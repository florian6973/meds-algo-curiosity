"""Low-memory preprocessing (0.1.7): the streaming vocabulary fit is byte-identical to the 0.1.6 fit that collected
the whole training split, and the flat pretraining sequences are the 0.1.6 per-subject arrays."""

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from curiosity_meds import Curiosity, CuriosityConfig, _model, _tokenizer
from curiosity_meds._tokenizer import (
    AGE_TOKENS,
    ATTRIBUTES,
    BIRTH_CODE,
    BOS,
    EOS,
    LAB_BUCKETS,
    LAB_LEVELS,
    PAD,
    TIME_BUCKETS,
    UNK,
    _numeric,
    _races,
    _sub_token,
    _time_token,
    _Vocabulary,
    _with_columns,
    split_code,
    year_token,
)
from curiosity_meds.curiosity_meds import _training_sequences


def _reference_fit(train: pl.LazyFrame, config: CuriosityConfig, race: pl.LazyFrame | None,
                   hierarchy: tuple[dict, ...] = ()) -> _Vocabulary:
    """``_Vocabulary.fit`` as of 0.1.6 (verbatim): it collects the whole split, the reference for the streaming fit."""
    rows = _with_columns(train).filter(pl.col("code") != BIRTH_CODE).collect()
    timed = rows.filter(pl.col("time").is_not_null())
    floor = max(config.min_code_count, config.min_code_share * timed.height)

    def kept(values: pl.Series) -> list[str]:
        """Values seen at least ``floor`` times (one threshold for codes, result and attribute values)."""
        counts = values.drop_nulls().value_counts()
        return sorted(counts.filter(pl.col("count") >= floor)[values.name].to_list())

    # Whole codes, or (hierarchy) heads and depth-tagged sub-parts, each kept by the same threshold.
    code_counts = dict(rows["code"].value_counts().iter_rows())
    splits = {code: split_code(code, hierarchy) for code in code_counts} if hierarchy else {}
    whole, heads, subs, joiners = {}, {}, {}, {}
    for code, n in code_counts.items():
        split = splits.get(code)
        if split is None:
            whole[code] = n
            continue
        head, parts, joiner = split
        heads[head] = heads.get(head, 0) + n
        joiners[head] = joiner
        for depth, part in enumerate(parts, 1):
            subs[(depth, part)] = subs.get((depth, part), 0) + n
    codes = sorted(code for code, n in whole.items() if n >= floor)
    kept_heads = sorted(head for head, n in heads.items() if n >= floor)
    kept_subs = sorted(key for key, n in subs.items() if n >= floor)
    known_heads, known_subs = set(kept_heads), set(kept_subs)
    split_known = [code for code, split in splits.items() if split is not None and split[0] in known_heads]
    split_codes = sorted(code for code in split_known
                         if all((depth, part) in known_subs for depth, part in enumerate(splits[code][1], 1)))
    in_vocabulary = rows.filter(pl.col("code").is_in([*codes, *split_known]))
    numeric = in_vocabulary.filter(_numeric())
    bucketed = numeric.group_by("code").len().filter(pl.col("len") >= config.min_bucket_observations)["code"]
    text = in_vocabulary.filter(pl.col("numeric_value").is_null() & pl.col("text_value").is_not_null())
    text_codes = kept(text["code"])
    results = kept(text.filter(pl.col("code").is_in(text_codes))["text_value"])
    attributes = [f"ATTR//{c.upper()}//{v}" for c in ATTRIBUTES for v in kept(in_vocabulary[c])]
    quantiles = {}
    if len(bucketed):
        stats = numeric.filter(pl.col("code").is_in(bucketed.implode())).group_by("code").agg(
            pl.col("numeric_value").min().alias("min"),
            *(pl.col("numeric_value").quantile(level, "linear").alias(f"q{i}") for i, level in enumerate(LAB_LEVELS)),
            pl.col("numeric_value").max().alias("max"),
        )
        columns = ["min", *(f"q{i}" for i in range(len(LAB_LEVELS))), "max"]
        quantiles = {row["code"]: tuple(float(row[c]) for c in columns) for row in stats.iter_rows(named=True)}
    races = sorted(_races(race.collect() if race is not None else None)["race"].unique().to_list())
    starts = timed.group_by("subject_id").agg(pl.col("time").min())["time"].dt.year()
    years = sorted({year_token(y) for y in range(int(starts.min()), int(starts.max()) + 1)}) if len(starts) else []
    tokens = (
        PAD, BOS, EOS, UNK,
        *(_time_token(name) for name, _, _ in TIME_BUCKETS), _time_token("6mt"),
        *AGE_TOKENS, *years, *(f"RACE//{value}" for value in races),
        *(f"LABQ//{i}" for i in range(1, LAB_BUCKETS + 1)),
        *(f"RESULT//{v}" for v in results), "RESULT//[OTHER]", "RESULT//[MISSING]",
        *attributes,
        *(f"CODE//{code}" for code in codes),
        *(f"CODE//{head}" for head in kept_heads),
        *(_sub_token(depth, part) for depth, part in kept_subs),
    )
    cutoff = timed["time"].max()
    return _Vocabulary(tuple(dict.fromkeys(tokens)), quantiles, tuple(text_codes),
                       (cutoff or datetime(1970, 1, 1)).isoformat(), tuple(hierarchy),
                       {head: joiners[head] for head in kept_heads}, tuple(split_codes))


T0 = datetime(2150, 1, 1)
ICD_RULES = ({"regex": "^DIAGNOSIS//ICD//(9|10)(CM)?//", "separator": None, "widths": [3, 2, 2]},
             {"regex": "^DIAGNOSIS//", "separator": "|", "widths": None})
SCHEMA = {"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float32,
          "text_value": pl.String, "route": pl.String, "dose": pl.String, "race": pl.String}
RACES = ["WHITE", "BLACK", "ASIAN", "OTHER", "HISPANIC"]


def _synthetic_meds(directory, shards=4, subjects=40, seed=0):
    """A multi-shard train split: static and birth rows, races (some static, some changing), labs with numeric values
    (ties, NaN, infinities, nulls) and codes under and over every floor, text results, attributes, hierarchy-split
    ICD and separator codes, deaths, rare codes."""
    rng = np.random.default_rng(seed)
    labs = [f"LAB//{i}//mg/dL" for i in range(10)]
    texts = [f"LAB//TEXT//{i}" for i in range(4)]
    icd = [f"DIAGNOSIS//ICD//{v}//{letter}{n:02d}{s}" for v in (9, 10) for letter in "EIJ" for n in range(10, 14)
           for s in ("", "1", "65", "001A")]
    separated = [f"DIAGNOSIS//{a}|{b}|{c}" for a in ("cardio", "renal") for b in ("shock", "failure") for c in ("x", "y z")]
    meds = [f"MEDICATION//{i}" for i in range(6)]
    paths = []
    for shard in range(shards):
        rows = []
        for subject in range(shard * 1000, shard * 1000 + subjects):
            start = T0 + timedelta(days=int(rng.integers(-15 * 365, 5 * 365)))
            rows.append((subject, None, rng.choice(["GENDER//F", "GENDER//M"])))
            rows.append((subject, start - timedelta(days=int(rng.integers(1, 90 * 365))), BIRTH_CODE))
            if rng.random() < 0.2:
                rows.append((subject, None, "STATIC//RACE", None, None, None, None, str(rng.choice(RACES))))
            times = sorted(start + timedelta(minutes=int(m)) for m in rng.choice(400_000, int(rng.integers(5, 60)), replace=False))
            for k, time in enumerate(times):
                kind = rng.random()
                if k < 2 and rng.random() < 0.7:
                    rows.append((subject, time, "ADMISSION", None, None, None, None, str(rng.choice(RACES))))
                elif kind < 0.45:
                    code = labs[min(int(rng.zipf(1.6)) - 1, len(labs) - 1)]
                    draw = rng.random()
                    value = (float("nan") if draw < 0.03 else float("inf") if draw < 0.05 else None if draw < 0.1
                             else float(np.round(rng.normal(5 * len(code), 10), 1)))
                    text = "Neg" if value is None and rng.random() < 0.5 else None
                    rows.append((subject, time, code, value, text))
                elif kind < 0.6:
                    code = texts[min(int(rng.zipf(1.8)) - 1, len(texts) - 1)]
                    value = None if rng.random() < 0.9 else float(rng.integers(0, 3))
                    text = None if rng.random() < 0.1 else str(rng.choice(["Neg", "Pos", "Weird", f"rare{rng.integers(50)}"]))
                    rows.append((subject, time, code, value, text))
                elif kind < 0.75:
                    rows.append((subject, time, str(icd[min(int(rng.zipf(1.3)) - 1, len(icd) - 1)])))
                elif kind < 0.82:
                    rows.append((subject, time, str(rng.choice(separated))))
                elif kind < 0.95:
                    rows.append((subject, time, str(rng.choice(meds)), None, None, str(rng.choice(["IV", "PO", "SC", None])),
                                 str(rng.choice(["1", "2", f"d{rng.integers(40)}"]))))
                else:
                    rows.append((subject, time, f"RARE//{rng.integers(30)}", float(rng.normal())))
            if rng.random() < 0.15:
                rows.append((subject, times[-1] + timedelta(days=1), "MEDS_DEATH"))
        frame = pl.DataFrame([(*r, *([None] * (8 - len(r)))) for r in rows], orient="row", schema=SCHEMA)
        path = directory / "data" / "train" / f"{shard}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.sample(fraction=1.0, shuffle=True, seed=shard).write_parquet(path)  # rows in no particular order
        paths.append(path)
    return paths


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    return _synthetic_meds(tmp_path_factory.mktemp("meds"))


@pytest.fixture
def train(shards):
    return pl.scan_parquet(shards)


CONFIGS = [
    CuriosityConfig(min_code_count=1, min_code_share=0.0, min_bucket_observations=1),
    CuriosityConfig(min_code_count=8, min_code_share=0.0, min_bucket_observations=30),
    CuriosityConfig(min_code_count=2, min_code_share=0.004, min_bucket_observations=100),
    CuriosityConfig(),  # defaults: most codes rare, no value buckets
]


def _saved(vocabulary, path):
    vocabulary.save(path)
    return path.read_bytes()


@pytest.mark.parametrize("hierarchy", [(), ICD_RULES], ids=["whole", "hierarchy"])
@pytest.mark.parametrize("config", CONFIGS, ids=["floor1", "floor8", "share", "defaults"])
@pytest.mark.parametrize("batch", [None, 1, 150], ids=["one-batch", "per-code", "batched"])
def test_streaming_fit_saves_the_same_vocabulary(train, config, hierarchy, batch, tmp_path, monkeypatch):
    if batch is not None:
        monkeypatch.setattr(_tokenizer, "_QUANTILE_BATCH_VALUES", batch)
    algorithm = Curiosity(config)
    reference = _reference_fit(train, config, algorithm._race(train), hierarchy)
    fitted = _Vocabulary.fit(train, config, algorithm._race(algorithm._race_rows(train)), hierarchy)
    assert _saved(fitted, tmp_path / "new.json") == _saved(reference, tmp_path / "old.json")
    saved = json.loads((tmp_path / "new.json").read_text())
    if config.min_code_count == 8:  # the dataset exercises what it should
        assert saved["quantiles"] and saved["text_codes"] and any(t.startswith("RACE//") for t in saved["tokens"])
        assert any(t.startswith("ATTR//DOSE//") for t in saved["tokens"])
        assert any(t.startswith("RESULT//") and "[" not in t for t in saved["tokens"])
        assert "CODE//RARE//1" not in saved["tokens"] and bool(saved["split_codes"]) == bool(hierarchy)


def test_streaming_fit_without_optional_columns(train, tmp_path):
    config = CONFIGS[1]
    bare = train.select("subject_id", "time", "code", "numeric_value")
    assert _saved(_Vocabulary.fit(bare, config, None), tmp_path / "new.json") == _saved(
        _reference_fit(bare, config, None), tmp_path / "old.json")


def _reference_pack(sequences, pad_id, length):
    """``_model._pack`` as of 0.1.6, on a list of per-subject arrays."""
    if not sequences:
        return np.empty((0, length), dtype=np.int64)
    stream = np.concatenate(sequences).astype(np.int64)
    windows = int(np.ceil(len(stream) / length))
    padded = np.full(windows * length, pad_id, dtype=np.int64)
    padded[: len(stream)] = stream
    return padded.reshape(windows, length)


def test_pretraining_sequences_are_the_per_subject_arrays(shards, train, tmp_path):
    config = CONFIGS[1]
    algorithm = Curiosity(config)
    vocabulary = _Vocabulary.fit(train, config, algorithm._race(algorithm._race_rows(train)), ICD_RULES)
    data, reference = tmp_path / "prepared", []
    for shard in shards:  # what preprocess_data writes, and the 0.1.6 pretraining arrays
        frame = pl.read_parquet(shard)
        events, subjects = vocabulary.events(frame, algorithm._race(frame.lazy()).collect(), config)
        for kind, table in (("events", events), ("subjects", subjects)):
            (data / kind / "train").mkdir(parents=True, exist_ok=True)
            table.write_parquet(data / kind / "train" / shard.name)
    for shard in sorted((data / "events" / "train").rglob("*.parquet")):
        subjects = pl.read_parquet(data / "subjects" / "train" / shard.name)
        rows = vocabulary.sequences(pl.read_parquet(shard), subjects)["tokens"].to_list()
        reference += [np.asarray(row, dtype=np.int64) for row in rows]
    sequences = _training_sequences(vocabulary, data, "train")
    assert sequences.tokens.dtype == np.int32 and len(sequences) == len(reference) == 4 * 40
    assert all(np.array_equal(a, b) for a, b in zip(sequences, reference, strict=True))
    assert sequences.total == sum(len(s) for s in reference)
    # Same packed windows, in storage and in a shuffled order, and the same stage-1 checkpoint key.
    order = np.random.default_rng(0).permutation(len(reference))
    for length in (16, 100):
        assert np.array_equal(_model._pack(sequences, 0, length), _reference_pack(reference, 0, length))
        assert np.array_equal(_model._pack(sequences, 0, length, order),
                              _reference_pack([reference[i] for i in order], 0, length))
        assert _model._windows(sequences, length) == len(_reference_pack(reference, 0, length))
    key = (CuriosityConfig(), 10_000, 0, 0)
    assert _model._stage1_key(key[0], sequences, _model.Sequences.of([]), *key[1:]) == _model._stage1_key(
        key[0], reference, [], *key[1:])
    assert len(_training_sequences(vocabulary, data, "tuning")) == 0


def test_pack_of_no_sequences():
    assert _model._pack(_model.Sequences.of([]), 0, 8).shape == (0, 8)
