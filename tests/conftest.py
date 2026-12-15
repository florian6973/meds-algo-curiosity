import dataclasses
import logging
from pathlib import Path

import pytest
import torch
from meds_algorithm.conformance.cases import AlgorithmCase

from curiosity_meds.config import CuriosityConfig
from curiosity_meds.curiosity_meds import STUB_PROFILES, create_repository

from .e2e import TEST_CONFIG, fitted_codes, prepare_meds_dev_run, run_e2e

# Many-core aarch64 CPUs run this tiny model fastest single-threaded; it also keeps CPU runs reproducible.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="curiosity_meds",
        create_repository=create_repository,
        # vocabulary_size: parameter and FLOP counts, checked by the shared scaling-interface test.
        configurations=(
            CuriosityConfig(vocabulary_size=7105),  # defaults: Curiosity-S size, two-stage context, n=100
            dataclasses.replace(TEST_CONFIG, vocabulary_size=200),
            CuriosityConfig(vocabulary_size=7105, train_flops_budget=1e17, budget_evaluations=10),
            CuriosityConfig(vocabulary_size=7105, capacity=2.0, race_column=None, horizon_days=730.0, n_samples=64, follow_up_days=0.0,
                            extension_warmup_epochs=0.0, extension_epochs=0.0, min_code_count=1, downsample_hours=None),
        ),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


SIGNAL_LOGS: list[str] = []


@pytest.fixture(scope="session")
def signal_run(tmp_path_factory):
    """One real lifecycle on the synthetic ICU fixture, shared by the behavior and artifact tests. Its log lines
    (every ``curiosity_meds`` record at INFO) are kept in ``SIGNAL_LOGS``."""
    logger, handler = logging.getLogger("curiosity_meds"), _Records()
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        return run_e2e(tmp_path_factory.mktemp("signal"), profile="zero_shot_materialized")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        SIGNAL_LOGS[:] = handler.lines


@pytest.fixture(scope="session")
def shuffled_run(tmp_path_factory):
    return run_e2e(tmp_path_factory.mktemp("shuffled"), profile="zero_shot_materialized", shuffle_outcomes=True)
