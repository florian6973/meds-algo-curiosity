"""Small backend-neutral command dispatcher."""

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from .curiosity_meds import create_repository


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # MEDS-DEV and Hydra-style commands pass unquoted lists such as splits=[held_out].
        if text.startswith("[") and text.endswith("]"):
            return [_value(item.strip()) for item in text[1:-1].split(",") if item.strip()]
        return text


def _configure_logging() -> None:
    """Stream step progress to stderr, one flushed line per record, so it reaches the step log while running.

    Core sends a step's stdout and stderr to ``logs/<step>.log`` (and, under SLURM, the job's output files) as they
    are written. Python block-buffers ``print`` to a file, whereas a logging handler flushes every record.
    ``LOG_LEVEL`` (default ``INFO``) sets the level. An existing configuration is kept.
    """
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@contextlib.contextmanager
def _exit_on_termination():
    """Turn SIGTERM (SLURM's signal at the time limit, before SIGKILL) into ``SystemExit`` so cleanup code runs: the
    runner removes its staging directory and releases the output's ``.<name>.lock``. Python's default would end the
    process at once and leave the lock, and a retry would then stop at "Artifact is locked". ``pretrain`` resumes
    from its last saved epoch (``_default_checkpoint_dir``). The previous handler is restored afterwards."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def main() -> None:
    repository = create_repository()
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        try:
            from meds_algorithm.orchestration.cli import main as run_profile
        except ImportError as error:
            raise SystemExit('Install the runner with: pip install "meds-algorithm-curiosity[orchestration]" (or uv sync --extra orchestration in a checkout)') from error
        arguments = sys.argv[2:]
        explicit_directory = any(arg == "--config-dir" or arg.startswith("--config-dir=") for arg in arguments)
        if not explicit_directory and not (Path.cwd() / "configs" / "runs").is_dir():
            arguments = ["--config-dir", str(Path(__file__).parent / "resources" / "runs"), *arguments]
        run_profile(repository, module="curiosity_meds", argv=arguments)
        return
    parser = argparse.ArgumentParser(description="Run one declared MEDS algorithm profile")
    parser.add_argument("command", help="run (prototype), profiles, commands, or a step name")
    parser.add_argument("--profile", choices=repository.profiles)
    parser.add_argument("arguments", nargs="*", metavar="key=value")
    args = parser.parse_intermixed_args()
    if args.command == "profiles":
        if args.arguments:
            parser.error("profiles does not accept key=value arguments")
        print("\n".join(repository.profiles))
        return
    try:
        profile = repository.select_profile(args.profile)
        if args.command == "commands":
            if args.arguments:
                parser.error("commands does not accept key=value arguments")
            print("\n".join(repository.profile_commands(profile)))
            return
        arguments = {}
        for item in args.arguments:
            if "=" not in item:
                parser.error(f"Expected key=value, got {item!r}")
            key, value = item.split("=", 1)
            if not key or key in arguments:
                parser.error(f"Empty or duplicate argument {key!r}")
            arguments[key] = _value(value)
        _configure_logging()
        with _exit_on_termination():
            repository.run(args.command, arguments, profile=profile)
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
