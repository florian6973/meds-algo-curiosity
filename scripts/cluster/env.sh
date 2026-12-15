#!/usr/bin/env bash
# Sourced by step.sh on a compute node, from the run's code snapshot.
# Builds (once per uv.lock) a shared, locked environment and puts it on PATH. The project itself is not installed
# into it: each run imports its own snapshot through PYTHONPATH, so concurrent runs at different commits cannot
# overwrite each other's code.
set -euo pipefail

SMS_SPACE="${SMS_SPACE:-/groups/mm6677_gp/$USER/sms-space}"
export UV_CACHE_DIR="$SMS_SPACE/uv/cache"
export UV_PYTHON_INSTALL_DIR="$SMS_SPACE/uv/python"
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "[env] uv not found; installing it to ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi

lock_id="$(sha256sum uv.lock | cut -c1-12)"
export UV_PROJECT_ENVIRONMENT="$SMS_SPACE/envs/curiosity-$lock_id"
mkdir -p "$SMS_SPACE/envs"
echo "[env] environment $UV_PROJECT_ENVIRONMENT"
flock "$UV_PROJECT_ENVIRONMENT.lock" uv sync --locked --no-install-project --python 3.12

export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c "import curiosity_meds, sys; print('[env] curiosity_meds from', curiosity_meds.__file__, 'python', sys.version.split()[0])"
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
