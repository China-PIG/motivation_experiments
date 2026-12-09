#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ${1:-} == --help ]]; then
    printf '%s\n' 'Usage: bash setup_server.sh' 'Optional variables: PYTHON, ALFWORLD_DATA.'
    exit 0
fi
if (( $# )); then
    printf 'Use environment variables for configuration. See bash setup_server.sh --help.\n' >&2
    exit 2
fi

export ALFWORLD_DATA="${ALFWORLD_DATA:-$PWD/alfworld-data}"
python_bin=${PYTHON:-python3.11}
if [[ -z ${PYTHON:-} ]] && ! command -v "$python_bin" >/dev/null; then
    python_bin=python3
fi
venv_python=.venv/bin/python
if [[ ! -x "$venv_python" ]] || ! "$venv_python" -c 'import pip' >/dev/null 2>&1; then
    "$python_bin" -m venv .venv
fi
"$venv_python" - <<'PY'
import sys

if not (3, 9) <= sys.version_info[:2] <= (3, 12):
    sys.exit("Use Python 3.9–3.12 for TextWorld (3.11 recommended). Set PYTHON to its executable and use a new .venv.")
PY

printf '\nChecking out the pinned memory implementations\n'
"$venv_python" - <<'PY'
import subprocess
from run_alfworld import UPSTREAM

for path, (url, version) in UPSTREAM.items():
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--quiet", str(path)], check=True)
    if not (path / ".git").exists():
        raise SystemExit(f"Expected a Git checkout at {path}")
    git = ["git", "-C", str(path)]
    head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], capture_output=True, text=True)
    if head.returncode == 0 and head.stdout.strip() != version:
        raise SystemExit(f"{path} already has a different checkout. Expected commit {version}.")
    if head.returncode != 0:
        subprocess.run([*git, "fetch", "--depth=1", url, version], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", version], check=True)
    print(f"{path.name}: {version}", flush=True)
PY

printf '\nInstalling Python dependencies\n'
export PATH="$PWD/.venv/bin:$PATH"
"$venv_python" -m pip install 'alfworld==0.4.2' 'textworld[pddl]==1.8.0' openai pyyaml requests termcolor matplotlib

if ! "$venv_python" - <<'PY'
import os
from pathlib import Path
from run_alfworld import missing_data

raise SystemExit(bool(missing_data(Path(os.environ["ALFWORLD_DATA"]))))
PY
then
    printf '\nDownloading ALFWorld data to %s\n' "$ALFWORLD_DATA"
    .venv/bin/alfworld-download --data-dir "$ALFWORLD_DATA"
else
    printf '\nUsing existing ALFWorld data at %s\n' "$ALFWORLD_DATA"
fi

printf '\nChecking environment startup without a model\n'
"$venv_python" run_alfworld.py --check-setup --data "$ALFWORLD_DATA"
