#!/usr/bin/env bash
# Reuse the official installer functions, keeping the environment prefix local.
set -euo pipefail
integration_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$integration_dir/env/bin:$PATH"
export CONDA_PREFIX="$integration_dir/env"
export CONDA_DEFAULT_ENV="$integration_dir/env"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
source "$integration_dir/RoboDojo/scripts/install.sh" --help
if [[ "$(python -c 'import sys; print(sys.prefix)')" != "$integration_dir/env" ]]; then
  echo 'Incorrect environment prefix' >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  set -- base_deps isaacsim isaaclab curobo
fi
for step in "$@"; do
  case "$step" in
    base_deps|isaacsim|isaaclab|curobo) "setup_$step" ;;
    *) echo "Unsupported runtime step: $step" >&2; exit 1 ;;
  esac
done
