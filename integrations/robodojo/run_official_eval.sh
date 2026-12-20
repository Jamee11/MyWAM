#!/usr/bin/env bash
# One official evaluation case by default, using only the isolated runtime.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo 'usage: bash run_official_eval.sh TASK POLICY_PORT RUN_ID [EVAL_NUM=1]' >&2
  exit 2
fi
integration_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
task_name="$1"
policy_port="$2"
export ROBODOJO_RUN_ID="$3"
export EVAL_NUM="${4:-1}"
export PYTHONPATH="$integration_dir/RoboDojo:$integration_dir/RoboDojo/XPolicyLab"
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1 HF_HUB_OFFLINE=1
# Keep CUDA and Vulkan native device indices aligned on this host.
unset CUDA_VISIBLE_DEVICES ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
kit_args="--/app/extensions/registryEnabled=false --ext-folder $integration_dir/runtime_extensions"
kit_args+=' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera'
kit_args+=' --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0'
cd "$integration_dir/RoboDojo"
exec bash "$integration_dir/run_direct_loader.sh" -u -c \
  'import faulthandler, signal, runpy; faulthandler.register(signal.SIGUSR1, all_threads=False); runpy.run_path("src/eval_client/main.py", run_name="__main__")' \
  --task_name "$task_name" --env_cfg_type arx_x5 --num_envs 1 \
  --device_id 0 --policy_name OpenWAM \
  --port "$policy_port" --host 127.0.0.1 --protocol ws \
  --policy_server_url "ws://127.0.0.1:$policy_port" \
  --additional_info environment_smoke --seed 0 --headless --enable_cameras \
  --kit_args "$kit_args"
