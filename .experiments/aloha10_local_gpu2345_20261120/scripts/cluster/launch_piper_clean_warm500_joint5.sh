#!/usr/bin/env bash
set -euo pipefail
root=/home/mingfeihangroup/xiaoming/projects/OpenWAM
code="$root/.experiments/piper_clean_warm500_joint5_20261116"
cd "$code"
export PIPER_ARCHIVE_MANIFEST="$root/datasets/piper_train_rgb_only_20261110/manifest.clean1988_train_20261116.json"
export PIPER_INITIAL_CKPT="/home/mingfeihangroup/xiaoming/ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors"
run_root="$root/outputs/piper_sidecar/clean_warm500_joint5_job${SLURM_JOB_ID}"
export PIPER_ARCHIVE_OUTPUT="$run_root/warmup/runs" PIPER_DIRECT_START=1
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HDF5_USE_FILE_LOCKING=FALSE TORCH_WARM_POOL=0
export TORCH_EXTENSIONS_DIR="$code/.cache/torch_extensions" TRITON_CACHE_DIR="$code/.cache/triton"
unset PYTHONHOME PYTHONPATH EA_HANDOVER_DIR EA_GAS_CHECK_DIR EA_STOP_AFTER_OPT_STEPS
python="$root/.venv/bin/python"
if [[ "${CHECK_ONLY:-}" == warmup ]]; then
 exec "$python" scripts/train_piper_archive_patchwam.py --config-name=train_piper_clean_grounded_warmup500 --cfg job --resolve
fi
if [[ "${CHECK_ONLY:-}" == joint ]]; then
 export PIPER_INITIAL_CKPT="$run_root/warmup/pending/checkpoint_step_500.safetensors"
 export PIPER_ARCHIVE_OUTPUT="$run_root/joint/runs"
 exec "$python" scripts/train_piper_archive_patchwam.py --config-name=train_piper_clean_grounded_joint5epochs --cfg job --resolve
fi
mkdir -p "$run_root"
echo warmup > "$run_root/current_stage.txt"
"$python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc_per_node=4 \
 scripts/train_piper_archive_patchwam.py --config-name=train_piper_clean_grounded_warmup500 > "$run_root/warmup.log" 2>&1
PIPER_INITIAL_CKPT=$("$python" - "$run_root" <<'PY'
from pathlib import Path
import json,sys
files=list((Path(sys.argv[1])/'warmup/runs').glob('*/checkpoint_step_500.safetensors'));assert len(files)==1,files
p=files[0];assert p.stat().st_size==24862363126
with p.open('rb') as f:n=int.from_bytes(f.read(8),'little');h=json.loads(f.read(n))
assert sum(k.startswith('sidecar.') for k in h)==140
assert n+8+max(v['data_offsets'][1] for k,v in h.items() if k!='__metadata__')==p.stat().st_size
print(p)
PY
)
export PIPER_INITIAL_CKPT
export PIPER_ARCHIVE_OUTPUT="$run_root/joint/runs"
echo joint > "$run_root/current_stage.txt"
"$python" -m torch.distributed.run --standalone --local-addr=127.0.0.1 --nproc_per_node=4 \
 scripts/train_piper_archive_patchwam.py --config-name=train_piper_clean_grounded_joint5epochs > "$run_root/joint.log" 2>&1
"$python" - "$run_root" <<'PY'
from pathlib import Path
import json,sys
files=list((Path(sys.argv[1])/'joint/runs').glob('*/checkpoint_step_5705.safetensors'));assert len(files)==1,files
assert files[0].stat().st_size==24862363126
for rank in range(4):
 with (files[0].parent/f'metrics_rank{rank}.jsonl').open('rb') as f:f.seek(max(0,(files[0].parent/f'metrics_rank{rank}.jsonl').stat().st_size-5000));row=json.loads(f.read().splitlines()[-1])
 assert(row['optimizer_step'],row['micro_step'])==(5705,11410)
PY
echo complete > "$run_root/current_stage.txt"
