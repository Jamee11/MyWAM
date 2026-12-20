# Piper21952 真机部署与测试

当前入口：`client_repo/inference/agilex_inference_openwam_smooth.py`。
模型为 **21952**，GPU服务器端口 **5901**，机器人访问 **210.45.70.21:37217**。
旧 `run_piper_flask.sh` 默认12000/5902；本流程不用它。

## 1. GPU服务器：启动模型

现有服务正常时不用重复启动。重启前确认5901未被占用，GPU4有约26GiB以上可用显存：

```bash
cd /remote-home/jinminghao/OpenWAM
ss -ltnp 'sport = :5901'
nvidia-smi
```

确认原服务已停止后，下面命令放在独立终端或tmux中运行：

```bash
cd /remote-home/jinminghao/OpenWAM
export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="$PWD/outputs/real_robot/http_deps:$PWD"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -u benchmarks/real_robot/piper/serve_piper_flask.py \
  --checkpoint outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_21952.safetensors \
  --host 0.0.0.0 --port 5901 \
  --token-file outputs/real_robot/deploy_20261104/api_token \
  --record-dir outputs/real_robot/piper21952_flask/inference_records \
  --min-free-gib 0
```

另开终端检查服务，token不需要手动输入或重新生成：

```bash
cd /remote-home/jinminghao/OpenWAM
.venv/bin/python - <<'PY'
from pathlib import Path
import requests
token = Path('outputs/real_robot/deploy_20261104/api_token').read_text().strip()
r = requests.get('http://127.0.0.1:5901/health', headers={'Authorization': 'Bearer '+token}, timeout=10)
r.raise_for_status()
print(r.json())
PY
```

确认 `checkpoint_step_21952`、`horizon=32`、`action_dim=20`、`denoise_steps=10`。

## 2. 机械臂服务器：操作入口

```bash
ssh ubuntu@114.214.215.88
cd ~/client_repo
cat RUN_PIPER.md
```

完整机器人端命令见 [client_repo/RUN_PIPER.md](client_repo/RUN_PIPER.md)，真机同路径为 `~/client_repo/RUN_PIPER.md`。
顺序是：环境/相机/只读驱动 → 状态 → 使能 → 复位 → 推理测试 → 复位 → 失能。
当前末次确认两臂已失能；本次文档整理没有重新使能或移动。

## 3. 参数与记录

- 完整32步chunk；控制30Hz，动作名义10Hz，SDK速度20%。实际chunk时长由轨迹限速决定。
- 当前宽松版：反馈超时1秒，FK反馈差异10mm/10°；正常夹爪接触不再触发客户端中止。保留硬件故障与运动限速，模型输入输出不变。宽松版尚未做运动验收。
- IK/平滑轨迹精度默认5mm/5°，参数为 `--pose_tolerance_mm` / `--pose_tolerance_deg`；同一失败chunk的离线回放已通过，原始预测保持不变。
- 服务端原始输入输出：`outputs/real_robot/piper21952_flask/inference_records/<record_id>/`。
- 机器人端平滑轨迹、实测反馈和原始动作：`~/client_repo/logs/manual/<时间>/`；`response_*.json`中的record_id可关联两端记录。
- 详细诊断历史：[平滑客户端记录](../../../docs/PIPER21952_REAL_ROBOT_SMOOTH_CLIENT_20261106.md)。

## 最新续训Piper21200：另一台共享路径服务器启动

```bash
cd /remote-home/jinminghao/OpenWAM
GPU_ID=0 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_flask.sh
```

指定targeted8_grounding_guide_patchwam_gasfix的checkpoint_step_21200；沿用原token，原始输入输出写入outputs/real_robot/piper21200_grounding_guide_flask/inference_records。GPU_ID/PORT可改，不会停止已有服务。可用TOKEN_FILE/PYTHON_BIN/RECORD_DIR覆盖路径。仅提供启动器，不代表已在另一台机器部署验收。当前真机smooth客户端的固定权重SHA校验已按用户要求默认注释，仅保留21200的SHA参考；服务端仍记录实际权重SHA。

### 双卡启动（另一台机器GPU7主体/GPU2 T5）

停止该机器上原Piper单卡服务后运行：

```bash
cd /remote-home/jinminghao/OpenWAM
MODEL_GPU_ID=7 TEXT_GPU_ID=2 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_split_flask.sh
```

GPU7为模型主体，GPU2为T5（约11GiB），不足时CPU权重保留并等待可用显存。模型输入输出不变。日志：outputs/real_robot/piper21200_grounding_guide_flask/server.log；新进程每条失败记录的error.json含完整Traceback。

## Kai0式滚动融合新版（2026-11-11）

真机与项目入口：client_repo/inference/agilex_inference_openwam_temporal.py。命令见[RUN_PIPER_TEMPORAL.md](client_repo/RUN_PIPER_TEMPORAL.md)；差异、证据与验证范围见[审计报告](../../../docs/PIPER_KAI0_ROLLING_SMOOTHING_AUDIT_20261111.md)。新client不需重启server，旧完整32步入口保留。
