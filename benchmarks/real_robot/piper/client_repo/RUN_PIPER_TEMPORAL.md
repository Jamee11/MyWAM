# 新版：滚动融合与平滑跟随

入口：`inference/agilex_inference_openwam_temporal.py`。先按原 `RUN_PIPER.md` 准备环境、相机和机械臂状态。
此脚本不会自动使能、复位或失能。不要与旧client同时运行。

## 只读检查（不发动作，需要已使能）

```bash
cd ~/client_repo
source scripts/activate.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN_DIR="$HOME/client_repo/logs/temporal/$(date +%Y%m%d_%H%M%S)_shadow"
python inference/agilex_inference_openwam_temporal.py \
  --host 210.45.70.21 --port 47380 \
  --prompt 'Place the mouse onto Cyan mat.' \
  --record-dir "$RUN_DIR" --shadow
```

## 现场确认后：3次预测，滚动融合

```bash
RUN_DIR="$HOME/client_repo/logs/temporal/$(date +%Y%m%d_%H%M%S)_execute"
mkdir -p "$RUN_DIR"
set -o pipefail
python -u inference/agilex_inference_openwam_temporal.py \
  --host 210.45.70.21 --port 47380 \
  --prompt 'Place the mouse onto Cyan mat.' \
  --record-dir "$RUN_DIR" --chunks 3 --mode rolling \
  --control_hz 30 --action_hz 5 --speed_percent 15 \
  --inference_rate 2 --blend_seconds 1.5 --tracking_smooth_seconds 0.30 \
  --pose_tolerance_mm 10 --pose_tolerance_deg 10 \
  --execute 2>&1 | tee "$RUN_DIR/client.log"
```

- `--chunks 3`表示最多请求3个模型chunk；新预测会融合、覆盖旧chunk剩余部分，最后采用的轨迹执行到末尾。**不再表示每个chunk的32步都执行完**，这是已确认的Kai0式滚动模式。
- 每次完整32×20原始预测仍保存在 `actions_N.npy` / `response_<record_id>.json`；模型输入、权重、归一化和相机处理不变。
- 默认1.5秒平滑融合，必要时自动加长窗口。无法在限速内融合时继续旧轨迹，并记录 `fusion_deferred`，不会强行跳到新目标。实际采用数看最终 `integrated_chunks`。
- 跟随落后时平滑减速，避免旧版逐帧停走；夹爪和双臂共用时间轴。参考轨迹预留部分速度/加速度余量，因此小幅运动也可能比原单段规划慢。
- `--inference_rate 2`只是请求频率上限，实际受HTTP推理和IK时间限制。`control_hz`是发布频率；不要拿30Hz的发布步数裁剪5Hz的原始action。
- Ctrl+C停止继续发目标，已发目标仍可能完成，电机保持使能；不是硬件急停。

## 对照与回退

- 新版关闭滚动融合、完整执行32步：把 `--mode rolling` 改为 `--mode full_chunk`，仍使用新版平滑时间轴。
- 原版完整32步入口保留：`inference/agilex_inference_openwam_smooth.py`。
- 真机改动前备份：`~/client_repo/backups/before_rolling_20261111T144126Z/`；模型服务和原client未被新版覆盖。
- 若复用已有日志目录，新版自动创建新的 `run_<时间>/` 子目录，实际目录会打印到终端，避免覆盖。

## 验收边界

已完成CPU回归、3组真实记录离线规划、2个保存轨迹边界融合，以及禁止全部运动API的真机shadow联调。尚未做新版实际运动/抓取验收，不能将离线回放改善等同现场抖动已消除。测试结束仍按原流程手动复位、现场支撑后失能。
