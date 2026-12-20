# Piper21952：机器人端操作

GPU服务：`210.45.70.21:37217` → GPU服务器5901。token沿用 `~/openwam_api_token`。
当前两臂已失能。以下运动/使能/失能命令由现场人员手动执行；使能和失能时支撑双臂，失能可能下垂。

## 1. 每个终端准备环境

```bash
cd ~/client_repo
source scripts/activate.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

先检查已有相机/驱动，正常运行就跳过下面的启动步骤：

```bash
rosnode list
rostopic hz /camera_f/color/image_raw
# Ctrl+C仅结束这个频率检查
```

若ROS尚未启动，另开三个终端。A/C准备上述环境；B按下面单独切换相机环境：

```bash
# 终端A
roscore

# 终端B：三相机
source ~/miniconda3/etc/profile.d/conda.sh
conda activate kai0_ros1
source ~/catkin_ws/devel/setup.bash
roslaunch realsense2_camera rs_multiple_devices.launch \
  serial_no_camera1:=236522071783 serial_no_camera2:=215522070483 serial_no_camera3:=838212073971 \
  camera1:=camera_f camera2:=camera_l camera3:=camera_r

# 终端C：仅反馈，不自动使能；保持mode=0，勿另开Kai0控制程序
roslaunch piper start_ms_piper.launch mode:=0 auto_enable:=false
```

## 2. 状态、使能、复位

在操作终端准备环境，打开执行臂供电，检查CAN和状态：

```bash
ip -brief link show can_left
ip -brief link show can_right
python scripts/arm_power.py status
```

若提示 `No fresh robot feedback`，先检查执行臂供电和CAN；仅SSH能连接、CAN接口up不代表机械臂已有反馈。

确认现场可运动后使能，再复位到训练初始关节零位、张开夹爪：

```bash
python scripts/arm_power.py enable
python scripts/reset_to_zero.py
```

复位完成显示 `reset_complete`；复位脚本不会使能或失能。零位指六轴关节0°，不是EEF坐标全零。
失能后J2/J3可能偏出URDF标称边界约2°；新版允许起始偏差最多3°，先发边界内的小修正目标再平滑回零，所有目标保持在标称范围内。超过3°会打印具体关节与偏差并停止。
复位已提速：最短轨迹3秒，关节路径限速30°/s、末端0.16m/s、SDK速度40%；保留平滑起停和跟随检查。大幅回零会按路径延长，不保证3秒到位。此参数只用于复位，不改变推理执行速度。

## 3. 每次推理测试

只采集真实观测并请求模型/规划，不发送动作（需要已使能）：

```bash
RUN_DIR="$HOME/client_repo/logs/manual/$(date +%Y%m%d_%H%M%S)_shadow"
python inference/agilex_inference_openwam_smooth.py \
  --host 210.45.70.21 --port 37217 \
  --prompt 'Place the gray bowl onto the green plate.' \
  --record-dir "$RUN_DIR" --shadow
```

实际执行3个完整chunk；将 `--chunks 3` 改成1或10即可：

```bash
RUN_DIR="$HOME/client_repo/logs/manual/$(date +%Y%m%d_%H%M%S)_execute"
mkdir -p "$RUN_DIR"
set -o pipefail
python -u inference/agilex_inference_openwam_smooth.py \
  --host 210.45.70.21 --port 37217 \
  --prompt 'Place the gray bowl onto the green plate.' \
  --record-dir "$RUN_DIR" --chunks 3 \
  --control_hz 30 --action_hz 10 --speed_percent 20 \
  --feedback_timeout 1 --feedback_fk_mm 10 --feedback_fk_deg 10 \
  --pose_tolerance_mm 5 --pose_tolerance_deg 5 \
  --execute 2>&1 | tee "$RUN_DIR/client.log"
```

`chunk_complete`表示一个完整32步chunk完成；最后 `complete`确认总数。每个chunk重新取图和实测状态。
`--speed_percent`是SDK速度；`--action_hz`是轨迹名义节拍，均不是模型推理频率。
IK/平滑轨迹允许偏离预测目标5mm/5°（内部IK留5%平滑余量）；这是客户端规划精度阈值，和FK反馈检查10mm/10°不同。原始预测不改，完整32步保留。
换任务只改prompt。Ctrl+C停止程序继续发目标，电机保持使能；不是硬件急停，已发目标仍可能完成，不会自动失能。

## 4. 测试结束

先等推理程序退出；需要复位并失能时依次执行：

```bash
python scripts/reset_to_zero.py
# 确认reset_complete，现场支撑好双臂后再执行：
python scripts/arm_power.py disable
python scripts/arm_power.py status
```

确认左右 `enabled` 全为false。失能不等于断电；不要同时运行复位和推理程序。

## 5. 日志

- 本次推理：`$RUN_DIR`，含三图、state/actions、trajectory、events.jsonl和response中的record_id。此命令不自动录视频。
- 复位：`~/client_repo/logs/resets/<时间>/`；使能/失能：`~/client_repo/logs/arm_power/`。
- 当前宽松版通过24项离线测试，尚未运动验收；Piper硬件故障仍会停止客户端。模型权重、输入输出与坐标编码不变。

交接更新（2026-11-06）：助手此前启动的ROS master和Piper反馈驱动已停止，相机旧进程已退出；请自行按第1节启动。GPU模型服务保留。本次停止进程未发送电机控制指令。
