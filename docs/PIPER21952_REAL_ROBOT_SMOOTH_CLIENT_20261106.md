# Piper21952 平滑部署客户端（2026-11-06）

更新时间：2026-11-06T03:51:57.828793+00:00。

**新版代码已放到本地和真机client_repo，仅完成离线验证；未启动新版真机控制。用户已要求停止移动，下一次运动必须先请求并等确认。双臂保持使能，不自动失能、断电或急停。**

## 已确认的问题

此前用户授权的10个完整chunk已发送320次目标更新，控制器无故障，结束后实测motion_status均0。最终灰碗仍未放入绿盘，不计任务成功。

旧bounded调试版每步同步做IK、重新模式握手、按实测位置截短目标；实际更新3.85–4.92Hz，SDK速度5%。左臂对原模型目标位置误差均值43.27mm、最大130.73mm，目标推进比例中位0.0864。处理全部32行不等于每个原始目标到位。当前试验不能排除控制跟随/阶段不同步，不能单独判断模型没训好。

## Kai0参考与本版参数

已读取用户指定`benchmarks/real_robot/piper/agilex_inference_openpi_temporal_smoothing.py`及真机`kai0_repo`对应脚本、Readme_dual_arm.md和部署手册。

Kai0文档采用30Hz发布、2Hz推理、50步、latency_k24、min_smooth_steps12；参考代码的网络线程/控制线程分离，StreamActionBuffer线性过渡新旧序列。现有ROS驱动MotionCtrl_2硬编码100%。这是参考配置，不代表可以将14维关节/50步/24步裁剪/100%直接搬到OpenWAM。

| 项目 | 新版 |
|---|---|
| 模型接口 | 保留三相机、实测EEF20、原始32×20绝对动作 |
| 执行顺序 | 全32行保留，整块预规划，不按实测位置反复截成一小部分 |
| 控制循环 | 独立30Hz，循环中不做网络请求/IK/逐点模式握手 |
| 模型动作名义时间轴 | 10Hz，可用action_hz改回5；超动态限制时重定时，不追赶跳点 |
| 请求频率 | inference_rate=2仅为上限；完整chunk执行完才使用下一块，实际频率取决于轨迹和服务器耗时 |
| SDK速度 | 建议首次待验证值20%，替代旧5%；并非已完成真机速度验证 |
| 物理动态上限 | 关节25°/s、100°/s²、2000°/s³；EEF线速度0.10m/s、角速度30°/s |
| 平滑 | 关节空间零相位Gaussian去高频，五次起落过渡；夹爪不做Gaussian，保持同一轨迹时钟 |
| 目标近似误差 | 默认最多3mm/2°，属于执行规划而非修改模型预测；可用pose_tolerance参数收紧 |
| 跟随滞后 | 超过3°或10mm时暂停轨迹时钟，夹爪阶段一起暂停；不跳过后续行 |
| 完成判据 | 末端/关节实际到位后才使用下一chunk；完成标志作为日志，不因标志异常自动失能 |

名义10Hz不是声称训练数据固定10Hz。新方案不能同时保证2Hz换块和旧32步全部执行，因此默认遵守用户的完整chunk要求，不照搬Kai0提前覆盖旧chunk/裁剪24步。推理和IK在后台工作时，控制线程保持最后目标；不会不断发起运动以填补网络等待。

## 输入输出不变的证据

- 新模型输入始终由实测SDK关节/夹爪构造，沿用已验证的FKsim和SAPIEN joint6变换；绝不使用平滑后的计划状态冒充观测。
- 10组保存的EEF20输入逐元素/位级一致。
- 两组相同原图、状态、prompt重新请求原5901服务，全部32×20原始预测逐元素/位级一致。记录见model_contract.json。
- 未修改权重、归一化、三相机布局/颜色/拼图、prompt、80维槽位、去噪步数/CFG、server或训练代码。
- 原始actions_N.npy/响应JSON单独保存；平滑后的trajectory_N.npz、实际command和实测反馈分开记录。规划不会原地改写模型动作数组。

## 具体代码

本地：
- `benchmarks/real_robot/piper/client_repo/inference/agilex_inference_openwam_smooth.py`
- `benchmarks/real_robot/piper/client_repo/inference/smooth_trajectory.py`
- `kinematic_frames.py`只为控制IK增加可选权重/求解状态，model_pose/state20未改。

真机：以上文件已复制到`/home/ubuntu/client_repo/inference/`。原bounded客户端、原robot.json、Kai0文件和模型均保留。SDK反馈辅助继续复用已有scripts/fixed_joint_probe.py中的只读函数；新客户端不调用其测试main/send/enable分支。

预规划对每个原始目标求合法IK，目标几何误差受显式容差约束；若软权重IK在两个容差间权衡失败，使用约束可行性IK寻找邻近解，仍不放宽关节限位/丢点。平滑后再验证目标误差；时间参数化分别约束关节与真实URDF计算的末端速度。速度限制不会靠每一帧重新截短空间目标实现。

30Hz循环只读取反馈、采样轨迹和发JointCtrl/必要GripperCtrl。控制模式/SDK速度在开始时只握手一次；调度延迟不补发一串过期目标。退出/错误均不调用EnableArm、DisableArm、EmergencyStop或复位，保持现有驱动目标，等待用户决定下一步。

## 离线验收

14项CPU回归通过：完整32行/原数组不变、速度/加速度/jerk界限、边界连续、关节限位、夹爪相位、跟随滞后时共同暂停、调度卡顿不跳时钟、异常指令跳变拒绝、无硬件/网络的回放入口、非法参数与短chunk拒绝。

真实保存的10个chunk全部预规划通过，所有32行保留；每组规划约0.8–1.5秒，规划轨迹时长6.76–8.31秒，最大目标误差不超过3mm/2°，动态限制通过。轨迹时长包含物理重定时，不能把名义10Hz解释成必定3.2秒走完；这次规划的是完整目标路径，不是旧版实际只追一小部分。未来真机速度与平滑效果尚需确认后的单chunk验证。

真机环境已运行--help和--replay离线检查，输出hardware_connected=false；没有实例化SDK、ROS节点或发送控制命令。

证据：`outputs/real_robot/piper21952_smooth_client_20261106/`中的acceptance_manifest.json、tests_final.log、replay_results.json、model_contract.json及trajectory_N.npz。之前失败/调参日志保留，不计成实机成功。

## 使用方式

无需机械臂的离线回放：

```bash
cd /home/ubuntu/client_repo
source scripts/activate.sh
python inference/agilex_inference_openwam_smooth.py \
  --replay logs/place_container_plate_20261106/full32_5hz_05_10chunks \
  --record-dir logs/place_container_plate_20261106/smooth_offline_check \
  --chunks 10
```

**以下是下一次获用户明确运动确认后才可执行的命令，本次未运行：**

```bash
python inference/agilex_inference_openwam_smooth.py \
  --host 210.45.70.21 --port 37217 \
  --prompt 'Place the gray bowl onto the green plate.' \
  --record-dir logs/place_container_plate_20261106/smooth_live_01 \
  --chunks 1 --control_hz 30 --action_hz 10 --speed_percent 20 \
  --execute
```

该命令要求当前双臂已使能、反馈正常；不会自动使能、复位或失能。新一轮前必须由用户确认现场有人观察及是否需要复位，不能直接沿用之前测试结束姿态。下一次失能仍需先说明并获得用户当次确认。


### 2026-11-06T04:05:19.014878+00:00：首次平滑版现场尝试中止及规划进程隔离修复

用户授权新版执行一个完整chunk。实际 smooth_live_01 在等待规划时 CAN 反馈超过0.3秒，54次控制更新的轨迹phase均为0：发送了当前关节保持目标及一次模式设置，尚未开始模型轨迹，不能算chunk执行完成。错误后退出，无自动复位/失能/断电/急停，两臂保持使能，前后关节读数未变化。保留原始视频、模型原始输入输出、轨迹和逐tick反馈。

只读同机负载对照复现同进程IK线程阻塞SDK反馈接收：线程规划0.758秒、最大反馈年龄0.697秒；独立spawn进程规划0.539秒、最大年龄0.128秒。因此只把CPU密集IK移到独立进程，网络/图像仍在后台线程；不放宽0.3秒新鲜度检查，不改模型输入输出、权重、归一化、图像处理、prompt或去噪参数。新增 --shadow 在模式握手之前返回，仅相机/实测CAN/模型/规划，可审计完整链路。

修复后的真机只读联调 smooth_shadow_process_02 把全部SDK运动/夹爪/使能/失能API替换为抛异常函数，完成73次观测，29.373Hz，最大反馈年龄0.193832秒，完整32点规划时长7.76754秒，motor_commands_sent=false。15项CPU回归通过；本机与真机三源文件SHA一致。首次shadow stdin测试因spawn无法加载<stdin>而失败，改实际文件main guard后通过；失败记录保留。此为控制与规划并行链路验收，不是实际运动平滑/抓取验收。

证据：outputs/real_robot/piper21952_smooth_client_20261106/smooth_live_01/（events.jsonl、front.mp4、feedback_load_probe.json）及smooth_shadow_process_02/；tests_process_shadow_final.log。源文件agilex_inference_openwam_smooth.py SHA256=00ece2c96a15cdc9b79aee645751337fa5995f51892d74d9a544c28fe2e87a97。

当前无运动控制进程；已明确告知用户不会自动重跑，下一次运动仍须新确认。下一步只请求修正版单chunk实际验证，保持30Hz/SDK20%/完整32点与反馈门控；不得声称实际运动稳定、任务完成，失能仍须单独确认。

补充验证：--shadow新增后使用项目 .venv/bin/python 再跑15项CPU测试，15 passed in 16.79s，正式结果为 tests_process_shadow_final_venv.log。系统默认Python缺scipy导致收集失败的 tests_process_shadow_final.log 保留，不作为通过证据；未安装或改动任何环境。


### 2026-11-06T04:12:40.774132+00:00：单chunk实机通过、10chunk中止与反馈快照修正

用户先授权1chunk，后授权10chunk，最后要求只检查并解决反馈差异。smooth_live_process_02 实际完成完整32行，控制326tick/30.007Hz，总10.869秒，轨迹7.377秒。相对上一条平滑指令的实测关节lag均值0.639°/max2.298°，末端lag均值3.508mm/max12.198mm；不是对原始模型目标的误差。最大CAN年龄0.21472秒，控制器正常、末尾两臂停止并保持使能。用户观察动作较合理，不等同任务成功或无抖动验收。front.mp4以15fps编码了约30fps实录，物理时间以video_timestamps.jsonl为准。

随后 smooth_live_process_03_10chunks 实际完成1chunk，在第2chunk phase=3.666328秒时因实测pose与真实URDF FK差异门限退出，不能报完成10chunk。529tick/30.002Hz，最大CAN年龄0.294267秒；最后有效记录的FK最大误差1.845765mm/1.695600°，触发失败那一帧旧版未记录，不能确定其具体误差/丢包原因。停稳后左/右FK位置误差0.078827/0.074882mm、角度0.003233/0.003607°。after_state.json确认两臂全部使能、motion_status=0、err_code=0。视频记录启动较晚，仅75帧，不能当完整10chunk视频。无自动重跑、复位、使能/失能、急停或断电。

SDK源码审计确认GetArmJointMsgs/GetArmEndPoseMsgs等直接返回可变缓存引用，各六维数据由3个独立CAN包逐部分更新，共用时间戳只代表最后收到的部分，不保证六维同时或关节/pose同时。SDK源码SHA256 ee63f0fa68286f7d0970ac9b53828c407f135ee68624064404fc419b0acede92。故现有日志支持异步/拼包是可疑因素，但尚无失败帧证据，不把它当已证明唯一原因。

按用户要求只改控制采样：新增feedback_snapshot.py，使用安装SDK已有逐消息锁复制缓存，返回脱离缓存的不可变数值；不修改SDK/Kai0/驱动。FK不一致时在最多min(25ms,一个控制周期)内等待新反馈重采样，等待期间不下发新目标、不推进轨迹；不外推、不用命令代替实测、不用旧样本代替当前状态。原2mm/2°门限和0.3s新鲜度不放宽；陈旧/故障/失能仍立即失败，持续不一致仍终止。每个拒绝样本保存feedback_rejected及原始值/时间戳/误差。SDK各包本身仍可能混合，当前为检测+短暂重采样，不声称实现硬件同步或逐包时间对齐。与现场SDK私有缓存锁适配，只对已审计版本验收，未来SDK升级须重新核验。

模型/权重/归一化/prompt/图像/EEF20编码/原始32×20输出不改；实测关节→simFK的定义不改，仅确保传入的是一致且不可变的实测样本。19CPU回归通过（tests_feedback_snapshot.log），覆盖快照不被缓存更新污染、混合帧重采样、不掩盖持续错误/陈旧反馈和原完整chunk控制。真机全控制API禁用的smooth_shadow_snapshot_04通过79观测/29.532832Hz/max反馈年龄0.176014秒，motor_commands_sent=false；当前静止未触发不一致，不能据此宣称已验证动态恢复。真机和本机源SHA相同：smooth客户端67620179274d6ab9a490812438191f9036077b3d0ca20f79e7e54852933999bf，采样模块d43497c9d03a09c60cafeb18300c1d0a3014e63adcd6d9f3cfefedd3a68eac73。旧客户端备份保留在10chunk记录目录client_before_feedback_snapshot.py。

证据位于outputs/real_robot/piper21952_smooth_client_20261106/的smooth_live_process_02、smooth_live_process_03_10chunks、smooth_shadow_snapshot_04及各summary.json。下一步需用户新授权后验证一个动态chunk中的拒绝帧/重采样恢复/实际运动，不自动补跑剩余9chunk。当前双臂保持使能静止，运动和失能仍分别需当次确认。反馈修正不保证抓取/放置成功，相机域差、模型轨迹质量、坐标标定/限位、接触与夹爪时序等历史未解决项仍保留。


### 2026-11-06T04:20:47.974260+00:00：三chunk尝试中止、用户授权复位失能、离线放宽客户端检查

用户授权3chunk，smooth_live_snapshot_05_3chunks实际0个完成，第1chunk phase4.265381秒中止，211tick/30.013806Hz；无feedback_rejected，触发的是客户端Unexpected open-gripper contact，非Piper硬件故障。末12个有效样本指令开度60.62→66.37mm，实际开度56.1→63.5mm，普通张开滞后约3–4mm。旧条件拿“命令开度-实测开度”当异常收缩并结合瞬时effort>.2，会误报；失败当帧未记下，不能声称真实接触排除。现场两臂status正常，之后没有补跑模型动作。证据该目录events.jsonl、summary.json、front.mp4（540帧30fps）及after_state.json。

用户明确要求先复位再失能，随后再次确认“可以失能了”。复用已核验真实URDF，通过有限quintic关节插值回双臂六轴零位，20%SDK/30Hz，计划14.630375秒、关节峰值目标<=15°/s、线速目标<=.08m/s；实测最终六轴全部0、两臂motion_status0，夹爪约69.1/69.3mm。收到再次确认后发送左右DisableArm(7)，反馈各6轴enable全部false。没有断电或急停；失能后位姿不能再沿用复位时状态。记录reset_and_disable_20261106/reset_events.jsonl、reset.log、disabled_by_user.json及reset_to_zero.py。此后不再使能/运动，未来运动仍须新授权。

用户授权离线放宽已触发的客户端检查：删除基于夹爪开度差+接触effort的客户端中止，正常接触/张闭滞后仅按原样记录；CAN与夹爪反馈超时默认0.3→1.0秒（--feedback_timeout）；关节FK对控制器pose差异门限2mm/2°→10mm/10°（--feedback_fk_mm/--feedback_fk_deg），保留锁内快照与短时重采样。此处仅控制反馈一致性阈值，不改变轨迹IK的3mm/2°规划精度。Piper自身arm_status/err_code、真实夹爪故障位、意外失能、长时间无反馈仍停止；实际跟随门控/关节限位/速度加速度jerk及避免目标突跳原逻辑保留。错误样本现在feedback_fault会保存原值与时间戳，成功样本增加feedback_age_s/fk_consistency，不改变模型状态数值。

24项CPU回归通过，tests_relaxed_feedback.log；正常接触和0.6s短反馈延迟通过，硬件故障/失能/超过1s反馈丢失仍拒绝。代码只改客户端/反馈模块，模型、server、权重、prompt、归一化、三相机处理、实测q→simFK→EEF20和原始action均不改。当前宽松版尚无真机运动验收，不能以本次静态/CPU验证保证抓取成功。新增默认允许更大的反馈延迟与位姿偏差，历史相机/坐标/接触/模型轨迹问题仍待后续现场验证。保留原已测源码备份，计划仅同步文件供下次使用，不启动控制。


### 2026-11-06T13:05:48.697079+00:00：操作员复位起始偏差误拒绝修正（未执行运动）

用户手动reset_to_zero报left measured joints outside physical limits。读取真机logs/resets/20261106_210208/reset_events.jsonl：左q=[.173,-2.005,1.782,.527,17.535,.432]，右[0,-2.086,1.045,.393,21.202,.419]，两臂全部enabletrue、ctrl_mode0、arm_status0/err_code0。只读status核验数值同日志，未发送动作。旧复位把URDF标称J2>=0/J3<=0当作实测起点只能偏差0.1°的硬条件，因此失能下垂后约2°偏差被误拒绝；原脚本在模式握手/目标发送之前退出。

新增纯CPU reset_joint_plan.reset_start：允许起始偏出标称界限最多3°，仅首目标投影至合法边界，后续从合法起点以原quintic轨迹回零；原始实测q不修改，超过3°详细报关节/上下界/偏差并拒绝。不放宽输出关节限位，不修改推理/模型坐标。当前记录对应左最大2.005°/右2.086°初始修正，真实URDF FK预估首目标位移8.6876/4.5125mm；这是一段有限小修正，不声称连续轨迹的首命令等于越界实测值。所有输出目标均在标称范围，SDK20%和原30Hz/限速保持；需现场由用户运行复位验证，尚未执行此修正版运动。

纯CPU回归8通过（5复位起点/路径/大偏差拒绝+3生命周期假SDK），真机两文件仅AST语法解析通过、没有执行main。旧脚本备份于210208记录目录；reset_to_zero.py/reset_joint_plan.py与RUN_PIPER.md已同步真机。复位日志现在包含起点边界修正deg/mm及范围。当前机器人使能状态来自用户手动enable，勿沿用历史“已失能”的描述；后续仍由用户自己复位/测试/失能，本轮仅远程读取与代码同步。


### 2026-11-06T13:52:46.628748+00:00：用户现场IK残差误拒绝与5mm/5°验收阈值

用户报告full target IK rejected(3.289mm/1.960deg);no rows dropped。读取~/client_repo/logs/manual/20261106_210735_execute/client.log，最新错误确为Row4 arm0；读取最后request与当前actions_0.npy，用相同真/仿URDF与q=全零/实测gripper做纯CPU离线规划精确复现。默认3mm/2°内部留5%余量，IK实际需<2.85mm/1.9°且solver_success，故两个残差都未通过。这是客户端可执行近似轨迹验收阈值，不是Piper硬件故障；不能据此断言预测错误/训练不足、或证明目标不可达（数值求解/关节限位/奇异均可能相关）。

用户授权提高阈值后改CLI与build_trajectory默认为5mm/5°，内部IK4.75mm/4.75°，错误信息显示实际IK阈值。对同一原始32行actions重放完整规划通过：最大平滑knot误差4.962251mm/1.477334°，规划1.1406秒，轨迹11.471943秒，关节max速度23.8972°/s、加速度87.7037°/s²、jerk1910.1753°/s³。原始action数组不修改、不丢行；放宽的是执行规划近似精度，不修改模型输入/输出/训练/服务器。FK反馈10mm/10°与此为两个独立参数，运动限速/关节限位保留。5mm近似是用户选择的精度折中，离线通过不保证精细接触/抓取成功。

15项完整chunk控制CPU回归通过（tests.log）；真机仅导入检查CLI/planner默认均5/5，不运行main、不连SDK或发送动作。代码及RUN_PIPER.md已同步，旧两源文件before_5mm5deg备份保留。证据本目录request.json/actions_0.npy/simulation_piper.urdf/comparison.json/两版回放轨迹。日志目录存在76request/57chunk_complete且轮次多次从0重启、动作文件被覆盖，不能直接当单次试验统计；本次仅用最后request与当前action0精确复现保证配对。今后每次启动重新定义带时间戳RUN_DIR避免覆盖。用户现场继续操作，本轮没有远程执行机器人动作。
