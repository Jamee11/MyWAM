# RoboDojo 数据选型与 replay 核查

更新：2026-11-05。数据固定 revision：`1127bda94f172d757386945af3eb3a6754d1a4e6`。

用户已要求暂停完整数据下载，先完成环境验证和数据核查。原下载与远程图像抽检进程已终止，既有文件、断点与检查结果保留；不自动恢复旧任务，也不自动下载另一份完整数据。

最新核查（2026-11-05，以下历史记录保留）：当前本地359/3500条原生示范已通过固定revision的SHA校验，合计223.153GB，正式EA-RSIG标注仍为0。35个任务各首条示范的完整字段/属性名审计均未发现物体位姿、实例分割、接触、原始场景或采集种子；这不等于逐个检查了3500条内容。

**EE v3暂不验收为训练输入**：3500条元数据中，三个视角分别有15/7/4个视频区间比状态长度少一帧。实际读取头视角file-040容器头后，视频确实为12597帧，而对应状态合计12599行；正常对照file-000为14161帧，与状态相同。不能仅用时间戳端点约定解释，也不能未经验证补尾帧。缺帧位置及可否安全修复仍未证实。v2.1对照未留下完成结果，不能据此称其视频没有问题。证据：`compact_video_endpoint_analysis.json`、`compact_video_header_endpoint_probe.json`。

相机标定有独立进展：已有359条/5任务与其余30任务各一条，共389条/246314帧，支持相同固定头相机模型、固定link6到腕相机变换。由原生世界坐标末端位姿重建的存储相机矩阵最大位置差低于2.73e-7米、旋转差低于3.49e-5度，内参一致。这只验证存储矩阵的数值关系；完整紧凑数据对齐、物体真值仍未解决。证据：`camera_template_audit.json`、`camera_template_cross_task_summary.json`、`remaining_task_calibrations.json`、`all_task_schema_metadata.json`。

2026-11-05T21:08:44Z新增纯离线关节FK核查：359条/229750帧、双臂，用固定版本官方X5A.urdf和dual_x5.yml世界基座计算，未拟合修正，和原生记录link6位姿相比最大位置差0.171707毫米、旋转差0.017384度。关节版可能提供近似末端状态，但尚未读取其实际关节向量验证排列/单位，也未验收其视频。该误差不能称为逐元素还原，更不能生成物体真值。证据：`native_joint_fk_audit.json`，脚本`audit_native_joint_fk.py`，正常退出0；没有新增网络请求、修改源数据或训练。

2026-11-05T21:11:21Z进一步核查读取兼容性：实际执行现有`compute_file_local_offsets`函数（从共享源码AST提取，未改源码），把已缓存的3500条EE元数据作为输入。若复用通用v3读取器的累计状态长度偏移，头/左/右分别有197/233/46条轨迹的视频起点与发布的`from_timestamp×25`不符，去重470条，偏差最多2/1/1帧。例如file-040的episode744，累计起点2141，而发布视频起点2139；其自身长度没有少帧，仍会受前面短片段影响。故仅处理26个短区间还不够，也不能整文件累计原始状态长度定位视频。此为元数据兼容性审计，不声称已逐帧检查470条实际视频；独立集成仍使用HDF5，未启用此通用v3路径。证据：`compact_reader_offset_audit.json`、`audit_compact_reader_offsets.py`。缺帧根因尚无足够证据。

## 完整格式的实际大小

以下来自固定 revision 的完整分页文件清单，而非网页的近似容量。

| 版本 | 大小（十进制 GB） | 覆盖声明 | 机器人状态/动作 |
|---|---:|---|---|
| 原生 RGB HDF5 | 1836.760，另有约14.437预览视频 | 35任务、3500轨迹 | 原生末端、关节、夹爪；有相机标定 |
| LeRobot v2.1 视频 | 63.439 | 35任务、3500轨迹 | 14维关节/夹爪向量 |
| LeRobot v3 视频 | 119.761 | 35任务、3500轨迹 | 14维关节/夹爪向量 |
| **EE LeRobot v3 视频** | **65.499** | **35任务、3500轨迹** | **16维双臂 xyz+wxyz+夹爪** |

EE v3 声明1856102帧、25Hz、三视角480×640 AV1视频。它因直接保留末端位姿成为候选，但已发现上文所述帧数问题，**尚未决定采用或启动完整下载**。首条轨迹已完成578帧实值核查：16维 state 与原生世界坐标末端/夹爪一致，最大差2.97e-8；action最大差5.92e-8，其中XYZ差也低于5.92e-8米。本次数值核查范围读取1,180,988字节，无代理、未下载整个分片。首条视频的稀疏颜色/时间对应另有实测，不能据此宣称全数据训练可用。

证据：`outputs/robodojo_setup/*lerobot*_inventory.json`、对应`*_sample_info.json`及`full_corpus_inventory.json`。

## 它们是否直接提供 EA-RSIG 真值

35个任务各首条原生HDF5的完整字段/属性名检查，只发现机器人状态/动作、图像、相机标定、指令和频率等字段，没有物体位姿、实例分割、接触或原始场景恢复记录。远程样本仅检查元数据，未完成整个HDF5内容的哈希校验。

EE v3 的实际 Parquet schema 也已通过镜像字节范围读取检查：只读约1.10MB footer，没有下载105.88MB数据分片。实际列为：

```text
observation.state, action, timestamp, frame_index,
episode_index, index, task_index
```

已读取并校验的 episode 元数据有3500行，task元数据有35行。episode字段是任务、长度、数据/视频索引与统计；没有初始场景、采集种子或物体真值。EE格式也没有声明相机内外参。因此，换紧凑格式可以节省容量，**不会自动解决 object-grounding/relation/plan 的真值来源**。

证据：`compact_ee_metadata_schema.json`、`compact_ee_data_footer_schema.json`、`compact_ee_alignment_probe.json`、原生样本`episode_0000000/audit.json`。

补充核查`data/demo`：目录共20个HDF5、60个预览视频，没有场景/种子sidecar；首个114.04MB HDF5仅读取35,048字节元数据，实际字段同样没有物体位姿或初始场景记录。此结论限于公开目录清单与已查样本，不能推断未公开记录不存在。证据`demo_recursive_metadata.json`、`demo_episode0_metadata.json`。

## 现有示范能否直接 replay

公开资产包含评估布局，不能未经验证就当作训练示范初始场景。

对`stack_blocks`原生episode0的三个观测重建中心，与已下载的全部165份同任务评估布局做最优物体匹配：没有一份三个物体均在3mm以内。最近布局的XY均方根差约78.6mm，最大物体差约105.9mm。这排除了“随便使用现成评估布局再重放动作，就得到该示范真值”的做法。

该结果只覆盖这个样本，不证明其他记录或官方未公开采集文件不存在。当前**没有证据证明能够忠实恢复原始3500条示范**，不能承诺直接 replay 取真值。

证据：`recorded_vs_eval_layout_check.json`；代码路径`env/seed_manager/seed_manager.py`的`init_eval`读取的是`Assets/Eval_Layout`。

## 可行标注路线及边界

- 若取得原始场景状态/可恢复的采集记录：验证初始图像与状态对应，再replay并同步导出物体ID、位姿、分割、接触、任务角色和目标；由后续8/16/32帧生成plan。
- 若记录无法取得：现有官方数据只能走视觉/几何重建的**伪标注**路线，并明确质量与无效掩码；不能称为仿真真值。
- 若重新采集带oracle的仿真示范：可以获得真值，但这是另一份数据，不能冒充原始3500条示范的补标，须先与用户确认路线。

当前267×130输出是候选标签实验，其中只有33帧左臂物体区间，未知接触和目标保持屏蔽。尚无正式训练标注验收，未启动训练。

## 环境验证的真实状态

官方checkpoint和完整仿真资产已下载校验；官方XPolicyLab适配器已在真实归档观测上生成32步原生双臂动作，重复一致。这不是闭环仿真成功率。

独立IsaacSim/IsaacLab/CuRobo安装脚本已退出成功，原生静态RGB-D渲染已通过（见文末最新实测），X5物理响应和一条官方任务的闭环运行已验收；该任务0/1成功，见文末实测。首个启动失败的明确原因是IsaacLab要求legacy URDF2.4.31，而IsaacSim wheel只自带2.4.30。官方converter还显式使用2.4.31的固定关节合并行为，因此不能靠改版本名或简单换成2.4.30宣称兼容。

已从官方NVIDIA registry核对并无代理直连补齐精确匹配Kit107.3.3/cp311的17.48MB环境扩展，保留SHA与ZIP校验，放在独立目录；已完成一条官方配置闭环检查，关闭registry自动下载。没有改动主项目核心模型、训练器或全局系统库。

镜像地址与代理路由是两件事。旧任务遗漏清除HTTP/HTTPS代理，现已终止；本任务网络入口清除六个代理变量，小型直连检查已通过。数据下载继续保持停止。

2026-11-05T21:13:49Z依赖实测：独立Python3.11环境`pip check`仍有四项冲突，其中Pandas3.1.1因NumPy1.26低于要求2.0.2而实际导入失败；该环境尚不能用于依赖Pandas的转换。pytest导入/packaging版本解析、httpx2导入/IDNA往返、Starlette进程内ASGI请求最小检查通过，不能代替冲突消除或完整API验收。官方安装器明确固定NumPy1.26、packaging23、Starlette0.45.3，不应无依据整体升级。主项目`.venv`为Python3.10、Pandas2.3.3，不能直接复制其二进制包给3.11；本机pip缓存也只找到不兼容的Pandas3.1.1轮子。本轮无安装/网络请求。已有原生闭环证据保留，数据审计使用主项目环境；不将其混称私有环境依赖全部通过。证据`runtime_constraint_use_audit.json`。

### 2026-11-05T19:11:32.326250+00:00 环境验证续记

原生GPU索引4被Fabric拒绝；CUDA_VISIBLE_DEVICES重映射还导致Omniverse CUDA/Vulkan对应失败，相关失败日志均保留。当前改为不设置CUDA_VISIBLE_DEVICES、原生cuda:0，使用未修改的主机驱动别名与独立glibc2.35 loader；进程已完成应用启动，仍未产出RGB-D结果，不计验收通过。当前日志`native_render_gpu0_native_index.log`；四项私有环境依赖冲突仍待处理（`runtime_guest_pip_check.log`）。没有恢复数据下载。

### 2026-11-05T19:14:51.510673+00:00 CuRobo 实际内核核查

官方X5 URDF的17组关节姿态已在独立环境执行CUDA正运动学，和独立NumPy URDF链计算相比，最大位置误差4.01e-8米、旋转误差2.30e-6度（`curobo_fk_probe.json`，退出0）。这验证了实际运动学内核，尚未验证IK、碰撞规划、Isaac物理或闭环任务。渲染进程仍存活且无结果；调用栈读取被系统权限拒绝，未修改系统权限或按超时重启。

### 2026-11-05T19:20:15.528412+00:00 紧凑视频实值抽检

三视角首4帧及稀疏100/300/577帧已通过AV1真实解码，PTS间隔25Hz；100/300在三个视角都最接近原生同号帧。RGB PSNR约37–41dB，通道反转误差显著增大。末帧577在三视角最接近576，尚不宣称尾帧逐帧精确对应。两轮范围请求共3,473,408字节，直接镜像、每视角2MiB上限，没有完整视频/数据下载。证据`compact_video_probe.json`、`compact_video_seek_probe.json`。上述证据限于首条轨迹，不证明完整3500条或补齐物体真值。

渲染定位：24步已经执行，退出时官方STOP回调进入循环，先前异常被finally清理遮住。独立探针已采用上游测试的clear_instance清理并先记录异常，下一次结果待验收。


### 2026-11-05T19:20:39.385942+00:00: source duplicate tail explains compact sample ambiguity
Local native arrange_largest_number episode0 last two source JPEGs576/577 are byte-identical in all3views, RGBMSE0. Therefore sparse compact frame577 nearest native576 does not demonstrate a shift:576and577 are indistinguishable in the source itself. Evidence compact_video_tail_source_check.json. Together with exact state/action correspondence and sampled mid-frame identity, this accepts only this episode's sampled numerical/RGB temporal correspondence, not all3500episodes or a complete compact reader. No extra network was used for this tail check.

### 2026-11-05T19:27:17.097471+00:00 原生渲染已通过

`native_render_gpu0_camera_reset/result.json`、`rgb.png`、`capture.npz`均已生成，退出0、无failure。24步下已知表面误差中位0.50mm，方块拟合中心误差0.96mm、立方体对称等价朝向误差0.085度，均通过原设阈值，实际图像已查看。相机默认不刷新位姿缓存，独立探针补camera.reset；退出前用上游clear_instance避免STOP循环。未改官方/共享源码。该结果仅验收原生静态RGB-D和此已知方块几何，不是原始示范标注或任务成功率。官方X5物理响应与固定起点的位移IK目标测试正在运行。

### 2026-11-05T19:29:15.782245+00:00 X5 物理执行与偏移 IK 通过

官方X5 USD/原版执行器配置下，200步物理仿真正常退出，0.05rad关节命令的最终误差1.49e-8rad，关节/刚体状态有限；证据`native_x5_physics/result.json`。CuRobo从固定默认起点求解3个目标（其中2个位移目标），保留自碰撞和CUDA Graph，最大报告位置误差1.95e-7米；证据`curobo_ik_displaced_probe.json`，退出0。

这些验收覆盖安装后的渲染、正运动学、局部IK和单臂执行器物理响应，尚不覆盖官方双臂任务闭环、桌面/世界碰撞规划或成功率；私有环境的4项包版本约束冲突也仍需保留记录。完整数据下载继续停止，原始示范物体真值的缺失仍是标注路线的核心未决项。

### 2026-11-05T19:58:07.005261+00:00 官方任务链路已跑通，任务结果0/1

原版`stack_blocks/arx_x5`、布局0、原550步预算，实际官方checkpoint经本机WebSocket完成550步并正常退出。官方结果为**0/1成功、15/100分、0不稳定布局**，不是任务已解决或完整benchmark复现。三视角视频逐帧解码通过：各551帧、640×480、25Hz；抽帧可见真实抓取/移动方块，但未完成完整三块堆叠。结果目录`integrations/robodojo/RoboDojo/eval_result/RoboDojo/stack_blocks/OpenWAM/arx_x5/0_environment_smoke/independent_envcheck_20261105_single_icd`；视频校验`native_official_episode_review/video_acceptance.json`。

修复只涉及独立进程的Vulkan ICD选择、单GPU渲染与启动器：8张卡正确枚举一次，GPU0负责渲染；主机驱动/配置及共享OpenWAM不变。临时模型服务和仿真均已退出，日志/权重保留。完整下载继续暂停；标注是否接受可核查的伪标注、还是必须仿真真值，仍待用户明确选择。4项私有环境包约束冲突仍保留记录。
