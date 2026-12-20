# ManiSkill：Baseline18000 vs Sidecar20872 组合困难场景优势案例采集

## 目标和用途

按用户2026-11-14明确请求：全程在当前L20，生成新的组合HardRandom，配对测试Baseline18000和旧Sidecar20872，保留Sidecar成功而Baseline失败的80个案例；8任务各10。它是按模型结果筛选的**优势案例诊断集**，不能用入选80条计算无偏方法成功率或冒充随机测试集。全部候选、专家失败、双方成绩都保留，报告候选总数及真实筛选率。

新数据根目录：`datasets/maniskill_advantage_hard_paired80_20261114`。旧16000训练数据和标准1600评估均不覆盖。输出不放到原评估archive里；现有ManiSkill数据确实位于项目`datasets/`，本次新建相邻独立目录。

## 两个模型

- Baseline：`outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_18000.safetensors`。完整32步1600分数1543/1600=96.4375%。模型L20 GPU5单卡，23200–23215。
- Sidecar：`outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors`。完整32步1600分数1572/1600=98.25%，是用户指定此前Sidecar20872，不是Guide41744。Full Sidecar，Guide关闭。模型GPU6单卡，23240–23255。
- 复用各自已验收deployment、normalization、tokenizer和serve验证。Baseline保留官方joint MoT compile/cache；Sidecar保留FFN/cache；10去噪、执行32、cfg1、600步/20Hz、同两相机与absolute achieved TCP/EEF10映射到80维0:10。cache .99/max3近似沿用历史，不声称无缓存等价。编译BF16与eager差异照原日志记录，不宣称bitwise。

## 场景改变（独立注册，不改旧环境）

新`benchmarks/maniskill/advantage_hard_envs.py`继承原Hard10K M域，8个`FrankaAdvantageHardV1-v1`环境。沿用物理参数、成功判据、预算及碰撞专家：

1. 2–4个动态碰撞干扰物，其中至少两个与目标同primitive类别；颜色从目标的最近**其他命名颜色**选取，不制造同形同色且语言不可区分的目标。peg保留双色方向标记，目标颜色/几何不偷偷置换。
2. front平移±2.5cm，局部XYZ旋转±2/5/5度；wrist平移±3mm、旋转±1.5度。独立visual RNG。
3. 光照强度0.5–1.6、RGB tint0.8–1.2及方向扰动。
4. 原8桌面色系加无碰撞棋盘格视觉层，不修改桌面物理碰撞。
5. 仍最多4clutter，原state/segmentation/contact schema不截断；记录真实相机、灯光、clutter属性在HDF5 observation/state中。seed从2000000000起、每任务10000000独立范围，与旧train/val/test范围分开。

这是新组合分布，不能直接对照旧HardRandom来声称纯性能差。当前没有加入动态遮挡或改变物理质量/摩擦，不扩展本次范围。

## 采集与配对

`mine_maniskill_advantage_case.py`通过**进程私有adapter**复用原`pilot_franka20k.collect`、碰撞感知专家、native关节动作与控制器回放、原RGB/depth/seg/state HDF5记录和原数据内容验收。不冒用旧production gate：单独用户授权diagnostic contract，专家与控制回放必须真成功。只省略MP4编码，原始视觉数据照存。

每个候选完成专家回放后，在同一个新环境两次reset并恢复同一HDF5初始状态，分别执行两个模型。交替模型先后次序，保存初始双相机+achieved state SHA；不一致直接报错，不计为优势。每条模型结果、命令和实际状态trace分开存，异常不当作策略失败。两模型均评完后才生成`paired.json`。

8个任务各有独立串行候选流，GPU1/3/4共最多8路（每卡至多3），模型session独立，GPU7不使用。每任务优先保留前10条符合条件的案例，满额即停该任务；慢任务继续直到目标。不能预先保证每任务一定存在10条或有限时间内完成；若某任务长期筛不到会由实际计数反映，不降低对照要求、不改变成功标签。

## 文件与运行

- `experiment.json`：冻结的采集分布/推理参数。
- `runtime/{baseline,sidecar}`：部署配套只读链接、模型检查、日志与manifest。
- `candidates/<task>/<index>/case.json`：专家通过后的完整场景复现参数。
- 同目录`attempt*/seed*/native/source.h5`和`M/replay.h5`：原专家数据、RGB/depth/seg及状态/命令。
- `baseline.json`、`sidecar.json`、`*_initial.npz`、`*_trace.npz`、`paired.json`：配对评测结果与证据。
- `REJECTED.json`、`failure_*.json`和worker log：拒绝/基础设施异常，不删除。
- `all_paired_results.json`：全部配对候选，含双方失败/成功及反向案例。
- `selected/manifest.json`：最多80条优势案例引用，不复制或丢弃原文件。
- `status.json`：每任务入选数、候选数、模型PID、真实worker数量。

启动：`.venv/bin/python -u scripts/supervise_maniskill_advantage_mining.py --output "$PWD/datasets/maniskill_advantage_hard_paired80_20261114"`。当前已后台启动；不要重复执行。需要停止可创建数据根`STOP`文件；监督会停止自有模型和采集worker、保留所有结果。恢复前移除STOP并确认旧监督已结束，重新同命令会复用已配对记录及partial case，不重新计数。

## 当前验证和后续

Python语法已通过；首条pick_cube专家与控制器回放成功，但94帧触及旧训练数据100–300帧长度筛选。新诊断将此唯一长度范围适配为1–600控制步，保留其他原始内容/可见性/成功检查；原collector未修改。重新采集和两个模型加载尚在实测，不能把部署启动称为采集验收通过。完成首条真实配对后记录初始化SHA相同和输出shape/执行参数。达到80后输出逐任务候选筛选率、两模型在**所有候选**上的分数及胜负配对，再分析相似颜色、相机、光照/背景影响；优势80只能用于可视化/诊断。若进一步训练，必须另划新family/seed训练集与无偏测试集并给baseline公平数据。


### 首条采集通过
15:41UTC，pick_cube seed2010000000专家和pd_ee_delta_pose回放均成功，93动作/94观测，两视角干扰物像素1423/3099，四槽clutter/相机/灯光标签已读取。first_candidate_views.png已查看，目标蓝色cube及两同类不同命名色干扰物、棋盘背景和相机扰动存在。初次长度配额拒绝原始文件保留，新attempt1验收通过。旧训练采集器源文件未改。Sidecar单卡GPU6已通过原FFN两fixture检查并起服，Baseline GPU5正在官方joint MoT冷编译。首真实双模型配对仍待。


### 2026-11-14T15:55:26.704778+00:00：真实配对已跑通
两个模型单卡起服及各自compile/cache检查通过，8路采集/配对实际运行。当前已配对29个场景，入选4/80；逐任务{'push_cube': 0, 'pick_cube': 0, 'pick_cuboid': 1, 'pick_sphere': 0, 'stack_cube': 0, 'place_sphere': 1, 'pull_cube': 1, 'lift_peg_upright': 1}。首条lift_peg_upright seed2070000000：Baseline600步失败，Sidecar247步成功，初态RGB+achieved state SHA双方完全一致；没有把基础设施异常计作baseline失败。后续pick_cuboid也已有正向案例。模型部署中的Sidecar checkpoint路径是旧eval投影的hardlink，samefile与用户原midtrain20872确认True、24,862,363,126bytes、SHA62d66aea890035c98acd20728f6ff134e9bd6ea0368c8bd460f3934cfefc8eb8。
旧20K归档seed namespace与新2e9起点已全量核对无重叠，证据seed_namespace_validation.json。原0.085m布局是中心间距而非表面间隙；仍沿用原碰撞感知规划和真实成功回放，不声称证明所有布局零接触。新case是组合困难分布，单条胜负不能归因某一种扰动。

### 2026-11-14T16:01:08.639191+00:00：后台采集持续
已配对53、入选6/80、8路活跃；各任务{'push_cube': 0, 'pick_cube': 0, 'pick_cuboid': 1, 'pick_sphere': 1, 'stack_cube': 0, 'place_sphere': 1, 'pull_cube': 2, 'lift_peg_upright': 1}。所有胜负/反向和专家拒绝保留。不把未入选案例删除，不把已筛优势80用作无偏总体成功率；目标未完成，监督按每任务10持续采集。

2026-11-14T19:25:59.588780+00:00：paired764，入选66/80，各任务{'push_cube': 6, 'pick_cube': 5, 'pick_cuboid': 6, 'pick_sphere': 10, 'stack_cube': 10, 'place_sphere': 10, 'pull_cube': 9, 'lift_peg_upright': 10}，active4。满额任务自动退出，剩余任务继续；所有候选当前Baseline644、Sidecar688，不把outcome-mined80声明为无偏测试结果。

2026-11-14T20:16:59.041392+00:00：配对868，入选70/80，逐任务{'push_cube': 9, 'pick_cube': 5, 'pick_cuboid': 6, 'pick_sphere': 10, 'stack_cube': 10, 'place_sphere': 10, 'pull_cube': 10, 'lift_peg_upright': 10}，仅未满额3任务继续。所有配对候选基线741成功、Sidecar788成功；剩余目标不拿未运行数据填充，优势集仍不可作为无偏评估。
