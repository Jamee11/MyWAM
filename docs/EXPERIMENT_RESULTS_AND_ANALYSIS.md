# 实验结果与分析

## 2026-10-14 UTC：前四卡共享资源下的 bs=1 启动调试（进行中）

用户要求在物理 GPU 0–3 验证训练启动；随后明确允许在其他人的作业仍占卡时尝试，且暂不计算训练时间。不停止、不挂起其他作业，不改变模型、数据或资源门槛实现。

### 设置与当前证据

- 8×A100-SXM4-80GB；选择物理卡 0,1,2,3。启动前四卡各使用 21155MiB、空闲 59998MiB，计算利用率约 98–100%。容器内 `nvidia-smi --query-compute-apps` 无结果，不代表 GPU 空闲。
- 当前 CPU 数据预检实际通过：50 tasks、2500 episodes、557651 source frames、Foundation 80D heads。证据：`outputs/ea_lite/debug_20261014_bs1/preflight.json`。
- A 配置实际解析成功，batch1/rank、world4、accum8（有效 batch32）、BF16、ZeRO2、fused AdamW、checkpointing、CPU 初始化、完整 Foundation 暖启动、max160 micro-steps、每40 micro-steps保存、保存5个更新后计划退出。证据：同目录 `config_A.yaml`。
- 原 launcher 实测 exit1，原因是 profile80 要求每卡空闲至少70000MiB；日志 `launch_A.log`。这次失败发生在资源门槛，未分配模型，不能解释为 bs1 训练 OOM。
- 用户明确要求在共享卡继续尝试后，直接调用同一 `torchrun → debug_ea_lite.py → official trainer` 入口。保留资源检查文件原样，不伪称独占门槛通过。A 为官方原架构基线，复用 Lite reader，auxiliary=false；它的通过不能替代 C Lite joint 验证。
- 共享试跑日志：`outputs/ea_lite/debug_20261014_bs1/shared_A.log`；输出前缀 `outputs/ea_lite/shared_bs1_A_joint`。当前尚无完整优化器更新成功的结论。

### 分析与下一步

共享作业同时减少显存并占用计算，可能影响启动容量、耗时与运行稳定性。若失败，需定位模型加载、前反向或 AdamW 更新阶段，并保留全 rank 终态；不将共享状态下 OOM 外推为独占四卡不能训练。先观察连续更新和保存，再按证据测试 Lite C joint；warmup 冻结主干通过不能代替 joint。训练时间估算按用户最新要求暂缓。

### A 实测完成与显存解释

2026-10-14 UTC：进程 exit0，全部 rank 完成40 micro-steps / 5 optimizer updates，最后 loss_total=0.1550704688，未发生OOM。完整权重 `checkpoint_step_40.safetensors` 已保存，full-state 的 `trainer_state.json` 确认为global_step40/opt_step5/epoch0，模型、四rank optimizer、scheduler及四rank RNG文件存在；未见独立sampler.bin（不能用保存日志替代文件验收）。尚未实际恢复，不宣称恢复通过。

实际run：`outputs/ea_lite/shared_bs1_A_joint/2026-10-14_12-49-52`。

| rank | peak allocated GiB | peak reserved GiB |
|---|---:|---:|
| 0 | 49.797 | 52.752 |
| 1 | 49.801 | 51.814 |
| 2 | 49.885 | 51.932 |
| 3 | 49.793 | 53.670 |

参数日志：total12406.8M，trainable6021.2M。按BF16全权重、四卡ZeRO2的FP32master/Adam两状态/局部分片梯度估算，分别约23.1/16.8/5.6GiB；与49.9GiB峰值之间余约4.4GiB。这只是理论拆账与差额，未对各项做运行时独立计量，不能把差额全部当作激活或按bs线性放大。权重/master/Adam/最终参数梯度大小主要由参数和world决定；bs增大主要增加中间激活、输入编码特征及部分算子workspace。通信缓冲通常仍主要由参数及bucket配置决定。

bs1单点不能可靠确定空闲四卡最大bs，尚无bs2增量实测；模型峰值也不是nvidia-smi总占用，后者包含其他作业、分配器缓存和CUDA/NCCL开销。前四卡外部占用约20.7GiB/卡，完全空闲只意味着释放这部分空间，不能据此保证bs4/8。

### C joint 验证开始

随后启动完整Lite C joint，保留batch1/rank、world4、accum8、BF16/ZeRO2/fused AdamW/真实全50-task reader/Foundation80D。只覆盖40 micro / 5更新，save_steps0避免再次写入大状态，日志 `outputs/ea_lite/debug_20261014_bs1/shared_C.log`，输出前缀 `outputs/ea_lite/shared_bs1_C_joint`。此轮不验收C保存/恢复/部署；须全rank连续更新与终态证明启动可行。

### C joint bs1 完成；bs2 增量测试

C bs1 进程exit0，四rank均40micro/5updates，最后loss_total=0.4253222644；真实非零EA masks、有限辅助loss、adapter输出非零；最终所有被诊断的EA projection/ground/relation/plan/attention/out与video patch/action encoder梯度有限且非零。全模型C joint训练启动通过，不是冻结主干warmup。

run：`outputs/ea_lite/shared_bs1_C_joint/2026-10-14_13-06-32`。

| rank | peak allocated GiB | peak reserved GiB |
|---|---:|---:|
| 0 | 49.868 | 51.896 |
| 1 | 49.875 | 51.896 |
| 2 | 49.957 | 51.975 |
| 3 | 49.863 | 52.814 |

此轮save_steps0，只有配置/tokenizer/stats与诊断，无更新后的C权重；不计保存恢复或部署通过。停止后GPU0–3均回到原外部占用21155MiB。

用户追问bs2显存与空闲四卡容量，追加C joint bs2短测：其余参数保持bs1配置，accum8/global64、40micro/5updates、save_steps0，真实全模型训练；不是与bs1同global batch的效果对照。日志 `outputs/ea_lite/debug_20261014_bs1/shared_C_bs2.log`，输出前缀 `outputs/ea_lite/shared_bs2_C_joint`。单点bs1和理论差额不能证明最大bs，须等待bs2实际峰值与终态。

### 用户追问：方案对应关系与 loss 趋势

配置与实现核对：C实际variant为joint_self_attn_ea_rsig_lite、stage joint、action_conditioning true、adapter_layer0、512D/15tokens，80D heads及32action/9video；当前clean VAE patchify，不额外调用观测DiT，不用video residual；Ground .025/Relation .01/Plan .05分别进入总loss。对应首版Lite核心方案，直接joint只为容量验收，正式warmup尚未执行。生成拒绝privileged targets，训练targets独立仅用于loss。

40条rank0诊断确认：`loss_total=loss_video+loss_action+loss_ea`最大误差8.94e-8，加权三辅助项与loss_ea最大误差3.58e-8。最后A video/action/total=0.1445425/0.0105280/0.1550705；C video/action/weightedEA/total=0.1434777/0.0098157/0.2720289/0.4253223。总loss更大主要是目标新增辅助监督，不代表原FM误差变大。

按每8micro一组、每组平均（对应一次优化器更新的数据）：

| 更新组 | C video | C action | C weightedEA | C Ground raw | C Relation raw | C Plan raw |
|---|---:|---:|---:|---:|---:|---:|
| 1 | .21256 | .03549 | .28815 | 7.76149 | 1.09556 | 1.66310 |
| 2 | .21748 | .04415 | .27402 | 7.54936 | 1.15964 | 1.47379 |
| 3 | .22948 | .04410 | .26959 | 7.72369 | 1.10710 | 1.30863 |
| 4 | .19564 | .03345 | .26827 | 7.71454 | .94970 | 1.31820 |
| 5 | .22247 | .02853 | .27640 | 7.71360 | .93807 | 1.48361 |

数值有限、masks非零、条件/主干梯度连通，未见数值发散；EA辅助项/Relation/Plan有短期下降迹象，Ground基本持平，均非单调。只有5次更新且不同随机窗口/noise，不能认定正式收敛。A max160micro/LR horizon20updates，C max40micro/horizon5updates，学习率曲线不同（且此次不跑warmup），不能将C主loss略低当作同预算效果提升。下一步正式趋势需固定同LR horizon/数据曝光与seed、更多更新以及grounding/plan质量和闭环SR；当前不擅自延长为长期训练或调整loss权重。

### C joint bs2 完成与增量结论

bs2进程exit0，四rank均完成40micro/5updates，全部loss指标有限，最后loss_total0.4822226167，相关video/action/EA被诊断梯度有限且非零。真实bs2进入整批input_latents/actions/proprio/EA context并参与训练（prepare_inputs整批拼接，Lite observe核验context与latent的batch一致，无拆成bs1的额外wrapper）。run：`outputs/ea_lite/shared_bs2_C_joint/2026-10-14_13-19-15`。

| rank | peak allocated GiB | peak reserved GiB |
|---|---:|---:|
| 0 | 49.868 | 52.098 |
| 1 | 49.875 | 52.098 |
| 2 | 49.957 | 52.176 |
| 3 | 49.864 | 52.820 |

以rank0为例，首个更新后下一累积周期的普通前反向运行峰值（micro10–15）bs1=47.6861GiB、bs2=47.7901GiB，增约0.104GiB；更新边界micro16的全程峰值两者都约49.868GiB。因此bs2主要增加的激活/输入及workspace未超过原本optimizer更新临时峰值，总峰值基本不变；不能据此断言没有任何batch增量，更不能将此小区间斜率外推为最大bs。

共享卡实测bs1和bs2均通过五次全参Lite joint更新；完全空闲四卡仍需继续按4/8等档位实测才可确定最大值。此次没有测bs4/8、独占吞吐、长期训练、C checkpoint部署或ZeRO实际恢复。三run四rank摘要位于 `outputs/ea_lite/debug_20261014_bs1/runtime_verification.json`。结束时无本次debug训练进程，GPU0–3均恢复原外部占用21155MiB；未操作其他作业。官方训练时间估算按用户最新要求暂缓。

## 2026-10-14 UTC：快速启动可靠性与更新速度对照

用户要求复核主方案新增第23节，并允许复用既有数据、日常快检、迁移后全检。现有代码已经提供训练入口默认EA_DATA_CHECK=fast、ready清单和startup_mode=prepared；复用这些开关，未新增重叠校验器、未修改模型/数据核心逻辑。

### CPU与真实资产验证

- 对当前ready清单执行fast→full→fast：0.2637s / 44.9688s / 0.1152s，均通过；fast明确不证明全部未访问文件完整。报告 `outputs/ea_lite/startup_comparison_20261014/preflight_times.json`。
- ready去除startup_metadata后与原manifest逐字段相等；本轮额外核对50任务的2500份缓存指令和全部scene_info与现有源文件一致（约5.50s），不将此重新扫描加入日常启动。报告 `cache_semantics_audit.json`。
- startup/preflight CPU检查13 passed，194.34s包含冷依赖导入；覆盖tiny真实HDF5 prepared/scan首中尾图像/动作/指令/mask逐字段一致、启动不glob/打开HDF5、缓存缺失拒绝、source size/mtime和sidecar SHA按需拒绝。日志 `cpu_tests.log`。
- 原先C bs1/bs2其实已经使用prepared；A最初为旧扫描路径。不能用A/C不同模型直接比较数据初始化策略。为此另跑同配置C scan完整对照。

### 四卡同配置C对照

共同设置：Foundation、C joint、bs1/rank、world4、accum8/global32、seed42、相同损失系数、max40micro/LR horizon5updates、save0、BF16/ZeRO2/fused AdamW/checkpointing；prepared复用前一run，scan新run `outputs/ea_lite/startup_scan_C_joint/2026-10-14_13-38-15`。全量预检此前完成，scan显式恢复逐轨迹reader扫描。两者均40micro/5updates、exit0。排除首次8micro；对后32micro每步取最慢rank时间，再统计完整8micro周期。

| 模式 | 平均micro秒 | 平均完整更新秒 | samples/s | peak allocated GiB | peak reserved GiB |
|---|---:|---:|---:|---:|---:|
| prepared | 2.0257 | 16.2058 | 1.9746 | 49.957 | 52.814 |
| scan | 1.9654 | 15.7231 | 2.0352 | 49.957 | 52.814 |

本次scan较prepared快约2.98%；均为共享GPU且每种模式仅一次短测，不能归因为启动模式、更不能称统计等价。机制上计算路径不改，实测未见明显持续更新速度变化。prepared减少启动全量扫描与重复审计，实际RGB解码、VAE/T5编码与主干forward仍在训练中执行。

全部rank/40步有效标签比例一致，首组8micro所有loss一致；后续loss_total最大差0.00028816、video0.00024045、action0.00034820；梯度范数最大差0.1043124，不能宣称全程bitwise parity。CPU样本parity与缓存源内容核验支持数据合同保持，后续BF16分布式更新差异的根因未单独隔离。报告 `training_comparison.json`；scan日志 `scan_C_training.log`，进程终态 `scan_process_result.json`。

额外观察日志中mixed_precision→first finetune区间：prepared约50.86s、scan229.20s，包含分布式/模块初始化和dataset构造，不能当纯reader计时。scan端到端788.08s，不能与无对应启动时钟记录的prepared直接作精确端到端差值。共享盘依赖冷导入和完整权重加载仍是启动耗时，不在fast preflight的0.26s中。

首次尝试使用本机不存在的/usr/bin/time，exit127，未启动训练；失败保留scan_C.log。随后stdlib subprocess计时器启动实际scan_C_training.log，不因观测等待重复启动。

### 日常使用与EA 0.5建议

日常使用ready+prepared，启动器默认fast；迁移/换数据版本后离线执行full一次，正常训练仍可用prepared，无需再扫描HDF5。指令/scene改动需离线更新ready。诊断旧路径才显式startup_mode=scan；不关闭样本合同、统计hash和按需源检查。

当前C bs1 mean(video+action)=0.2526705、mean(weightedEA)=0.2752869，EA占总loss约52.14%。0.5倍辅助项按当前输出算会降到约35.26%，这是数值重算，不是新训练效果证据。Ground在3×14×14分类位置上的均匀交叉熵加两份BCE约ln(588)+2ln2=7.76，与初始raw Ground实测一致，不能以raw7.7判定损失异常。联合梯度日志未分离EA/FM对共享参数的贡献，不能证明EA梯度支配。

建议joint阶段把0.5作为可选试验，保持warmup与现有基线默认不变。复用现有配置将ground/relation/plan分别设0.0125/0.005/0.025，与原加权EA整体乘0.5严格等效。已实际CHECK_ONLY resolve通过，产物 `config_C_half_aux.yaml`；未运行0.5权重训练，不宣称其收敛/闭环更好。本次速度对照两组都使用原系数，不混入损失策略变化。

最后无本次训练残留进程，GPU0–3恢复原外部占用21155MiB。下一步：正式joint选择辅助系数后固定A/B/C相同LR horizon/曝光预算做更多更新与闭环验证；官方全量微调排期按用户要求仍暂缓。

### 缓存生命周期与预算配置核对补充

代码核对：启动fast preflight只读清单/统计/权重记录与header，不将全量训练数据载入缓存。prepared元数据用于索引/指令/scene构造。每worker的source size/mtime首次检查结果用无界LRU缓存；EA sidecar数据仅缓存8条轨迹，淘汰后再次加载会重新计算SHA。RGB/动作仍按batch从HDF5读取并解码，输入形状合同仍逐batch检查。当前DataLoader未开启persistent_workers（PyTorch默认false），新epoch重新创建worker，原worker缓存随之失效；恢复/重新启动进程同样重建缓存。因此不能声称“全部快检一次后，后续10000步所有数据都常驻且不再发生任何校验/I/O”。相关代码：trainer build_dataloader、Lite reader _check_source_on_first_read/_labels及official reader _build_sample。

在耗时估算仍暂缓的前提下，额外仅CHECK_ONLY核对论文Clean2Random global256/10740更新的计数：world4×bs1×accum64=256，max_steps687360micro对应10740更新。A/C配置dump均成功，保存在 `outputs/ea_lite/official_budget_readiness_20261014/`；save_steps32000仅为对齐500更新边界的示例，不是官方保存协议。配置保留当前数据/增强/LR合同，仅匹配batch与更新数量，不等于复现论文完整protocol；accum64尚未GPU实测，未启动任何长期训练或计算总训练时间。

### 官方在线解码路径与离线RGB缓存体积

2026-10-14 UTC，用户询问官方是否预解码以及缓存规模。在线读取固定官方commit4d7f642b841913ea3c176010b692b1de3d5ef180的robotwin.py及wan_backbone.py：RoboTwin样本从HDF5读取JPEG并在线解码，trainer每batch调用prepare_inputs，Wan训练预处理在线执行text encoder和VAE；这条基线路径没有全数据RGB/latent预缓存。DataLoader worker预取和OS文件缓存不等于应用层全数据解码缓存，也不意味着GPU每一步必须串行等待所有读取。部署prompt cache不能当作训练T5缓存证据。

按当前manifest557651个源时间帧与555151个训练窗口，只算无压缩RGB载荷、忽略容器/索引/压缩效果，十进制GB/TB：
- 逐唯一帧缓存384×320拼接canvas、uint8：205.572GB；FP32：822.290GB。
- 若三路原图均240×320，逐原图缓存uint8：385.448GB；FP32：1541.793GB（原图尺寸假设需按各view确认，非已生成缓存的实测体积）。
- 每训练窗口单独缓存9张384×320 uint8 canvas：1841.858GB，约1.84TB；重叠窗口重复存储是额外膨胀来源。
- 若三路每帧各存一个文件，约1672953个文件；按轨迹/分片打包可减少文件数，不改变总无压缩载荷。

解码RGB缓存消除JPEG解码但仍需VAE/T5在线编码；冻结encoder的latent/text缓存是另一种缓存，通常更紧凑，但需核对encoder版本、窗口因果边界/首帧、增强及prompt合同，不能把每帧独立latent直接拼成时序VAE输出。当前未构建RGB或latent缓存，也没有这类缓存的实测速度/存储结论，未修改核心reader。

官方源码来源：
[固定commit RoboTwin reader](https://github.com/OpenWAM-Official/OpenWAM/blob/4d7f642b841913ea3c176010b692b1de3d5ef180/openwam/dataloader/robotwin.py)、
[固定commit Wan训练预处理](https://github.com/OpenWAM-Official/OpenWAM/blob/4d7f642b841913ea3c176010b692b1de3d5ef180/openwam/model/video_backbone/wan_backbone.py)。


## 2026-10-15 UTC：空闲GPU0–3从bs4开始的容量/速度测量（进行中）

用户明确要求从bs4向上测，重复独立数据预检跳过。起始GPU0–3均4MiB占用、81150MiB空闲。现有完整Lite C joint/Foundation80D/真实50task prepared reader/BF16/ZeRO2/gradient checkpointing/fused AdamW、原loss系数；bs4/rank、accum1/global16、20micro=20次更新、save0，无长期训练。日志outputs/ea_lite/capacity_20261015/bs4.log。独立preflight不运行，reader原样保留stats合同和实际样本按需检查；不重建数据、不改模型或EA权重。

后续准备复用已有benchmark扫描，以可选参数从bs8起、每档连续多次真实更新，并用原DataLoader/Accelerate分片和worker测数据读取开销，避免每档重新加载。新路径仅语法检查，须待实际终态；第2步/optimizer状态、最慢rank稳态速度、allocated/reserved与整卡显存均需记录。


## 2026-10-15T02:54:48.732039+00:00：用户授权正式Clean50 EA-RSIG-Lite五epoch训练（已提交）

用户要求立即将GPU0–3用于bs64、acc1/global256、Clean全数据5epochs；checkpoint按用户后续指定每2000更新。旧不启动长期训练约束对此run已被明确授权覆盖。沿用已验证C joint/Foundation80D/32action9video、原EA系数.025/.01/.05（未使用0.5档）、video/action LR1e-5/base1e-4、BF16/ZeRO2/fused AdamW/checkpointing/seed42、color jitter关闭。num_epochs5/max_steps null，实际按reader epoch终止，不用论文10740更新覆盖本数据集的5epoch。

持久后台PID823163，位置outputs/ea_lite/clean50_C_joint_bs64_5epochs_20261015：train.log、metrics/rank*.jsonl、runs下实际带时间戳产物。使用原trainer与标准DataLoader，只保留逐步测量，不启用batch sweep或额外梯度hooks。独立数据预检跳过，样本合同和源/标签按需检查保留。launch_record.json记录启动参数；首轮连续更新及真实run路径仍待终态证据。显存余量极小，若OOM须报告具体阶段，不擅自降低batch；每2k权重/full-state和最后最终权重按原trainer保存，keep_last_k2/keep_final_resume_state true。


### 2026-10-15T02:56:46.269427+00:00：空闲四卡容量测量已完成

bs4独立20次更新、随后同一模型连续扫描8/16/32/64各8次更新，全部四rank真实DataLoader batch长度与optimizer step断言通过、loss/指标有限、exit0，无OOM。未启用有界参数组、未修改模型/EA权重，accum1。bs4排除前三步、其余每档排除前两步，对每一步取四rank较慢时间；后续每档仅6个稳态样本，属于短测，非长期稳定结论。

| bs/rank | 更新数 | 秒/更新 | 四卡samples/s | allocated GiB | reserved GiB | 整卡1Hz采样峰值GiB |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 20 | 1.525 | 10.489 | 49.957 | 56.674 | 58.304 |
| 8 | 8 | 2.309 | 13.857 | 49.957 | 56.637 | 58.267 |
| 16 | 8 | 3.786 | 16.904 | 49.957 | 56.781 | 58.411 |
| 32 | 8 | 6.937 | 18.451 | 56.313 | 59.828 | 61.458 |
| 64 | 8 | 14.542 | 17.604 | 72.564 | 77.617 | 79.247 |

整卡采样按逐步耗时和JSONL完成时间近似对齐phase，非连续精确峰值。bs64最少仅free4MiB，虽通过8更新但显存几乎用满；吞吐17.60低于bs32的18.45，工程建议bs32作为余量更充分的档位，不能宣称64为绝对最大bs。bs4入口额外挂梯度诊断，sweep入口不挂，测速包含实际数据读取/预取与训练。sweep外层无sampler导致seed wiring warning；实际内层使用trainer.build_dataloader(seed42 generator)与Accelerate分片，未独立审计各档完整样本顺序，不用于收敛效果对比。配置、四rank逐步指标、采样与摘要位于outputs/ea_lite/capacity_20261015，结果summary.json；结束时均释放到4MiB，监控进程已退出。

### 2026-10-15T02:56:46.269427+00:00：五epoch正式训练持久启动修正

初次nohup PID823163在工具返回后消失，train.log空、无worker/更新，不计成功启动。随后新增本次输出目录内launch_tmux.sh，用独立tmux会话ea_clean50_bs64_20261015持久运行相同正式配置，PID825005；在第二次独立终端调用确认pane dead=0、torchrun存活，尚处初始化。launch_record.json保留首次失败原因和新PID/会话。用户再次确认checkpoint每2000步，正式命令已设置2000而非先前建议500；5epoch/bs64/acc1/global256不变。


### 2026-10-15T03:06:29.797018+00:00：正式训练已完成真实更新

四rank均已完成至少10次AdamW更新，tmux ea_clean50_bs64_20261015 / PID825005存活，四卡利用率100%，无OOM。核对实际config：bs64/rank、acc1/global256、5epoch、max_steps null、save_steps2000，调度总10845更新。第10步loss总0.565409（video0.228331/action0.047280/加权EA0.289799），约13.46秒/更新；单卡整卡占用79599–79999MiB，空闲1154–1554MiB。原EA权重.025/.01/.05，未使用0.5档。产物目录outputs/ea_lite/clean50_C_joint_bs64_5epochs_20261015/runs/2026-10-15_03-02-52，日志同根train.log，四rank逐步证据metrics/rank*.jsonl。当前仅确认启动和早期连续更新；尚未达到首个2000步保存点，5epoch训练、长期稳定性和效果评估未完成。下一步保持训练，观察loss/显存并在保存点核验checkpoint。


### 2026-10-15T03:15:38.907570+00:00：论文SFT协议与当前run差异核实（未更改训练）

用户要求核实官方协议。已在线读取官方main的assets/openwam_usage_docs/openwam-alpha-finetuning.md、configs/train.yaml与configs/dataloader/robotwin.yaml；本地既有论文提取docs/OpenWAM_paper_extracted.txt第2372–2387行（附录B.2、表10，PDF第34页）明确：SFT除batch/训练量/是否增强外沿用表9；Clean2Random为global256、5epochs、ColorJitter(0.2,0.2,0.2,0)。官方train默认基础LR1e-4且action/video_lr为null；RoboTwin YAML增强默认false，与论文Clean2Random协议存在差异。当前正式run骨干1e-5与关闭增强来自本地Lite文档16.2/16.3及train_ea_lite_4gpu.yaml，并非论文规定。当前run不可标记为除EA外完全对齐论文。Foundation路径及train.log第454–461行确认实际加载checkpoint_step_154000.safetensors成功，未使用下游C2R SFT权重。

建议保留旧run证据，从同一Foundation新开run，将action_lr/video_lr设1e-4并启用color_jitter.enabled=true，其余bs64/acc1/global256/5epochs/save2000及EA权重保持；本次仅核实和解析配置，不停止、重启或更改运行中训练。用户尚未确认此训练策略调整；按AGENTS第2条须先确认。后续A/B/C同样必须使用一致增强和骨干LR。新配置长期稳定、C保存部署和闭环效果仍待验证。来源：https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/train.yaml ，https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/dataloader/robotwin.yaml ，https://arxiv.org/pdf/2609.07398#page=34 。


### 2026-10-15T03:20:40.433424+00:00：用户授权纠正正式SFT学习率并开启ColorJitter

用户先授权将本地自行降低的骨干学习率纠正回官方1e-4，随后明确要求开启ColorJitter。修改configs/train_ea_lite_4gpu.yaml action_lr/video_lr为1e-4；保留三个等学习率优化器组，避免历史单组ZeRO2临时显存问题。configs/dataloader/ea_rsig_lite.yaml enabled改true，幅度0.2/0.2/0.2/0，复用官方reader clip一致增强实现，无核心逻辑改动。旧配置备份在新输出目录*.before.yaml，旧run日志/指标保留。新run为outputs/ea_lite/clean50_C_joint_bs64_5epochs_lr1e4_jitter_20261015，从同一Foundation重新初始化，bs64/acc1/global256/5epochs/save2000/原EA权重保持，prepared启动且跳过独立重复预检。已解析配置，真实更新与新增强下容量/速度待验证；旧run未到2000步无权重checkpoint，不能把日志保留称为权重保存。增加增强不改变窗口数或10845调度更新，可能增加CPU开销。下一步结束旧run、tmux持久启动并确认四rank真实更新。


### 2026-10-15T03:30:21.162129+00:00：LR1e-4 + ColorJitter新run已实际更新

旧run于77步停止，无checkpoint（未到2000步）；日志/配置/逐步指标保留。用户“先新加载再停旧”的消息在停止后到达，已如实告知；本次未做到重叠衔接，后续应先评估双进程内存并将CPU准备阶段提前。新tmux ea_clean50_bs64_lr1e4_jitter_20261015/PID845189、workers845451–845454均存活。Foundation读取成功、CPU构建与共享文件系统加载约数分钟后，四rank均完成至少4次真实AdamW更新，指标全部有限，无OOM。实际run配置确认action/video/base峰值学习率均1e-4、ColorJitter enabled true；当前LR仍处5% warmup，不应将日志瞬时低LR误认为覆盖失败。最新确认loss 0.551812，更新耗时13.643s，allocated72.564GiB，整卡79599–79999MiB/free1154–1554MiB/util99–100%。与先前约13s/步接近，仅早期样本，不能据此声称增强无开销或收敛改善。产物outputs/ea_lite/clean50_C_joint_bs64_5epochs_lr1e4_jitter_20261015/runs/2026-10-15_03-27-34，原5epoch/10845步/bs64/acc1/global256/save2000及EA系数不变；训练继续，首次checkpoint/长期稳定/闭环未验证。


### 2026-10-15T03:54:06.257243+00:00：用户授权Baseline跨集群训练包与Slurm流程

目标/home/mingfeihangroup/xiaoming，incoming上传、projects/OpenWAM解压、ckpts存Foundation；分区mhan0035、单节点4×A100，不设置time。新增configs/train_alpha_baseline_clean50.yaml与scripts/cluster下baseline launcher、sbatch、一次性路径准备、复用旧installer的环境入口、独立打包器，无核心模型/数据逻辑改动。Baseline为官方joint_self_attn/80D，数据沿用现有wxyz适配+prepared reader、auxiliary=false，因此不添加EA模块/损失/输入；bs64/acc1/global256/5epochs/LR1e-4/ColorJitter开启/save2000、fused AdamW/BF16/ZeRO2/等LR三组与当前配对预算。源数据/当前训练不改写。

用户后续明确要求保留EA标签，数据包包含2500个Clean HDF5逻辑35,943,837,132 bytes、全部EA labels/stats/ready manifests及指令/scene信息，不包含MP4/PKL回放。代码包排除venv/git/log/历史权重，Foundation单独包。打包器dereference并仅写regular-file，PAX精确纳秒mtime，流式每文件和归档SHA256；已用软链接输入完成GNU tar解压roundtrip，实字节/无link成员/纳秒时间/hash通过。Hydra参数解析与Shell语法检查执行中/结果见交付记录。目标gnode06目前用户报告drng，可能排队，目标CUDA/NCCL/实际训练未验证；bs64按80GB档，40GB需另配。完整说明docs/BASELINE_CLUSTER_TRANSFER_20261015.md。


### 2026-10-15T04:06:05.510662+00:00：用户将集群Baseline数据改为官方原始Clean，EA训练暂不切换

用户指定/remote-home/jinminghao/DiT4DiT/datasets/robotwin2_official_raw_20261001。只读清点其raw/aloha-agilex内50个Clean包、2500HDF5、35,044,845,222 bytes、无直接软链接；不使用Randomized/Piper/archive zip。抽查官方episode0根仅endpose/joint_action/observation/pointcloud，无ea_rsig_oracle_v3，帧140与旧自采同编号146不同，旧EA标签不得直接嫁接官方RGB。已告知并获用户明确选择“先准备官方baseline，现有EA暂时保持运行”，因此此前“重新启动本机EA”的要求被此澄清暂缓，PID845189不停止。

新增只写新outputs目录的prepare_official_clean50.py，复用现有wxyz→xyzw EEF转换、官方stats accumulator/Rot6D identity，生成独立统计与prepared manifest，无EA伪标签。官方源robot.py _trans_endpose使用transforms3d mat2quat（wxyz），保留0.12m EE/TCP偏移合同。交付数据改为官方HDF5+元数据；按用户保留标签要求，旧全部EA labels/stats/原manifest单独放data/legacy_ea_lite、明确不对应官方轨迹，不自动relocate为官方EA。打包器新增显式manifest与复用已校验Foundation归档选项；旧自采包不作为最终交付。

Slurm仍mhan0035、4×A100、无time，内存改mem0覆盖四进程CPU构建峰值；本站不允许时用sbatch mem参数覆盖。新数据统计/实际baseline样本/最终归档尚待完成验证，目标GPU训练未做。文档BASELINE_CLUSTER_TRANSFER_20261015.md已改为官方源，旧版另存generated_data_superseded.md。


### 2026-10-15T04:12:31.327782+00:00：官方Clean50离线元数据验收完成

prepare_official_clean50.py完整处理50任务/2500轨迹，三相机长度、EEF有限/单位wxyz四元数与夹爪[0,1]检查通过；每任务50份指令，独立stats已拟合且Rot6D identity。新manifest位于outputs/baseline_official_clean50/data_20261015/manifest.ready.json：552287源帧、549787窗口、35044845222源HDF5 bytes，global256每epoch2148更新/5epoch10740（不再使用旧10845）。官方原始数据没有EA监督，auxiliary_labels_available=false；用户选择本机旧EA继续。新交付目录将为/remote-home/jinminghao/transfer_packages/OpenWAM_official_baseline_clean50_20261015。Foundation压缩完成19909835361 bytes，原始文件逐项hash与download_verification核对通过；新包复用此普通归档文件而非重新压缩。官方baseline真实样本/路径迁移/最终归档完整校验继续执行，目标Slurm/GPU仍未运行。


### 2026-10-15T06:47:53.858710+00:00：wrist020本机新入口准备完成；用户手动切换受GPU访问权限阻塞

用户明确新路径wrist020正确，旧clean50_v6_raw腕部near0.1裁剪异常；选取新根raw/aloha/EA_RSIG_v3/Clean，按原prepare_ea_lite_data.py完整再生成2500份8/16/32标签和统计，557651源帧/555151窗口。全部相机/动作时间线、有限/旋转、EE→TCP与oracle几何/130D目标检查及full preflight2500源size/mtime+sidecar/stats hash通过。统计重新拟合后hash与旧相同，符合重建物理轨迹不变；bbox/ground可见标签重新生成，绝不借用旧bbox。三任务old/new图像人工查看，近裁剪原隐藏物体在新图中可见；正常贴近/机械臂遮挡仍存在，不称全数据全视角都无遮挡。

新增configs/train_ea_lite_wrist020_clean50.yaml、scripts/train_ea_lite_wrist020_clean50.sh、scripts/stop_training_run.py、scripts/check_cuda_access.py及LOCAL_EA_WRIST020_CLEAN50_20261015.md。纯配置resolve、shell语法、真实fast preflight+fake torchrun命令构造、只读旧PID核对均通过；未运行真实torchrun新训练，未发停止信号。CPU150样本覆盖50任务首/中/末：32x80绝对EEF、1x80 proprio、9视频、130D EA、2x10 effectors+2presence、图像增强和首帧条件一致/有限值通过。一开始临时校验将effectors误写2x11产生断言，已按真实2x10+独立presence合同修正并完整通过，不是数据/模型错误。新入口保持C joint/bs64/acc1/global256/5epochs10845/LR1e-4/ColorJitter/原EA权重/save2000，从Foundation新开；原run保持。

NVML当前Unknown Error：/dev/nvidiactl/nvidia0/nvidia-uvm对新进程open返回EPERM；ctypes cuInit=100/CUDA_ERROR_NO_DEVICE；新PyTorch进程device_count0/No CUDA GPUs available。旧run PID845189、四worker仍推进到893，因此当前容器新GPU进程访问被拒，不能先结束旧run或绕过GPU检查强行切换。已只读检查设备/proc/权限，dmesg被拒，未修改设备/cgroup、未reset GPU、未重启容器/驱动；触发原因需宿主机管理员核对。官方NVIDIA容器故障文档说明这类报错可能由容器失去GPU访问造成，但不据此断言具体触发事件。新脚本/data准备已完成，GPU容量/首更新须权限恢复后由用户启动验证；GPU访问故障与数据质量/打包独立。

集群official baseline三包已全部生成并逐成员hash+归档hash复核通过：代码原309成员，官方HDF52500+指令/scene+legacyEA共7553成员，Foundation10成员，全部regular-file、PAX纳秒mtime无link。只刷新小代码包以携带新本机脚本/说明；已验证的官方数据/权重包保持字节不变。目标路径/home/mingfeihangroup/xiaoming/projects/OpenWAM，Foundation到ckpts，Slurm mhan0035/4A100/no time；目标集群GPU运行仍未做。


### 2026-10-15T07:16:17.437849+00:00：当前训练RGB通道复核，旧腕部临时预览颜色说明纠正

用户询问旧导出视频的RGB/BGR问题是否影响当前训练。只读读取实际rank0进程845451的EA_LITE_MANIFEST单项，确认当前reader绑定outputs/ea_lite/data/manifest.ready.json及旧clean50_v6_raw。当前RoboTwinDataset._decode_jpeg为cv2.imdecode→Image.fromarray，不额外BGR2RGB；此旧RoboTwin JPEG将RGB直接交给cv2.imencode，名义BGR解码得到原RGB，PIL直接读取反而R/B交换。模型当前读HDF5，不读取此前导出的LeRobot视频；ColorJitter及Wan preprocess均不交换通道。

按实际方法源码提取执行并与独立官方decode_image_bit参考逐像素比对：当前旧数据50task/150episode/1350三视角JPEG，new wrist020同样50/150/1350，标记standard JPEG均0、reference mismatch均0。当前旧数据另对照450帧raw preview MP4 RGB，全像素平均MAE1.8446（H264/JPEG压缩差异），交换R/B后6.2153；349张颜色明显帧在彩色像素上MAE5.3273 vs交换63.3414，无一张交换后改善超过2。blocks_ranking_rgb训练解码/原始视频均左红中蓝右绿，PIL直读变左蓝中红右绿。未发现训练RGB通道错误；未扫描每一帧，不能称所有数据绝无其他问题。已通过的动作/时间线/EA几何工程检查也不证明闭环效果或全部视觉质量。

纠正此前临时腕部对照图：/tmp/inspect_openwam_wrist_views.py曾PIL直解legacy JPEG，颜色不代表训练实际输入；几何裁剪比较不受该通道交换影响。已保留原图并在outputs/ea_lite/rgb_audit_20261015生成*_training_rgb_comparison.png和rgb_order_comparison.png，按真正训练decoder重新导出。完整抽查记录audit.json。未修改训练reader、数据、模型、配置或运行进程。未来混入带XPL-RGB1标记的新版标准JPEG时，当前legacy-only decoder不可不加核对直接沿用；本次两批抽样均legacy，无需改核心解码逻辑。


### 2026-10-15T07:57:17.440916+00:00：运行中与wrist020两套sidecar路径核实

只读核对运行中rank0进程845451的EA_LITE_MANIFEST，仍为outputs/ea_lite/data/manifest.ready.json，对应旧clean50_v6_raw及outputs/ea_lite/data/labels。新wrist020准备清单在outputs/ea_lite/wrist020_clean50_20261015/data/manifest.ready.json，标签在同目录labels，新训练未启动。按(task,episode)对齐2500条记录比较文件SHA256：2411不同、89相同；不将hash不同直接当作所有字段都改变。三个任务adjust_bottle/pick_dual_bottles/place_dual_shoes的episode0实际npz逐数组核对：effectors、arm_present、targets前70D非视觉监督逐元素相同；后60D bbox/visibility不同，符合near修复后的图像监督更新。未改任何训练配置、数据或进程。


### 2026-10-15T09:01:37.765669+00:00：目标集群ensurepip缺失的环境安装修复

用户在(base)执行cluster安装器，系统python3.10缺ensurepip，旧python -m venv失败并留下半成品。仅修改scripts/cluster/install_environment.sh：先找uv，缺工具时明确提示在活动环境安装uv；不完整.venv改名备份后用uv venv --no-python-downloads --seed创建，不依赖系统venv包；健康环境复用，单独缺pip时uv补pip，继续原锁定依赖安装主体。无模型/数据/训练配置变更、无sudo或系统包修改；本机正在训练的.venv未改动。真实/usr/bin/python3.10无ensurepip的隔离恢复验证通过，失败文件保留、pip/activate及UV_BIN交接通过；主体Torch安装用stub隔离，目标完整安装仍待用户执行。说明ENVIRONMENT_ENSUREPIP_FIX_20261015.md提供无需重传数据的命令。已交付原43GB大包保持不变，另提供小安装补丁。


### 2026-10-15T12:29:22Z：uv 新旧索引参数优先级导致 cu128 安装失败的修复

目标用户日志：第一阶段从镜像装入 torch2.7.1（无+cu128，NVIDIA依赖12.6），第二阶段锁定torch2.7.1+cu128无候选。此前建议的UV_DEFAULT_INDEX与旧脚本--index-url混用有缺陷。通过本机uv0.13.0、独立localhost HTTP索引及--dry-run复现：环境UV_DEFAULT_INDEX指mirror时，CLI --index-url仍请求mirror；改CLI --default-index请求显式pytorch路径。仅修改scripts/install_ea_environment.sh第一阶段为--default-index与三包显式+cu128，并在进入其余lock安装前核对发行版metadata精确版本。保留通用依赖镜像、已有venv与缓存；不改模型/数据/训练参数，不执行任何真实安装或GPU操作。shell语法通过，本机既有三包metadata核验通过；没有重跑全依赖安装或目标GPU验收。目标用户需同步小脚本修改后重新执行；cu126到cu128替换仍需下载不同构建，不承诺复用所有已下载字节。暂停的4350数据验收仍保持暂停。


### 2026-10-15T12:43:34Z：PyTorch cu128 本地 wheel 交付完成

目标PyTorch官方源及用户测试的交大镜像连接超时。用户已有torch2.7.0+cu128/torchvision0.22.0+cu128，不满足现有2.7.1/0.22.1锁，保持训练环境版本要求。新增installer可选OPENWAM_TORCH_WHEEL_DIR分支：校验三件套精确文件名存在，直接本地wheel安装、普通依赖沿用可达镜像，第二阶段--find-links复用wheel，保留metadata版本门槛和锁文件；默认在线路径不变。未在正在训练的.venv执行安装或卸载。

本机官方索引可达，已下载torch2.7.1+cu128(1039365846 bytes)、torchvision0.22.1+cu128(8730539)、torchaudio2.7.1+cu128(3863565)，均cp310/cp310/manylinux_2_28_x86_64。三文件SHA256与官方index锚点逐项一致、ZIP METADATA名称/版本/Tag核对通过；官方download-r2链接保留于WHEEL_VERIFICATION.json。打包/逐成员SHA256/仅regular-file与归档SHA256通过：/remote-home/jinminghao/transfer_packages/OpenWAM_torch_cu128_cp310_20261015.tar，1051985920 bytes，旁置.tar.sha256。包含修复installer与README_INSTALL.md，原项目/数据/权重大包不变。

验证：bash -n通过，临时stub覆盖在线显式index、本地三wheel+mirror+find-links、缺wheel安装前拒绝三路径；真实uv --dry-run --no-index --no-deps对三wheel解析通过，未实际安装。此包不是全环境离线包：nvidia运行库和其他依赖仍由目标清华镜像获取。目标完整依赖安装、CUDA扩展、驱动/NCCL和训练尚未验收；下一步用户上传小包，校验、复制installer、设置wheel目录后继续安装，再pip check和目标GPU检查。暂停的数据验收未恢复，无训练进程操作。


### 2026-10-15T13:01:28.128719+00:00：用户要求补齐 NVIDIA cu128 大包并本地安装

用户列出慢速nvidia运行库并授权本机下载打包。按现有requirements-ea-lock固定版本获取14个nvidia-*、triton3.3.1、setuptools79.0.1，共16个Linux/CPython3.10兼容wheel、2800356559 bytes；每个文件均按PyPI per-release JSON的大小/SHA256与ZIP METADATA包名版本检查通过，未改训练版本。新增OPENWAM_CUDA_WHEEL_DIR可选安装路径：先--no-index从运行库包的requirements-cuda-runtime.txt完整安装CUDA依赖，再将runtime/Torch目录共同作为两阶段find-links；保留既有Torch本地入口、三包版本门槛和通用依赖镜像。默认路径不变，正在训练的.venv与GPU进程未操作。

交付/逐成员SHA256/regular-file与归档SHA256核验通过：/remote-home/jinminghao/transfer_packages/OpenWAM_cuda_runtime_cu128_cp310_20261015.tar，2800414720 bytes，SHA256 f459a2bb29181b42c20b887e9c5e0476a042f921c4b1552ffe406fc0d54563b1，旁置.tar.sha256；与此前1.05GB Torch三件套包配合使用，不重复携带Torch。包含更新后的install_ea_environment.sh、runtime锁清单、PyPI哈希证据、SHA256SUMS、README_INSTALL.md。

验证：shell语法、临时stub三阶段参数构造通过；新建空Python3.10虚拟环境，以真实uv --dry-run --no-index只用本地wheel成功解析完整16包依赖闭包（OFFLINE_RESOLVE_CHECK.txt）。初次尝试的uv --ignore-installed参数不支持，未安装任何内容；改用新空环境完成独立解析。未在本机实际安装/卸载NVIDIA包，也未启动训练。其余项目依赖仍需清华镜像，完整环境离线与目标GPU驱动/NCCL/训练尚未验收。目标应先结束仍运行的安装命令，校验上传包、复制新installer并设置两个本地目录再继续；保留.venv及缓存。暂停的4350数据验收保持暂停。


### 2026-10-16：RoboTwin标准评估本地化与首轮运行（进行中）

用户目标为先跑通官方Clean2Random checkpoint，再具备OpenWAM自身标准评测流程；已确认评测层修复，并要求复制runtime、不影响旧DiT4DiT。当前项目主线为80D/32步EEF Lite，历史native14/40步V3文档不能用于该合同。

已复用现有OpenWAM服务/adapter/native evaluator，补齐小样本原生结果分母、独立run身份/结果验收工具；默认保持官方专家筛seed、unseen、RT和原动作预算。私有runtime/链接资产复制后为22793文件/16921381661逻辑bytes，无外部软链接，源码/config hash与独立inode/全文件size核验通过；保留所有tracked基线内容，原DiT4DiT源码/环境不安装不覆盖。31项联合CPU测试通过，最新13项纯评测测试通过；官方权重本机SHA256复核一致，完整BF16加载/normalizer/80D→20D/PONG确认，尚无策略episode结果。

首轮失败原因为迁移后的cuRobo.so需GLIBC2.32而当前系统2.31，自动JIT又因PATH缺ninja失败；不改planner或shader绕过。正在用本地12.4 toolkit+torch2.7.1cu128、L20 sm89编译独立缓存，多个模块已成功。环境副本复制仍进行中，期间检查只读旧已安装依赖、关闭pycache写入，cuRobo源/资产/输出均来自OpenWAM私有目录。下一步必须完成MotionGen/专家规划、真实Clean/Random策略rollout及独立环境验证，之后推进标准100条/全任务入口；不能据服务READY或CPU测试声称闭环跑通。

完整设置、证据、当前run路径及后续命令见`docs/ROBOTWIN_STANDARD_EVALUATION_20261016.md`。


2026-10-16T04:22Z 追加：系统ffmpeg PATH隔离修复后，官方Clean2Random真实adjust_bottle闭环Clean1/1、Randomized1/1通过；Clean seed100001、123/400动作成功，原生_result.txt=1.0/验收一致，H264录像124帧可解码、首尾确认横卧瓶到右手竖直拿起。仅冒烟，不是统计成绩。独立仿真环境复制exit0，本地prefix/torch/cuRobo五个.so/CUDA实际导入通过，原.so保留hash备份。

用户要求多GPU尽量并行，已启动parallel_official100_20261016：100个唯一task/split×各100条，17 workers，GPU7已有模型先供1个标准100条客户端，GPU0共享模型新增16个独立端口/PolicyServer/WAMPolicy动作缓存，predict互斥串行执行相同原engine，多GPU仿真并行。新真实policy/executor的跨端口reset与调用互斥加原评测共16项CPU通过；不改模型/采样参数/RT/成功判据/预算。当前首个正式100条run已成功1个episode，GPU0模型仍加载、16个waiting_model，完整100条和17路真rollout/容量仍待验收。动态队列保留失败不自动换seed，完整coverage前无全量分数；源DiT4DiT diff hash复核不变。详见专用评估记录。


### 2026-10-17：旧 Lite C joint 五 epoch 训练完成核对

范围仅为 outputs/ea_lite/clean50_C_joint_bs64_5epochs_lr1e4_jitter_20261015/runs/2026-10-15_03-27-34。用户要求不处理另一组实验，本次不对其他实验采取操作。

该组配置为原自采Clean50数据、Lite C joint、bs64/rank、acc1、global256、5epochs、LR1e-4、ColorJitter开启、原EA权重、每2000步周期保存。train.log确认10845/10845更新完成，训练进度计时40:06:21，末次显示loss0.2409/video0.0840/action约0.0003；这些是末批显示值而非全数据评估。2026-10-16 19:35:25日志确认Saved final，checkpoint_step_10845.safetensors实际存在、大小24842070546 bytes。

现场保留权重8000、10000、10845三份，完整恢复状态为8000、10000（最终10845只保存权重）。周期keep_last_k=2会清理旧周期产物，但keep_final_resume_state=true使finish阶段跳过统一清理，因此最终额外权重使现场权重数为3；不能声称结束后严格只保留两份，也不能把10000恢复状态说成10845状态。未做24.84GB全量hash或部署/闭环评估。

结论：此旧run的计划训练与最终权重保存已完成，不构成模型效果提升结论。该run仍受已知旧数据wrist near0.1视觉问题限制。下一步如需评估，应明确选用最终10845权重并区分旧数据试验与后续匹配数据对照；本次仅只读核对和记录，没有启动/停止/恢复任何实验或改动训练配置。


### 2026-10-18：官方RoboTwin复现审计更新

97项百条完成，Clean全50=80.66%对官方89.36%；Randomized同47=38.7234%对官方同47=47.7660%。详见[官方复现审计](ROBOTWIN_OFFICIAL_REPRODUCTION_AUDIT_20261018.md)及outputs/robotwin_eval/audit_official_20261018/per_task_comparison.csv。未改当前队列、核心代码、依赖或原DiT4DiT。

已澄清“提交不同”的范围：直接按官方验证提交tree blob核对envs/task_config/description/script，719文件相同，仅_base_task/test_render历史默认关闭扩展及_install安装差异；不能把GitHub compare的共同祖先差异列表当两端点差异。主要未解决项仍是SAPIEN3.0.3对3.0.0b1、cuRobo v0.7.7-9-gd64c4b0对v0.7.8、Warp1.12.1对1.13、仿真Torch2.7.1对2.4.1，以及外部资产revision/hash未全量对照。cuRobo既筛seed也执行策略EEF轨迹，需受控消融，不能宣称已证明低分根因。共享pool仅CPU隔离/互斥测试，真实模型独立服务等价仍未做；不因长期无崩溃断言数值/动作等价。

随机数记录修正：实际engine.generate默认seed42，动作和视频初始化用显式新generator/seed，故早期“共享请求交织导致模型全局噪声流变化”不能直接套用；规划器/环境RNG仍需分别验证。当前100个run启动wrapper/adapter/deploy/policy/step-limit各自hash一致，官方主体生成/预处理代码静态审计一致，未启用EA分支。后续保留结果，独立准备官方栈，优先鞋子/scan_object等差距任务，固定输入/seed/指令对照，不改预算/判据逼分。


### 2026-10-18T06:34:34.447744+00:00：用户授权双轨RoboTwin重建与Sidecar20k评测

新官方源码/Conda/资产全部位于OpenWAM内独立路径，GPU0–3用于复现和控制，GPU4–7用于Sidecar现有环境；旧DiT4DiT不变。官方指定依赖已镜像安装完成，cuRobo v0.7.8及PyTorch3D独立编译准备中；镜像资产三zip固定revision并逐项size/SHA验证/解包/与旧资产hash比较中。Sidecar两个服务已实际strict加载并PONG就绪，12个原生100条仿真客户端启动中，尚无完成episode，不能声称效果通过。20k完整权重已复制独立文件防止训练keep_last策略删源；20k文件对应10000次optimizer更新。

Sidecar源码明确拒绝DiTcache、不支持原compile，按其已有部署配置关闭二者；历史baseline配置不同，额外启动原模型同部署控制全量队列。原模型与Sidecar按各自训练的quaternion/normalizer合同处理，不把表示差异伪装为同权重结构消融。新资产Aloha config planner字符串不同，但实际EEF路径仍固定CuroboPlanner，尚不能归因；全部资产hash比较未完成。新增可选配置/任务子集启动器16项回归通过，默认旧行为保留。独立官方服务与共享池的真实双观测32动作交错/reset对照已启动等待服务；结果未出前不作等价断言。详见ROBOTWIN_DUAL_TRACK_EVALUATION_20261018.md。


### 2026-10-18T06:43:58.768972+00:00 cuRobo源码版本表述修正

重新clone官方v0.7.8后发现其tag指向d64c4b005459db10c5dd867d8b30a87d5bda9bdb，旧cuRobo HEAD同为此提交且两者tracked diff均空。旧describe=v0.7.7-9-gd64c4b0是旧checkout缺少v0.7.8 tag造成的版本描述，不代表算法源码不同；不能将前文版本字符串差异当作cuRobo源码升级/已定位的根因。新环境已实际编译安装nvidia_curobo0.7.8（Torch2.4.1），旧扩展绑定Torch2.7.1；SAPIEN/Torch/Warp及二进制运行栈仍有差异。证据outputs/robotwin_eval/rebuild_official_20261018/curobo_source_equivalence.json及git ls-remote tag。当前正式Sidecar队列为balanced_queue7/balanced_queue5共10sim，旧12sim pilot因实测显存余量仅3–4GiB而停止并保留，不混入正式SR。


### 2026-10-18T06:47:38.838199+00:00：真实独立服务/共享池动作对照通过

fresh官方OpenWAM服务19400（GPU2）对原共享pool19000/19001（GPU0），发布同一权重、官方默认cache/compile/10步，使用两个真实HDF5首观测的三视图/EEF/固定指令，各32动作；池两端口交错请求，再reset并交换观测。四组序列均bitwise_equal=true、max_abs_error=0.0。只证明此真实fixture范围，不外推所有输入/长期共享状态或Sidecar模型；本次已明显降低“共享池本身改变原模型action”的嫌疑。证据outputs/robotwin_eval/rebuild_official_20261018/action_parity/result.json，原始请求inputs.json保留。Sidecar原20k与独立副本SHA256均0d67d651577ef53d5a86b0e1e03dd93f6cc7bf652c3c7af08734b7712042ea6e，size24862363126，copy_verification.match=true。新物体包9368文件与旧资产全同；背景纹理还在逐文件核验，官方native诊断仍等新环境完整编译验收。


### 2026-10-18T06:54:16.855785+00:00：旧baseline尾项渲染失败与完整重跑

stack_bowls_three/demo_randomized在55/92、seed100178后，下一episode获取left_camera RGB时报RuntimeError cannot create buffer，原100条作业已标failed/incomplete，不能作为最终SR。发生于Sidecar12sim pilot扩容期间，GPU6此前仅余约4GiB，可能受显存压力影响；不能仅凭异常字符串断定所有底层原因。保留全部旧日志，Sidecar已调为10sim并分散GPU7；在GPU2较大余量下以同一旧环境/权重/cache/预算/seed group0完整重跑100，目录historical_recovery_stack_bowls_three_randomized_20261018，复用原pool19013。禁止将旧92与重跑拼接、禁止选择较高分；最终汇总应以有效完整重跑替换此task/mode，其他原完成项保留。旧parallel.json继续保留失败事实，不手工改成complete。


### 2026-10-18T07:00:38.577430+00:00：官方独立环境与资产完整验收

Torch2.4.1+cu121/SAPIEN3.0.0b1/Warp1.13.0/mplib0.2.1、cuRobo0.7.8五模块、PyTorch3D0.7.8均在新prefix安装/编译完成。runtime_smoke.json确认五个本地.so实际导入、CUDA张量有效及RT32spp/depth8/oidn离屏32×32RGBA有限。完整依赖检查发现Conda默认继承/root/.local用户site；已启用PYTHONNOUSERSITE=1、在新prefix补齐缺失依赖，pip_check_isolated.log为No broken requirements found，isolated_import_paths.json确认九个关键模块均新prefix加载。旧环境不改。第一次native仅作为preflight_usersite保留，正式official_diagnostic100隔离重启，不混结果。

镜像三zip均上游size/SHA通过，物体9368/9368、背景11000/11000与旧资产同hash。Aloha除config.yml planner字段外文件相同；官方update_embodiment_config_path.py实际生成六个本地路径配置，left config替换Root前缀后与旧版逐字相同。旧流程实际引用InternVLA目录URDF/碰撞文件，已只读比对与本地副本hash相同；不能仅由副本无symlink宣称旧流程完全不依赖外部路径。Sidecar按用户要求保留该现有流程，新官方流程全部绑定新目录。资产、源码、runtime与动作对照证据见rebuild_official_20261018。

Sidecar正式10路已完成首批episode，但未满任何任务100条，不给总体效果结论；初始pilot不计。原版同cache/compile关闭控制4路继续运行，原baseline失败尾项完整100重跑继续，保留旧不完整92条及失败事实。


### 2026-10-18T07:04:32.049446+00:00：双轨真实闭环启动验收

独立官方环境正式place_dual_shoes/Clean已经专家筛seed后进入策略take_action，现场最后步数[('102', '600')]，原预算600，源码/独立服务/环境/资产均新路径；native环境PYTHONNOUSERSITE=1实查。Sidecar正式10sim与原版同部署控制4sim均推进真实闭环；当前未满单任务100，不能给总体SR。16项回归通过、六个修改/新增Python入口ruff通过；新Conda isolated pip check通过。原DiT4DiT diff hash仍为63b6f6bd72695fd2d2c573427b49e59ed3721c8d941b48864899390a8ed1f884，与首次复制记录一致。旧尾项92条渲染失败保留并完整重跑，不混入有效百条。后续按完整结果核查accepted seeds及差值，单个episode/当前子集不作效果结论。


### 2026-10-18 09:14 UTC：首个完整Sidecar结果及新官方环境初步改善

新官方环境place_dual_shoes/demo_clean已34/36（94.44%），尚未满100；旧环境该项完整13/100，官方issue46报告89/100。结合前述真实输入action parity完全一致、物体/背景资产hash一致，当前证据支持优先排查仿真运行栈差异，但单任务部分样本不能证明具体SAPIEN/Torch/Warp版本的因果作用，也不能外推其余任务。继续原生100条，不提前停表。

Sidecar正式两分区合计约370/10000条（约3.7%），首个完整task/mode为place_container_plate/Clean=99/100，无result错误，与历史发布模型该项99/100相同；同cache/compile关闭控制此项仍排队，不能称已完成匹配部署比较。其余当前部分样本：adjust_bottle/Clean=43/46、Randomized=6/21；beat_block_hammer/Clean随后55/59、Randomized=22/56；place_cans_plasticbox/Clean26/26、Randomized15/17。仍不能给50任务综合宏平均。

读取各日志相同前N完成episode进行对照：adjust_bottle/Clean前46条Sidecar43/46、匹配部署原版45/46，accepted seed前缀全部相同；Randomized前21条Sidecar6/21、原版5/21，seed前缀全部相同。beat_block_hammer/Clean前59条Sidecar55/59、原版40/59；Randomized前51条Sidecar20/51、原版18/51，但这两项accepted seed前缀不同，不能视为逐seed配对改善。总体看Sidecar部分Clean任务表现积极，Randomized瓶颈尚在，须等待完整覆盖再判断。下一步继续百条及全量队列，按有效完整结果和accepted seeds复核。


### 2026-10-18 16:13 UTC：官方双鞋百条完成、Sidecar六项完整结果

新官方环境place_dual_shoes/Clean完整92/100，result complete=true/errors=[]；旧环境13/100，官方issue46为89/100。当前Randomized3/20，仍部分样本。相同发布模型、已核对资产及真实输入动作parity条件下，新官方栈显著改善该Clean任务，但尚不能归因到某个独立依赖。后续继续原定五任务双域100。

Sidecar正式两个分区各3 complete/5 running/42 queued，共6/100项、1036/10000 episodes（10.36%）。完整结果且errors均空：adjust_bottle/Clean95；beat_block_hammer/Clean92、Randomized35；place_cans_plasticbox/Clean100；place_container_plate/Clean99、Randomized70（每项分母100）。同cache/compile关闭原模型完成4项：adjust_bottle/Clean97、Randomized33；beat_block_hammer/Clean65、Randomized33。锤子Clean完整任务差值+27个百分点，Randomized+2个百分点；专家接受seed集合可能不同，不能视为严格逐seed配对/纯架构消融。Sidecar当前仍旧环境，双鞋Clean3/31，应与新官方环境92/100区分。

历史原版99项完整、1项旧失败；指定stack_bowls_three/Randomized完整重跑68/100已完成（取代旧55/92，不拼接/选高），因此合并有效覆盖100项/10000条，总5981成功，综合59.81%，Clean80.66%、Randomized38.96%。旧parallel.json失败记录保留。

速度：各服务最后500个完整10步Joint denoising循环，读取最终tqdm rate估算循环时长：Sidecar GPU7均1.18064s、中位1.19617s；GPU5均1.53218s、中位1.53139s；原模型同cache/compile关闭均0.94623s、中位0.94029s；旧原模型cache/compile开启均0.39028s、中位0.41425s。Sidecar相对优化开启历史运行约3.03–3.93倍循环耗时，相对均关闭优化原版约1.25–1.62倍。此为现有并发负载下循环观测，非隔离硬件严格架构benchmark，也非同步CUDA事件或端到端请求延迟（不含排队/预处理/仿真）；两Sidecar GPU任务负载不同，不将全部差值归因于模块。数据来自各pool.log，未改变现行评测或插入请求。

下一步维持正式队列推进，等待更多完整task/mode，分别汇总新官方环境诊断与旧环境Sidecar/匹配部署控制，不把当前混合任务部分样本平均当全量指标。


### 2026-10-18 16:17 UTC：按用户要求计算原模型替换汇总

对原模型历史99项有效百条加指定失败项完整恢复，确认100项/10000条，Clean4033/5000=80.66%、Randomized1948/5000=38.96%、综合5981/10000=59.81%。新官方诊断当前仅place_dual_shoes/Clean完成有效百条，13/100→92/100，增加79个成功（单项+79个百分点）。仅替换这一项后：Clean4112/5000=82.24%（+1.58个百分点）；Randomized仍38.96%；综合6060/10000=60.60%（+0.79个百分点）。此为混合新旧环境的假设替换汇总，不能命名新官方环境全量成绩；Randomized及其余诊断项未满100不纳入。后续对预先指定任务所有有效完整重测均替换，无论升降，避免选择较高分。旧原始文件不改。计算快照：outputs/robotwin_eval/rebuild_official_20261018/mixed_environment_replacement_snapshot_20261018T1617Z.json。


### 2026-10-18T16:40:03.953137+00:00：新环境smoke通过；默认融合compile未通过数值门槛

Sidecar新官方仿真瓶子Clean与双鞋Clean各2/2、exit0、complete=true，均只作链路验收，不计正式任务成绩。GPU0同两真实输入、每组3次CUDA同步warm engine.generate：eager0.95865s、cache0.43736s（每10步skip6）、compile0.62616s、compile+cache0.26386s。默认Inductor融合相对各自eager出现max0.01953125/0.0078125动作误差，预设atol0.005/rtol0.01未通过；launcher正确拒绝正式队列，完整失败产物保留fast_validation_default_fusion。不能将失败改称parity通过，也未放宽门槛。

读取安装版Torch2.7.1 torch/_inductor/config.py说明：低精度融合默认省略BF16中间downcast/upcast；新增compile options emulate_precision_casts=True/force_same_precision=True以保留eager舍入边界，未改模型权重/计算拓扑/训练/缓存阈值。原服务停止后，新候选0验证及1/7服务用新选项重新加载，仍须相同门槛复验；若仍不通过则不能按精度等价放行。保留原官方19400单会话诊断。


### 2026-10-18T16:58:50.387754+00:00：Sidecar编译范围隔离与原版9小时并行验证

第二轮仅保留BF16舍入仍未通过原门槛（compiled max0.0234375、cached对应0.0078125）；原始产物保留fast_validation_precision_casts，不放宽容差。第三轮同一已加载模型依次测试conservative全forward（关闭pattern/epilogue融合、fusion size1）、仅Sidecar read/write、仅三层Sidecar FFN，全部保留原主干/三处读写，均按原eager/同缓存eager参考检查。新增serve_sidecar_checked.py在同一模型上完成验证后直接服务，避免重复加载；只有通过者才写最终deploy_selected.yaml/打开服务。四项CPU测试通过130.11s，相关入口ruff通过；实际GPU数值/速度仍待本轮结果。

用户进一步要求原版异常任务至多9小时出结果。原流程实际仅1个native客户端，仍原样保留；新增官方原有labtasker manifest/run_eval调度（源码不改），3个专家清单builder已实际筛seed，8个策略worker等待100条封存清单。任务为双鞋Randomized及单鞋/扫码/递积木/铃铛两域，共9项900条，每项10个无重叠10条分片。新原版模型pool GPU4、19900–19907，原19400/原native继续；部署默认cache/compile。Sidecar调整8sim（model0/1/7；sim0:2,5,0；sim1:6,2,1；sim7:6,7），原版分片8sim（3,3,3,5,5,5,6,6）以保留显存余量，不操作其他namespace/未知作业。目标截止2026-10-19T01:43UTC，须基于实际吞吐检查，不保证硬件未验证的绝对工期。

官方manifest另含固定instruction/CUDA RNG与任务状态初始化，不能声称与传统native逐位相同，也不能把两者样本拼接；分别报告。结构化JSON汇总按完整100及manifest hash/episode覆盖验证，禁止用上游小样本_result.txt固定100分母。保留native双鞋Clean92/100。目录baseline_official_manifest_deadline_20261018；进度/截止与有效结果自动更新docs/ROBOTWIN_LIVE_RESULT_ANALYSIS_20261018.md，并将新完整结果追加EXPERIMENT_RESULTS_AND_ANALYSIS。专门加速经验文档SIDECAR_INFERENCE_ACCELERATION_20261018.md已建立。


### 2026-10-18T17:07:59.134583+00:00：最终采用FFN局部compile + 联合cache，原门槛通过

本轮8变体在GPU0同两真实输入、每组3次CUDA同步warm，eager0.912392s，eager_cached0.377508s，conservative0.647082s/cached0.275161s，Sidecar读写compile0.941083s/cached0.388895s，FFN局部compile0.939386s/cached0.400740s。前两种编译范围至少一个未缓存参考未过原门槛，均保留失败，不放宽容差；FFN策略的两fixture×未缓存/同缓存四组动作对照max_abs_error全部0.0，原allclose门槛通过。FFN确有4个新Inductor kernels，非仅把enabled写true。

选择ffn：只编译3层Sidecar内部FFN，主干与三次read/refine/write全部保持原路径，未旁路/关闭Sidecar。cache开启0.99/max3，每generate reset，10步实际重算4次/复用6次已实测。组合相对完整eager约2.28倍，速度贡献主要来自cache；本轮FFN compile未观察到额外吞吐收益（相对cache-only略慢），不能称全模型compile已解决。相同缓存条件的编译保真不等于缓存与完整计算等价；缓存相对完整eager的两fixture动作最大差0.03125/0.01171875，须闭环百条判断成功率。

最终配置outputs/robotwin_eval/sidecar20000_officialenv_20261018/deploy_selected.yaml（compile.enabled=true/sidecar_strategy=ffn/cache=true），数值/耗时/全部动作证据fast_validation/result.json。checked模型GPU0直接复用为19600–19602，已预热/reset并启动正式queue0三个百条客户端：adjust_bottle两域、place_shoe/Clean；新官方Conda与runtime/PYTHONNOUSERSITE=1，原RT/预算/成功判据不改。模型GPU1/7新副本正在加载，各预热后启动queue1/queue7，合计8sim/50任务两域10000条，不混短测/旧环境。


### 2026-10-18T17:18:05.575263+00:00：正式新环境双队列启动验收

Sidecar三个模型GPU0/1/7已全部READY并以真实fixture预热/reset，三个pool配置SHA一致d1de0dd89a16eae0a9cb08b685c265100b17b766c77c6d0cf27d35dca70ceb6b。queue0/1/7分别3/3/2个百条作业启动，父进程实查全部存活，共8路覆盖100个唯一task/mode、10000条；queue0已完成真实成功episode，新增各路仍有初始化过程，不能把启动当任务完成。当前任务瓶子两域、单鞋Clean、双鞋两域、扫码Clean、锤子两域。

原版传统官方single_eval仍保留；新增官方manifest并行组8个run_eval子进程已实际创建，双鞋Randomized100专家清单封存，递积木Randomized100亦完成并开始下一专家任务，3个清单builder继续。run.json当前无errors。目标截止2026-10-19T01:43UTC；实际耗时须看分片吞吐，不把队列创建称已完成。每个清单全100，逻辑0–99分成10条且验证无重复；分析仅将协调器确认exit0/manifest/逻辑覆盖的完整100条纳入替换，不以progress=100代替验收。

启动验收证据outputs/robotwin_eval/sidecar20000_officialenv_20261018/launch_acceptance_snapshot.json，包含pid/存活/配置hash/当前baseline任务/显存。四项针对性CPU测试通过130.11s，七个新文件ruff全通过。加速经验与策略限制见SIDECAR_INFERENCE_ACCELERATION_20261018.md；实时结果、共同完整任务对比、替换平均及截止预测自动写ROBOTWIN_LIVE_RESULT_ANALYSIS_20261018.md，新完整成绩自动追加EXPERIMENT_RESULTS_AND_ANALYSIS.md。


2026-10-18T18:28:19.713533+00:00 Sidecar20k新环境 beat_block_hammer/demo_clean：99/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T19:13:31.799996+00:00 Sidecar20k新环境 place_shoe/demo_clean：94/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T20:24:49.972362+00:00 Sidecar20k新环境 place_dual_shoes/demo_clean：85/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T20:33:52.705528+00:00 Sidecar20k新环境 adjust_bottle/demo_randomized：34/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T21:03:00.590366+00:00 Sidecar20k新环境 adjust_bottle/demo_clean：98/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T21:20:05.387215+00:00 官方manifest复测 place_dual_shoes/demo_randomized：16/100，旧环境0/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_randomized/place_dual_shoes。


2026-10-18T21:55:16.802714+00:00 Sidecar20k新环境 handover_block/demo_clean：80/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T22:04:19.443354+00:00 Sidecar20k新环境 place_container_plate/demo_clean：98/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-18T22:28:27.761361+00:00 官方manifest复测 handover_block/demo_randomized：46/100，旧环境17/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_randomized/handover_block。


2026-10-18T22:42:33.097384+00:00 官方manifest复测 click_bell/demo_randomized：77/100，旧环境78/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_randomized/click_bell。


2026-10-19T00:06:01.713359+00:00 Sidecar20k新环境 place_shoe/demo_randomized：49/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T00:16:05.003965+00:00 Sidecar20k新环境 scan_object/demo_clean：83/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T00:20:06.313364+00:00 Sidecar20k新环境 scan_object/demo_randomized：53/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T00:31:10.548306+00:00 官方manifest复测 place_shoe/demo_randomized：49/100，旧环境19/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_randomized/place_shoe。


2026-10-19T00:57:19.201381+00:00 Sidecar20k新环境 place_dual_shoes/demo_randomized：10/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T01:03:21.166950+00:00 Sidecar20k新环境 beat_block_hammer/demo_randomized：40/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T01:13:24.661312+00:00 官方manifest复测 handover_block/demo_clean：85/100，旧环境86/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_clean/handover_block。


2026-10-19T01:21:27.885373+00:00 官方manifest复测 place_shoe/demo_clean：97/100，旧环境50/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_clean/place_shoe。


2026-10-19T01:30:32.658765+00:00 官方manifest复测 click_bell/demo_clean：100/100，旧环境100/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_clean/click_bell。


2026-10-19T01:59:45.973492+00:00 Sidecar20k新环境 click_alarmclock/demo_clean：100/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T02:44:10.988321+00:00 官方manifest复测 scan_object/demo_randomized：56/100，旧环境14/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_randomized/scan_object。


2026-10-19T02:48:12.853364+00:00 Sidecar20k新环境 place_container_plate/demo_randomized：69/100；实际优化配置见sidecar20000_officialenv_20261018/deploy_selected.yaml；训练数据/表示合同不同，不是纯架构消融。


2026-10-19T03:04:19.744483+00:00 官方manifest复测 scan_object/demo_clean：89/100，旧环境66/100；固定专家清单/指令、原成功判据/预算/RT。与传统native协议分列。源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/baseline_official_manifest_deadline_20261018/shards/demo_clean/scan_object。


2026-10-19T04:29:24.681371+00:00 Sidecar32k L20 click_alarmclock/demo_clean：98/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu5/queue/jobs/demo_clean/click_alarmclock。独立运行，不与A100或20k样本混合。


2026-10-19T05:21:39.061392+00:00 Sidecar32k L20 beat_block_hammer/demo_clean：98/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/beat_block_hammer。独立运行，不与A100或20k样本混合。


2026-10-19T05:41:45.837369+00:00 Sidecar32k L20 place_container_plate/demo_clean：97/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/place_container_plate。独立运行，不与A100或20k样本混合。


2026-10-19T06:59:09.533809+00:00 Sidecar32k L20 grab_roller/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/grab_roller。独立运行，不与A100或20k样本混合。


2026-10-19T07:13:13.991510+00:00 Sidecar32k L20 place_dual_shoes/demo_clean：88/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/place_dual_shoes。独立运行，不与A100或20k样本混合。


2026-10-19T07:15:14.749370+00:00 Sidecar32k L20 scan_object/demo_clean：87/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_clean/scan_object。独立运行，不与A100或20k样本混合。


2026-10-19T07:17:15.473359+00:00 Sidecar32k L20 move_pillbottle_pad/demo_clean：96/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/move_pillbottle_pad。独立运行，不与A100或20k样本混合。


2026-10-19T07:36:22.041365+00:00 Sidecar32k L20 adjust_bottle/demo_clean：97/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/adjust_bottle。独立运行，不与A100或20k样本混合。


2026-10-19T07:51:28.417413+00:00 Sidecar32k L20 click_alarmclock/demo_randomized：65/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/click_alarmclock。独立运行，不与A100或20k样本混合。


2026-10-19T07:52:29.022205+00:00 Sidecar32k L20 place_cans_plasticbox/demo_clean：99/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/place_cans_plasticbox。独立运行，不与A100或20k样本混合。


2026-10-19T07:54:29.893533+00:00 Sidecar32k L20 handover_block/demo_clean：93/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/handover_block。独立运行，不与A100或20k样本混合。


2026-10-19T08:09:35.928244+00:00 Sidecar32k L20 click_bell/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/click_bell。独立运行，不与A100或20k样本混合。


2026-10-19T08:34:45.193352+00:00 Sidecar32k L20 grab_roller/demo_randomized：49/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/grab_roller。独立运行，不与A100或20k样本混合。


2026-10-19T08:37:46.289368+00:00 Sidecar32k L20 beat_block_hammer/demo_randomized：33/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/beat_block_hammer。独立运行，不与A100或20k样本混合。


2026-10-19T08:43:48.266709+00:00 Sidecar32k L20 place_shoe/demo_clean：92/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu5/queue/jobs/demo_clean/place_shoe。独立运行，不与A100或20k样本混合。


2026-10-19T08:57:52.875189+00:00 Sidecar32k L20 adjust_bottle/demo_randomized：37/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/adjust_bottle。独立运行，不与A100或20k样本混合。


2026-10-19T09:21:35.887507+00:00 Sidecar32k L20 scan_object/demo_randomized：52/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_randomized/scan_object。独立运行，不与A100或20k样本混合。


2026-10-19T09:32:39.450788+00:00 Sidecar32k L20 place_container_plate/demo_randomized：79/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/place_container_plate。独立运行，不与A100或20k样本混合。


2026-10-19T09:42:59.790345+00:00 Sidecar训练收敛审计：4rank连续36030micro、全部有限且跨rank指标已global mean；32k→36k total -1.81%、action -18.67%、relation -43.00%、plan -27.28%。ground3.386接近3000帧soft-target熵抽样3.382，不能将非零底部当未收敛。无独立val曲线，不能从train loss判Randomized泛化。报告docs/SIDECAR_TRAINING_LOSS_ANALYSIS_20261019.md，图/CSV/原始统计同evidence目录；未改训练或进程。


2026-10-19T10:22:59.833359+00:00 Sidecar32k L20 pick_diverse_bottles/demo_clean：78/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/pick_diverse_bottles。独立运行，不与A100或20k样本混合。


2026-10-19T10:27:01.445370+00:00 Sidecar32k L20 lift_pot/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/lift_pot。独立运行，不与A100或20k样本混合。


2026-10-19T10:56:12.325386+00:00 Sidecar32k L20 blocks_ranking_rgb/demo_clean：95/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_clean/blocks_ranking_rgb。独立运行，不与A100或20k样本混合。


2026-10-19T11:20:22.102131+00:00 Sidecar32k L20 place_cans_plasticbox/demo_randomized：86/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/place_cans_plasticbox。独立运行，不与A100或20k样本混合。


2026-10-19T11:31:25.955300+00:00 Sidecar32k L20 dump_bin_bigbin/demo_clean：91/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/dump_bin_bigbin。独立运行，不与A100或20k样本混合。


2026-10-19T11:32:26.417972+00:00 Sidecar32k L20 place_bread_skillet/demo_clean：94/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/place_bread_skillet。独立运行，不与A100或20k样本混合。


2026-10-19T12:11:41.891215+00:00 Sidecar32k L20 pick_diverse_bottles/demo_randomized：61/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/pick_diverse_bottles。独立运行，不与A100或20k样本混合。


2026-10-19T12:50:57.313364+00:00 Sidecar32k L20 place_shoe/demo_randomized：66/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu5/queue/jobs/demo_randomized/place_shoe。独立运行，不与A100或20k样本混合。


### 2026-10-19T12:56:44.550636+00:00 原版 baseline 冗余队列收尾

用户指出预定原版异常任务复测已完成。确认 baseline_official_manifest_deadline_20261018/run.json 为 complete；另一条传统 native 串行复核队列仍在运行，属于调度收尾遗漏。本次停止该冗余控制器、当前 place_shoe/Randomized 客户端及其 ffmpeg、19400 原版服务及编译子进程，共 10 个进程；所有已有结果和日志保留，native run.json 明确标为 stopped_redundant，不将未完成结果视为完整评测。详细进程与显存证据：outputs/robotwin_eval/rebuild_official_20261018/official_diagnostic100/redundant_queue_stop_20261019.json。

停止前后 GPU2 用量 38144→13459MiB，释放 24685MiB（约24.1GiB）；GPU3 用量 41341→35567MiB，释放5774MiB（约5.6GiB）。核验32k的6个模型服务、18个评测worker均存活，未停止它们；GPU2仍有Sidecar仿真，不称整卡已空闲。后续仅推进32k既定队列及指定失败恢复，额外原版复核不再继续。


2026-10-19T13:16:07.473370+00:00 Sidecar32k L20 place_mouse_pad/demo_clean：83/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/place_mouse_pad。独立运行，不与A100或20k样本混合。


### 2026-10-19T13:22:01.297432+00:00 GPU2 第七份32k模型与仿真按容量扩容

用户授权利用GPU2空余显存增加相同32k模型，并调整/增加仿真。复用既有serve_checked_ffn.py及expand_gpu6.py中的原子保存、真实退出码和百条验收函数，新增独立输出目录控制器expand_gpu2.py：接管GPU7原队列20个条件的3个运行子进程（3849503/4021124/4145828），只暂停原调度器3490337，不暂停任何客户端；原3个子进程退出且验证成功后才终止该已暂停调度器。源快照保留，新权威队列expanded_queue27替代gpu7/queue；与gpu0/1/4及expanded_queue56合计恰好100个唯一task/mode，无重复派发。

新增模型启动PID170637（控制器170490），GPU2，端口21620–21622，独立gpu2/inductor缓存，完全复用固定32k checkpoint/deploy.yaml/官方环境/动作预算/RT；加载等待GPU2空余>=32000MiB。仍须本卡FFN+cache数值验收及端点token检查通过，才能启用新增3个worker。GPU2现有handover_mic/Clean完整100条结束后其后续任务才可迁至其他卡；press_stapler/Clean继续。新队列后续任务在GPU0/2/3/5/6/7中按空闲显存选择，GPU2验收前不分配新仿真；每次目标卡需>=12288MiB，并串行等待60秒让renderer分配后再选下一卡。GPU1/4当前余量不足，新增worker不选择它们；不操作未知进程。7模型/21仿真为目标上限，实际并发以running为准，不保证立即增加3路或线性加速。

更新本次输出内watch_results.py并保留变更前快照；监控PID170795，识别expanded_queue27并排除冻结源队列，验收前仍显示6模型18路、验收后显示7/21配置上限并附容量等待说明。click_bell指定恢复调度保持原协议和独占端点规则；其显存选择仍需>=12GiB，不能与新增仿真保证无竞态，已保留容量余量，后续须监视OOM/OIDN。当前仅启动/容量等待，尚未声称GPU2验收或新增闭环任务已开始。后续查看expansion_gpu2_state.json、gpu2/server.log、expanded_queue27/parallel.json。


2026-10-19T13:28:58.205362+00:00 Sidecar32k L20 open_laptop/demo_clean：92/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/open_laptop。独立运行，不与A100或20k样本混合。


2026-10-19T13:37:01.113361+00:00 Sidecar32k L20 handover_mic/demo_clean：92/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_clean/handover_mic。独立运行，不与A100或20k样本混合。


2026-10-19T14:09:12.434207+00:00 Sidecar32k L20 press_stapler/demo_clean：94/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/press_stapler。独立运行，不与A100或20k样本混合。


2026-10-19T14:35:21.806006+00:00 Sidecar32k L20 move_can_pot/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/move_can_pot。独立运行，不与A100或20k样本混合。


2026-10-19T14:41:24.073369+00:00 Sidecar32k L20 dump_bin_bigbin/demo_randomized：64/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/dump_bin_bigbin。独立运行，不与A100或20k样本混合。


2026-10-19T15:00:32.610222+00:00 Sidecar32k L20 shake_bottle/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/shake_bottle。独立运行，不与A100或20k样本混合。


2026-10-19T16:10:02.405350+00:00 Sidecar32k L20 lift_pot/demo_randomized：16/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/lift_pot。独立运行，不与A100或20k样本混合。


2026-10-19T17:26:37.203965+00:00 Sidecar32k L20 place_mouse_pad/demo_randomized：19/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/place_mouse_pad。独立运行，不与A100或20k样本混合。


2026-10-19T17:32:39.981363+00:00 Sidecar32k L20 move_can_pot/demo_randomized：38/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/move_can_pot。独立运行，不与A100或20k样本混合。


### 2026-10-19 18:10 UTC：32k与官方同任务阶段比较

完整百条36/100条件，有效4566/10000条；Clean23项94.09%对issue46相同23项94.39%，-0.30pp；Randomized13项51.15%对相同13项53.15%，-2.00pp。这些是按已完成覆盖配对的均值，不是全50任务均值；新增任务组成使均值变化，不能将相对上一时点的数值变化当作同一模型能力随时间提升。Randomized最高增益place_shoe66vs51、grab_roller49vs38、lift_pot16vs6、move_can_pot38vs29；主要缺口beat_block_hammer33vs55、adjust_bottle37vs51、click_alarmclock65vs77、place_cans_plasticbox86vs96。Clean总体接近，Randomized差异集中且有正负，不据单次100条宣称统计显著或结构因果。

当前19路running、3个failed。只读复核三个原始client.log末尾均为camera.take_picture RuntimeError: cannot create buffer：click_bell/Randomized6/8、shake_bottle/Randomized2/2、move_playingcard_away/Clean1/1；失败11条全部排除成绩。后两项为新增基础设施失败，目前未有本次已启动恢复证据，不将其计为策略失败，也不假称均已排队恢复。后续需恢复完整100条并保留原始日志，继续观察容量/OIDN与渲染错误；本轮报告未改调度/模型/参数。官方数据重新读取https://github.com/OpenWAM-Official/OpenWAM/issues/46；实时详情见docs/ROBOTWIN_SIDECAR32K_L20_LIVE_20261019.md。


2026-10-19T18:12:56.097387+00:00 Sidecar32k L20 stamp_seal/demo_clean：73/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_clean/stamp_seal。独立运行，不与A100或20k样本混合。


2026-10-19T18:33:03.721360+00:00 Sidecar32k L20 move_pillbottle_pad/demo_randomized：31/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/move_pillbottle_pad。独立运行，不与A100或20k样本混合。


2026-10-19T18:41:06.443479+00:00 Sidecar32k L20 place_a2b_right/demo_clean：97/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/place_a2b_right。独立运行，不与A100或20k样本混合。


2026-10-19T18:48:09.110780+00:00 Sidecar32k L20 blocks_ranking_size/demo_clean：62/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/blocks_ranking_size。独立运行，不与A100或20k样本混合。


2026-10-19T19:22:21.372206+00:00 Sidecar32k L20 open_laptop/demo_randomized：57/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/open_laptop。独立运行，不与A100或20k样本混合。


2026-10-19T20:25:44.214958+00:00 Sidecar32k L20 handover_mic/demo_randomized：15/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_randomized/handover_mic。独立运行，不与A100或20k样本混合。


2026-10-19T20:42:51.581375+00:00 Sidecar32k L20 place_dual_shoes/demo_randomized：10/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/place_dual_shoes。独立运行，不与A100或20k样本混合。


2026-10-19T20:49:53.629364+00:00 Sidecar32k L20 press_stapler/demo_randomized：46/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/press_stapler。独立运行，不与A100或20k样本混合。


2026-10-19T21:20:05.237363+00:00 Sidecar32k L20 place_empty_cup/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/place_empty_cup。独立运行，不与A100或20k样本混合。


2026-10-19T21:24:06.753364+00:00 Sidecar32k L20 place_bread_skillet/demo_randomized：41/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/place_bread_skillet。独立运行，不与A100或20k样本混合。


2026-10-19T21:38:11.002970+00:00 Sidecar32k L20 blocks_ranking_rgb/demo_randomized：46/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu7/queue/jobs/demo_randomized/blocks_ranking_rgb。独立运行，不与A100或20k样本混合。


2026-10-19T21:42:12.837267+00:00 Sidecar32k L20 place_bread_basket/demo_clean：90/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/place_bread_basket。独立运行，不与A100或20k样本混合。


2026-10-19T21:54:16.108917+00:00 Sidecar32k L20 stamp_seal/demo_randomized：28/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue56/jobs/demo_randomized/stamp_seal。独立运行，不与A100或20k样本混合。


2026-10-19T23:03:36.788381+00:00 Sidecar32k L20 place_object_stand/demo_clean：99/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/place_object_stand。独立运行，不与A100或20k样本混合。


2026-10-20T00:22:53.379899+00:00 Sidecar32k L20 click_bell/demo_randomized：71/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_click_bell_randomized_attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T00:25:53.742782+00:00 Sidecar32k L20 handover_block/demo_randomized：40/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/handover_block。独立运行，不与A100或20k样本混合。


2026-10-20T00:28:54.685376+00:00 Sidecar32k L20 place_a2b_right/demo_randomized：23/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/place_a2b_right。独立运行，不与A100或20k样本混合。


2026-10-20T01:25:06.561283+00:00 Sidecar32k L20 place_burger_fries/demo_clean：99/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue27/jobs/demo_clean/place_burger_fries。独立运行，不与A100或20k样本混合。


2026-10-20T01:59:15.550206+00:00 Sidecar32k L20 blocks_ranking_size/demo_randomized：15/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/blocks_ranking_size。独立运行，不与A100或20k样本混合。


### 2026-10-20 02:04 UTC：32k阶段评测效果

55个完整百条条件，6109条有效episode；Clean30项92.80%对官方相同30项92.97%（-0.17pp），Randomized25项43.52%对相同25项47.24%（-3.72pp）。55条件合计70.40%对72.18%（-1.78pp），覆盖不均衡，不能代替50任务双域全量均值。Clean总体接近但stamp_seal73vs89明显偏低；Randomized新增place_bread_skillet41vs61（-20pp）、handover_block40vs52（-12pp）。Randomized跨25任务仍有正负变化，整体暂低于官方，不能由训练loss收敛推出泛化提升。与上次13项51.15%的绝对均值变化来自新增任务覆盖，不代表同一固定集合性能随时间恶化。

click_bell/Randomized指定100条恢复已complete，71/100对官方75；原失败8条仍保留且不拼接。另shake_bottle/Randomized2条及move_playingcard_away/Clean1条失败部分共3条继续排除，不能按策略失败计入。当前监控14个running，部分0/0不代表实际已完成rollout；没有据配置21路宣称21路活跃。后续继续收集完整任务并解决剩余基础设施失败；本轮只读核查和结果记录，不修改运行代码/参数。源docs/ROBOTWIN_SIDECAR32K_L20_LIVE_20261019.md及相应run.json，官方issue46已存逐项快照。


2026-10-20T02:20:23.054211+00:00 Sidecar32k L20 place_object_stand/demo_randomized：63/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/place_object_stand。独立运行，不与A100或20k样本混合。


2026-10-20T02:27:25.656009+00:00 Sidecar32k L20 place_empty_cup/demo_randomized：77/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/place_empty_cup。独立运行，不与A100或20k样本混合。


2026-10-20T03:09:42.329350+00:00 Sidecar32k L20 open_microwave/demo_clean：61/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/open_microwave。独立运行，不与A100或20k样本混合。


2026-10-20T03:15:44.701344+00:00 Sidecar32k L20 rotate_qrcode/demo_clean：85/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/rotate_qrcode。独立运行，不与A100或20k样本混合。


2026-10-20T03:28:50.057448+00:00 Sidecar32k L20 place_bread_basket/demo_randomized：76/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/place_bread_basket。独立运行，不与A100或20k样本混合。


### 2026-10-20 04:06 UTC：评测数据采集进度与无有效产出进程

实时汇总60个完整条件（Clean32、Randomized28），6439/10000有效episode；相对02:04增加5个完整条件、330条有效episode。Clean同任务91.56vs92.53（-0.97pp），Randomized46.57vs49.54（-2.96pp）。原源队列59complete+click_bell指定恢复1complete=60，不得将源failed重复算作额外完整条件。有效完整双域任务28/50。

只读核查发现expanded_queue27三项被父调度器标running且PID存活，但无有效rollout，不应报告14路全部正常推进：move_playingcard_away/Randomized日志停在2026-10-19 14:12:45任务初始化；pick_dual_bottles/Clean日志停在14:16:25，含OIDN out of memory和vk::Queue::submit ErrorDeviceLost；pick_dual_bottles/Randomized截至04:06仍反复setup_demo异常Robot缺right_planner。存活不等于健康，三项0/0不能参与成功率，当前有效并发低于调度器running14。新的错误表明12GiB启动余量和60秒分配观察未避免所有运行期资源/初始化问题，不可宣称扩到7模型必然加速。后续需保存异常现场、定位卡住子进程与显存，按完整百条恢复并加强健康检查；不能靠改变RT/动作预算或拼接部分结果解决。本轮仅核查与记录，尚未停止/恢复三项，不声称已经修复。


2026-10-20T05:11:36.469368+00:00 Sidecar32k L20 place_burger_fries/demo_randomized：70/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue27/jobs/demo_randomized/place_burger_fries。独立运行，不与A100或20k样本混合。


2026-10-20T05:34:46.989222+00:00 Sidecar32k L20 move_stapler_pad/demo_clean：72/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/move_stapler_pad。独立运行，不与A100或20k样本混合。


2026-10-20T05:38:48.689370+00:00 Sidecar32k L20 hanging_mug/demo_clean：33/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/hanging_mug。独立运行，不与A100或20k样本混合。


2026-10-20T06:13:02.569369+00:00 Sidecar32k L20 place_fan/demo_clean：89/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/place_fan。独立运行，不与A100或20k样本混合。


2026-10-20T07:29:40.045361+00:00 Sidecar32k L20 rotate_qrcode/demo_randomized：12/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/rotate_qrcode。独立运行，不与A100或20k样本混合。


### 2026-10-20T07:40:44.969554+00:00 修复32k无进展任务与启动共享模型吞吐A/B

用户指出不能仅等待异常，明确授权恢复并在GPU2/7试验共享模型多仿真是否更快。进一步读取pick_dual_bottles/Randomized原日志首个异常：right CuroboPlanner warmup中torch.OutOfMemoryError，CUDA free仅28.56MiB，随后Robot.reset反复缺right_planner；不是新出现的模型结构错误。Clean原日志OIDN out of memory及ErrorDeviceLost；原始日志（Randomized约789MB）保留，不删除、不原地截断。

仅SIGSTOP旧expanded_queue27控制器170490，核对进程树并停止三路异常outer/native/ffmpeg与GPU2模型170637及编译子进程，共15个明确目标。两路正常place_object_basket/Clean PID1388716与Randomized PID1624568原PID继续仿真，采用真实退出码+完整100验收后才回收冻结控制器，不打断正常episode。GPU2移除模型后约44GiB空余，避免模型与多sim叠加原问题。详细现场及进程清单recovery_stalled_20261020/cleanup.json。

新增recover_stalled.py（PID1728264），复用既有真实退出码/百条验收，接管expanded_queue27全部20条件并加shake_bottle/Randomized，21个key覆盖原100集合子集；原运行快照保留。五项完整百条重跑优先于六项原queued任务，最多每项新增两次基础设施恢复，不拼接、不按SR择优。正常两路原PID继续；新增3worker复用已验收GPU5 ports21650/21651和GPU6 port21661。新sim启动free>=16000MiB、每卡本恢复队列至多2sim，派发串行观察CUDA占用>=4GiB或120秒；16GiB余量不是运行期资源安全保证，后续需看峰值和外部作业。每10秒检查致命CUDA/OIDN/renderer/planner错误，30分钟client日志无活动则停止该attempt、保留现场并完整重试，避免永远标running。共享默认runner/官方源码/模型/训练/预算/RT均未修改。

watch_results.py本次输出内已更新：以恢复队列按task/mode覆盖原源记录，强制100唯一key；click_bell指定恢复仍单独覆盖源失败；GPU2模型停止后显示6模型。原失败部分不纳入最终SR，历史日志及history保留；failed=0仅说明现在恢复状态，不表示旧失败不存在。新监控PID1728299。新两路move_playingcard_away/Clean与Randomized父进程已启动，07:40前后Clean开始官方仿真初始化；尚未据父PID宣称恢复完整百条。

此前没有严格相同工作集的单仿真vs多仿真端到端吞吐A/B。原cache约2.28倍来自engine.generate计时，不含仿真/通信，不能用于证明共享模型并发加速。用户要求后新增benchmark_sim_concurrency.py/PID1732239，独立throughput_ab_20261020，不纳入正式成绩：同一GPU6已验收32k模型，独占ports21660/21662，同adjust_bottle/Clean、两份每份2条工作，seed group0及原RT/预算；serial依次在simGPU2/7执行，再parallel2同时在相同GPU位置执行，总8条pilot。记录墙钟/启动与首步/有效episode/实际step行数/三GPU峰值/accepted seeds。原生模型CUDA RNG未额外固定、共享机器负载与I/O可能变化，小样本不能声称确定的普遍加速或严格动作配对。

为使GPU6模型测速期间没有正式推理请求插入，临时SIGSTOP本次恢复控制器1728264（尚未派发port21661），已启动的两个恢复客户端和两个正常客户端继续，不SIGSTOP它们。hold记录benchmark_hold.json；测速脚本finally无论成功失败均SIGCONT恢复调度，phase最多1小时。模型未新增，GPU2/7只是仿真；其他节点42960/ManiSkill不操作。后续须验收本次恢复真实rollout及A/B结果，不能以已启动当完成。


2026-10-20T07:50:44.163266+00:00 恢复与测速实况：move_playingcard_away/Clean恢复已6条、Randomized已2条，均进入真实policy动作且未再见原致命错误；其余三项仍在优先恢复队列，不称五项全已完成。测速serial job0已完成首条，仍在第2条，尚无速度比。守护PID1735504监测暂停派发期间恢复客户端的致命错误及一小时整体限时，必要时SIGINT测速以执行finally释放；结果报告PID1740887持续写docs/ROBOTWIN_SIM_CONCURRENCY_BENCHMARK_20261020.md，结束自动入实验总记。后台共享机器负载/首次启动缓存及实际动作步数差异须保留，不能把小样本倍数当全量保证。


# 单模型单仿真与双仿真吞吐实测

状态：failed

32k固定权重、同一GPU6模型，独占两个策略端口；两份adjust_bottle/Clean任务，各2条native评测，仿真参数为GPU2/3（GPU7余量不足，在其子任务启动前改为GPU3，两个阶段一致）。先serial依次执行，再parallel2同时执行。与正式10000条成绩分开。

| phase | status | wall seconds | episodes/hour (pilot) | printed steps | rollout window seconds |
|---|---|---:|---:|---:|---:|
| serial | complete | 1296.3351739123464 | 11.108238278022437 | 489 | 490.58412903919816 |
| parallel2 | running | pending | pending | 0 | pending |

边界：每组仅4条episode；顺序serial→parallel2可能有共享盘/库/资产缓存预热偏差；其他卡后台负载变化；GPU参数控制CUDA选择，未据此声称已经逐进程审计所有Vulkan/OIDN实际物理设备。native模型CUDA RNG未额外固定，不能称动作逐位配对。比较同seed仍须核对实际step差异。墙钟含启动、权重校验、仿真初始化与收尾；rollout window从首次观察step起估计，不是细粒度模型耗时。共享模型predict锁串行，若有加速来自流水交叠，不是模型并行计算。

证据：outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/throughput_ab_20261020/state.json；不将失败/部分pilot纳入正式SR。


### 2026-10-20T08:14:28.669509+00:00 32k恢复调度正式接续、测速资源不足终止

共享模型推理锁串行，之前没有端到端并发加速对照。此次实际完成serial两子任务各2条adjust_bottle/Clean（总4次rollout，seed group0相同两条各重复一次）：job0 wall630.94s、job1 wall665.40s，合计1296.34s（21.61min，排除GPU7无client运行的纯容量等待）；打印policy step共489行，从首次step到各自结束合计490.58s。GPU7 free由约20GiB降至3.7GiB，未启动的第二slot曾改至GPU3并完成匹配serial子任务；之后GPU3 free亦降至约4.9GiB，parallel第二路未能按14GB余量启动。中断本次未完整parallel组、完整保留serial及partial，未获得speedup，不能说双仿真更快或更慢。原KeyboardInterrupt错误字符串为空，已将state状态明确标interrupted_insufficient_capacity及说明。未发现已结束serial运行的私有runtime残留子进程；新增大显存占用归属未确认，不操作未知进程。

不继续以测速占住正式恢复调度。暂停期间四个正常客户端始终继续，move_playingcard_away双域已实际产出；原source两客户端也仍在执行。恢复控制器先升级为四活跃job真实adoption与GPU2最多三sim/free20GiB门槛，发现当前两sim以外无安全16GB余量，仍会等待。进一步确认GPU6模型3549591已无任何standard_eval客户端引用（指定click_bell恢复早已完整结束，expanded_queue56源已无running），只停止该空闲模型及其编译子进程，释放约24GiB；不停止GPU6原有其他仿真。记录idle_gpu6_model_stop.json。GPU2与GPU6累计移除两份冗余/无可用仿真容量的模型，而非一味增加模型。

最新权威recover_stalled_capacity.py/PID1762422，复用同一21项state，保存resume_capacity_snapshot.json，正常四个outer PID全部保留；其native父调度器170490与1728264继续仅暂停以保留真实僵尸退出码，只有各自所有adopted子任务验收结束才kill父调度器。中间无子进程的等待控制器1759421已停止，不重复派发。7worker固定模型端口：(7,21670)/(7,21671)接原basket双域，(5,21650)/(5,21651)接已恢复card双域，新增(7,21672)/(5,21652)/(1,21610)服务dual_bottles双域和shake/Randomized；源GPU1队列21610对应worker已无queued/running，确认空闲后复用。GPU6专做仿真，新增任务free>=16000MiB且本恢复队列最多3sim；GPU2 free20GiB/max3，其他卡free16000MiB/max2；保留分配观察/致命错误与30分钟无日志活动检测/最多两次完整恢复。瞬时容量仍不保证未知作业不增长，异常需排除并保留。

监控PID1763251读取恢复覆盖与100唯一key；实际模型5份，队列最大15路，不能把上限当真实活跃。08:13 dual_bottles/Clean已启动于simGPU6，另两新worker逐次等待admission锁，不称已完成恢复验收。测速4条独立，不混正式SR；AB、原始所有失败日志与权重均保留。后续验收三项真正step/episode及无fatal，按实际完整任务推进；没有因资源问题降低RT、动作预算、缓存参数或改变权重。


2026-10-20T08:18:14.169764+00:00 现场验收：五项异常条件均已重新启动，原Card双域有实际step/episode（Clean26条、Randomized7条）；dual双域及shake/Randomized已启动于simGPU6，仍处初始化，未宣称真实百条验收。中央process.json现指向1762422并明确两暂停父调度器禁止SIGCONT；100唯一key覆盖检查通过。新控制器errors为空，旧正常四个outer PID继续。


2026-10-20T08:21:53.832643+00:00 Sidecar32k L20 place_a2b_left/demo_clean：94/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/place_a2b_left。独立运行，不与A100或20k样本混合。


### 2026-10-20 08:23 UTC：纠正并发测速分母与吞吐外推口径

8.18分钟（490.584s）为两个各2条子任务从首次观察step至进程退出的窗口累计，共4条，不是一条rollout的完整端到端耗时；遗漏各子任务首条之前的启动/专家筛选等，又包含两条之间重置及退出收尾。粗摊122.646秒/条、理想8路约234.82条/小时，仅adjust_bottle/Clean微样本外推。含每2条重新启动/验权/初始化的总1296.335s外推8路88.87条/小时，但正式100条启动成本会被摊薄，这也不是长期单路吞吐。不能据8.18分钟/条推8路64条/小时。

当前08:22:54有效7146条；自07:30:40的6978条增加168条/0.8704h，即193.01条/h，含恢复/调度变化，非稳定并发A/B；自06:50为176.31条/h、自02:04为164.33条/h。任务与域覆盖不同（单路测速仅瓶子Clean、当前混合长Randomized），不能拿235理论对193混合实际判胜负。结论仍是没有有效同条件端到端并发加速比，不能声称8组单模型单仿真明显更慢。


### 2026-10-20 08:54 UTC：当前模型/仿真并发与吞吐解释

只读按/proc实际非僵尸入口核验：常驻32k模型5份，GPU0/1/4/5/7，每份3个standard_eval客户端，共15路。GPU6仿真参数分配5路，GPU3分配4路，GPU2/0/4各2路；快照GPU3/6利用率100%/99%，GPU6余1453MiB，GPU1瞬时0%。单点整卡利用率同时受仿真、模型及未知作业影响，不能直接当模型推理利用率，也不能据此量化哪一环耗时占比。GPU6容量偏紧与仿真分配集中是明确现场事实，需要持续错误监视，不能把15进程等同15路独立GPU算力。

serve_parallel.py对完整predict持同一模型锁，每模型请求串行；各端口独立动作状态。复用常驻模型不等于重新加载模型，任务runner启动的权重校验/环境检查与仿真初始化应和推理区分。并行可交叠不同仿真的物理/渲染/规划与推理，从而填补模型等待间隙；若推理已饱和则新增请求排队，若仿真GPU已满则增加仿真争用，不能保证加进程提速。没有证据表明复用次数本身造成模型越用越慢；尚未建立preprocess/queue/generate/RT阶段计时，不能将现象归因到未验证的重编译或cache增长。

应区分相同5模型下5sim对15sim，和8模型8sim对5模型15sim两种比较：后者少了3份可独立推理引擎、多了7sim，资源分配不同，并不必然较快。当前小样本serial4条与混合任务整体吞吐不可作此因果对照。此轮仅记录部署实况与代码所确定的机制，不声称获得并发加速实测。


2026-10-20T09:02:11.659470+00:00 Sidecar32k L20 place_fan/demo_randomized：42/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/place_fan。独立运行，不与A100或20k样本混合。


2026-10-20T09:11:15.297001+00:00 Sidecar32k L20 place_phone_stand/demo_clean：83/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/place_phone_stand。独立运行，不与A100或20k样本混合。


2026-10-20T09:30:24.211641+00:00 Sidecar32k L20 place_object_basket/demo_clean：88/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue27/jobs/demo_clean/place_object_basket。独立运行，不与A100或20k样本混合。


2026-10-20T10:00:37.222719+00:00 Sidecar32k L20 move_playingcard_away/demo_clean：99/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_clean/move_playingcard_away/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T11:12:08.454560+00:00 Sidecar32k L20 shake_bottle_horizontally/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_clean/shake_bottle_horizontally。独立运行，不与A100或20k样本混合。


2026-10-20T12:21:39.455907+00:00 Sidecar32k L20 move_stapler_pad/demo_randomized：16/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/move_stapler_pad。独立运行，不与A100或20k样本混合。


### 2026-10-20 12:45 UTC：32k阶段进度与恢复验收

有效7973/10000条，72个完整百条条件（Clean40、Randomized32），32个任务双域均完整。相同完整任务Clean89.70vs官方91.08（-1.38pp），Randomized45.12vs47.81（-2.69pp），不是全50最终均值。五项恢复：card/Clean已99/100完整；card/Randomized46/84、dual_bottles/Clean83/91、dual_bottles/Randomized14/23（第2次恢复）、shake/Randomized70/76仍为部分观察，不计完整SR。当前15项running。

pick_dual_bottles/Randomized首次新恢复在2026-10-20T10:28:16.905799+00:00被watchdog检测OIDN Error: out of memory，完整保留attempt1并停止其进程树；按既定有界恢复策略从头开始attempt2，目前23条。不得将前一次部分与当前拼接，也不能把本次低分当策略失败。该事件表明移除空闲模型、16GB余量与分阶段admission仍未完全消除运行期渲染显存风险；后续更改须继续考虑场景峰值、共卡多sim及未归属作业增长，不能声称基础设施问题已彻底解决。最新状态controller errors为空仅表示没有未处理线程错误，不代表历史无错误。本轮只读核查和记录，未变更任务、模型或协议。


2026-10-20T13:03:55.333366+00:00 Sidecar32k L20 pick_dual_bottles/demo_clean：92/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_clean/pick_dual_bottles/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T13:42:10.461374+00:00 Sidecar32k L20 move_playingcard_away/demo_randomized：53/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_randomized/move_playingcard_away/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T13:56:16.217370+00:00 Sidecar32k L20 shake_bottle/demo_randomized：91/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_randomized/shake_bottle/attempt1。独立运行，不与A100或20k样本混合。


### 2026-10-20 UTC：Sidecar 训练/评估 EEF 的目标与实际位姿语义核查

用户要求核对 IK/控制目标 EEF 与执行后实际 EEF 是否混用。已沿实际训练 manifest、reader、原采集 getter、当前官方 sim getter 和 EE action 执行链只读核查：训练 proprio(t) 与评估 proprio(t) 均来自实际 link global_pose 转换的 endpose；训练 action 标签为同一实际 endpose 序列 t+1…t+32，不是专家规划目标。当前 client 解码预测后将其作为绝对 EE 控制目标，重新规划并执行。因此未发现状态侧目标/实际语义混用，但专家 achieved-pose 标签被再次作为 command 执行的跟踪误差尚未测量，不能保证可忽略、不能归因为当前 SR 下降的原因。

特别区分 joint_action/get_arm_jointState 的 drive_target 来源与本次 endpose reader；不能因名称包含 State 就认定 qpos 是实测，也不能把旧 FK 分支当本次训练输入。训练和当前 Sidecar client 的 wxyz/column-Rot6D、左右臂20D→80D、自有stats与官方 endpose/TCP 12cm 区别均已核对代码。数值往返检查不替代物理回放。下一步应做独立专家 EEF 标签经原 take_action('ee') 的闭环回放，记录目标 vs 执行后实际 mm/degree、规划失败和接触阶段误差，并核对采样节奏；任何改标签或控制协议须另行确认。详见 docs/ROBOTWIN_EEF_TRAIN_EVAL_ALIGNMENT_20261020.md。本轮未修改训练/数据/模型/正式评估，未运行新的 GPU 物理实验。


### 2026-10-20T14:13:05.983665+00:00：32k剩余任务全局均衡接管已验收

用户明确授权将未启动任务均匀分配。原独立队列gpu0剩7项、gpu4剩2项、恢复队列剩1项，其他队列完成后不能跨队列领取，导致尾部等待。已新增输出内独立global coordinator，接管原100唯一条件：75complete、15running、10queued；15个原outer PID保留、端口唯一、16线程、errors空。新控制器2037013，监控2037485；实时汇总改以global_remaining_20261020/parallel.json覆盖旧源。15端口全忙，首个结束者即领取全局待跑条件，不等其原分区；不宣称新增派发已发生。

源3490333/3490334/3490335/1762422仅暂停派发，仿真继续。不得SIGCONT源调度器；新控制器收齐每个实际父PID所有adopted子任务真实退出码/百条验收后才kill父，保留此前170490等的退出码生命周期。源快照保留，禁止用旧冻结状态重复计分。容量admission现统计全100条件的sim占用，沿用内存门槛/串行分配观察/有界异常恢复，不提高并发、不改模型/训练/RT/预算/seed。

日志步数证据：hanging_mug/Randomized成功4条均323步，失败56条全900步；open_microwave/Randomized成功3条均460.7步，失败89条全1500步；adjust_bottle/Clean成功97条均119.8步。后期长失败轨迹确实增加工作量，但不是已测得模型每次推理变慢或wall-time倍数。均衡后ETA需看实际吞吐，不能保证此前10–15h估计；场景显存峰值/外部占用/原历史异常重试影响仍在。详见ROBOTWIN_SIDECAR32K_GLOBAL_REBALANCE_20261020.md及global目录handoff_acceptance/slow_episode_step_analysis。


### 2026-10-20T14:23:10.730567+00:00：32k与官方baseline正常复测5任务双域成功步数对照

用户要求比较之前旧环境异常任务在新官方环境正常复测的baseline与当前32k。共同5任务10条件均完成100条，两模型各1000条；baseline沿用9项官方manifest分片+dual_shoes/Clean传统native92的固定规则，不择优换protocol。全部90分片逐episode seed/success核对通过；Sidecar各100条成功数/accepted seed顺序及完整终态核对通过。

SR baseline70.7%→32k69.9%（-0.8pp）；Clean92.6→92.0（-0.6pp），Randomized48.8→47.8（-1.0pp）。各条件成功均步再等权183.95→185.88（+1.94步/+1.05%），7/10项差约±2.4%内。click_bell/Randomized89.75→110.28（+20.53步/+22.87%，SR77→71）；place_dual_shoes/Randomized228.69→240.80（+12.11步/+5.30%，SR16→10）；place_shoe/Randomized SR49→66，成功均步191.33→191.05。这个子集不支持成功动作步数普遍数倍增加；不外推全部50任务。

步骤为原生take_action_cnt而非去噪步/推理请求/scene.step或秒数。4个视频独立核查frames=动作步+1，额外1帧为官方成功终态写入，不把它计动作。成功样本集合不相同，9项baseline manifest vs Sidecar native、accepted seed交集79–100，不能当严格同场景/指令/RNG配对或纯结构效率因果。证据和同seed双方成功子集见ROBOTWIN_BASELINE32K_SUCCESS_STEPS_20261020.md及docs/evidence/robotwin_baseline32k_success_steps_20261020。未改模型/训练/协议/当前进程；后续完成其余条件并按共同集合更新，如做因果对照需固定相同manifest。


### 2026-10-20T14:39:47.405043+00:00：复现baseline10740十任务接续评测已后台排队

用户明确授权：当前32k优先收尾，全部完成且有显存后测outputs/1020-baseline-reproduced/checkpoint_step_10740.safetensors，优先Sidecar比官方低≥10pp的约10任务。当前全局15worker继续共享剩余队列；新增独立one-shot supervisor PID2060359/PPID1，status=waiting_for_sidecar32k_completion，每30秒心跳，未启动baseline GPU。只有100唯一条件全百条/无errors/run.json真实退出码验收后触发，检查本机host+boot。

权重只读hardlink固定在outputs/robotwin_eval/baseline10740_after_sidecar32k_20261020/checkpoint_step_10740，24813767464 bytes，SHAbd1ab96a0ae5697dff3b8f2cedf5519e6be66d6e8141fd2cd245a20238ea2187；config/stats/tokenizer独立复制。结构2089 BF16 tensors无Sidecar；自有20D EEF/旋转identity/夹爪stats通过，不套用Sidecar stats。最终按完整32k每task最差官方差距选10个不同任务并固定selection，优先≤−10pp，不足则明示补位；两域各100共2000，先测入选负差条件，再另一域对照，不按baseline结果换任务。

前序完成后仅释放已固定PID/start_ticks且无活跃客户端引用的本次5个32k模型；实时容量最多3模型9sim，全局队列、模型free33GB/sim16GB且每GPU最多2sim/逐次admission，不抢未知进程。两个真实fixture匹配cache进行baseline compile数值门槛，未过则同cache eager；新权重GPU验收和闭环尚未发生，不能声称已通过。官方RT/seed筛选/预算/成功判据/视频保留，异常最多两次完整恢复、不拼结果。

重要未解决因果约束：baseline配置5epochs/bs64acc1，Sidecar计划10epochs/bs32acc2且测中途32k；自有stats不同、baseline完整日志/实际manifest未提供。对照不能单独隔离模块收益，也不能认定官方数字过高；选取负差任务也不代表无偏全50平均。CPU门槛/排序/语法及实际waiting状态已验收。详细候选、设置和风险见ROBOTWIN_REPRODUCED_BASELINE10740_HANDOVER_20261020.md，后续结果自动comparison.json/md。


2026-10-20T14:40:21.509378+00:00 Sidecar32k L20 shake_bottle_horizontally/demo_randomized：90/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/shake_bottle_horizontally。独立运行，不与A100或20k样本混合。


2026-10-20T14:51:26.669367+00:00 Sidecar32k L20 place_a2b_left/demo_randomized：21/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/place_a2b_left。独立运行，不与A100或20k样本混合。


2026-10-20T15:25:41.549365+00:00 Sidecar32k L20 place_phone_stand/demo_randomized：14/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/place_phone_stand。独立运行，不与A100或20k样本混合。


2026-10-20T16:38:12.330510+00:00 Sidecar32k L20 open_microwave/demo_randomized：3/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu4/queue/jobs/demo_randomized/open_microwave。独立运行，不与A100或20k样本混合。


2026-10-20T16:44:14.677361+00:00 Sidecar32k L20 pick_dual_bottles/demo_randomized：72/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_randomized/pick_dual_bottles/attempt2。独立运行，不与A100或20k样本混合。


2026-10-20T17:06:23.827941+00:00 Sidecar32k L20 stack_bowls_three/demo_clean：76/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_clean/stack_bowls_three。独立运行，不与A100或20k样本混合。


2026-10-20T17:56:45.657364+00:00 Sidecar32k L20 place_object_scale/demo_clean：94/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_clean/place_object_scale/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T18:16:54.413371+00:00 Sidecar32k L20 stack_bowls_three/demo_randomized：73/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu1/queue/jobs/demo_randomized/stack_bowls_three。独立运行，不与A100或20k样本混合。


2026-10-20T18:59:14.926644+00:00 Sidecar32k L20 place_can_basket/demo_clean：75/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_clean/place_can_basket。独立运行，不与A100或20k样本混合。


2026-10-20T19:00:15.447286+00:00 Sidecar32k L20 turn_switch/demo_clean：47/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_clean/turn_switch/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T19:14:21.489375+00:00 Sidecar32k L20 stack_blocks_three/demo_clean：93/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_clean/stack_blocks_three/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T19:58:42.145375+00:00 Sidecar32k L20 place_object_basket/demo_randomized：30/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/expanded_queue27/jobs/demo_randomized/place_object_basket。独立运行，不与A100或20k样本混合。


2026-10-20T20:25:54.185380+00:00 Sidecar32k L20 place_object_scale/demo_randomized：37/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/place_object_scale/attempt1。独立运行，不与A100或20k样本混合。


2026-10-20T20:26:54.661374+00:00 Sidecar32k L20 hanging_mug/demo_randomized：8/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/gpu0/queue/jobs/demo_randomized/hanging_mug。独立运行，不与A100或20k样本混合。


2026-10-20T23:35:07.717369+00:00 Sidecar32k L20 stack_blocks_two/demo_clean：100/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_clean/stack_blocks_two/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T00:07:20.029375+00:00 Sidecar32k L20 turn_switch/demo_randomized：34/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/turn_switch/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T00:45:33.649358+00:00 Sidecar32k L20 stack_blocks_two/demo_randomized：82/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/stack_blocks_two/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T02:24:11.041357+00:00 Sidecar32k L20 stack_bowls_two/demo_clean：93/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_clean/stack_bowls_two/attempt1。独立运行，不与A100或20k样本混合。


### 2026-10-21T03:15:36.919292+00:00：baseline10740改为提前共存启动，保留32k收尾

用户明确授权有空闲资源即提前baseline，不等待全32k。停止仅等待的2060359，保留原script/spec历史；新控制器2448303，旧GPU1模型3486828经全3worker finished、无running端口、无活跃引用及PID/start_ticks验证后单独回收，释放后约39037MiB空闲。模型0 PID2448335在GPU1加载，计划3端口/3sim；此时尚未通过GPU数值门槛/闭环，禁止称已完成rollout。其余7个32k外层PID保留，93条件完整约9827条，当前global调度2037013不变。

共存阶段baseline sim限GPU3/4/7、每GPU最多1sim/free16GB，并合并Sidecar活动占用；GPU3有未知计算负载，不称空卡、不动未知进程。后台scaler只释放全部worker finished且无活跃引用的固定32k模型，free33GB后最多增至3baseline模型9worker；ready后加入相同全局队列。先测当前完整双域任务中差距≤−10pp的10任务最差域，再另一域，共2000；selection在baseline成绩前固定，替代原全32k结束后排名规则。

两个真实fixture匹配cache的compile门槛及fallback原样保留，权重、统计、官方RT/预算/判据/视频不变。当前仅CPU入口/选取检查通过；后续关注加载/实际数值/首个原生动作及场景峰值/未知显存增长，不能把已启动当验收通过。Sidecar监控2448546采用存活模型数，避免GPU1回收后仍硬写5。详见ROBOTWIN_BASELINE10740_EARLY_COEXISTENCE_20261021.md；原先5epochs/不同stats的因果限制仍有效。


### 2026-10-21T03:37:20.290378+00:00：原版compile差异与Sidecar缓存影响核查、baseline正式协议纠正

baseline可运行原版完整compile（693kernels，cached warm约.26–.27s vs eager .37–.38s）；先前fallback由本地额外atol=.005/rtol=.01门槛触发，非官方要求/非编译失败。两fixture各3/640标量越界，均近零Rot6D；转物理目标最大3.699/3.404mm、旋转.417/.530deg。PyTorch2.7.1源码说明BF16融合省略中间downcast/upcast可改变舍入，机制符合，但未逐层唯一定位；不可说compile改变动作就等于实现错误或量级无害。

32k已保存动作重算：FFN+cache vs同cache eager在五副本同两个fixture均误差0；cache on/off则最大位置2.980/2.707mm、旋转.450/.401deg。cache均跳过6/10完整forward，仍复用含Sidecar作用的速度但未重算这些步的关系读写。官方cache代码同时核对video/action余弦且逐字相同；不能由FFN匹配证明cache质量无损，尚无同manifest闭环cache A/B，SR影响未解决。

源码校对：原版joint_self_attn、compile_options、dit_cache、model_loader、默认deploy逐字一致；Base.generate/normalize_deploy_proprio/inactive-map AST一致。engine/policy只增加相关EA守卫/字段。当前wxyz适配须跟训练合同，不可盲改默认xyzw。并行、accepted seed/指令、训练5epochs/自有stats等仍是限制，不能纯归因模块。

按用户要求原版加速，旧baseline eager pilot仅停止本身3sim与模型/控制器，32k不动；原文件全保留，hammer有1成功episode，其余无终态，无完整百条，不混新成绩。正式新根baseline10740_officialcompile_early_20261021，控制器2457886，十任务名单/权重不变、原完整compile+cache，不再因额外eager阈值静默关闭compile；真实推理异常/非有限值仍拦截。新模型重新加载，启动四组eager/compiled×cache on/off输入诊断。详见ROBOTWIN_INFERENCE_PROTOCOL_AUDIT_20261021.md；未开启新增闭环cache消融，后续需固定manifest验证，现有32k保持原协议收尾。


2026-10-21T04:07:19.070060+00:00 Sidecar32k L20 put_object_cabinet/demo_clean：45/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_clean/put_object_cabinet/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T04:17:23.821381+00:00 Sidecar32k L20 put_bottles_dustbin/demo_clean：80/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_clean/put_bottles_dustbin/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T05:28:49.846453+00:00 Sidecar32k L20 put_bottles_dustbin/demo_randomized：37/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_randomized/put_bottles_dustbin/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T05:53:58.997370+00:00 Sidecar32k L20 place_can_basket/demo_randomized：38/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/place_can_basket/attempt1。独立运行，不与A100或20k样本混合。


2026-10-21T06:14:07.033377+00:00 Sidecar32k L20 stack_bowls_two/demo_randomized：76/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/stack_bowls_two/attempt1。独立运行，不与A100或20k样本混合。


## 2026-10-21 基于实际空余容量扩展 baseline 仿真

用户明确要求利用空闲GPU尽快产出分析结果。现场可用显存（MiB）GPU0/1/2/3/4/5/6/7约20772/14501/37656/39029/14891/20815/31254/15817；已部署3个baseline，但仅3个sim运行，根因旧共存规则只放行GPU3/4/7且每卡1sim。不是已有吞吐A/B证明一对一更优。

复用已验收的rebalance_remaining.py进程接管实现，新增输出内expand_capacity.py；冻结旧父2457886，仅暂停派发，2461744/2461942/2462124原sim与全部3个模型保持存活。新控制器2550008沿用canonical parallel.json，3模型×3独立端口、共9worker、全部GPU按剩余显存>=16000MiB且与Sidecar合计每卡最多2sim入场，串行观察分配，100条完整验收与至多两次基础设施重试不变。必须保存所有adopted子进程真实exitcode后才结束冻结旧父，禁止SIGCONT旧父造成重复派发。固定20条件、compile/cache/权重/stats/官方RT/预算/筛seed/成功判据/视频不变；原结果与原代码保留。baseline10740_current.json已指向新控制器。

此前测速只有serial阶段4条/1296.34s=11.11条/小时，parallel2在第二仿真启动前因容量变化中断，不能报告加速倍数。新增单独测速监督2551130，复用闲置Sidecar32k GPU0服务3486827的独立端口21600/21602；等待正式baseline9sim入场后，选择两张free>=16000MiB的固定sim卡，两组adjust_bottle/Clean×2条，serial再parallel2，两阶段同卡/同服务/同协议。记录启动/首动作/首episode/完整wall/步数/accepted seeds/显存峰值/聚合条数每小时，所有测速结果从正式SR排除。小样本、背景负载/随机指令及CUDA RNG交织仍是限制；该测速对象是Sidecar而非vanilla compile baseline，不以其倍数直接外推baseline。正式队列优先，测速若容量不足/异常明确报告而不抢占已有作业。

阶段启动与输出目录见capacity_expansion_20261021/{source_snapshot.json,controller.log,process.json}及Sidecar根throughput_ab_20261021/state.json。下一步确认9路真实动作与完成条数增长，待完整条件报告官方差距；待测速两阶段均完成才得出一对多的吞吐结论。


2026-10-21 07:22 UTC 容量细化：首轮扩至7路后，GPU2/6虽仍有大量显存，但通用每卡2sim上限再次限制入场。因此恢复已有Sidecar全局调度已使用的GPU2/6最多3sim规则（GPU2 free>=20480MiB、GPU6>=16000MiB，其余卡最多2sim），合并统计两批活动sim。新增expand_capacity_balanced.py，控制器2553273，canonical状态与指针已切换；冻结2550008，保留其4路及2457886的3路，按每个实际父进程的adopted子任务分别收齐真实退出码后再结束父进程，禁止恢复旧调度器。07:21已8路，hanging_mug/stamp_seal已出现真实动作；第9路仍按串行容量观察入场。原3模型无重新加载，所有原仿真PID保持。该调整不构成单/多仿真吞吐提升证据，仍等待独立测速。


2026-10-21T07:23:32.541384+00:00 Sidecar32k L20 stack_blocks_three/demo_randomized：49/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/recovery_stalled_20261020/jobs/demo_randomized/stack_blocks_three/attempt1。独立运行，不与A100或20k样本混合。

2026-10-21 07:23 UTC：baseline正式9路全部已派发（3模型各3端口），6路已有真实动作，其余初始化；errors为空，原3路PID保持。独立测速state=running/serial，首个adjust_bottle/Clean两条job PID2554666、sim GPU2，随后同两张固定sim卡测parallel2；尚无加速倍数。证据capacity_balanced_20261021/admission_acceptance.json。


## 2026-10-21T07:35:39.325448+00:00：baseline后续任务关闭视频保存

用户明确要求设置不保存视频以尝试加速。当前无完整100条条件；日志最接近hammer Randomized43/83、skillet Randomized33/73、microwave Clean31/42。仅在本次baseline10740根policy_config.yml显式添加eval_video_log:false，原配置备份保留。wrapper增加可选布尔配置：只在新任务私有runtime内复制两域task config并改该视频标志，其余配置仍链接官方原件；源RoboTwin/DiT4DiT/其他未设标志实验不变。保存源/私有config hashes到runtime/video_logging_override.json，run.json原有policy snapshot及wrapper hash继续记录。

验证：两域解析结果均只差eval_video_log、源文件字节不变、默认无flag仍保留原task_config链接，临时runtime检查通过。当前9路已加载配置，继续保存视频至各自结束，不重启、不删除已生成视频；随后新条件及异常完整重试使用关闭视频配置。视频标志移除逐帧raw RGB pipe/FFmpeg编码/文件I/O，但模型观测的相机渲染及物理步进仍须保留；未实测墙钟加速比例，不能承诺显著提速或直接据不同任务用时作因果比较。现有单/双sim测速仍按原有保存视频协议，两阶段不混改。下一步检查第一项新启动日志private eval_video_log=False及私有JSON、无ffmpeg进程/新mp4；如需量化收益应同任务同manifest单独video on/off对照。

证据：本次根video_logging_change.json、policy_config_before_no_video.yml、eval_policy_wrapper_before_no_video.py。


## 2026-10-21T07:53:53.380899+00:00：Sidecar32k接近完整结果，仍余cabinet Randomized

99/100条件完整且各100条验收，0失败/errors；put_object_cabinet/demo_randomized当前11/78，尚余22条。Clean50条件全部完成，4383/5000=87.66%，官方相同50条件89.36%，差-1.70pp。已完成49个Randomized为2252/4900=45.96%，官方相同49条件49.37%，差-3.41pp；不是最终Randomized全50平均。99完整条件等权67.02%，不能直接对比官方全100的69.04%。

按尚余22条全失败/全成功计算，若本次native继续完成而不重启此前样本，最终100条件整体范围66.46%–66.68%，对官方69.04%低2.36–2.58pp；这是条件边界，不是已完成最终成绩。最后一项官方17%，当前阶段11/78=14.10%。继续保留当前32k进程与原视频/协议，不因低成绩更换样本。后续待最后100条真实退出码/完整验收再生成正式全50双域报告。证据outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/near_final_summary_20261021.json。


## 2026-10-21T09:10:44.626574+00:00：32k尾项、baseline首两项完成及单/双仿真测速

32k仍为99/100完整、9983/10000 episodes；put_object_cabinet/Randomized12/83，当前577/700步，日志即时更新、errors空，非卡死。Clean全50为87.66% vs官方89.36%。

baseline10740已有2/20条件完整、458/2000条、9路运行/9条件排队、errors空。hammer Randomized51/100（官方55，32k33，baseline比32k+18pp）；skillet Randomized48/100（官方61，32k41，比32k+7pp）。其余阶段microwave Clean45/61，hanging_mug Clean8/14，stamp_seal Clean38/43，adjust_bottle Randomized2/17，click_alarmclock Randomized43/58，handover_block Randomized5/11，burger_fries Randomized36/38；后续cans Randomized6/6、hammer Clean10/10。不同训练预算/自有stats、非逐指令/RNG配对，不能纯归因模块。

独立Sidecar32k单/双仿真pilot已完整结束，所有8次episode成功、两阶段相同accepted seeds[100001,100002]、固定simGPU2/3及GPU0服务。serial两组各2条总wall1076.919s、13.371条/小时；parallel2同4条wall419.849s、34.298条/小时，观测总吞吐2.565倍。包含启动、环境初始化、expert筛seed、退出，且后跑parallel有热文件缓存/背景负载差异，不能当稳定长跑加速倍数或纯因果结论。动作步总数serial461、parallel479不同，非逐动作/指令CUDA随机严格配对。首动作到单job退出约serial266.6/262.3s、parallel174.9/186.3s，包含episode reset/退出，不等于逐条纯rollout秒数。只能支持本次pilot一服务带两仿真比串行获得更高观测吞吐，不能直接外推baseline三路或全任务。测速不混入正式SR。证据Sidecar根throughput_ab_20261021/state.json。

后续baseline两个新条件已验证private video_logging_override.json=false且无新mp4；原正在运行条件继续保存。证据：[{"path": "outputs/robotwin_eval/baseline10740_officialcompile_early_20261021/capacity_balanced_20261021/jobs/demo_randomized/place_cans_plasticbox/attempt1/demo_randomized/place_cans_plasticbox/runtime/video_logging_override.json", "enabled": false, "mp4_files": 0}, {"path": "outputs/robotwin_eval/baseline10740_officialcompile_early_20261021/capacity_balanced_20261021/jobs/demo_clean/beat_block_hammer/attempt1/demo_clean/beat_block_hammer/runtime/video_logging_override.json", "enabled": false, "mp4_files": 0}]。下一步待32k真实百条终态及baseline更多完整条件，保持既定协议与队列。


## 2026-10-21T09:39:21.837964+00:00：用户要求继续利用空闲GPU扩容、不保存视频

现场GPU0有约24GiB闲置Sidecar32k服务3486827，独立单/双sim测速已complete且无活动引用。调用既有release_previous_models，经PID/start_ticks、三个对应worker finished、无running端口与/proc客户端引用门槛后仅释放该闲置服务；活跃的最后Sidecar任务仍在GPU6仿真/GPU5服务，不操作。GPU0 free变45491MiB。新增baseline副本model3 PID2640695，GPU0/ports22430–22432，相同10740 pinned权重、自有stats、官方完整MoT compile+cache、同两fixture四组合真实推理验收，不静默fallback。启动时CPU依赖/权重加载中，不声称已ready。

新增activate_model4.py监督PID2641965等待独立validation.json/pool与12个端口真实ping通过，再冻结当前2553273仅派发，快照接管所有正在运行PID、保留真实父进程退出码生命周期，追加第4模型与3worker，共12。新的expand_capacity_model4.py复用已有adoption/完整100条验收/最多两次基础设施重试，并把容量配置独立到capacity_limits.json以便后续无需叠加调度器。GPU2/3/6最多3sim，其余最多2；GPU2 free>=20480MiB、其余>=16000MiB，始终合并Sidecar占用并串行观察分配。GPU3此时两sim/free约33968MiB，可再加一个sim；不在有活动仿真的卡冒险加载额外24GiB模型。

新增3项按原全局队列取open_microwave Randomized、place_bread_skillet Clean、hanging_mug Randomized（以加载结束时实际队列为准），不重排已有结果/不重复计分。baseline policy_config.yml已设eval_video_log:false，所有新任务私有runtime关闭视频，当前已在跑的旧配置不重启。原3模型/9sim在新模型加载期间继续；只在验证通过后接管，失败记录model4_handoff_status.json，冻结后尚未派发新控制器的失败会恢复原派发，不重复SIGCONT任何旧冻结父。未更改模型/训练/数据/RT/预算/成功判据/seed。

下一步核对第4副本官方compile验证通过、12路真实动作与新增私有video_logging_override.json=false；本轮未启动新的保存视频A/B，GPU优先成功率评测。证据本次root/model3、model4_handoff_process.json、model4_handoff_status.json与capacity_model4_20261021。


2026-10-21T12:05:24.187248+00:00 Sidecar32k L20 put_object_cabinet/demo_randomized：13/100；同新环境/FFN compile+cache，原RT/预算；源：/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar32000_officialenv_l20_20261019/global_remaining_20261020/jobs/demo_randomized/put_object_cabinet/attempt1。独立运行，不与A100或20k样本混合。


## 2026-10-21T13:21:24.388375+00:00：Sidecar32k全10000条完成；baseline四模型12路已接入

32k100/100条件、6648/10000=66.48%，官方69.04%，差-2.56pp；Clean4383/5000=87.66% vs89.36%（-1.70pp），Randomized2265/5000=45.30% vs48.72%（-3.42pp）。最后put_object_cabinet Randomized13/100（官方17），完整run.json全部逐项验证，无最终errors。解决此前未完成全50双域平均的事项；固定manifest cache A/B、EEF物理跟踪及训练预算/统计因果限制仍未解决。详见docs/ROBOTWIN_SIDECAR32K_FINAL_RESULTS_20261021.md及final_results JSON/CSV。

baseline第4模型已09:46:15 UTC验证并接入，新控制器2648154，当前4模型/12路真实推进，20条件全部启动。13:20快照8/20完整、1266/2000条，errors空；完整条件SR：hammer Randomized51、microwave Clean72、skillet Randomized48、stamp Clean88、alarm Randomized67、burger_fries Randomized83、hammer Clean100、alarm Clean100。其余12条件日志更新，不以部分分母替代100条终态。新增条件关闭视频保留物理/渲染/评判，旧运行任务未重启。继续完成baseline并对照官方及32k；无新增模型/训练/数据逻辑修改。


## 2026-10-22T03:47:56.942925+00:00：三组checkpoint组会汇总已冻结并验证

用户要求汇总32k、baseline10740及另一台机器42960，生成docs/ROBOTWIN_THREE_EXPERIMENTS_GROUP_MEETING_20261022.md与group_meeting_three_ckpts_20261022/RoboTwin_Three_Experiments_20261022.xlsx（9工作表，含全50任务双域、官方差值、共同交集、进度、口径来源），以及CSV/summary.json/source SHA256。136份原生run.json逐项核对exit0、complete、100条、无errors及成功数一致。官方100项与封存issue46 scores逐项相同，重新浏览原官方发布表。

当前Baseline19/20完整（最后microwave Randomized2/84不进入SR）、32k100/100、42960 17/100完整。各自完整范围综合：Baseline71.1053% vs官方同19条件73.1579%（-2.0526pp）；32k66.48% vs69.04%（-2.56pp）；42960 79.8824% vs同17条件80.4706%（-0.5882pp）。这些不同覆盖均值不能直接排名，综合按已完成条件episode等权，不在两个域完成数量不同情况下简单平均两域。

共同4任务（adjust_bottle、beat_block_hammer、click_alarmclock、handover_block）双域共8条件：官方75.875%，Baseline71.625%，32k70.125%，42960 75.75%。共同Randomized官方58.75% vs45.50/43.75/53.00%，42960该域仍低5.75pp，综合接近源于Clean更高，不能只凭综合称Randomized达标。42960共同整体高32k5.625pp、高Baseline4.125pp，只限交集；训练预算/stats/任务选取偏差及跨机非逐例seed/指令/RNG配对限制仍在，不能单独归因Sidecar结构。

Excel ZIP/XML结构、所有sheet行数及汇总分子分母运算检查通过，率和差值保留数值类型，展示四舍五入至2位；未完成留空，不填0，不拼接实验。全程只读原任务/原结果，未改变评测进程/模型/训练/数据。下一步继续原队列，待baseline最后100条和42960更多完整项后按同规则更新新快照，保留本次组会快照。


## 2026-10-22T08:59:45.037497+00:00：L20光追与硬件要求只读核查

L20真实Vulkan扩展确认acceleration_structure/ray_tracing_pipeline，RoboTwin原setup_scene使用rt/32spp/depth8/OIDN，源码SHA匹配32k记录、当前git tracked diff空；既有RT smoke图像有限值。官方只列能力/驱动要求，未要求必须4090；L20当前满足此栈RT运行能力。这个问题已解决到能力与配置层，不等于与官方硬件逐像素/SR等价；资产历史snapshot、同manifest跨卡RGB/动作/闭环、并发RNG及Sidecar cache闭环影响仍未解决。记录docs/ROBOTWIN_L20_RENDER_AND_PROTOCOL_AUDIT_20261022.md；不改当前进程/源码/训练/数据。下一步若需要硬件因果应固定官方权重与完整manifest跨卡对照，不能凭L20品牌或均值直接归因。


### 2026-10-22T09:02:25.279097+00:00：资产表述纠正

用户指出当前已重新下载官方代码/资产并对齐环境。复核官方TianxingChen/RoboTwin2.0固定revision3dc3b798668feb99ac61cc9086d84cbcc3d79186，objects.zip、embodiments.zip、background_texture.zip三份已有验收manifest的SHA256/size均与官方LFS清单逐项相同，且有解包逐文件清单。当前没有资产错误证据。上一条把“缺官方发布成绩当次单独版本快照”列成实际资产疑点措辞过宽，应改为历史复现信息边界，不能用作当前低SR解释或要求重新下载；核查文档已更正。此次比对已有验收记录，并非重新全量hash14GB资产；未改资产/环境/评测进程。


## 2026-10-22T14:17:02.241914+00:00：baseline10740十任务双域全部完成

20/20条件、2000/2000条，全部原生run.json/真实退出码0核验、errors空。最后open_microwave Randomized3/100，官方7。Clean891/1000=89.10% vs同任务官方87.90%（+1.20pp）；Randomized463/1000=46.30% vs51.80%（-5.50pp）；综合1354/2000=67.70% vs69.85%（-2.15pp）。完整逐任务与同范围32k见docs/ROBOTWIN_BASELINE10740_FINAL_RESULTS_20261022.md及输出final_results_20261022.json。组会03:48旧快照保留，不把不同快照/不同覆盖均值混用。此十任务按32k负差预选、训练预算/stats不同，非全50或纯模块消融。下一步如需组会最新三组对照，以本最终baseline和42960新快照另生成版本。


### 2026-10-22T14:23:46.087989+00:00：4350数据集原始图像尺寸与OpenWAM训练输入核对

只读抽查用户数据目录raw/aloha的adjust_bottle、blocks_ranking_size、open_microwave和raw/piper的blocks_ranking_size、open_microwave，各episode0三训练相机首尾JPEG帧，另含Aloha front_camera，共36个JPEG头尺寸均H240×W320。没有据抽样声称4350轨迹逐帧重新验收。当前Sidecar manifest指向raw/aloha，LiteRoboTwinSource继承原RoboTwinDataset读原始JPEG，显式height384/width320，与保存训练config一致；三视角分别resize至H256×W320、H128×W160、H128×W160后拼成H384×W320。目录DATASET_SUMMARY/REAL_LOADER_CHECK中旧验收[3,224,672]属于另一个processed数据loader的横拼输出，不是这次OpenWAM训练输入。此次未修改数据/配置/训练，后续以原始分辨率与模型输入尺寸分层表述，不能混为一谈。


### 2026-10-22T14:26:10.584510+00:00：训练图像实际拼接预览

按用户要求直接读取raw/aloha/adjust_bottle/demo_clean/data/episode0.hdf5首帧和第70帧，沿训练cv2.imdecode→Image.fromarray通道约定（不额外BGR/RGB交换），调用实际assemble_multiview_layout生成两幅H384×W320 PNG并目视检查。三原图均H240×W320；主视角双线性直接变为H256×W320（高放大6.67%，宽不变），腕部变为H128×W160，非保持宽高比的裁剪/补边，不因源图更小而报错，也不补出新细节。无随机ColorJitter，明确为训练几何预处理预览，不冒称训练某次随机增强后的精确输入。原文件与训练/评估配置未改。证据outputs/robotwin_eval/training_image_preview_20261022/{evidence.json,initial_training_input_H384_W320.png,middle_training_input_H384_W320.png,raw_resize_and_full_input_comparison.png}。


## 2026-10-22T14:34:04.316060+00:00：图像尺寸链路一致，但发现训练/官方评估腕部near差异

训练raw JPEG三相机H240×W320，评估D435实时RGB同尺寸、无损PNG/base64传输；两端同一assemble_multiview_layout输出H384×W320，未发现分辨率不匹配。但给定数据采集manifest明确wrist_near_m=0.02、head约0.1，而当前官方camera.py:81及双腕相机构造使用near0.1，wrapper无相关修改。这是具体可见内容分布差异，不能再把“符合官方相机配置”外推“与训练采集全部相机参数一致”。影响大小及SR因果未测，保持为必须考虑的未解决项。证据和范围见docs/ROBOTWIN_TRAIN_EVAL_IMAGE_ALIGNMENT_20261022.md与camera_clipping_alignment_evidence.json。只读核查，不改现行near/训练/资产/已完成成绩；下一步需独立同scene近裁剪面对照，不混入原官方协议。


补充验证：使用此前实际HDF5解码并保存的首帧/第70帧三路RGB，调用真实encode_numpy_b64进行PNG/base64编码，再调用真实ObsPreprocessor.preprocess，输出均为H384×W320；与训练assemble_multiview_layout生成的参考PNG逐像素max_abs_difference=0。为避免加载无关模型依赖，通过文件加载实际模块，未改动图像函数。该检查仅证明同RGB输入下传输/解码/几何预处理一致，不消除训练JPEG压缩、场景差异或腕部near0.02/0.1的内容差异。证据training_image_preview_20261022/train_eval_png_preprocess_parity.json。


## 2026-10-22T14:45:46.966092+00:00：用户授权启动32k腕部near配对诊断及保存图片

独立nearclip32k_ab_20261022，固定三Randomized任务各3原专家manifest场景，9对/18rollout，0.1与0.02两组、无视频；新GPU1模型2905958保持原32k缓存/FFN协议、CPU加载/数值验证与free33GB门槛，控制器2906368先采同状态双near PNG再自动接续策略评估。原官方源/正式成绩及异机进程不改。图片用same physics state、相机姿态/内参/动作计数断言、近裁剪面实际readback、同near重复渲染作噪声对照，并恢复实验near。当前仅启动，不能称策略评估已开始或有SR；结果受9对样本/RT采样与新增拍照调用限制。详见docs/ROBOTWIN_WRIST_NEAR_AB_20261022.md。下一步验首图/完成原生18条及配对seed/指令，保留异常不拼成绩。


## 2026-10-22T15:11:04.263265+00:00 实验异常

["RuntimeError('eval/adjust_bottle/near0.1: exit1; inspect /remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/nearclip32k_ab_20261022/eval/near0.10/adjust_bottle/client.log')"]。这是基础设施/运行异常，不是策略失败率；完整诊断见state.json与各client.log。

所有原始图片：outputs/robotwin_eval/nearclip32k_ab_20261022/{capture,eval}；同状态双near、重复渲染噪声指标见各images/*/evidence.json；原标准评估成绩保持原记录。


## 2026-10-22T15:16:14.878209+00:00：RoboTwin 跨机模型/仿真入口已搭建，42960部署待资源与SSH

用户明确授权当前L20模型服务、4090仿真远程调用，并指定Sidecar42960。新增
benchmarks/robotwin/remote_eval.py、serve_remote_sidecar.py、remote_tunnel.sh，
复用原共享池、FFN/cache数值门槛与single_eval/wrapper；不改模型/训练/原评估入口。
官方near0.1/RT/专家筛seed/unseen/动作预算保留，无视频；1条仅smoke，100条才标准结果。
每sim独占slot，SSH只转发loopback；shared filesystem下按hostname隔离sim JIT缓存，
各部署隔离Inductor缓存，记录checkpoint/config/stats/source指纹、实际分母/原生结果。

本机真实已载入32k服务仅ping：直连与临时TCP转发均返回正确slot/token，错误身份拒绝；
没有reset/predict，不代表42960新模型验收、SSH链路或4090闭环通过。语法/bash检查通过；
42960原路径与封存路径的device/inode/size一致（24862363126 bytes），本次不重复全量hash，
沿用已验证SHA501addbed687e6d7587af60ab4480b9c79eaa2c8867d723b74d54e0acc9deb55。
证据outputs/robotwin_eval/split_host_setup_20261022/validation.json；操作文档
docs/ROBOTWIN_SPLIT_HOST_EVAL_20261022.md。当前所有卡不足新模型33GiB余量，
未停旧/未知作业；用户需提供4090 SSH地址/公钥完成及模型GPU分配。
共享Conda异机GLIBC/驱动/cuRobo/Vulkan RT和真实闭环、网络耗时/完整rollout吞吐
仍待验收，不能据ping外推速度/SR。腕部near训练.02与官方评估.1差异继续保留，
本跨机方案不静默改near，不拼接此前正式成绩。下一步连通后预检→42960 ready→
4090单条→100条，并固定任务/seed对照L20仿真耗时。


## 2026-10-22T15:19:45.279526+00:00：4090 SSH与真实反向隧道通过，补齐异机部署参数

用户提供root@210.45.70.21:26199，现场确认8×4090、共享路径与仿真Python/包版本可读取。新增独立remote_reverse_tunnel.sh，使模型主机主动SSH到4090，不再依赖模型主机SSH入口。临时4090:22790→L20:21652通过真实薄client ping/slot/session验证，随后仅停止本次隧道；未reset/predict、未启动42960新模型或4090闭环。证据split_host_setup_20261022/ssh_reverse_validation.json。当前L20 GPU0仅21287MiB空闲且98%利用率，未强行启动。用户选择可自行在另一模型主机部署；具体GPU/SSH端口/模型端口/隧道左右端口/session/Python/路径/任务参数及三步命令已写docs/ROBOTWIN_SPLIT_HOST_EVAL_20261022.md第4节。共享Conda真实CUDA/cuRobo/RT/首rollout与速度仍未验收，近裁剪面/缓存与跨机随机性边界保持。下一步在可用GPU启动42960→反向隧道→4090一条闭环，再100条正式评估。


## 2026-10-22T16:27:20.236948+00:00：后台SSH重复Stopped处理

用户在A100三次nohup反向隧道均Stopped；符合SSH终端交互导致暂停的现象，尚未确认密码/host-key/密钥口令中的具体原因。两个独立隧道脚本补-n、BatchMode=yes与ConnectTimeout=15，不再后台等待交互。bash语法和隔离假ssh参数转发检查通过，证据split_host_setup_20261022/background_ssh_fix_validation.json；没有据此声称A100认证已成功。文档第5节给出仅清理已核实重复隧道、前台确认认证、免密重试及ssh -fNT先认证后后台方案。不结束模型、训练或未知ssh，不影响正式评测/数据。


## 2026-10-22T16:47:59.973822+00:00：42960未完成80条件中的24条件4090续测方案已交付

用户报告A100→4090模型调用与仿真链路已验证通过，要求写六路标准续测脚本、不重复原完整任务。本次读取旧LIVE及停止final_record，按100=50task×2域口径选12个此前两域均未启动的task，共24条件/2400条，与20complete和8partial重叠0；选集旧记录SHA固定。tasks为handover_mic、lift_pot、move_pillbottle_pad、move_playingcard_away、move_stapler_pad、open_laptop、open_microwave、place_bread_skillet、place_burger_fries、place_cans_plasticbox、stamp_seal、turn_switch。

新增eval_remaining24.py，六独立slot动态队列，Randomized优先/官方预算大优先派发但预算不改；每条件继续调用原remote_eval sim，无视频，保留RT/native筛seed/unseen/EEF/cache/FFN/near0.1。检查checkpoint SHA/session/端口/4090初始容量，旧数据不改。launch_remaining24_from_a100.py通过免交互SSH在4090分离启动dispatcher，shell参数shlex编码、独占启动标记防重复；用户可在A100终端执行全部流程。

CPU替身实际控制流验证通过：24项唯一派发/六路均参与、单项失败继续且分母排除、旧输出拒绝覆盖；远端bootstrap本地替身检查含带特殊字符路径与重复提交拒绝。证据split_host_setup_20261022/remaining24_validation.json与remaining24_launch_validation.json，dry-run计划封存。没有调用真实模型/GPU，不能当新SR/吞吐。本助手未启动2400条，避免与用户当前实例重复。完整选集、GPU/SSH/端口/RUN参数、A100模型及隧道启动、A100一条命令远程六路评测、日志/完成口径已追加docs/ROBOTWIN_SIDECAR42960_LIVE_20261020.md，旧停止快照保留。

限制/下一步：用户选择空闲4090卡并确保旧smoke不占slot后执行；8000MiB/路仅初始门槛不保证峰值，CUDA/cuRobo/RT按用户验证范围而非本CPU测试外推。near训练.02/评估.1、跨硬件RT与随机性、cache闭环影响仍保留。完成24/24且2400实际分母后才给本批SR；旧20条件独立保存，不自动混合episodes，后续跨机总体需逐条件核查并保留硬件来源。


## 2026-10-23T07:32:30.099823+00:00：24000模型多GPU部署启动

用户授权指定outputs/1022-sidecar-warmup2k/checkpoint_step_24000.safetensors尽量并行部署并要求GPU6补充。精确权重SHAc8835677cb59324ce3f2bf8c01e80178e36397ac3379d7bc1ca3d0d6ea23de76，独立hardlink及自有config/stats/tokenizer合同固定；实际config为isolation2K，不混同full-backward新实验。仅回收已完成/失败且无连接的本助手旧32k服务PID2905958/3486830，原日志成绩保留；GPU0–6七份服务CPU加载中，GPU6初始28GB余量按用户要求降初始门槛27000MiB但真实峰值待验，不当成ready。每份FFN/cache真实数值门槛及三端口20D线上动作验收后才汇报。专门文档ROBOTWIN_WARMUP2K24000_DEPLOYMENT_20261023.md；输出/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar_warmup2k24000_l20_deploy_20261023T072845Z。尚未启动仿真/无新SR；未解决near/cache/RNG/跨卡容量边界保持。


## 2026-10-23T07:44:26.112558+00:00：24k FFN数值门槛失败，独立部署改为完整Sidecar eager+cache

GPU0–6载入成功且完成真实fixture推理，FFN4kernel已生成但同缓存参考的严格allclose门槛未通过，最大归一化动作差0.0078125；各卡一致，不是GPU6容量失败。未放宽阈值或声称SR受损。两fixture热请求均值：GPU0 eager_cached0.3634s/ffn_cached0.3758s，GPU5 .3865/.4394，GPU6 .3834/.3850；有限样本，不外推吞吐。

按用户持续部署授权及原先不影响Sidecar能力原则，仅本次输出目录新增serve_eager_cached.py/launch_eager_cached.py，三tap保持、compile=false、cache .99/max3与10步保持，自有stats/权重不变；不改生产核心代码/原入口。GPU0–7八份重新启动，两个fixture各重复两次必须与原同checkpoint eager_cached参考逐元素相等后才开放服务，再验各slot真实20D动作。原FFN失败报告与进程记录完整保留compiled_attempts。为减少GPFS mmap启动等待，将精确权重复制到/dev/shm/openwam24000_c8835677cb59324c，流式SHA/size与共享权重一致（local_weight_cache.json），不是下载、无数学变化；重启主机需重建本机RAM缓存。8卡容量与线上返回仍在验收。文档ROBOTWIN_WARMUP2K24000_DEPLOYMENT_20261023.md/本次deployment.json为权威，不把初期FFN计划当最终部署参数。


## 2026-10-23T07:55:55.087507+00:00：24k八卡模型部署完成，4090全24路验收通过

精确权重c8835677cb59324ce3f2bf8c01e80178e36397ac3379d7bc1ca3d0d6ea23de76，GPU0–7八份完整Sidecar+cache、compile=false服务最终ready。32个真实fixture比较（8×2×2）逐元素等于原eager_cached参考、max差0，本机24路和4090经反向隧道24路真实PNG/state→20D有限动作全部通过并reset。GPU6/7亦通过，未终止其未知原作业。最终证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar_warmup2k24000_l20_deploy_20261023T072845Z/final_deployment_acceptance.json；映射ready_endpoints.json，跨机remote4090_acceptance.json，专用文档ROBOTWIN_WARMUP2K24000_DEPLOYMENT_20261023.md已更新。

初期FFN门槛失败不放宽，eager初试保存被处理器修改的fixture产生ndarray序列化错误而退出；保留失败脚本/日志，修复独立副本与原JSON存储后v2全部验收。未改变生产核心或训练。权重在本机/dev/shm精确SHA缓存以加快启动，重启需按local_weight_cache.json重建，原共享权重和固定hardlink保留。这里只验部署，不是正式rollout/成功率或吞吐因果；cache近似、两fixture范围、原near差异/RT跨卡/RNG限制保持。下一步按用户指定任务独立部署sim并绑定本次SHA/端口，不直接运行旧42960 SHA限定队列。


## 2026-10-23T08:30:43.631943+00:00：24k全50任务双域30条趋势评估已在4090启动

用户明确授权标准流程先每条件30条、不存视频，100=50task×Clean/Randomized，总3000。GPU0–7 L20八模型完整Sidecar/cache .99 max3、compile=false，4090 24独占端口待命；当前显存安全容纳9仿真，先分布8模型，第9路第二slot。4090 GPU1/4各2路、0/2/3/5/6各1路，GPU7余量不足不放sim。共享100条件动态队列，短锚点先看趋势、其后长原预算优先、域交错；不固定任务子队列，不停未知原作业。原生expert筛seed/unseen/seed0、RT32/OIDN、near.1、成功判据/预算不变，ROBOTWIN_TEST_NUM=30通过原wrapper修分母。

独立输出/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/warmup2k24000_4090_all100_30ep_20261023T081011Z，controller PID1521681/4090 host55fda0705558。process-local Scene显式cuda:0（CUDA_VISIBLE映射后）绑定，逐进程渲染PCI匹配指定GPU断言通过；不改上游源，官方commit0aeea2d669c0，source_evidence.json记录sha/diff。9路真实policy动作推进/终态已出现，无基础设施错误，不把启动/ping当rollout。

用户要求监督GPU1/4/6可否再加：一分钟采样最低free分别2278/5208/5531MiB，启动预热已上涨，暂不足额外稳定仿真。单路整卡差估计4.5–6GiB；当前预算6656MiB/路+1024MiB卡余量，启动信用避免尚未分配显存时超派。gpu146_peak_sampling.json保留30个2s样本。每条件基础设施失败可独立新attempt重跑至多一次，不拼失败partial、完整30才计该条件SR；45min无完整episode看门狗保守，现有episode远小于此。

raw client日志带ANSI颜色，原native最终验证会剥离；独立watch_trend.py也剥离原日志后生成live_progress.json和docs/ROBOTWIN_WARMUP2K24000_30EP_LIVE_20261023.md（每30s），不依赖初期state内partial计数、原日志不改。中途混合partial仅进度，不外推完整总体。完整100×30结束再汇总正式本批趋势，不当作官方100episode SR。缓存近似/相机near训练.02与官方.1、硬件/seed未配对等边界保持。下一步继续队列、按显存观察补路、记录完整30条条件与实际速度；尚未完成3000条。


## 2026-10-23T08:29:45.223323+00:00：24k 30×100趋势评估初期速度估计

9路仿真，启动约15.12分钟已有65条终态；最近187.88秒完成16条，约306.58episode/h；包含初始化的总平均258.01episode/h。剩余2935条按短窗线性约9.57h。早期以短锚点任务为主，后续较长任务/低成功率完整预算可能拉长，因此目前给用户的工作估计为还需10–16小时（9路持续、无新故障）；不是确定ETA。首个完整30条件尚无，click_alarmclock Clean已19/30，仅此类短任务预计较快先完成；混合57/65不当全任务SR。证据speed_snapshot_before.json/after.json；下一步积累更长窗口及长任务吞吐，容量允许扩路后重估。


## 2026-10-23T08:41:26.985121+00:00：24k首个完整30条条件及官方对照

首个click_alarmclock Clean30/30=100%，官方99%，+1pp；完整范围仅1条件，不能作为总体100%。其他partial：adjust_bottle Clean17/17、Random3/6（官方90/51）；hammer Clean16/18、Random3/8（99/55）；alarmclock Random12/15（77）；shoe Clean23/23、Random6/10（98/51）；dustbin Clean3/3（83）。总观察130条、9路、infra errors0。已逐项验证complete原生30分母/exit/错误，在线复核Issue46官方表；对照快照/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/warmup2k24000_4090_all100_30ep_20261023T081011Z/official_comparison_20261023T084247Z.json。专用FIRST_OFFICIAL_COMPARISON文档已写；smallN/短任务覆盖偏差保留，hammer暂低不能判定全Randomized或模块影响，继续收齐各30条。


## 2026-10-23T09:17:30.822608+00:00：GPU4补路、修复错误看门狗、无损接管进行中评测

用户询问GPU5/4空余及总耗时。GPU5完成place_shoe Clean30条后启动open_microwave Randomized，暂时2.2GiB占用时空闲6GiB，实际随规划/rollout上涨到约5.5GiB、余量约2.8GiB，不能再加。GPU4的hammer Clean完成释放后实际补到3仿真，整卡现约23.8GiB/24.2GiB，余量仅约0.4GiB；全局并行已10路，不再强塞该卡。

发现并已告知用户：原dispatch.py的partial解析未剥离ANSI颜色，导致启动信用未释放且last_progress未更新，45min误将6项仍推进的条件TERM（不是模型失败/OOM）。原partial日志保留，6项由原控制器启动新attempt重测，正式汇总不混入旧partial。看门狗错误发生前3项Clean完整30结果有效。

新增elastic_v2.py，ANSI剥离、动作步/episode双进度心跳、正确释放信用。控制切换采用保留native进程和真实exit状态：封存handoff_snapshot，原snapshot写入路径设排空标记以阻止旧线程继续派发；旧控制器暂停，9个在跑native子进程继续、不重启不重置模型；/proc zombie wait status由独立collector读取，仍要求真实exit0+原validate_result完整30条后写run.json并移交V2，非猜测返回码。真实fork子进程exit7与waitpid对照通过。全部旧native结束后才退出旧控制器释放slot锁；新控制器独立管理空闲slot/新任务。旧watchdog已无法再误杀，collector仅45min无日志动作进展才判停滞。

标准仿真/seed筛选/成功判据/预算/视频关闭均未改变；只有orchestration修正。原state备份state.before_elastic_v2.json，canonical state.json链接elastic_v2/state.json；live watcher保持读取，另统计physical含重测rollout与最新attempt覆盖，避免重跑后把总工作量变少或重复计入最终SR。paused_legacy_parent.json、legacy_exit_collection.json、adopted_native_exit.json、native_exit_status_collection_test.json记录身份和真实退出证据。

09:14:03 UTC快照：自08:14:38运行3565s（59m25s），实际完成229条终态（含重测/中止前终态）；当前最新attempt覆盖128条，其中3项完整90条；10路活跃，历史调度误停6次、未归为模型失败。后续继续30×100趋势任务，需待完整30结果再做官方对照；初期10–16h ETA需考虑这次调度误停损耗重估。


## 2026-10-23T14:50:53.017923+00:00：17条件阶段对比与显存保护进一步修正

{"utc": "2026-10-23T14:50:53.017923+00:00", "elapsed_minutes": 396.24542463333336, "physical_including_retries": 912, "current_attempt_episodes": 736, "current_attempt_successes": 474, "summary": {"all": {"conditions": 17, "successes": 337, "episodes": 510, "rate": 66.07843137254902, "official": 68.82352941176471, "gap_pp": -2.7450980392156907}, "demo_clean": {"conditions": 9, "successes": 226, "episodes": 270, "rate": 83.7037037037037, "official": 84.88888888888889, "gap_pp": -1.1851851851851904}, "demo_randomized": {"conditions": 8, "successes": 111, "episodes": 240, "rate": 46.25, "official": 50.75, "gap_pp": -4.5}}, "active": 13, "historical_errors": 12}

新增6次渲染cannot create buffer：GPU1一次、GPU4一次、GPU6四次（发生于扩至多路后），不直接认定模型失败，不能声称全部修复。冻结V2并保留13个在跑native不重启，V3按live perGPU caps1/2/1/1/2/1/1/0保守接续，不因瞬时低占用超派；给buffer失败重试>=8192MiB。当前在跑超限项自然完成后再回落安全并发，不主动终止有效rollout。新lease epoch避开冻结旧coordinator锁，显式检查legacy相同port忙时不派发，防policy串扰。collector读取冻结父进程持有的真实zombie wait code/原30结果，原生验证未放宽。handoff_v3.json、elastic_v3/capacity_policy.json、exit_collection.json保留审计。全部完整条件重新validate_result通过；详细逐项对比docs/ROBOTWIN_WARMUP2K24000_REPAIR_AND_COMPARISON_20261023.md，原始队列/失败/partial不删除不拼样本。下一步继续监督buffer峰值/重试，重点跟踪hammer Random和microwave Clean明显偏低，不能单独归因Sidecar结构。


## 2026-10-23T15:39:53.073755+00:00：用户质疑吞吐后的实际工作量核对

{"utc": "2026-10-23T15:39:53.073755+00:00", "complete_conditions": 25, "validated_episodes": 750, "current_coverage": 869, "physical_including_retries": 1066, "discarded_previous_attempts": 197, "last_hour_effective_episodes_per_hour": 169.417150369322, "active": 10, "errors": 13}

整项验收、最新attempt覆盖、累计物理终态三个数必须分别报告，不能用含重测的物理数冒充3000条目标进度。调度ANSI误停和多路渲染buffer错误造成重跑浪费；初期按短任务306/h估10–16h依据偏乐观，当前近小时有效吞吐约169.4条/h。V3已经改正心跳/端口隔离与每卡上限、提高buffer重试门槛，现有native不中断；后续需继续记录稳定窗口和任务预算构成再估ETA。确认官方close_env原已按clear_cache_freq周期清理SAPIEN缓存，未擅自修改该频率或渲染质量换速度。


## 2026-10-23T16:04:37.548820+00:00：24k阶段27条件对照

{"all": {"conditions": 27, "successes": 549, "episodes": 810, "rate": 67.77777777777779, "official": 71.85185185185185, "gap_pp": -4.074074074074062}, "demo_clean": {"conditions": 15, "successes": 369, "episodes": 450, "rate": 82.0, "official": 86.8, "gap_pp": -4.799999999999997}, "demo_randomized": {"conditions": 12, "successes": 180, "episodes": 360, "rate": 50.0, "official": 53.166666666666664, "gap_pp": -3.1666666666666643}}
当前10路、944最新attempt覆盖、1141物理含重测、历史异常13未新增、无最终failed项。27条件重新原生exit0/30分母校验通过。最大缺口microwave Clean7/30 vs82%，hammer Random8/30 vs55%；鞋Random21/30 vs51%为正向。仅事后定位：其他25项71.2 vs72.12（-0.92pp），不能替换总体27项67.78 vs71.85（-4.07pp）。文档/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_WARMUP2K24000_RESULTS_20261023T160437Z.md与comparison_20261023T160437Z.json保留快照。下一步继续全部100项，重点诊断两个大缺口；30对100统计/near差异/cache/跨硬件及训练预算因果边界继续保留，未改模型或训练。


## 2026-10-24T02:09:11.285245+00:00：24k 30条趋势队列终态

{"utc": "2026-10-24T02:09:11.285245+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 2046, "executed_rollouts_including_retries": 3205, "executed_successes_including_retries": 2195, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 14, "episodes_per_hour_estimate": 32.43550696512386, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/warmup2k24000_4090_all100_30ep_20261023T081011Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


## 2026-10-24T02:08:51.994191+00:00：24k全50双域×30条趋势评估完成并重新验收

{"all": {"conditions": 100, "successes": 2046, "episodes": 3000, "rate": 68.2, "official": 69.04, "gap_pp": -0.8400000000000034}, "demo_clean": {"conditions": 50, "successes": 1307, "episodes": 1500, "rate": 87.13333333333333, "official": 89.36, "gap_pp": -2.2266666666666737}, "demo_randomized": {"conditions": 50, "successes": 739, "episodes": 1500, "rate": 49.266666666666666, "official": 48.72, "gap_pp": 0.5466666666666669}}
实际墙钟17.9038h，100/100完整、3000条，100份native exit0/实际30分母/seed递增独立复验通过。没有最终失败/待测项。历史异常{"old_watchdog_false_stop": 6, "renderer_buffer_failure": 8}，中止partial不计正式分母；保留所有尝试。最终整体68.20 vs官方69.04（-0.84pp），Clean87.13 vs89.36（-2.23pp），Random49.27 vs48.72（+0.55pp）。这修正早期选集-4.07pp印象，不能说完整Randomized整体更差，也不能小幅+0.55就认定Sidecar收益。每项30 vs官方100、小样本/训练预算与stats/near/缓存与硬件非配对限制保留。结果/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/warmup2k24000_4090_all100_30ep_20261023T081011Z/final_results_20261024.json及CSV，专用FINAL_RESULTS文档含50task逐项；下一步按用户决定异常任务深入诊断/独立baseline同配置同seed配对，不自行扩到100条或修改训练。


## 2026-10-24T05:21:56.122895+00:00：新full-backward warmup2k20k独立30×100评估准备

用户指定权重：`/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z/2026-10-22_13-54-18/checkpoint_step_20000.safetensors`。SHA256：`0295ed0bebb304929bf0e6baaa94421242440979b1796ccf502c687b01a4127c`；精确20k独立固定目录，自己的config/stats/Sidecar contract。与24k归一化统计SHA相同。

50个task × demo_clean/demo_randomized ×30条 =3000条。完整Sidecar三tap7/15/23；compile=false，cache=true（.99/max3），10步去噪、32动作chunk；与24k最终有效配置一致。不存视频。官方expert筛seed、unseen、seed0、原成功判据/动作预算、RT32spp/OIDN、near.1保持。

本轮模型在L20 GPU0–7，仿真在4090 host55fda0705558。23900/23901/23902至23970/23971/23972，独立token与结果目录。八份模型必须通过本checkpoint fixture重复/跨副本精确一致、本机24路与远端24路真实PNG/state→20D动作验收；验收不等于仿真rollout。

动态共享100条件队列，从八份不同模型开始分配。初始显存预算7680MiB/路+1024MiB整卡余量，perGPU caps1/1/1/1/2/1/1/0；实际并行还受空闲显存约束，不终止未知作业。使用24k最终V3的ANSI剥离、episode/action进度看门狗（45min无进展）、启动信用、端口独占保护；全新队列无旧attempt接管。基础设施异常至多3attempt，失败partial不合并，完整30条才计SR。

输出：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z`。模型部署：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k20000_deploy_20261024T051552Z`。source_evidence.json保留与24k运行脚本的差异/上游commit。live_progress.json记录进度，comparison.json仅完整条件按相同任务子集与官方/24k比较，结束复验后写final_results.json/CSV。动态任务列表见[实时表](ROBOTWIN_FULL_BACKWARD20000_30EP_LIVE_20261024.md)。

24k已完成：Clean87.13%、Randomized49.27%、整体68.20%；官方相应89.36%、48.72%、69.04%。新20k为前2k步完整反向但延迟WAM更新，旧24k为isolation warmup2k；训练步数亦不同，因此差值不能单独归因warmup方案。训练near.02与官方eval.1、cache近似、不同GPU/seed未逐条配对及每项30的小样本边界继续保留。未修改模型、训练、数据或上游官方源。

下一步完成八卡/跨机验收，启动4090队列，确认真实动作推进与显存，再报告初始进度。


## 2026-10-24T05:25:07.667197+00:00：full-backward20k七模型跨机验收通过，30×100队列已启动

精确checkpoint SHA 0295ed0bebb304929bf0e6baaa94421242440979b1796ccf502c687b01a4127c。GPU0–6七模型，本checkpoint两个fixture各重复两次/跨副本逐元素一致；本机及4090全部21路真实PNG/state→20D有限动作通过。GPU7被外部作业显存上涨挤占，加载OOM，失败日志保留在独立deployment_with_gpu7_failed.json；不归为任务失败，不停未知作业。原24k100项完成，已确认无客户端后退出其空闲服务，所有结果与权重保留。

4090 dispatcher PID1887540，开始2026-10-24T05:24:39.708159+00:00，7路当前启动，GPU1自由显存从16173降至7696MiB，7680+1024门槛自动暂缓；容量政策不放松。输出/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z。同24k标准协议/完整Sidecar/cache开启compile关闭/视频关闭；任务各30。watch_trend/watch_comparison后台运行，后者只比较完成30条的同任务子集，终态原生复验。此记录仅部署和队列启动证据，尚待真实policy动作/终态，不当成功率。


## 2026-10-24T05:28:21.325496+00:00：full-backward20k评估真实闭环已跑通

8路全部出现真实policy action推进，首个beat_block_hammer/demo_clean seed100000在111步成功；非ping/fixture冒充rollout。基础设施异常0，尚无完整30条条件，不外推总体成功率。first_rollout_acceptance.json位于/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z，逐路记录原日志/进度；GPU渲染PCI、独占端口、新20kSHA、视频关闭/unseen/EEF/30条配置8路验收通过。持续动态队列与显存门槛，完成同条件再与24k/官方对照；结果独立保留，不修改训练或上游源。


## 2026-10-24T05:32:56.151975+00:00：初始32k与warmup24k全100条件核对

两份封存final_results逐键对齐100/100，官方对照100项完全一致。32k10000条66.48%，warmup24k3000条68.20%，+1.72pp；Clean87.66→87.13（−0.53pp），Random45.30→49.27（+3.97pp）。对官方综合69.04差距−2.56→−0.84pp。不同N、训练步数、编译和仿真硬件，不作warmup单因素因果结论。完整50任务双域表与100条件CSV见docs/ROBOTWIN_INITIAL32K_VS_WARMUP24K_FULL_COMPARISON_20261024.md。下一步继续新full-backward20k30条队列，收齐后同条件比较。


## 2026-10-24T05:39:32.386413+00:00：24k低分任务与官方checkpoint/10740交叉核对

主要证据：open_microwave/Clean10740=72 vs24k=23.33（差−48.67pp），beat_block_hammer/Randomized51 vs26.67（−24.33pp），stamp_seal/Randomized38 vs10（−28pp），stamp_seal/Clean88 vs73.33（−14.67pp）。hanging_mug/Clean10740=49与官方相同、24k36.67；handover_block/Clean官方新环境复测85、10740=95、24k73.33。不能将这些结果统一解释为“本地仿真只能支持到24k这个成功率”。相反place_bread_skillet/Randomized：10740=48、24k=50、官方61，共同下降，仍可能有训练/任务/评估共性因素。

官方同一发布权重5任务双域旧44.3→新70.7%，官方该子集72.1%，证明历史旧环境/执行栈问题确有显著影响。并非全部50任务的官方权重新环境复测；本表11条件仅handover_block/Clean具有该新环境复测，其余不可将旧值当新值。9项manifest+1传统native的协议限制保留。

10740完整20条件：67.70%，官方同范围69.85%；32k同范围62.80%；warmup24k在同20条件61.50%。这十任务按32k低分预选，不能外推50任务。24k全100条件68.20%不应与该20条件67.70%直接当同集合比较。

因果边界：10740和32k主要L20仿真，24k当前4090；样本100 vs30、训练预算/stats、compile配置、accepted seed/指令/RNG未配对。证据倾向checkpoint特定任务能力差异，不能单独认定Sidecar结构或warmup导致，也尚未完全排除当前4090配置交互。下一步若需定因，应在当前4090相同native流程固定场景/指令/RNG/accepted manifest，对open_microwave Clean、beat_block_hammer Randomized、stamp_seal Randomized做官方checkpoint/10740/24k配对对照。此次未额外启动这些权重，保持用户当前20k主队列。


完整11条件表见docs/ROBOTWIN_WARMUP24K_LOW_TASK_BASELINE_DIAGNOSIS_20261024.md；具体JSON/CSV见/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z/low_task_diagnosis_20261024。


## 2026-10-24T05:41:09.762356+00:00：用户授权4090 GPU1/4各补一路，已验证真实动作

GPU1由1→2、GPU4由2→3，总并行8→10。新增put_bottles_dustbin双域各30条、视频关闭、独占23931/23901端口，真实动作推进与渲染绑定已验收。当前free GPU1=5073MiB、GPU4=4651MiB；历史infra errors=0。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z/gpu14_capacity_trial_20261024T053746Z/action_acceptance.json，2s采样samples.jsonl，sole supervisor PID1896446。使用现有live capacity policy，无重启原评估；低于2048MiB或本卡出现cannot create buffer即恢复原cap，仅停止最新自有额外sim，其partial保留但不计完整SR。GPU4历史三路buffer失败仍为风险，不能因当前成功推进认定永久解决。原supervisor版本留存，v2原状态接续并新增buffer失败回退，不存在两个活跃守护同时改配置。

低分交叉分析：11个warmup24k相对官方≤−10pp条件已核对，10740在microwave Clean72%、hammer Random51%、stamp Random38%明显高于24k23.33/26.67/10%；官方ckpt新环境仅五任务复测，不能用旧环境未复测数值替代。详细docs/ROBOTWIN_WARMUP24K_LOW_TASK_BASELINE_DIAGNOSIS_20261024.md。checkpoint特定差异比统一环境天花板更符合现有证据，但4090尚无同条件官方/10740配对，不能排除硬件/compile/样本协议交互，也不能单独归因模块。继续20k主队列与资源监督，定因需未来同4090固定输入/accepted seed/指令RNG对照。


## 2026-10-24T08:16:14.372580+00:00：full-backward20k首8条件进度与资源回退

{"utc": "2026-10-24T08:16:01.483270+00:00", "status": "running", "scope": "30episode trend; not standard100", "observed_episodes": 402, "observed_successes": 275, "executed_rollouts_including_retries": 402, "executed_successes_including_retries": 275, "completed_conditions": 8, "planned_episodes": 3000, "active_simulators": 9, "errors": 1, "episodes_per_hour_estimate": 73.9326047332202, "linear_remaining_hours": 35.140111854230916, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
完整条件同范围对比：{"all": {"conditions": 8, "episodes": 240, "successes": 189, "rate": 78.75, "official_same_subset": 77.5, "gap_pp": 1.25, "old24k_same_subset": 75.83333333333334, "delta_vs_24k_pp": 2.916666666666657}, "demo_clean": {"conditions": 4, "episodes": 120, "successes": 118, "rate": 98.33333333333333, "official_same_subset": 96.5, "gap_pp": 1.8333333333333286, "old24k_same_subset": 95.83333333333333, "delta_vs_24k_pp": 2.5}, "demo_randomized": {"conditions": 4, "episodes": 120, "successes": 71, "rate": 59.166666666666664, "official_same_subset": 58.5, "gap_pp": 0.6666666666666643, "old24k_same_subset": 55.833333333333336, "delta_vs_24k_pp": 3.3333333333333286}}
完整条件仅4短锚点任务双域8项，不能将78.75%外推全100条件；hammer Random8/30仍明显低于官方55%，新20k未显示该项改善。open_microwave Clean当前9/20=45%只是partial，不能与24k完整7/30直接定论。GPU1额外sim在06:12:58 free1795MiB触发既定2GiB保护，blocks_ranking_size Random首attempt在0episode时TERM、未计SR；已自动在GPU5重跑推进14/30。不是模型失败或未处理卡死。当前GPU1回退1路、GPU4维持3路，总9路，其他活跃日志均有动作推进；无最终failed条件。GPU6 free14GiB为实时资源变化，本次状态核查未改容量/新增进程。后续继续全100条件，留意长预算1700/1500/1200步的吞吐下降及GPU3显存余量，保持原预算/成功判据，不凭早期高SR外推。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z，具体资源回退见gpu14_capacity_trial_current.json目标rollback_gpu1.json。


## 2026-10-24T08:20:04.804402+00:00：32k四任务双域前30条回溯

结论：32k综合73.25→74.58（+1.33pp），Clean96.25→98.33（+2.08pp），Random50.25→50.83（+0.58pp）；小样本变化不统一，alarmclock Random+11.67pp、hammer Random−6.33pp。新20k同范围78.75%，相对32k完整100差+5.50pp；换同N前30参照差+4.17pp，其中Clean两者都是118/120=98.33，Random为71/120 vs61/120，相差+8.33pp。warmup24k75.83相对32k前30差+1.25pp。hammer Random三份30条均8/30，原32k全部100为33/100，说明该项30条低值亦有样本窗口因素，不能仅据26.67 vs33判warmup退化；对官方55仍有较大差距。

仅8条件早期选集，不外推完整100条件，不能以这一组78.75替代全任务最终成功率。32k前30与新20k的accepted seed不必逐条相同，且指令、RNG、硬件/compile及训练步数不同；同N仅消除样本数量差异，不是受控因果配对。

证据docs/ROBOTWIN_SIDECAR32K_FIRST30_FOUR_TASKS_20261024.md及docs/evidence/sidecar32k_first30_four_tasks_20261024/analysis.json与comparison.csv；全部100条原始成功计数/seed/最终run已校验。


## 2026-10-24T08:36:29.830617+00:00：用户授权L20对照4090四任务各30条

权重：`/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z/2026-10-22_13-54-18/checkpoint_step_20000.safetensors`；SHA256 `0295ed0bebb304929bf0e6baaa94421242440979b1796ccf502c687b01a4127c`。共享盘精确权重已验证RAM缓存，不下载新文件。完整Sidecar三tap、cache .99/max3、compile=false、10步/32chunk，官方同commit和同隔离Conda、标准native seed0/unseen/expert筛seed、RT32/OIDN/near.1、原动作预算与成功判据，视频关闭。

|Task|Mode|L20仿真GPU|独占端口|4090成功/30|4090率|4090整任务秒/条|
|---|---|---:|---:|---:|---:|---:|
|adjust_bottle|demo_randomized|2|24970|16/30|53.33%|162.33|
|beat_block_hammer|demo_randomized|4|24971|8/30|26.67%|154.46|
|click_alarmclock|demo_clean|6|24972|30/30|100.00%|34.54|
|place_shoe|demo_clean|5|24973|28/30|93.33%|91.18|

模型单独部署在本机L20 GPU7，一份engine串行服务4个独立PolicyServer会话，24970–24973，无SSH隧道，避免现有4090调度器随时复用同一端口。初始GPU7 free28989MiB，模型重复/跨GPU动作与同checkpoint规范参考严格逐元素比较通过后，再验四端口真实PNG/state→20D动作。若资源失败保留日志，不终止未知进程。GPU3部署期间空闲下降，place_shoe改GPU5，其他三卡2/4/6，每卡仅新增一个sim。

速度口径：四个历史4090任务原run.json wall_seconds/30（包含CUDA/场景初始化、专家筛seed、全部rollout）与L20相同整任务口径对比。L20另以process-local只读计时包装get_obs、take_action、policy RPC及每条policy rollout边界，原方法每次只调用一次、参数返回值不改、不额外渲染或抽RNG。原4090历史日志没有这些分段计时，不伪造或声称已能纯对比GPU渲染耗时。

限制：新独立模型四会话共用engine、4090历史每模型约1–2路；本机GPU与模型服务共卡负载、背景进程/CPU/网络不同，整任务速度差不能纯归因L20/4090型号。SR采用相同原生seed扫描协议，但不同硬件可能使expert接受seed不同，将报告顺序相同与交集，不自动称逐seed/指令/RNG精确配对。这是用户要求的当前部署方式系统对照；若需单变量硬件因果，需后续固定相同manifest/推理服务负载与软件/场景/指令/RNG再测。

调度：独占token+slot锁，四任务固定卡并行，各任务只有基础设施错误最多3attempt；native完整30/exit0/成功分母验证，policy失败不重试；45min无episode或动作进展才中止。每次启动要本卡至少10GiB空闲，不动未知作业。独立源码source_evidence.json记录上游commit/脚本SHA/只读timing差异/主机负载和驱动。

输出：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward20000_l20_vs4090_4x30_20261024T083037Z`。后台dispatch.py/report.py完成后自动生成final_comparison.json/CSV；[实时表](ROBOTWIN_FULLBACKWARD20K_L20_VS_4090_LIVE_20261024.md)。

当前模型验收/仿真启动进行中，未产生L20正式SR结论。


## 2026-10-24T08:39:45.639214+00:00：L20四路对照已全部进入真实policy动作

GPU2 adjust_bottle/Randomized、GPU4 beat_block_hammer/Randomized、GPU6 click_alarmclock/Clean、GPU5 place_shoe/Clean全部实际推进；四路CUDA/render PCI与NVIDIA L20断言通过，独立24970–24973四会话、GPU7同20k模型通过重复/跨副本逐元素一致及四端口真实动作验收。视频关闭；每任务30，原4090队列继续。timing.jsonl的policy rollout边界/get_obs/take_action/policy_rpc均已验证记录有限非负耗时，原调用一次无额外渲染或RNG。当前infra errors=0，还没有完整30条条件，不能报告L20成功率或GPU速度因果。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward20000_l20_vs4090_4x30_20261024T083037Z/first_action_acceptance.json。后台dispatch/report持续，结束自动写final_comparison.json/CSV；速度对照保留单新模型四路共享 vs历史4090每模型1–2路、CPU/网络/背景负载不同等限制。


## 2026-10-24T10:23:11.074269+00:00：L20/4090四条件对照结束

{"completed_conditions": 4, "planned_conditions": 4, "observed_episodes": 120, "planned_episodes": 120, "active": 0, "l20_complete_successes": 82, "complete_episodes": 120, "l20_complete_rate": 68.33333333333333, "reference4090_same_subset_rate": 68.33333333333333}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward20000_l20_vs4090_4x30_20261024T083037Z；同native协议、30条；速度包含不同模型共享负载/CPU/网络，不能纯归因GPU。完整结果见专用LIVE/final_comparison.json。


## 2026-10-24T14:41:44.244791+00:00：L20/4090同20k四条件全部完成并复验

L20四项120条无infra error，重新validate_result通过。两卡均82/120=68.33%，各项差+2/−1/0/−1次成功；seed交集29/24/30/29，只有alarmclock完全相同accepted seed。整任务等权135.87 vs110.63秒/条，L20多耗时22.82%；鞋L20反而较快21.99%。没有支持硬件导致SR统一降低，亦不能证明硬件完全等价；负载/模型共享/样本未完全配对，不能纯归因GPU速度。hammer Random两卡均23.33/26.67低，不支持仅因4090导致该项异常。详细/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_FULLBACKWARD20K_L20_VS_4090_FINAL_RESULTS_20261024.md。继续20k主队列，纯因果需固定manifest/指令/RNG与推理负载同仪表配对，不自行扩测或动未知作业。


## 2026-10-24T14:43:37.047849+00:00：主20k评估35条件进度

{"all": {"conditions": 35, "episodes": 1050, "successes": 718, "rate": 68.38095238095238, "official_same_subset": 72.48571428571428, "gap_pp": -4.104761904761901, "old24k_same_subset": 68.57142857142858, "delta_vs_24k_pp": -0.190476190476204}, "demo_clean": {"conditions": 18, "episodes": 540, "successes": 451, "rate": 83.51851851851852, "official_same_subset": 88.44444444444444, "gap_pp": -4.925925925925924, "old24k_same_subset": 84.25925925925927, "delta_vs_24k_pp": -0.7407407407407476}, "demo_randomized": {"conditions": 17, "episodes": 510, "successes": 267, "rate": 52.35294117647059, "official_same_subset": 55.588235294117645, "gap_pp": -3.235294117647058, "old24k_same_subset": 51.96078431372548, "delta_vs_24k_pp": 0.39215686274510375}}
约1191/3000条推进，35完整/8运行/57待测。已完整1050条718成功=68.38，官方同35项72.49（−4.10pp），24k同35项68.57（−0.19pp），覆盖扩展后不再支持早期8项+2.92pp代表总体。Clean83.52 vs官方88.44、24k84.26；Random52.35 vs官方55.59、24k51.96。microwave Clean11/30=36.67比24k23.33改善13.33pp但距官方82仍大；handover_block Random7/30=23.33较24k60下降36.67pp；hammer Random8/30与24k相同；dustbin Random26.67较24k40下降13.33pp。该阶段不能推断warmup方案因果或全100条件最终结论，任务样本/训练预算/RNG等限制保留。两次显存保护触发的重跑条件当前状态[["blocks_ranking_size", "demo_randomized", "complete"], ["stack_blocks_three", "demo_randomized", "complete"]]，没有最终失败；不把中断当policy失败。继续现有标准30×100队列。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z/progress_snapshot_20261024T1443.json。


## 2026-10-24T14:46:10.105258+00:00：full-backward20k 30条趋势队列终态

{"utc": "2026-10-24T14:46:10.105258+00:00", "status": "interrupted", "scope": "30episode trend; not standard100", "observed_episodes": 1203, "observed_successes": 822, "executed_rollouts_including_retries": 1203, "executed_successes_including_retries": 822, "completed_conditions": 35, "planned_episodes": 3000, "active_simulators": 0, "errors": 2, "episodes_per_hour_estimate": 191.80317488413036, "linear_remaining_hours": 9.368979429488487, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward20000_4090_all100_30ep_20261024T052041Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


## 2026-10-24T14:50:55.882374+00:00：用户中止20k，切换full-backward24k全100条件×30

权重：`/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z/2026-10-22_13-54-18/checkpoint_step_24000.safetensors`；SHA256 `d9ed4954c2088f014651d15cee769426c83de6f12674a5f3b32be093242e040d`。精确step24000硬链接单独固定目录，config/stats/contract/tokenizer自本run保留；RAM副本源文件和目标再次流式SHA一致、源inode/size/mtime稳定。不是HF下载，不消耗镜像/VPN流量。

范围：50任务×Clean/Randomized×30条=100条件3000条；不存视频。完整Sidecar三tap7/15/23；cache .99/max3开启、compile=false，10 denoise、32chunk。继续官方原生expert筛seed、seed0/unseen、RT32spp/OIDN/near.1、原动作预算与成功判据。同官方checkout/隔离Conda，不改模型/训练/数据/上游或原DiT4DiT流程。任务顺序沿用20k/前24k，四短锚点双域后长原预算交错共享队列，均完整30才计SR。

L20 GPU0–7已各启动一份新24k模型，25900–25972共24个独占会话；重复两fixture各2次、跨副本逐元素一致、本机24路/4090隧道24路真实PNG/state→20D动作验收通过后才派发。first-ready副本原子建立本checkpoint规范参考，避免固定单卡延迟拖住其他副本，不与20k或其他24k输出强求相等。旧20k八份服务（含已完成L20对照专用GPU7）均核对身份后停止，新端口/token/权重SHA隔离。

4090尽量并行：当前caps1/2/1/1/3/1/1/0，容量允许最多10路；单路启动预算7680MiB+1024MiB卡余量、信用至首条完整policy episode后释放。GPU1/4 live守护2s采样，低于2048MiB或发生render cannot create buffer回退1/2路，仅停最新自有额外sim，原partial保留不混SR，基础设施最多3attempt。GPU7当前free3730MiB不放sim；GPU6当前free11943MiB先1路，其他作业不停止。保留45min无episode或action进展看门狗及ANSI剥离、独占token/slot锁和渲染PCI断言。

旧20k已用户中止：35/100完整，1050条718成功=68.38%，当前子集官方72.49、isolation24k68.57；全部旧原始日志、35完整结果和中断partial保留，不能称20k已完成全量。stop目录由outputs/robotwin_eval/fullbackward20000_stop_current.json指向。旧20k状态interrupted，不并入新24k正式分母。

新输出：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z`；模型部署：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k24000_deploy_20261024T144703Z`。配置/代码差异与官方commit见source_evidence.json；pointer fullbackward24000_30ep_current.json。live_progress.json用于进度，comparison.json只对完整同任务子集对照官方与之前isolation24k，结束原生复验后生成final_results.json/CSV。此刻模型加载/验收进行中，尚无新24k真实rollout结果。

比较边界：本次训练步数都24k，但warmup机制不同，仍须核对其他训练超参/seed；相同30样本数量不保证accepted seed/指令/RNG逐条一致。保持历史near差异、cache近似与硬件/推理负载限制，不将阶段子集外推全量或宣称单因素因果。



## 2026-10-24T14:54:51.196032+00:00：full-backward24k八模型/24端口验收通过，4090九路启动

权重SHA d9ed4954c2088f014651d15cee769426c83de6f12674a5f3b32be093242e040d，8卡全部完整Sidecar/cache开启compile关闭，两个fixture每卡各重复2次并跨卡逐元素一致；本机/4090全部24路真实RGB/state→有限20D动作通过。dispatcher PID2037254，开始2026-10-24T14:53:33.319768+00:00，首批9路，不同模型优先。live caps1/2/1/1/3/1/1/0，GPU4第3路等待启动信用与显存，2GiB/buffer-error资源守护已运行，无占用未知作业。此记录仅队列启动，尚非真实rollout成功率。

training_budget_config_comparison.json核对：new full-backward24k与isolation24k batch32/accum2/lr1e-4/epochs10一致；新backbone_warmup_updates2000/isolation0，旧isolation2000，无架构/数据修改。相同step不自动证明其他训练/场景/RNG完全受控，结果按相同完整条件比较。旧20k已中止，35项1050条718成功保留且不混入本轮。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k24000_deploy_20261024T144703Z/final_deployment_acceptance.json和/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z。下一步确认真实仿真动作/首条终态后继续后台全部100条件。


## 2026-10-24T14:57:56.349922+00:00：新full-backward24k十路已启动，至少九路真实动作推进

八份L20模型全部ready（GPU0–7），4090现10路，9路均已出现真实policy动作，新增第10路仍在初始化；click_alarmclock双域已有成功终态，非ping/fixture冒充rollout。video关闭、new24k SHA、unseen/EEF和独占端口逐路通过；已出render证据项GPU PCI均通过，infra errors=0。每卡仿真数{"0": 1, "1": 2, "2": 1, "3": 1, "4": 3, "5": 1, "6": 1, "7": 0}，GPU4首条终态释放启动信用后已自动补至3路。资源2GiB/buffer-error保护运行。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z/first_rollout_acceptance.json；专用LIVE/后台comparison仅完整同条件30条计SR。旧20k已中止/结果保留，新24k独立3000条继续；相同step24000、batch32/accum2配置已核对。


## 2026-10-25T04:52:53.968170+00:00：full-backward24k主实验85条件阶段

{"all": {"conditions": 85, "episodes": 2550, "successes": 1757, "rate": 68.90196078431373, "official_same_subset": 71.6, "gap_pp": -2.698039215686265, "old24k_same_subset": 70.94117647058826, "delta_vs_24k_pp": -2.039215686274531}, "demo_clean": {"conditions": 44, "episodes": 1320, "successes": 1142, "rate": 86.51515151515152, "official_same_subset": 90.0909090909091, "gap_pp": -3.575757575757578, "old24k_same_subset": 87.95454545454544, "delta_vs_24k_pp": -1.4393939393939235}, "demo_randomized": {"conditions": 41, "episodes": 1230, "successes": 615, "rate": 50.0, "official_same_subset": 51.75609756097561, "gap_pp": -1.7560975609756113, "old24k_same_subset": 52.68292682926828, "delta_vs_24k_pp": -2.6829268292682826}}
2637/3000当前attempt覆盖，85完整/9运行/6排队。当前完整子集68.90%，官方同范围71.60（−2.70pp），isolation24k同范围70.94（−2.04pp）；Random50 vs官方51.76/旧24k52.68，Clean86.52 vs90.09/87.95。仅同85项，不能拿68.90对旧全100项68.20得出收益；剩余任务分布不同。hanging_mug Clean2/30=6.67较旧24k36.67差30pp，stack_blocks_three Random40较63.33低23.33pp，hammer Random33.33较26.67有所恢复但距官方55仍大。一次GPU显存保护中断重跑已自动完成，无最终failed项；部分中断5条保留不混SR。近15分钟316.7条/h线性剩约1.15h，尾部排队/长任务可拉长，非承诺ETA。继续既定30×100队列，不改预算/成功判据/原结果；结束原生完整30复验。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z/progress_snapshot_20261025T0453.json。


## 2026-10-25T06:50:56.943786+00:00：full-backward24k 30条趋势队列终态

{"utc": "2026-10-25T06:50:56.943786+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 1984, "executed_rollouts_including_retries": 3005, "executed_successes_including_retries": 1986, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 1, "episodes_per_hour_estimate": 24.501649868428412, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


## 2026-10-25T07:30:53.035733+00:00：full-backward24k全100条件评估完成并复验

{"all": {"conditions": 100, "episodes": 3000, "successes": 1984, "rate": 66.13333333333334, "official_same_subset": 69.04, "gap_pp": -2.9066666666666663, "old24k_same_subset": 68.20000000000002, "delta_vs_24k_pp": -2.066666666666677}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1287, "rate": 85.8, "official_same_subset": 89.36, "gap_pp": -3.5600000000000023, "old24k_same_subset": 87.13333333333334, "delta_vs_24k_pp": -1.3333333333333428}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 697, "rate": 46.46666666666667, "official_same_subset": 48.72, "gap_pp": -2.2533333333333303, "old24k_same_subset": 49.26666666666666, "delta_vs_24k_pp": -2.79999999999999}}
100×30=3000条，1984成功66.13%；结束2026-10-25T06:50:18.818178+00:00、耗时15.9460h。100份native exit0/30条/seed递增/实际成功数再次校验全通过，只有1次显存保护重跑，5条中断不计正式分母。与isolation24k68.20差−2.07pp；与官方69.04差−2.91pp。Clean85.80（旧87.13/官方89.36），Random46.47（旧49.27/官方48.72）。完整覆盖后不再引用85项68.90作为最终整体，尾部任务改变均值。相同训练step/batch但其他混杂未完全配对，不作warmup单因素因果结论。全部原始日志保留，未修改训练或预算。证据/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_FULL_BACKWARD24000_30EP_FINAL_RESULTS_20261025.md和/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward24000_4090_all100_30ep_20261024T144937Z/final_independent_audit_20261025.json。下一步按用户选择做固定场景/指令/RNG的异常任务诊断，不擅自扩测。


## 2026-10-25T07:39:20.523563+00:00：用户要求full-backward32k标准30×100并最大化资源

权重：`/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z/2026-10-22_13-54-18/checkpoint_step_32000.safetensors`；SHA256 `2a74859c3c36aa8d9e21af3d98e034230ca367ada0b61403c33f14f86a3adeb9`；精确step32000固定目录，自己的config/stats/contract/tokenizer，RAM副本源/目标各SHA一致、源inode/size/mtime稳定。所有文件本地，无HF下载。

50task×Clean/Randomized×30=100条件3000条，不存视频；完整Sidecar三tap7/15/23，cache .99/max3开启、compile=false，10去噪步/32动作chunk。继续上游官方commit与原生expert筛seed/seed0/unseen、RT32/OIDN/near.1、原预算和成功判据，与前24k评估一致。不修改模型/训练/数据/上游及旧DiT4DiT评测。

L20八卡各启动一份完整模型，26900–26972共24个独立会话。GPU5加载前free25324MiB为较小余量，其他未知作业不终止；若外部负载使某份服务失败，保留该卡失败日志/报告，已通过验证副本继续，不把模型部署失败当任务SR0。两fixture各重复两次逐元素相等、跨副本严格相同、本机及4090所有实际启用端口真实PNG/state→20D动作验收之后才开始queue；不放宽数值门槛、不比较不同checkpoint应输出相同。

4090当前GPU1 free24189MiB、GPU4 free23210MiB，尝试各3路，GPU0/2/3/5/6各1路，GPU7余3730MiB暂不放；最多11路，实际受7680MiB启动预算+1024MiB整卡余量/首条完整episode释放信用限制。GPU1/4独立2s资源守护，低于2048MiB或渲染buffer错误回退至各2路，仅停最新自有额外sim，partial不混SR；基础设施最多3attempt。ANSI剥离、45min无episode/action进展看门狗、独占token/slot锁与渲染PCI断言沿用。不能以短暂低显存把卡塞满而反复中断。

新结果单独保存在`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z`；部署`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k32000_deploy_20261025T073319Z`；pointer fullbackward32000_30ep_current.json。comparison.json只统计完整30条件，与官方同任务、已完成full-backward24k同任务对照；同时回溯旧初始Sidecar32k各任务原始前30条，原100条计数/成功/accepted seed均验证，已封存reference_initial32k_first30.json（共2000/3000=66.67%，旧全100条66.48%），新32k按同N对照，不能把仅相同N称场景/指令/RNG完全配对。这里old24k字段明确指full-backward24k而不是isolation24k。

source_evidence.json保留脚本SHA/diff/官方commit；live_progress.json与专用LIVE用于进度，后台原生完整30复验后自动输出final_results.json/CSV。当前模型加载/验收进行中，尚无新32k正式成功率。相机near训练.02与官方eval.1、cache近似、不同硬件/负载、训练预算/seed与非逐条配对的因果限制继续保留。



## 2026-10-25T07:41:58.818253+00:00：full-backward32k八模型/24端口验收通过，4090十路启动

八张L20各一份完整Sidecar32k，GPU5虽余量较小仍通过两个fixture各2次重复与跨副本逐元素一致、本机及4090全部24端口真实RGB/state→有限20D动作，SHA 2a74859c3c36aa8d9e21af3d98e034230ca367ada0b61403c33f14f86a3adeb9。dispatcher PID2394680，开始2026-10-25T07:40:06.467136+00:00。目前GPU1三路、GPU4两路，其余0/2/3/5/6各1路，总10路；GPU4第三路等待首条终态释放信用后尽量补到11。资源守护3/3→2/2回退门槛2GiB/buffer错误，未停止未知作业。此时仅验部署与队列启动，尚无完整30条件，不能报成功率。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k32000_deploy_20261025T073319Z/final_deployment_acceptance.json。

同100条件前30条旧初始32k参考全量回溯完成：所有原100条计数/成功数/seed与canonical run.json相等，首30共2000/3000=66.67%，保留各条件seed；新watch_comparison同时列full-backward24k、官方和初始32k同N参考，old24k字段明确为full-backward24k，非isolation24k。样本数量对齐不等于严格场景/指令/RNG因果配对。下一步确认所有native真实动作与首条终态，再持续后台完成3000条。


## 2026-10-25T07:45:43.537355+00:00：full-backward32k十路真实闭环已验收

至少10路均出现真实policy动作，hammer Clean及alarmclock双域已出现成功终态；new32k SHA/独占端口/video关闭/unseen/EEF与实际render GPU PCI均通过，infra errors=0。每卡仿真数{"0": 1, "1": 3, "2": 1, "3": 1, "4": 3, "5": 1, "6": 1, "7": 0}，GPU4第三路按启动信用和显存门槛自动补；最多11，不人为降低渲染质量或预算。八份完整L20模型全部正常服务。first_rollout_acceptance.json位于/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z。已有后台live_progress/同完整条件comparison/终态原生复验，未到完整30不输出阶段总体SR；旧24k/初始32k参考独立保留，所有旧训练与DiT4DiT流程未改。


## 2026-10-25T15:18:13.963897+00:00：full-backward32k主实验39条件阶段

{"all": {"conditions": 39, "episodes": 1170, "successes": 870, "rate": 74.35897435897436, "official_same_subset": 74.61538461538461, "gap_pp": -0.2564102564102484, "old24k_same_subset": 69.74358974358975, "delta_vs_24k_pp": 4.615384615384613, "initial32k_first30_same_subset": 70.17094017094017, "delta_vs_initial32k_first30_pp": 4.1880341880341945, "initial32k100_same_subset": 70.64102564102564}, "demo_clean": {"conditions": 21, "episodes": 630, "successes": 554, "rate": 87.93650793650794, "official_same_subset": 89.23809523809524, "gap_pp": -1.301587301587304, "old24k_same_subset": 84.76190476190474, "delta_vs_24k_pp": 3.1746031746031917, "initial32k_first30_same_subset": 86.82539682539684, "delta_vs_initial32k_first30_pp": 1.1111111111111, "initial32k100_same_subset": 86.42857142857143}, "demo_randomized": {"conditions": 18, "episodes": 540, "successes": 316, "rate": 58.51851851851852, "official_same_subset": 57.55555555555556, "gap_pp": 0.9629629629629619, "old24k_same_subset": 52.22222222222222, "delta_vs_24k_pp": 6.296296296296298, "initial32k_first30_same_subset": 50.74074074074074, "delta_vs_initial32k_first30_pp": 7.777777777777779, "initial32k100_same_subset": 52.22222222222222}}
当前约1268/3000条，39完整/9运行/52待测；39项1170条870成功74.36，官方同范围74.62（−0.26pp）、同run full-backward24k69.74（+4.62pp）、初始32k前30同范围70.17（+4.19pp）。Random58.52 vs官方57.56/full-backward24k52.22/初始32k前30为50.74；Clean87.94 vs官方89.24/24k84.76/初始32k前30为86.83。阶段看32k相对同run24k有改善，仍不能以39项外推全100或归因某训练机制；官方全部69.04不能与当前39项74.36直接混比。两次资源守护中断重跑状态[{"task": "stack_bowls_three", "mode": "demo_clean", "status": "complete"}, {"task": "shake_bottle_horizontally", "mode": "demo_randomized", "status": "running"}]，没有最终failed项，中断9条不计最终SR。继续既定30×100队列；近窗约276条/h剩1732条线性6.3h，但尾部/长任务/资源可拉长，不作确定ETA。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/progress_snapshot_20261025T1518.json。


## 2026-10-25T15:26:59.519481+00:00：32k与另一个isolation24k按同39条件对齐

{"all": {"conditions": 39, "current32k": 74.35897435897436, "isolation24k": 71.19658119658119, "gap_pp": 3.1623931623931725, "fullback24k": 69.74358974358974}, "demo_clean": {"conditions": 21, "current32k": 87.93650793650794, "isolation24k": 85.71428571428571, "gap_pp": 2.2222222222222285, "fullback24k": 84.76190476190476}, "demo_randomized": {"conditions": 18, "current32k": 58.51851851851852, "isolation24k": 54.25925925925926, "gap_pp": 4.2592592592592595, "fullback24k": 52.22222222222222}}
与isolation24k综合71.20→74.36（+3.16pp），Random54.26→58.52（+4.26pp），Clean85.71→87.94（+2.22pp）。这是同39条件各30条，训练步数32k/24k不同，不把旧全量68.20与当前子集混比。证据/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_FULLBACKWARD32K_VS_ISOLATION24K_39COND_20261025.md及/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/isolation24k_same39_comparison.json。下一步继续全100评估，最终统一完整集合。


## 2026-10-25T15:28:03.938755+00:00：用户再次要求利用4090空余显存，GPU1/4各补一路

启动前68.36秒历史窗口GPU1 min9758MiB、GPU4 min11405MiB，现有各2路，其他卡free605/2990/2062/1956/3958/3730MiB不再加。保留过去GPU4于10:28/GPU1于14:46三路时低于2GiB的回退记录，明确本次是用户再次授权的受监督容量试验，不把旧失败称已永久解决。新独立资源守护PID2540305（旧守护已退出，身份已验），使用原helper，live caps2/2→3/3；GPU4新增place_dual_shoes Clean、GPU1新增同task Randomized各30条，不存视频，独占原模型slot，无重复任务或改成功判据。总并行9→11，新两路目前初始化中，无新增infra error，初期低占用不当峰值证明；<2048MiB或本卡render buffer异常恢复2路并只停新增自有sim，partial不拼最终SR。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/gpu14_reexpand_20261025T152635Z/launch_acceptance.json及samples.jsonl，新pointer gpu14_capacity_trial_current.json指向本试验，旧目录保留。后续跟踪首条policy/峰值和完成数，继续原100条件主队列。


## 2026-10-25T17:15:00.874863+00:00：full-backward32k主评估50条件阶段

{"all": {"conditions": 50, "episodes": 1500, "successes": 1112, "rate": 74.13333333333334, "official_same_subset": 73.74, "gap_pp": 0.3933333333333451, "old24k_same_subset": 70.26666666666667, "delta_vs_24k_pp": 3.8666666666666742, "initial32k_first30_same_subset": 70.33333333333333, "delta_vs_initial32k_first30_pp": 3.8000000000000114, "initial32k100_same_subset": 69.98}, "demo_clean": {"conditions": 27, "episodes": 810, "successes": 707, "rate": 87.28395061728395, "official_same_subset": 88.48148148148148, "gap_pp": -1.1975308641975317, "old24k_same_subset": 85.30864197530863, "delta_vs_24k_pp": 1.9753086419753174, "initial32k_first30_same_subset": 87.03703703703704, "delta_vs_initial32k_first30_pp": 0.24691358024691112, "initial32k100_same_subset": 86.07407407407408}, "demo_randomized": {"conditions": 23, "episodes": 690, "successes": 405, "rate": 58.69565217391305, "official_same_subset": 56.43478260869565, "gap_pp": 2.260869565217398, "old24k_same_subset": 52.608695652173914, "delta_vs_24k_pp": 6.086956521739133, "initial32k_first30_same_subset": 50.72463768115942, "delta_vs_initial32k_first30_pp": 7.971014492753625, "initial32k100_same_subset": 51.08695652173913}}
isolation24k同范围{"all": 72.13333333333333, "demo_clean": 86.29629629629629, "demo_randomized": 55.5072463768116}
1679/3000当前覆盖，50完整/10运行/40排队；当前完整1500条1112成功74.13%，官方同50项73.74（+0.39pp），isolation24k72.13（+2.00pp），同run full-backward24k70.27（+3.87pp），初始32k首30同范围70.33（+3.80pp）。Random58.70高于官方56.43/iso55.51/full24k52.61；Clean87.28仍略低于官方88.48。只为同50项子集，仍不外推全100或称机制因果提升。资源重新扩到11后GPU1于16:00再次低于2GiB回退2路，当前GPU4保留3路、总10；三次保护重跑的当前状态[["stack_bowls_three", "demo_clean", "complete"], ["shake_bottle_horizontally", "demo_randomized", "complete"], ["place_bread_skillet", "demo_randomized", "running"]]，无最终failed，中断15条不拼正式分母。近窗268/h剩1321条线性4.93h，尾部任务/资源仍可拉长；继续原标准协议，不改渲染/预算/判据。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/progress_snapshot_20261025T1715.json。


## 2026-10-25T21:58:01.426938+00:00：full-backward32k 30条趋势队列终态

{"utc": "2026-10-25T21:58:01.426938+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 2133, "executed_rollouts_including_retries": 3018, "executed_successes_including_retries": 2144, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 4, "episodes_per_hour_estimate": 61.958106564780586, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


## 2026-10-26T01:00:04.871785+00:00：full-backward32k完整100条件完成并独立复验

{"all": {"conditions": 100, "episodes": 3000, "successes": 2133, "rate": 71.1, "official_same_subset": 69.04, "gap_pp": 2.059999999999988, "old24k_same_subset": 66.13333333333335, "delta_vs_24k_pp": 4.96666666666664, "initial32k_first30_same_subset": 66.66666666666666, "delta_vs_initial32k_first30_pp": 4.433333333333337, "initial32k100_same_subset": 66.48}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1335, "rate": 89.0, "official_same_subset": 89.36, "gap_pp": -0.35999999999999943, "old24k_same_subset": 85.79999999999998, "delta_vs_24k_pp": 3.200000000000017, "initial32k_first30_same_subset": 87.80000000000001, "delta_vs_initial32k_first30_pp": 1.1999999999999886, "initial32k100_same_subset": 87.66}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 798, "rate": 53.2, "official_same_subset": 48.72, "gap_pp": 4.480000000000004, "old24k_same_subset": 46.46666666666667, "delta_vs_24k_pp": 6.733333333333334, "initial32k_first30_same_subset": 45.533333333333324, "delta_vs_initial32k_first30_pp": 7.6666666666666785, "initial32k100_same_subset": 45.3}}
100×30=3000条2133成功71.10，结束2026-10-25T21:57:41.423473+00:00、耗时14.2930h；100份原生exit0/30条分母/成功数/seed递增复验全部通过，无最终failed。Clean1335/1500=89.00，Random798/1500=53.20。对官方69.04综合+2.06pp；对isolation24k68.20+2.90；对同run full-backward24k66.13+4.97；对初始32k前30的66.67+4.43。4次资源/基础设施中断重测，中断18条不计正式分母。不能用阶段74.13当最终，末段任务改变整体。提升主要Random，但样本/seed/RNG/硬件与训练因素未严格控制，不宣称单因素因果或显著性。完整50任务表与证据/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_FULL_BACKWARD32000_30EP_FINAL_RESULTS_20261026.md及/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward32000_4090_all100_30ep_20261025T073709Z/final_independent_audit_20261026.json；下一步按用户决定低分任务诊断/配对验收，不擅自扩评测或改训练。


## 2026-10-26T01:12:02.298834+00:00：用户要求最终full-backward42960、L20模型/4090仿真

权重：`/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z/2026-10-22_13-54-18/checkpoint_step_42960.safetensors`；SHA256 `f57615f4fe3a8c83be0d5bc1c86f13adcb2baa2807d00f1a22519a1025e21c6d`。精确step42960固定目录，自己的config/stats/contract、同run tokenizer，RAM副本源和目标独立SHA一致、源inode/size/mtime稳定。权重本地已有，没有HF下载。32k100×30=3000条2133成功71.10%，其全量结果与原始日志/权重保留；只退出其八份自有空闲模型服务。

范围仍为50task×Clean/Randomized×30=100条件3000条，不存视频。完整Sidecar三tap7/15/23、cache .99/max3开启、compile=false、10去噪步/32chunk。保持相同官方checkout/隔离Conda、native expert筛seed/seed0/unseen、RT32/OIDN/near.1、原动作预算/成功判据。没有改模型/训练/数据/上游或DiT4DiT评测。此轮是每条件30条全任务覆盖，不能称已完成官方每条件100条复现。

L20 GPU0–7各启动1份完整模型，27900–27972共24独立会话。规范参考在本checkpoint内部首个通过重复推理的副本原子建立，其余重复/跨副本严格逐元素相同，再验本机及4090全部实际启用端口真实RGB/state→20D动作。若GPU受未知作业影响无法就绪，保留失败副本证据，已验证副本继续，不放宽数值阈值或把部署错误算作policy失败。L20没有仿真进程；暂定多host空目录在未启动时已重命名为4090-only，不存在L20评测结果混入。

4090动态共享100条件队列，caps1/3/1/1/3/1/2/1。当前GPU7 free3730MiB不足门槛，不会派发；GPU6 free19771MiB可尝试2路，GPU1/4各尝试3路，现有资源目标最多12路，若GPU7之后自然释放且达到门槛才可能13路。不终止未知作业。每路启动预算7680MiB+1024MiB卡余量，信用到首条完整episode后释放；GPU1/4/6独立2s守护，<2048MiB或renderer buffer异常分别回退2/2/1路，仅停最新自有额外sim，中断partial不并SR。其余ANSI剥离、45min无episode/action进展、token/slot独占和CUDA/render PCI断言沿用。

新输出：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z`；模型部署：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k42960_deploy_20261026T010521Z`；pointer fullbackward42960_30ep_current.json。live_progress.json用于进度；comparison.json只对完整30条件与官方同任务、同run完整32k相同子集、旧初始32k首30相同子集对照。previous32k字段明确指本run full-backward32k，不是初始32k。终态再次原生验证后自动写final_results.json/CSV。source_evidence.json保留脚本SHA/diff/官方commit。

当前模型正在加载/验收，尚无42960正式成功率。最后权重未必优于32k，等待完整结果再判断；同N不保证accepted seed/场景/指令/RNG相同，训练预算/运行负载等边界继续保留。每条件30仍有采样不确定性，不能单凭数值高低宣称单因素因果或显著性。



## 2026-10-26T01:14:44.474015+00:00：最终42960七模型/21端口验收通过，4090十路启动

GPU5加载阶段OOM，原日志与deployment_with_failed_replicas.json保留，未关闭其未知作业或降低模型能力；其余L20 GPU0/1/2/3/4/6/7七份完整Sidecar已通过本checkpoint重复/跨副本逐元素一致、本机/4090全部21路真实RGB/state→20D动作验收。bootstrap自动排除失败副本并将队列endpoint缩至21，模型失败不计task SR0。仅进度reporter纠正GPU/端口计数文案并重启，不重置模型/调度/仿真；生产核心代码与训练不变。

用户最新明确只在L20部署模型、全部4090仿真，现10路：GPU1/4/6各2路，其余0/2/3/5各1路；GPU1/4第三路等启动信用与显存容量，GPU7不足不派发，最多当前12路。dispatcher PID2723976，开始2026-10-26T01:13:03.654434+00:00；尚在场景初始化，未报正式成功率。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward_warmup2k42960_deploy_20261026T010521Z/final_deployment_acceptance.json；后续确认全部实际policy动作，继续后台30×100。


## 2026-10-26T01:18:55.597650+00:00：最终42960十路真实闭环通过，4090已扩至十二路

当前12路4090仿真，10路实际policy动作推进，新补GPU1/4各一路初始化中；已有成功终态，video关闭/new42960 SHA/unseen/EEF/独占端口及已生成render PCI证据逐路通过，infra errors=0。每卡数量{"0": 1, "1": 3, "2": 1, "3": 1, "4": 3, "5": 1, "6": 2, "7": 0}。L20严格只有GPU0/1/2/3/4/6/7七份模型，无L20仿真；GPU5加载OOM证据保留，未停未知作业，七模型21端口均验收通过。GPU1/4/6守护2GiB或buffer异常回退2/2/1路，继续标准100条件各30条共享队列，partial不混SR。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/first_rollout_acceptance.json；专用LIVE已按实际就绪模型更正文案，dispatch未重启/模型未reset；最终按同条件与本run32k和官方对比，不预判最终checkpoint更优。


## 2026-10-26T02:05:16.840277+00:00：最终42960首5完整条件进度

{"all": {"conditions": 5, "episodes": 150, "successes": 143, "rate": 95.33333333333333, "official_same_subset": 92.6, "gap_pp": 2.7333333333333343, "previous32k_same_subset": 95.33333333333334, "delta_vs_previous32k_pp": -1.4210854715202004e-14, "initial32k_first30_same_subset": 94.00000000000001, "delta_vs_initial32k_first30_pp": 1.3333333333333144, "initial32k100_same_subset": 90.0}, "demo_clean": {"conditions": 4, "episodes": 120, "successes": 116, "rate": 96.66666666666667, "official_same_subset": 96.5, "gap_pp": 0.1666666666666714, "previous32k_same_subset": 99.16666666666667, "delta_vs_previous32k_pp": -2.5, "initial32k_first30_same_subset": 98.33333333333334, "delta_vs_initial32k_first30_pp": -1.6666666666666714, "initial32k100_same_subset": 96.25}, "demo_randomized": {"conditions": 1, "episodes": 30, "successes": 27, "rate": 90.0, "official_same_subset": 77.0, "gap_pp": 13.0, "previous32k_same_subset": 80.0, "delta_vs_previous32k_pp": 10.0, "initial32k_first30_same_subset": 76.66666666666667, "delta_vs_initial32k_first30_pp": 13.333333333333329, "initial32k100_same_subset": 65.0}}
243/3000当前终态覆盖，5完整/12运行/83待测，infra errors0，仍12路并行。5项（4Clean/1Random）完整150条143成功95.33，与同run32k同5项95.33相同，官方该集合92.60；这是早期短任务偏置，不能报告全任务95.33或最终checkpoint已优。alarmclock Random27/30=90比32k80高10pp；adjust_bottle Clean28/30=93.33比32k100低6.67pp，shoe Clean93.33比96.67低3.33pp，相互抵消。继续标准全部100条件各30、视频关闭、全4090仿真/L20模型；只比较完整同条件集合，不凭短窗166/h承诺全量ETA。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T0205.json。


## 2026-10-26T03:34:01.035305+00:00：最终42960首8条件阶段

{"all": {"conditions": 8, "episodes": 240, "successes": 191, "rate": 79.58333333333333, "official_same_subset": 77.5, "gap_pp": 2.0833333333333286, "previous32k_same_subset": 80.0, "delta_vs_previous32k_pp": -0.4166666666666714, "initial32k_first30_same_subset": 74.58333333333333, "delta_vs_initial32k_first30_pp": 5.0, "initial32k100_same_subset": 73.25}, "demo_clean": {"conditions": 4, "episodes": 120, "successes": 116, "rate": 96.66666666666667, "official_same_subset": 96.5, "gap_pp": 0.1666666666666714, "previous32k_same_subset": 99.16666666666667, "delta_vs_previous32k_pp": -2.5, "initial32k_first30_same_subset": 98.33333333333334, "delta_vs_initial32k_first30_pp": -1.6666666666666714, "initial32k100_same_subset": 96.25}, "demo_randomized": {"conditions": 4, "episodes": 120, "successes": 75, "rate": 62.5, "official_same_subset": 58.5, "gap_pp": 4.0, "previous32k_same_subset": 60.833333333333336, "delta_vs_previous32k_pp": 1.6666666666666643, "initial32k_first30_same_subset": 50.833333333333336, "delta_vs_initial32k_first30_pp": 11.666666666666664, "initial32k100_same_subset": 50.25}}
430/3000当前覆盖，8完整/12运行/80待测，基础设施错误0。完整8项240条191成功79.58，前32k同8项80.00（−0.42pp，仅差1次成功），官方同8项77.50（+2.08pp）；Clean96.67 vs32k99.17，Random62.50 vs32k60.83。基本持平不能据此证明42960更优或更差，更不可与32k全100条件71.10直接混比；主要短锚点偏差仍在。hammer Random9/30=30低于32k14/30=46.67，仍低于官方55，保持问题定位，其他长预算任务正在运行。继续所有100条件各30/无视频，12路4090/L20模型；近期108条/h受长任务阶段影响，不外推确定ETA。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T0334.json。


## 2026-10-26T07:00:01.289382+00:00：最终42960主评估26条件阶段

{"all": {"conditions": 26, "episodes": 780, "successes": 579, "rate": 74.23076923076923, "official_same_subset": 73.8076923076923, "gap_pp": 0.4230769230769198, "previous32k_same_subset": 73.07692307692307, "delta_vs_previous32k_pp": 1.1538461538461604, "initial32k_first30_same_subset": 69.35897435897436, "delta_vs_initial32k_first30_pp": 4.871794871794862, "initial32k100_same_subset": 69.5}, "demo_clean": {"conditions": 15, "episodes": 450, "successes": 393, "rate": 87.33333333333333, "official_same_subset": 87.13333333333334, "gap_pp": 0.19999999999998863, "previous32k_same_subset": 84.8888888888889, "delta_vs_previous32k_pp": 2.4444444444444287, "initial32k_first30_same_subset": 85.11111111111111, "delta_vs_initial32k_first30_pp": 2.2222222222222143, "initial32k100_same_subset": 84.66666666666667}, "demo_randomized": {"conditions": 11, "episodes": 330, "successes": 186, "rate": 56.36363636363637, "official_same_subset": 55.63636363636363, "gap_pp": 0.7272727272727337, "previous32k_same_subset": 56.96969696969697, "delta_vs_previous32k_pp": -0.606060606060602, "initial32k_first30_same_subset": 47.87878787878788, "delta_vs_initial32k_first30_pp": 8.484848484848484, "initial32k100_same_subset": 48.81818181818182}}
当前928/3000条覆盖，26完整/10运行/64待测；26项780条579成功74.23，官方同范围73.81（+0.42pp），同run32k73.08（+1.15pp）。Clean87.33 vs32k84.89，Random56.36 vs56.97，阶段改善主要Clean、Random基本持平；不能外推全100或证明最终权重优于32k。microwave Clean73.33 vs32k60恢复，handover_block Random56.67 vs26.67恢复，hammer Random30 vs46.67下降，hanging_mug Clean30未变仍低官方49。两次2GiB资源保护中断后重跑状态[{"task": "stack_bowls_two", "mode": "demo_randomized", "status": "complete"}, {"task": "place_cans_plasticbox", "mode": "demo_randomized", "status": "running"}]，无最终failed；中断11条/10次成功不并正式SR。GPU4/6回退后当前总10路、GPU1仍3路受监控；L20仅模型、仿真全4090、30条/视频关闭保持。近窗206条/h余2072线性约10.05h，任务混合/资源可改变，不承诺准确ETA。继续原全部100条件，证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T0700.json。


## 2026-10-26T07:56:29.604287+00:00：42960剩余时间估算

{"utc": "2026-10-26T07:56:29.604287+00:00", "progress": {"utc": "2026-10-26T07:56:10.519741+00:00", "status": "running", "scope": "30episode trend; not standard100", "observed_episodes": 1098, "observed_successes": 790, "executed_rollouts_including_retries": 1115, "executed_successes_including_retries": 802, "completed_conditions": 33, "planned_episodes": 3000, "active_simulators": 9, "errors": 3, "episodes_per_hour_estimate": 162.79979213252938, "linear_remaining_hours": 11.683061600297691, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}, "rates_per_hour": {"30": 182.72525764282852, "60": 177.0885172705659, "120": 176.73826460928342, "240": 155.2120729583613}, "historical32k_remaining_work_hours": 66.11291847168881, "matched_completed_runtime_ratio": 1.0059694633991882, "matched_completed_median_ratio": 1.0029301954889118, "active_simulators": 9, "historical_calibrated_remaining_hours": 7.389730790968787, "range_hours": [7, 11], "estimated_finish_utc": ["2026-10-26T14:56:29.604287+00:00", "2026-10-26T18:56:29.604287+00:00"], "limitations": "same task historical costs and recent windows; remaining shorter budgets may raise rate; different outcomes/background loads/startup/retries and tail imbalance not exact; assumes current9 simulators stable"}
约1092/3000（36.4%）、33完整/9运行/58待测；近期1h182/2h177条/h，单纯线性约10.5h。借用32k每个相同剩余任务原生wall_seconds、按当前实际已完成episode扣减，剩余工作66.31进程小时；9路均衡约7.37h，已完成同任务总runtime比约1.006校准为7.41h。考虑队列尾部/资源/成败差异，给7–11h，约UTC15–19时/北京时间当晚23至次日03时，非承诺。所有旧动作日志持续更新，无卡死证据；近期三次保护已自动回退，未改任何模型/调度/预算。下一步继续原评估，随更长窗口更新ETA，不按当前阶段长任务低速盲目外推。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/eta_snapshot_20261026T0756.json。


## 2026-10-26T09:30:21.459754+00:00：42960主评估43条件及ETA更新

{"all": {"conditions": 43, "episodes": 1290, "successes": 949, "rate": 73.56589147286822, "official_same_subset": 74.13953488372093, "gap_pp": -0.5736434108527106, "previous32k_same_subset": 74.1860465116279, "delta_vs_previous32k_pp": -0.6201550387596768, "initial32k_first30_same_subset": 70.15503875968992, "delta_vs_initial32k_first30_pp": 3.4108527131783006, "initial32k100_same_subset": 70.02325581395348}, "demo_clean": {"conditions": 23, "episodes": 690, "successes": 606, "rate": 87.82608695652173, "official_same_subset": 87.8695652173913, "gap_pp": -0.043478260869562746, "previous32k_same_subset": 86.3768115942029, "delta_vs_previous32k_pp": 1.4492753623188293, "initial32k_first30_same_subset": 85.5072463768116, "delta_vs_initial32k_first30_pp": 2.318840579710141, "initial32k100_same_subset": 84.82608695652173}, "demo_randomized": {"conditions": 20, "episodes": 600, "successes": 343, "rate": 57.166666666666664, "official_same_subset": 58.35, "gap_pp": -1.1833333333333371, "previous32k_same_subset": 60.166666666666664, "delta_vs_previous32k_pp": -3.0, "initial32k_first30_same_subset": 52.5, "delta_vs_initial32k_first30_pp": 4.666666666666664, "initial32k100_same_subset": 53.0}}
约1397/3000覆盖，43完整/9运行/48待测，33项之后增加10完整条件。当前43项73.57 vs32k同43项74.19（−0.62pp），官方同集合74.14（−0.57pp），阶段仍接近，Clean87.83 vs32k86.38、Random57.17 vs60.17。仅子集不外推全100。暂无新增infra错误（累计3保护重跑），柜子Random日志一度约198秒未更新，随后观察恢复step1…12，属官方expert candidate异常筛选后继续，不视为卡死而无谓重启。

近1h200.9/2h193.3条/h，剩1603条线性约8.0–8.3h；按32k同剩余任务历史工作量51.92进程小时、已完成任务用时比1.023校准，9路约5.90h，故当前给6–9h，约UTC15:30–18:30/北京时间23:30至次日02:30。与之前7–11h窗口基本衔接，非准确承诺。继续原标准队列，不更改模型/数据/渲染/预算。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T0930.json。


## 2026-10-26T09:51:46.399918+00:00：42960主评估45条件更新

{"all": {"conditions": 45, "episodes": 1350, "successes": 997, "rate": 73.85185185185185, "official_same_subset": 74.37777777777778, "gap_pp": -0.5259259259259323, "previous32k_same_subset": 74.8148148148148, "delta_vs_previous32k_pp": -0.9629629629629477, "initial32k_first30_same_subset": 70.44444444444444, "delta_vs_initial32k_first30_pp": 3.4074074074074048, "initial32k100_same_subset": 70.37777777777778}, "demo_clean": {"conditions": 24, "episodes": 720, "successes": 633, "rate": 87.91666666666667, "official_same_subset": 87.95833333333333, "gap_pp": -0.04166666666665719, "previous32k_same_subset": 86.94444444444446, "delta_vs_previous32k_pp": 0.9722222222222143, "initial32k_first30_same_subset": 85.83333333333333, "delta_vs_initial32k_first30_pp": 2.083333333333343, "initial32k100_same_subset": 85.125}, "demo_randomized": {"conditions": 21, "episodes": 630, "successes": 364, "rate": 57.77777777777778, "official_same_subset": 58.857142857142854, "gap_pp": -1.0793650793650755, "previous32k_same_subset": 60.95238095238095, "delta_vs_previous32k_pp": -3.1746031746031704, "initial32k_first30_same_subset": 52.857142857142854, "delta_vs_initial32k_first30_pp": 4.9206349206349245, "initial32k100_same_subset": 53.523809523809526}}
1474/3000（49.1%），45完整/9运行/46待测；较上次1405条43条件增加69条及2完整条件。当前完整45项1350条997成功73.85，32k同集合74.81（−0.96pp），官方74.38（−0.53pp）；Clean87.92 vs32k86.94，Random57.78 vs60.95。阶段趋势维持Clean略高、Random较低，未完成全量不可比较32k全100项71.10。9路日志持续推进（最大取样日志年龄25s），无新增infra错误，累计3次保护重跑。近期1h182/2h192.5条/h，余1526条线性8.39/7.93h，前次按历史任务估计更短，预计UTC15:30–18:30区间仍合理但非承诺。继续原标准队列，不调整预算/成功判据或训练。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T0951.json。


## 2026-10-26T13:02:39.364423+00:00：42960主评估73条件阶段

{"all": {"conditions": 73, "episodes": 2190, "successes": 1588, "rate": 72.51141552511416, "official_same_subset": 71.83561643835617, "gap_pp": 0.6757990867579906, "previous32k_same_subset": 73.8812785388128, "delta_vs_previous32k_pp": -1.3698630136986338, "initial32k_first30_same_subset": 69.68036529680364, "delta_vs_initial32k_first30_pp": 2.8310502283105166, "initial32k100_same_subset": 69.04109589041096}, "demo_clean": {"conditions": 37, "episodes": 1110, "successes": 1007, "rate": 90.72072072072072, "official_same_subset": 90.16216216216216, "gap_pp": 0.5585585585585591, "previous32k_same_subset": 89.45945945945947, "delta_vs_previous32k_pp": 1.2612612612612537, "initial32k_first30_same_subset": 89.0990990990991, "delta_vs_initial32k_first30_pp": 1.621621621621614, "initial32k100_same_subset": 88.37837837837837}, "demo_randomized": {"conditions": 36, "episodes": 1080, "successes": 581, "rate": 53.7962962962963, "official_same_subset": 53.0, "gap_pp": 0.7962962962962976, "previous32k_same_subset": 57.870370370370374, "delta_vs_previous32k_pp": -4.074074074074076, "initial32k_first30_same_subset": 49.72222222222222, "delta_vs_initial32k_first30_pp": 4.074074074074076, "initial32k100_same_subset": 49.166666666666664}}
约2311/3000（77.0%）、73完整/9运行/18待测，暂无新增infra错误（累计3保护中断后重测）。当前同73项72.51 vs32k73.88（−1.37pp），官方71.84（+0.68pp）；Clean90.72 vs32k89.46，Random53.80 vs57.87（−4.07pp）。阶段趋势为Clean稍好、Random较低，不能提前称最终42960整体优于32k，也不能与32k全量71.10混比。近1h249.5/2h274.6条/h，剩689线性2.76/2.51h；历史32k剩余同任务校准2.32h，考虑任务尾部与资源不确定性给3–4h，即UTC16–17/北京时间次日00–01。各活跃日志年龄0–2s，未见卡死；继续原标准队列，不修改训练、预算或成功判据。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T1302.json。


## 2026-10-26T13:41:08.011296+00:00：42960主评估77条件进度

{"all": {"conditions": 77, "episodes": 2310, "successes": 1684, "rate": 72.9004329004329, "official_same_subset": 72.1948051948052, "gap_pp": 0.7056277056277054, "previous32k_same_subset": 74.32900432900433, "delta_vs_previous32k_pp": -1.4285714285714306, "initial32k_first30_same_subset": 70.21645021645021, "delta_vs_initial32k_first30_pp": 2.6839826839826912, "initial32k100_same_subset": 69.74025974025975}, "demo_clean": {"conditions": 40, "episodes": 1200, "successes": 1083, "rate": 90.25, "official_same_subset": 89.725, "gap_pp": 0.5250000000000057, "previous32k_same_subset": 89.41666666666667, "delta_vs_previous32k_pp": 0.8333333333333286, "initial32k_first30_same_subset": 88.83333333333334, "delta_vs_initial32k_first30_pp": 1.4166666666666572, "initial32k100_same_subset": 88.475}, "demo_randomized": {"conditions": 37, "episodes": 1110, "successes": 601, "rate": 54.14414414414414, "official_same_subset": 53.24324324324324, "gap_pp": 0.9009009009009006, "previous32k_same_subset": 58.01801801801801, "delta_vs_previous32k_pp": -3.873873873873869, "initial32k_first30_same_subset": 50.09009009009009, "delta_vs_initial32k_first30_pp": 4.054054054054056, "initial32k100_same_subset": 49.486486486486484}}
约2428/3000（80.9%）、77完整/9运行/14待测，无新增infra异常，活跃日志年龄0–23秒。完整同77项72.90 vs32k74.33（−1.43pp），官方72.19（+0.71pp）；Clean90.25略好于32k89.42、Random54.14低于32k58.02，阶段模式延续但尚非全100最终。余约572条，近期15min189条/h线性3.03h，尾部调度/400步失败预算波动，预计约2.5–3.5h，UTC16–17附近窗口仍合理，非确定承诺。继续原标准评估，不为加速修改成功判据或预算。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T1341.json。


## 2026-10-26T14:29:32.303737+00:00：42960尾段评估进度

{"utc": "2026-10-26T14:29:32.303737+00:00", "observed_episodes": 2644, "condition_counts": {"complete": 85, "running": 8, "queued": 7}, "summary": {"all": {"conditions": 85, "episodes": 2550, "successes": 1833, "rate": 71.88235294117648, "previous32k": 72.98039215686273, "official": 70.96470588235294}, "demo_clean": {"conditions": 43, "episodes": 1290, "successes": 1170, "rate": 90.69767441860465, "previous32k": 89.53488372093024, "official": 90.0}, "demo_randomized": {"conditions": 42, "episodes": 1260, "successes": 663, "rate": 52.61904761904762, "previous32k": 56.03174603174604, "official": 51.476190476190474}}}
已接近全量，实时state比30秒周期比较报表多完成1条件，故本次直接按同一state完整条件重算SR与32k/官方，不混用84和85条件均值。无新增infra异常；剩余均400步预算，当前吞吐短窗约273/h、线性约1.3h，但排队尾部/低成功率任务可拉长，预计约1.5–2.5h（UTC16–17附近/北京时间次日00–01）。仍非最终全100条件结果，继续原评估不改成功判据。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T1429.json。


## 2026-10-26T16:27:21.620648+00:00：42960仅剩最后两条件

{"utc": "2026-10-26T16:26:47.198857+00:00", "status": "running", "scope": "30episode trend; not standard100", "observed_episodes": 2996, "observed_successes": 2099, "executed_rollouts_including_retries": 3013, "executed_successes_including_retries": 2111, "completed_conditions": 98, "planned_episodes": 3000, "active_simulators": 2, "errors": 3, "episodes_per_hour_estimate": 52.21711816274544, "linear_remaining_hours": 0.07660323167458559, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
活跃[{"task": "place_phone_stand", "mode": "demo_randomized", "counts": ["6", "29"]}, {"task": "turn_switch", "mode": "demo_clean", "counts": ["15", "28"]}]
98完整同条件70.71 vs32k71.84、官方69.67；此数不代表最终全100，末两项较难。最近2994条2098成功时最终全部3000成功率数学范围69.93–70.13%，约70.0，仅作尾段边界不冒充已完成结果。无新infra异常，无排队；各log持续动作推进，预计约5–15min含收尾原生验证，实际以最终文件为准。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/progress_snapshot_20261026T1627.json。


## 2026-10-26T16:38:09.124443+00:00：full-backward42960 30条趋势队列终态

{"utc": "2026-10-26T16:38:09.124443+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 2100, "executed_rollouts_including_retries": 3017, "executed_successes_including_retries": 2112, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 3, "episodes_per_hour_estimate": 28.184769874013202, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


## 2026-10-26T16:39:43.522783+00:00：最终42960全100条件完成并复验

{"all": {"conditions": 100, "episodes": 3000, "successes": 2100, "rate": 70.0, "official": 69.04, "fullback32k": 71.1, "isolation24k": 68.2, "fullback24k": 66.13333333333333, "initial32k_first30": 66.66666666666667}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1349, "rate": 89.93333333333334, "official": 89.36, "fullback32k": 89.0, "isolation24k": 87.13333333333334, "fullback24k": 85.8, "initial32k_first30": 87.8}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 751, "rate": 50.06666666666667, "official": 48.72, "fullback32k": 53.2, "isolation24k": 49.26666666666667, "fullback24k": 46.46666666666667, "initial32k_first30": 45.53333333333333}}
100×30=3000条2100成功70.00%，结束2026-10-26T16:37:31.486438+00:00、耗时15.4077h。100份native exit0/实际分母/成功数/seed递增全部复验通过，无最终failed；3次保护重跑，中断partial不混正式SR。Clean1349/1500=89.93，Random751/1500=50.07；对32k整体−1.10pp，Clean+0.93、Random−3.13；对官方整体+0.96pp。当前完整试验32k总体更好，不单据此证明过拟合或warmup单因素因果。完整50任务表与审计/remote-home/jinminghao/OpenWAM/docs/ROBOTWIN_FULL_BACKWARD42960_30EP_FINAL_RESULTS_20261026.md及/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/full_backward42960_4090_all100_30ep_20261026T010703Z/final_independent_audit_20261026.json。保留全部结果，后续配对/扩样本按用户决定。


### 2026-10-26T17:11:32.954706+00:00：36k与heads-only42960双评测准备及显存限制

用户授权同时启动：36k四份L20模型+4090仿真，heads42960两至三份L20模型+L20仿真，各100条件×30不存视频。两权重源/独立RAM副本SHA通过，36k GPU0四端口真实动作验收通过；两组新rollout仍0。旧42960完整70.00%已保存，仅其7份服务停止。外部作业随后占用奇数卡，当前仅4张能安全部署完整模型，不可声称6份已启动，不杀未知进程。已请求资源分配偏好，待答复；保留已启动一份。具体证据与待启动项见docs/ROBOTWIN_36K_HEADSONLY42960_DUAL_EVAL_20261026.md及resource_allocation_pending.json。原生协议与near/EEF未解边界继续保留；heads仿真L20和历史4090对比标注硬件差异。


### 2026-10-26T18:12:27.212988+00:00：用户确认36k与heads42960各两份，已启动部署和自动评测队列

{"fullbackward36000": {"model_gpus": [0, 2], "model_status": "loading_and_validating", "requested_models": 2, "eval_root": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward36000_4090_all100_30ep_20261026T170539Z", "sha256": "7c67c7f7f622f5446a804509a756945ed3e467e0742c65f0c10072c37161b0a2", "episodes_per_condition": 30, "total_conditions": 100, "no_video": true}, "headsonly42960": {"model_gpus": [4, 6], "model_status": "loading_and_validating", "requested_models": 2, "eval_root": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_l20_all100_30ep_20261026T170539Z", "sha256": "e4c8c2d41a7f12902dd5ca5dbd807b2ea8b1ad982909433514d9ddaf916b1f35", "episodes_per_condition": 30, "total_conditions": 100, "no_video": true}}
36k复用GPU0已验收服务、新增GPU2；heads42960新增GPU4/6。四模型全部保留Sidecar，cache开compile关，各自统计与配置，12独立session/组；权重SHA前次已验。模型monitor和两组start_after_ready均实际运行，36k新端口reverse SSH已启动并预检远端端口空闲。此记录时新增模型仍加载，尚未宣称仿真/rollout开始。L20 native仅1/3/4/5/6/7且10240MiB最低启动空闲、7680+2048预算，4090按7680+1024入场；有保护的额外进程，不停止未知外部负载。heads在L20 vs父模型4090的硬件差异、near/EEF回放等未解边界继续标注。详见docs/ROBOTWIN_36K_HEADSONLY42960_DUAL_EVAL_20261026.md。


### 2026-10-26T18:23:09.782771+00:00：36k/heads-only42960各两份已通过验收并实际rollout

{"fullbackward36000": {"status": "running", "started_utc": "2026-10-26T18:16:46.022898+00:00", "models": [0, 2], "endpoints": 12, "active_simulators": 9, "observed_episodes": 14, "observed_successes": 14, "completed_conditions": 0, "errors": 0, "model_denoise_timing_estimate": {"0": {"samples": 40, "median_seconds": 0.671817341507976, "p95_seconds": 0.7385524372230429}, "2": {"samples": 55, "median_seconds": 0.6720430107526881, "p95_seconds": 0.7479431563201198}}, "output": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward36000_4090_all100_30ep_20261026T170539Z", "first_rollout_acceptance": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward36000_4090_all100_30ep_20261026T170539Z/first_rollout_acceptance.json"}, "headsonly42960": {"status": "running", "started_utc": "2026-10-26T18:16:56.454446+00:00", "models": [4, 6], "endpoints": 12, "active_simulators": 7, "observed_episodes": 5, "observed_successes": 5, "completed_conditions": 0, "errors": 0, "model_denoise_timing_estimate": {"4": {"samples": 19, "median_seconds": 0.6839945280437757, "p95_seconds": 0.7616146230007615}, "6": {"samples": 11, "median_seconds": 0.6872852233676976, "p95_seconds": 0.7042253521126761}}, "output": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_l20_all100_30ep_20261026T170539Z", "first_rollout_acceptance": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_l20_all100_30ep_20261026T170539Z/first_rollout_acceptance.json"}}
分配等待已解除；每组12端口，当前9路RTX+7路L20，两个原生队列均running，首批成功rollout及渲染亲和性通过。只读生成估计中位0.67–0.69s、初始p95约0.70–0.74s，没有超时/infra错误；初步未见模型供给不足，非端到端/稳态吞吐证明，不把整卡外部占用归因模型、不把短任务partial当整体SR。每15秒只读observer已运行，未来看长任务/完整30条吞吐与等待；heads与父模型的L20/4090硬件差异、near/EEF待回放边界继续保留。完整证据docs/ROBOTWIN_36K_HEADSONLY42960_DUAL_EVAL_20261026.md。


## 2026-10-27T01:58:46.254363+00:00：headsonly42960 30条趋势队列终态

{"utc": "2026-10-27T01:58:46.254363+00:00", "status": "interrupted", "scope": "30episode trend; not standard100", "observed_episodes": 444, "observed_successes": 320, "executed_rollouts_including_retries": 444, "executed_successes_including_retries": 320, "completed_conditions": 10, "planned_episodes": 3000, "active_simulators": 0, "errors": 0, "episodes_per_hour_estimate": 60.48474564508595, "linear_remaining_hours": 42.258588884512584, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_l20_all100_30ep_20261026T170539Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


### 2026-10-27T02:07:15.223668+00:00：用户停止heads-only并将36k扩至五副本/4090十二路

heads完整10条件246/300=82.00%（官方81.10、父模型82.67），含partial444条320成功；保存独立user_stop归档/逐条件CSV和docs/ROBOTWIN_HEADSONLY42960_PAUSED_RESULTS_20261027.md。停止的仅其核验身份的11仿真、两模型和容量监督。36k新增GPU1/4/6，与原0/2合计五份，源SHA及跨副本动作验证同原配置，新增12端口验收不reset原运行会话，总24slots。4090由9路增为12路；handover验收27完整条件逐项结果不变、9原native PID仍活、100条件唯一、错误0。V4复用旧父进程实际exit/run.json接续原9路，旧新调度分开文件/锁，冻结旧新分配而保留在途，全部排空才停旧父进程并解锁；不中断rollout，不计partial正式SR。新增路有独立显存监督和预算。原生协议/训练/数据/全局核心源未改；近裁剪/EEF回放、硬件对照非因果等边界继续保留，未称副本数与吞吐线性。详见专用双评测文档。


### 2026-10-27T10:08:51.300547+00:00：用户授权36k完成后自动接续heads42960，监督已就绪

用户明确确认43960指此前42960。监督PID3397012每15秒检查36k，当前97/100；只有100原生结果复验通过才释放其5份模型并在L20按实时>=26000MiB尽量部署heads、最多8×3sessions，所有通过动作验收后4090启动剩余90条件。旧10完整L20条件246/300通过重新验收并保留；144旧partial独立历史不拼分母，90在4090完整重测，最终混合硬件须标注。GPU4/6既往多sim峰值风险已纳入新静态峰值预算/限流/监督，不能称已永久解决。训练/数据/全局核心不动、无下载、原生标准/不存视频/eager+cache保持。监督和准备路径/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z；docs/ROBOTWIN_HEADSONLY42960_RESUME_AFTER36K_20261027.md。此刻仅准备与等待，不宣称新评测已开始；真实触发结果后自动记日志/最终报告。


### 2026-10-27T10:39:29.559770+00:00：36k全部完成、重新验收并触发heads-only续测

{"all": {"conditions": 100, "episodes": 3000, "successes": 2108, "rate": 70.26666666666667, "official": 69.04, "rate32k": 71.10000000000002, "delta_official_pp": 1.2266666666666595, "delta32k_pp": -0.833333333333357}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1340, "rate": 89.33333333333333, "official": 89.36, "rate32k": 88.99999999999999, "delta_official_pp": -0.026666666666670835, "delta32k_pp": 0.3333333333333428}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 768, "rate": 51.2, "official": 48.72, "rate32k": 53.19999999999998, "delta_official_pp": 2.480000000000004, "delta32k_pp": -1.9999999999999787}}
100份真实native exit0/30条记录验收通过，2次显存保护partial不并最终SR；完整表docs/ROBOTWIN_FULLBACKWARD36000_30EP_FINAL_RESULTS_20261027.md。仅此通过后停止36k自有模型并接续heads42960，不影响其他训练/数据/服务。


## 2026-10-27T10:39:36.234168+00:00：fullbackward36000 30条趋势队列终态

{"utc": "2026-10-27T10:39:36.234168+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 2108, "executed_rollouts_including_retries": 3011, "executed_successes_including_retries": 2116, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 2, "episodes_per_hour_estimate": 48.09077600345773, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward36000_4090_all100_30ep_20261026T170539Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


### 2026-10-27T12:39:45.214803+00:00：36k全部完成、重新验收并触发heads-only续测

{"all": {"conditions": 100, "episodes": 3000, "successes": 2108, "rate": 70.26666666666667, "official": 69.04, "rate32k": 71.10000000000002, "delta_official_pp": 1.2266666666666595, "delta32k_pp": -0.833333333333357}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1340, "rate": 89.33333333333333, "official": 89.36, "rate32k": 88.99999999999999, "delta_official_pp": -0.026666666666670835, "delta32k_pp": 0.3333333333333428}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 768, "rate": 51.2, "official": 48.72, "rate32k": 53.19999999999998, "delta_official_pp": 2.480000000000004, "delta32k_pp": -1.9999999999999787}}
100份真实native exit0/30条记录验收通过，2次显存保护partial不并最终SR；完整表docs/ROBOTWIN_FULLBACKWARD36000_30EP_FINAL_RESULTS_20261027.md。仅此通过后停止36k自有模型并接续heads42960，不影响其他训练/数据/服务。


### 2026-10-27T12:40:43.147903+00:00：自动接续回收竞态修复并真实恢复

36k于10:39:13完成100条件3000条、2108成功70.2667%，Clean1340/1500=89.3333、Random768/1500=51.20；独立native重验通过，对官方+1.2267pp、对32k−0.8333pp。原自动接续10:39:29在停止GPU0 launcher后、再检查其child时遇进程退出过渡cmdline为空，身份断言使脚本退出，heads未按预期启动；不能把这两小时称为评测时间。原错误日志和脚本已独立保留，36k结果与heads原10条件不受影响。

现修正stop_owned：对空cmdline退出过渡重读/幂等处理；对非空不匹配仍拒绝，使用pidfd固定进程身份后发SIGTERM，避免PID复用误停。当前Python未提供os.pidfd_open，按本机x86_64内核头文件434/424使用内核接口，原生21项真实子进程退出/重复停止/错误身份不发信号检查通过。恢复PID3404251已重新核验全部36k结果，身份正确的其余4份旧模型已停止，进入heads权重RAM哈希与重新查显存阶段。只修本实验接续脚本，不改模型/评测成功判据/数据，不停止其他工作负载。每轮后续以auto_transition_state/模型验收/原生rollout为准，不预称已运行。


### 2026-10-27T12:50:01.295121+00:00：36k验收后heads42960已自动接续

{"models": [1, 2, 4, 5, 6, 7], "slots": 18, "root": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z"}
旧10个L20完整条件保留，余90在4090重新完整30条，历史partial独立保留不拼最终分母。总结果为混合硬件，文档明确标注。完整Sidecar/cache开compile关，官方seed/成功/预算/RT/不存视频不变。


### 2026-10-27T12:50:54.827815+00:00：heads42960接续已恢复至真实4090队列运行

{"utc": "2026-10-27T12:50:54.827815+00:00", "status": "running", "model_gpus": [1, 2, 4, 5, 6, 7], "endpoints": 18, "active_simulators": 7, "carried_complete_conditions": 10, "remaining_conditions": 90, "infra_errors": 0, "new_native_started": true, "new_native_action_or_episode_evidence": "pending initial scene loading"}
旧服务回收退出竞态修复已经实际通过：其余36k服务已停、不误停任何未知负载；六份heads同权重重复/跨副本/在线和4090端口验收通过，监控切至新current。原10完整条件逐份复验不变，90全新完整重测、旧144 partial独立保留。新7路实际native PID已记录，但此时不宣称新episode终态；GPU6双路只在本轮静态19771MiB≥2×7680+3072预算且有额外进程保护时启用，其他卡未知负载导致不足预算不强塞。故先前自动接续失败已修复至部署/进程启动，新原生动作验收仍由observer继续；比较混合硬件和near/EEF未解项继续保留。


### 2026-10-27T13:18:23.716541+00:00：32k Randomized失败分层与随机因素归因边界

已核对full-backward32k全100条件及1500条Randomized日志，798成功/702失败均达到动作预算未满足条件，最终非程序崩溃。Clean89→Random53.2，12个Clean≥80且Random≤40任务贡献255失败。敏感任务涉及姿态对齐/双臂交接/小目标关系放置；分类是任务需求而非已观测失败阶段。官方Randomized同时启用最多10干扰、unseen墙桌纹理、灯光/2%动态灯光、桌高[-3cm,0]，头相机位移0；不能拆出各因素失败份额。已查训练源50场景中QR4型/杯10型/订书机7型/手机及支架/微波炉均覆盖task选择集合，因此这5任务不宜简单归为未见目标型号；非全部任务资产覆盖证明。原评测未保存每seed场景元数据/视频，干扰vs外观vs几何因果仍未解决，需固定场景因子对照；相同seed不自动保证配对。报告docs/ROBOTWIN_FULLBACKWARD32K_RANDOMIZED_FAILURE_ANALYSIS_20261027.md，原始结果不改，运行中heads42960不改，不额外启GPU实验。


### 2026-10-27T17:32:09.022804+00:00：heads42960与full-backward32k同条件对照

{"all": {"conditions": 16, "episodes_each": 480, "successes42960": 350, "successes32k": 352, "rate42960": 72.91666666666667, "rate32k": 73.33333333333333, "delta_pp": -0.4166666666666667}, "demo_clean": {"conditions": 9, "episodes_each": 270, "successes42960": 240, "successes32k": 235, "rate42960": 88.88888888888889, "rate32k": 87.03703703703704, "delta_pp": 1.8518518518518519}, "demo_randomized": {"conditions": 7, "episodes_each": 210, "successes42960": 110, "successes32k": 117, "rate42960": 52.38095238095238, "rate32k": 55.714285714285715, "delta_pp": -3.3333333333333335}}
当前整体近似持平，Clean略高、Randomized略低；不能据此称整体训练提升或退化已确定，保留10条件L20/其他4090与30条样本边界。逐条件docs/ROBOTWIN_HEADSONLY42960_VS_FULLBACK32K_MATCHED_20261027.md；仅新增分析，不改运行中评测。


### 2026-10-28T01:44:35.033449+00:00：heads42960续测62完整条件复核

{"all": {"conditions": 62, "episodes_each": 1860, "rate42960": 74.19354838709677, "rate32k": 74.89247311827957, "delta_pp": -0.6989247311827957}, "demo_clean": {"conditions": 33, "episodes_each": 990, "rate42960": 90.0, "rate32k": 89.29292929292929, "delta_pp": 0.7070707070707071}, "demo_randomized": {"conditions": 29, "episodes_each": 870, "rate42960": 56.206896551724135, "rate32k": 58.50574712643678, "delta_pp": -2.2988505747126435}}
完整62条件1380/1860=74.19%，官方同条件74.26（−0.06pp），修改前42960同条件73.66（+0.54pp），fullback32k74.89（−0.70pp）；Random对原42960+1.72pp，对32k−2.30pp。整体覆盖约1965/3000，7路持续、基础设施错误0。最终仍有10L20/90RTX混合硬件及30条样本边界，未作完整100条件结论。


### 2026-10-28T02:39:15.513060+00:00：按用户提示利用4090 GPU1/4余量，各加一路仿真

新增前GPU1空闲约16.7GiB、GPU4约15.3GiB，各原有1路；近30min最小空闲GPU1为5526MiB（有外部负载波动），GPU4为14434MiB。故只各加1路到2路，不盲目开3路；现场preflight两卡均>=11000MiB，guard接续新增需>=7680+2048+1024=10752MiB。总仿真7→9，新增place_a2b_left Clean在GPU1、Randomized在GPU4；实际native PID/正确渲染亲和性已记录，此时尚场景初始化不宣称新episode已终态。原7任务逐一PID相同或已完整结束，100条件唯一、错误0；L20六模型/18端口与原生30条/不存视频/标准判据保持。

为防两个策略写入器竞争，只替换CPU容量监督，不重启模型/仿真/dispatcher。最小扩展原resume分支，使已active GPU6的2路保护原样保留，并把满足现场峰值余量的新GPU1/4加入监测。原代码/config/status/policy/process均备份到/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z/gpu14_extra_trial_20261028T023634Z；当前active_caps={6:2,1:2,4:2}。低于2048MiB或渲染buffer失败会恢复该卡上限1并仅停最新本实验额外进程；中断partial不拼正式SR。单路/双路历史风险未永久解决，需继续观察完整episode峰值；尤其GPU1外部作业恢复占用时应自动退回，不以当前瞬时空闲继续叠加。


### 2026-10-28T02:43:20.142818+00:00：4090GPU5初始禁用上限随资源释放恢复一条

用户追问GPU1/4/5/6为何仍有空闲。已确认1/4新增路进入动作执行、6两路常态运行；5原启动自由3453MiB，初始cap0未随外部资源释放自动更新，当前8849MiB且30min稳定。以既有原生单路预算7680+1024=8704MiB准入恢复GPU5一条place_a2b_right Randomized，总9→10。对zero-native卡复用原标准首次进程门槛；已有仿真卡扩增仍保留10752MiB门槛，未改变模型/原生协议或全局预算。

CPU监督单写入器原样保留6/1/4 active，再加入5 cap1（original0），低于2048MiB会退回0并只停本实验新native，首次峰值仍需观察。新增GPU5已真实PID启动，但仍初始化，未称满episode稳定；原9个任务PID不变或自然完整结束，100条件唯一、错误0。记录/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z/gpu5_extra_trial_20261028T024206Z，现1=2/4=2/5=1/6=2。尚余显存是固定上限与场景峰值留量的结果，不一概称还在加载；GPU1/4第三路待首条完整rollout/峰值检验及外部占用波动评估，不盲目占满。


### 2026-10-28T04:10:29.792364+00:00：用户授权当前heads后32k每条件补70，队列已运行

目标full-backward32k source2a74859c…，原100条件×30=3000条2133成功保留，按每条件最后accepted seed+1接原生70（7000新条）形成10000条100/条件。6模型/当前9仿真安全目标切换时刷新，GPU5新额外进程曾触发2032MiB保护，保持cap0不盲目恢复。队列监督PID3459612，只在heads真实complete及100份结果重验后切换；当前heads继续，不提前分GPU。新进程内seed适配不改官方全局source，100条件CPU和真实分母helper联合检查通过，实际native70和终态100seed互斥检查待运行。

新发现关键口径：eval_policy.py把test_num传给generate_episode_descriptions作为候选指令上限，原30+70与native100指令池可能不同；这也适用于历史30条趋势结果的官方对比限制。已向用户说明并提供严格新100 vs按原补70选项；未收到更改前按用户明确补70排队，报告标分段扩展100条、不称严格官方100逐输入等价。若选严格100需完整重测，不把沉默当额外10000预算批准。详见docs/ROBOTWIN_FULLBACKWARD32K_COMPLETE100_QUEUE_20261028.md，/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward32000_supplement70_4090_20261028T035728Z。


### 2026-10-28T06:06:30.789307+00:00：heads42960全部完成、重新验收并触发32k分段补评

{"all": {"conditions": 100, "episodes": 3000, "successes": 2111, "rate": 70.36666666666666, "official": 69.04, "rate32k": 71.10000000000002, "delta_official_pp": 1.3266666666666538, "delta32k_pp": -0.7333333333333627}, "demo_clean": {"conditions": 50, "episodes": 1500, "successes": 1351, "rate": 90.06666666666666, "official": 89.36, "rate32k": 88.99999999999999, "delta_official_pp": 0.7066666666666634, "delta32k_pp": 1.066666666666677}, "demo_randomized": {"conditions": 50, "episodes": 1500, "successes": 760, "rate": 50.666666666666664, "official": 48.72, "rate32k": 53.19999999999998, "delta_official_pp": 1.9466666666666654, "delta32k_pp": -2.5333333333333172}}
100份真实native exit0/30条记录验收通过，2次显存保护partial不并最终SR；完整表docs/ROBOTWIN_HEADSONLY42960_30EP_FINAL_RESULTS_20261028.md。仅此通过后停止heads42960自有模型并接续32k，不影响其他训练/数据/服务。


## 2026-10-28T06:06:53.055989+00:00：headsonly42960 30条趋势队列终态

{"utc": "2026-10-28T06:06:53.055989+00:00", "status": "complete", "scope": "30episode trend; not standard100", "observed_episodes": 3000, "observed_successes": 2111, "executed_rollouts_including_retries": 3003, "executed_successes_including_retries": 2112, "completed_conditions": 100, "planned_episodes": 3000, "active_simulators": 0, "errors": 1, "episodes_per_hour_estimate": 44.34983922773122, "linear_remaining_hours": 0.0, "note": "linear ETA excludes task-mix correction; current short-task coverage is biased"}
证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/headsonly42960_4090_resume_all100_30ep_20261027T100232Z；完整率按30实际分母，不与旧实验拼episodes；详见专用LIVE。


### 2026-10-28T06:14:47.649445+00:00：heads结束验收后32k补70已真实启动

{"models": [1, 2, 4, 5, 6, 7], "slots": 18, "root": "/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward32000_supplement70_4090_20261028T035728Z"}
保持原每条件30条，分别从最后accepted seed+1补70，最终合并100唯一seed；不重复从100000跑70、不将旧SR外推100。目标6副本9并发受当前安全余量约束；GPU5既有失败上限0不盲目恢复。官方test_num也限制候选指令池，分段30+70与native100指令上限不同，报告明确标注；训练/数据/原生专家和成功判据/RT/动作预算、不存视频保持。


### 2026-10-28T06:53:32.244020+00:00：heads最终70.37%，32k补70真实接续运行

heads于06:06:24完成100条件3000条2111成功70.3667%，Clean1351/1500=90.0667，Random760/1500=50.6667；对官方+1.3267pp、对原fullback42960+0.3667pp、对fullback32k30条基准−0.7333pp。保留10L20+90RTX混合硬件及30条指令池口径。独立100份验收通过后自动回收自有六服务；32k六份/18端口全部通过旧canonical和4090真实动作验收，06:14:47续测70队列已真实运行，9路。

当前补测56/7000，保留原3000后累计3056/10000；未满70的条件不计完整100条SR。实际9路日志均已完成首个episode且候选seed起点证据正确，已接受seed大于原last且无重叠；例如put_bottles_dustbin Clean100040后从100041接受，Random100045后从100046接受，open_microwave Clean从候选100040继续但专家排除后首接受100041。非所有整数都必须接受；候选延续与专家筛选均保留。基础设施错误0，分段指令上限30/70不同于native100的既有边界继续注明。


### 2026-10-28T07:04:02.664856+00:00：四checkpoint统一30条口径汇总

[{"experiment": "Full-backward", "checkpoint_step": "32k", "clean_rate": 89.0, "randomized_rate": 53.2, "overall_rate": 71.1, "overall_successes": 2133}, {"experiment": "Full-backward", "checkpoint_step": "36k", "clean_rate": 89.33333333333333, "randomized_rate": 51.2, "overall_rate": 70.26666666666667, "overall_successes": 2108}, {"experiment": "Full-backward", "checkpoint_step": "42960", "clean_rate": 89.93333333333334, "randomized_rate": 50.06666666666667, "overall_rate": 70.0, "overall_successes": 2100}, {"experiment": "Heads-only（from40k）", "checkpoint_step": "42960", "clean_rate": 90.06666666666666, "randomized_rate": 50.666666666666664, "overall_rate": 70.36666666666666, "overall_successes": 2111}]
全部3000条完整结果，未混入正在运行的32k补70；32k整体/Random当前数值最好，heads对原42960+0.37pp仅11条，不称显著提升，保留10L20混合硬件及30/100指令池/样本边界。汇总docs/ROBOTWIN_32K_36K_42960_HEADSONLY_SUMMARY_20261028.md和同名CSV/JSON。


### 2026-10-28T07:12:54.875389+00:00：32k补70对齐官方候选指令100的方案检验（待确认）

真实官方生成器12组输入/RNG固定的CPU检查通过：新增70可只将候选生成上限固定100，文本及随机数状态与官方100生成相同；实际episode数仍70，seed续接和旧30保持。但原30上限30无法追溯修正，不称全100逐输入等价。当前尚无条件满70，建议归档未完整补测后独立新队列重跑，复用6服务，避免热改/混池。该评测输入逻辑变更按AGENTS2待用户确认，本轮只读分析和派生文档，未改运行中adapter/配置/进程；near/EEF/严格配对等其他边界保留。详见docs/ROBOTWIN_32K_SUPPLEMENT_INSTRUCTION_POOL100_ALIGNMENT_20261028.md。


### 2026-10-28T08:22:30.450959+00:00：用户选择保持当前32k分段协议，扩至11路并监测吞吐

用户明确“先按照当前这个来”，故不实施待确认的新增70候选池100方案；当前原30池30＋补70池70/seed续接/70分母保持，差异影响大小未闭环量化，不据用户判断称已证明很小。L20仍六份32k模型、GPU1/2/4/5/6/7，每份3session合18端口，均ready/进程存活。

扩容前实际滚动吞吐15/30/60min分别100.63/98.36/99.17条/小时，全部只算新补测、不把原3000条当本轮吞吐。首批为1700/1500/1200步长预算，不能拿此100/h直接外推全部剩余任务。近30min显存最小空闲：GPU1=10482、GPU4=7551、GPU5=8849恒定、GPU6=8812MiB。按明确尽量并行授权，GPU1在>=10240MiB现场门槛下2→3，GPU5依原单路>=8704MiB门槛0→1，其他不加，总9→11。GPU5历史保护触发2032仅比2048阈值低16MiB、无实际OOM；本试验仅GPU5阈值1792MiB(1.75GiB)，其他2048，若仍低会回退0并保留partial/整70重跑，不改模型或动作判据。

只替换单个CPU容量监督，不重启服务/dispatcher/原9路。为支持GPU1两层额外进程，guard在内存低或renderer错误时3→2→1逐层退、每次只停最新自有extra，pending_stop在dispatcher记下退出前禁止重复信号/连砍；相应tier CPU回归通过。保留GPU4/6已有额外路保护。新增GPU1 stack_blocks_three Random及GPU5 stack_bowls_three Clean实际PID已启动并验证渲染亲和性，尚初始化无新完成episode，不称峰值已经证明稳定；原9任务PID相同或自然完成，100条件唯一、错误0。证据/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/fullbackward32000_supplement70_4090_20261028T035728Z/gpu1_gpu5_extra_trial_20261028T081709Z，原代码/config/status/policy/process完整备份。

后续CPU guard重启必须先查看rollback事件及实际当前cap，已回退cap需校正trial配置后再启动，不能因清理后瞬时空闲直接重新启用已失败的级别。GPU1第三路/GPU5单路的稳态与峰值仍待监测，不承诺9→11会线性增加吞吐；用现有progress_history和本次activation时间做15/30min后观察，任务组合不同不称严格对照因果。


### 2026-10-29T13:36:52.159886+00:00：32k完整100条补评终态

{"status": "complete", "summary": {"all": {"conditions": 100, "episodes": 10000, "successes": 7019, "rate": 70.19, "official_same_subset": 69.04, "gap_pp": 1.1499999999999915, "prefix30_same_subset": 71.10000000000002, "delta_vs_prefix30_pp": -0.910000000000025}, "demo_clean": {"conditions": 50, "episodes": 5000, "successes": 4401, "rate": 88.02, "official_same_subset": 89.36, "gap_pp": -1.3400000000000034, "prefix30_same_subset": 88.99999999999996, "delta_vs_prefix30_pp": -0.9799999999999613}, "demo_randomized": {"conditions": 50, "episodes": 5000, "successes": 2618, "rate": 52.36, "official_same_subset": 48.72, "gap_pp": 3.6400000000000006, "prefix30_same_subset": 53.19999999999998, "delta_vs_prefix30_pp": -0.8399999999999821}}}
原30+完整70逐条件实际结果与100唯一seed重新验收；失败partial不混正式分母，完整文档docs/ROBOTWIN_FULLBACKWARD32K_COMPLETE100_LIVE_20261028.md。


### 2026-10-30T01:49:43.382510+00:00：PatchWAM ramp100 step20000快速评测完成

100条件各30条、3000条全部原生复验通过，2093成功69.77%，Clean84.20%/Randomized55.33%；32k原30条71.10%/89.00%/53.20%，新变化−1.33/−4.80/+2.13pp。官方69.04%/89.36%/48.72%。训练预算不同和确切语言未冻结，不单独归因增强；无视频、2模型/9sim、完整Sidecar/eager+cache/chunk32。详见docs/ROBOTWIN_PATCHWAM_RAMP100_20000_FINAL_20261030.md；后续分析Clean回撤/Randomized收益，未自动切其它权重。

## 2026-11-02：Sidecar实现与训练/诊断完整留存

详见[完整说明](OPENWAM_SIDECAR_IMPLEMENTATION_EXPERIMENTS_AND_DIAGNOSTICS_20261102.md)，快照2026-11-02T15:13:07.306011+00:00。含原始32k起全任务/子集结果、最近完整10epoch与XA/三阶段配置、最高完整速测C2R5epoch75.13%和最佳额外10epoch21480的74.83%精确配方、18组训练离线及19组配对闭环、AllReset/WriteOff/AllOff机制区别、后续计划与论文证据边界。机器数据outputs/analysis/sidecar_full_training_summary_20261102/snapshot.json，附训练表CSV和380行诊断矩阵。

本次只读复核R10/R11/XA三组各100完成日志，前两组明确渲染错误0，XA的move_stapler_pad/Randomized1条件有OIDN标记（原13/30）待复测，历史72.60%保留为原始记录。无训练/模型/评估改动，不补造缺失结果；完整10条诊断尚未完成，所有阶段表分母明确。


2026-11-02：新增[19组干预源码审计](ROBOTWIN_19ARM_IMPLEMENTATION_AUDIT_20261102.md)。真实21480三个Write beta均非零；All-Reset固定隐空间残差L2约0.07830/0.04243/0.05642（CPU FP32公式与MHA验证），非动作米数。确认每tap ReadRefine后Write前reset；EA head输出仍在reset前计算。Off/WOff路径不同，既有2fixture动作exact0；cache近似可与干预交互，最终闭环机制结论仍待完整配对/复核。未修改在跑实验。


2026-11-03：两个评估均完成，详见[最终结果](ROBOTWIN_DIAGNOSTICS_AND_MANISKILL_FINAL_20261103.md)。RoboTwin19组3800有效条审计通过，Full77%、RelationReset81.5%、AllReset78.5%、SidecarOff77.5%，WriteOff80%与Off差5/200待同输入诊断；不作显著因果宣称。ManiSkill1600条1170成功73.125%，Clean73.625%/HardRandom72.625%，最弱place_sphere38.5%。


2026-11-03：用户授权Refine-Off完整50任务双域各30条及XA move_stapler_pad/Randomized30条修复，已按原cache/eager/no-video/native协议启动25路4090仿真；详见[启动记录](ROBOTWIN_REFINEOFF21480_FULL50_30EP_20261103.md)。原Full模型复用2份/XA新增1份，渲染错误attempt重试不计分，旧XA13/30保留，修正汇总单独生成。尚无完整30条条件成绩，不把partial当最终结果。


2026-11-03：用户授权PatchWAM ramp100最终42960完整50任务双域各30条速测，完整Sidecar，沿用cache/eager/no-video/native30配置，与Refine-Off收尾共存。后台已启动权重RAM拷贝/双端SHA阶段，计划首份GPU2/T5 GPU4，第二份仅复用已完成XA服务腾出的GPU0/T5 GPU3。详见ROBOTWIN_PATCHWAM_RAMP100_FINAL42960_30EP_20261103.md；当前尚不能把staging当真实仿真运行。


2026-11-03研究决策：[Sidecar与DiT4DiT v1/v2/v3对照及下一步](SIDECAR_NEXT_STEPS_DIT4DIT_V1_V2_V3_EVIDENCE_20261103.md)。已重算原始六任务summary：v1 Full80K234/300、Plan-only80K286/300、v2 Full299/300/no-plan292/300；v3对应同问题解决证据不足。Refine-Off98条件比同subsetFull+0.95pp，原10任务扩30条后+1pp，并非诊断+4pp稳定延续。主张保留已运行Grounding-guided Read，最多提案单因素Refine-Off短续训（未改core/未开训）；不重复实现已有结构、不承诺固定收益。新最终42960一份split/16路真实启动，配置查明2K冻结计入总10epoch，与1030额外10epoch预算不同。


2026-11-03T08:52:51.465494+00:00：已按用户要求安排Refine-Off完整结束后自动追加1–2份PatchWAM最终42960模型，现有1份之外目标总3份，复用T5分卡。新增服务ready后控制器接管已有仿真（不重置在跑episode），动态最多40独立会话；若仅1份成功则28。CPU退出状态/端口覆盖检查通过，实际扩容仍待Refine收尾。详见ROBOTWIN_PATCHWAM_RAMP100_FINAL42960_30EP_20261103.md。


2026-11-03T09:34:09.734681+00:00：Refine-Off完整速测2271/3000=75.70%，Clean89.40%、Randomized62%，比旧Full74.83%高0.87pp；final_native_render_audit_20261103.json复核101条件通过（含XA30）。新PatchWAM最终42960已扩3模型/40会话，当前27sim，14条件322/420=76.67%；早期子集不可与整套排名。扩容controller failed重试变量遗漏已修复，两条无效attempt重新排队，正常在跑sim无重置。


2026-11-03T14:06:42.837751+00:00：用户授权新PatchWAM42960补70条至每条件100。已创建独立队列并在4090启动16路初始化中，复用三模型/40会话；保留原native30，按末accepted seed+1继续官方专家筛70，合并要求100unique。根据旧队列仅8未完成/first-free端口顺序，补测使用后缀排除旧live端口，原30正常收尾不停止。端口隔离/seed唯一/原adapter覆盖CPU检查通过，实际首条70结果尚待；分段语言RNG/pool cap不等价单次native100已明确。详见ROBOTWIN_PATCHWAM_FINAL42960_SUPPLEMENT70_20261103.md。


2026-11-03T14:28:17.719593+00:00：[原21480补68条件与当前42960比较](ROBOTWIN_FULL21480_68_VS_PATCH42960_20261103.md)。68条件原30率82.99→100条83.15%；替换回原全套100条件等权混合估计74.83→74.94%，+0.11pp（尚非全套100条）。当前共同66条件新42960/30条83.89%，旧21480/30条84.55%，差-0.66pp；旧同66/100条84.82%，不能混预算作强结论。


2026-11-03 17:43 UTC：PatchWAM ramp100最终42960完整速测2286/3000=76.20%，C87.87/R64.53；比原Full74.83%高1.37pp（Clean-0.80/Rand+3.53），比Refine-Off75.70%高0.50pp。100条件native/log复核通过。补70完成14条件/980新增条，合并100条14条件83.64%（同subset原30为85.48%），25sim活动。部分subset不得当全套成绩。


2026-11-04：新增[19组诊断与近期5组完整速测/baseline汇总](ROBOTWIN_DIAG19_RECENT_RAPID_BASELINE_SUMMARY_20261104.md)，原始snapshot/3张CSV在outputs/analysis/sidecar19_and_recent_rapid_summary_20261104。官方Issue46在线复核89.36/48.72/69.04；新42960全套76.20%，Refine-Off75.70%，XA渲染修正72.53%。本地无Sidecar baseline只10任务67.70%，同任务原Full/新42960均72.83%、Refine-Off71.67%；不混任务覆盖/条数/训练预算作结构因果。新42960补100完成71条件77.70%对同subset30条77.70%基本持平，非全套最终。


2026-11-04T02:22:18.706205+00:00：按用户澄清新增[仅完整50任务速测与100条汇总](ROBOTWIN_COMPLETE50_RAPID_AND_100EP_SUMMARY_20261104.md)，排除19组诊断、10任务baseline与68/71条件补测部分结果。近期5组速测+FB32k30条参考，已完成100条含Original Sidecar32k66.48%、FB32k70.19%、官方69.04%。同FB32k SHA的30→100从71.10→70.19，−0.91pp；不将阶段补测当全套。


2026-11-04T04:12:48.588619+00:00：用户授权恢复原Full21480剩32Randomized条件×70（2240新增条）。已核对原68完整条件和136日志无渲染标记、32前30seed与原速测一致，独立新根full21480_remaining32_supp70_20261104，旧数据/partial不覆盖。首份split主GPU1/T5 GPU4正在加载，旧Full canonical通过后启动；当新42960完整100条结束后自动追加第二份3/6，原32调度动态端口扩容。详见ROBOTWIN_ORIGINAL21480_REMAINING32_RECOVERY_20261104.md；当前未声称真实仿真已启动。


2026-11-04T04:14:19.304917+00:00：原Full21480剩32×70恢复实际启动：1/4 split通过原canonical动作验证，远端9路仿真已派发，无controller异常，继续自动补位；当前42960同时14路，未停止。最终报告将用旧68+新32完整100条件/10000条，第二份模型待42960完整审计完成后接续。

2026-11-04：新增[Piper21952独立标准评测框架](ROBOTWIN_PIPER21952_EVAL_FRAMEWORK_20261104.md)。从真实归档manifest选择35任务；双Piper间距.6、20D实际EEF/80D mask与checkpoint统计契约核对通过，原生专家筛seed/RT/成功/预算不改，默认无视频，复用现有cache/eager/chunk加速。修复archive手工三视图与部署默认single-view不匹配，仅在Piper专用配置显式multiview/layout；两真实首帧与训练reader逐像素一致，8项CPU回归及35×2×30 plan通过。GPU2/T53固定输入有限32×20/重复动作一致；GPU5原生click_bell Clean1/1(40步)、Randomized1/1(34步)，原生/渲染/分母/无视频审计通过。Aloha默认SHA未变；模型两会话保留，未启动35任务全量，2/2不外推总体SR。历史mplib采集与当前official curobo差异仍保留。

2026-11-04追加：Piper首轮GPU服务发现saved config缺multiview字段导致错误single-view，0有效闭环条，已排除并停止该Piper试验。专用deploy显式multiview=true/reader同款三视图layout；两真实episode的实际ObsPreprocessor对PreparedSimDataset首帧像素maxabs0，证据multiview_canvas_check.json及专用手册。没有修改共享server/模型/Aloha；正确multiview小试重新加载中，尚未形成Piper成功率。


2026-11-04T08:26:59.726141+00:00：保存[Aloha补70速度诊断](ROBOTWIN_ALOHA_SUPPLEMENT_SLOWDOWN_AUDIT_20261104.md)。五样本动作执行占约72–80%，RPC约5–8%；Patch累计失败尝试内已记录4108条、Full535条未计分，重复重跑是实质损耗；有68/70遇OIDN OOM整组重跑实证。当前全部未完条件均已启动。只读审计，不改协议或正在运行的任务；失败根因/episode级严格恢复仍未解决。


2026-11-04T09:01:19.408176+00:00：Aloha按episode恢复已上线，真实Original21480 place_a2b_left保留68、只补2，native70=36/70、exit0/原始分母/100唯一seed/源前缀SHA独立通过；新journal仅2条。四次接管避免约101条额外重复，其他正常在跑任务/已完成结果不改。新增日志保存指令与Python RNG；历史legacy边界保持，不宣称旧语言逐字连续。详见ROBOTWIN_ALOHA_EPISODE_RESUME_20261104.md和outputs/analysis/aloha_episode_resume_20261104/live_recovery_acceptance.json。


2026-11-04T09:40:47.026106+00:00：用户授权Patch42960完整100验收后接Piper21952全35任务×双域×100=7000。已挂queue_piper_after_patch100，计划2份L20模型/32独立会话、4090目标24路按8192MiB余量启动，不提前停Aloha；取消未执行的Full第二副本等待项但保留其现有评估。Piper显式三视图/无视频/官方协议，新增可选100条episode恢复与RNG记录，默认70恢复不变。当前仍等待Patch，不宣称新评测已开始；部署与完整7000结果待实际验证。见ROBOTWIN_PIPER21952_FULL100_AFTER_PATCH_20261104.md。


### 2026-11-04T09:43:12.121061+00:00：单臂ManiSkill20872真机HTTP临时分卡部署验收

按用户最终要求GPU6加载主体、GPU2加载T5，5901服务PID4157435保持运行；原模型/训练/接口和token保持，新增可选容量放置。真实archive push_cube/pick_cube/push重复三请求均32×10有限、重复maxabs0、原始输入输出记录核对通过，首次8.183s、后两次1.144/1.075s；25旧回归通过。结论仅为本次服务推理/记录可用，不是任务SR/硬件运动/稳态峰值。下一步沿用现场已验证client进行观测与预测核对。完整设置、分析、证据与重启命令见[MANISKILL20872_REAL_ROBOT_GPU26_DEPLOYMENT_20261104.md](MANISKILL20872_REAL_ROBOT_GPU26_DEPLOYMENT_20261104.md)。


2026-11-04T12:35:40.446865+00:00：两组Aloha各100条件/10000条已完整完成并独立审计通过：Patch42960 Clean88.02/Randomized64.02/综合76.02%，Original21480 Clean88.78/Randomized61.86/综合75.32%。相对各自30条速测为-0.18pp与+0.4867pp；Patch相对Full综合+0.70pp。Piper于10:40 UTC自动接续，两模型/23路仿真实际活跃；当前7/70条件700条完整验收，663成功=94.7143%，仅早期子集不可当35任务最终成功率。在跑批次另约1189条未最终验收。记录见piper21952_full100_after_patch_20261104/progress_snapshot_latest.json。


2026-11-04T12:49:19.503270+00:00：20872真机/仿真固定输入诊断完成，原服务保持。15次HTTP不执行机器人；同指令同EEF只换图像，32步位置RMS差23.69/25.70mm、末步35.98/41.56mm；训练同episode六窗口多数位置RMSE2.67–3.91mm，抓取附近80帧16.88mm/夹爪MAE.220，不能泛化为全训练拟合或SR。real0前下探已在预测中，重复一致；语言/视觉均有作用。视觉空间域差与抽样初始EEF偏离为候选，实际TCP/坐标/执行时序及command_estimate问题未解决，未更改模型/训练/client。详情docs/MANISKILL20872_REAL_VS_SIM_ACTION_DIAGNOSIS_20261104.md。


### 2026-11-04T13:32:51.597577+00:00：单臂action统一排查与闭环前缀诊断

用户要求将全部候选问题集中记录。新增docs/MANISKILL_REAL_ROBOT_ISSUE_CHECKLIST_20261104.md共20项，每项含优先级、证据程度、验证方法和未决状态；参考RobotWorkspace只读，未改现场或共享模型/训练/部署代码。全量16000轨迹/2687589状态确认real0超出place_sphere全部训练轨迹x/z范围且偏离初态；与全部训练初始朝向最近70.56°，但未归一化越界。真实训练复位EEF/四元数已保留，必须先确认真实base/TCP再使用。

同一训练scene的原生专家200步成功，front初始像素MAE0；当前HTTP模型按20Hz虚拟控制、300步预算，prefix1/4/8未抓住，16在228步、32在220步成功。单scene、训练集、仿真等待HTTP时暂停，不能外推真机或全任务SR。说明不能只归因sim-to-real环境差异，短前缀与模型闭环阶段推进也是直接候选。参考时序每点1s+sleep1.2s、夹爪后发；参考FK/IK可能混用arm-base和mobile-base（.2127,-.0021,.7766m偏移），现场版本未核验；IK失败回退/姿态误差漏检等仍未解决。TCP变换代数及203帧同q FK初检通过（约2mm位置差），不代表真实标定通过。详情docs/MANISKILL20872_POSE_CHUNK_ACTION_AUDIT_20261104.md和专用输出experiment_audit.json。原服务PID4157435仍ready，GPU5仿真已退出，无真机动作。


2026-11-04T14:35:17.659031+00:00：干净客户端离线验证：6新控制测试+7旧HTTP回归通过，参考FR3 URDF复位数值IK误差约1.96e-7m/5.65e-8rad。测试覆盖非identity底盘根帧、完整32点时间/夹爪事件、IK失败无部分发送、纯旋转误差、速度重定时/hold。限定软件与参考URDF，未驱动机器人；下一步将单文件复制到现场原Infer旁验证真实TF/TCP/控制器，见docs/MANISKILL_CLEAN_CLIENT_20261104.md。


2026-11-04T15:22:06.575759+00:00：用户最新0.1s/action真实严重抖动/绿色任务抓空。分析本地红/绿记录：绿组20chunk方向反转中位20次、路径92.67mm/净7.44mm，闭合/抬升预测存在；终点2–5mm不证明中途平滑。确认当前client仅positions、平均限速未保证速度连续，新增R21–R24；没有修改客户端/server。GPU5原生单训练scene七组视频：专家200步、正确模型20Hz220步/10Hz439步、错色438步、二值445步、命令估计445步、慢爪代理470步均成功；全部按20Hz物理采样，0.1s按笛卡尔目标保持两步，不是ROS effort/JTC复现。模型实际TCP二阶差分中位1.008mm vs专家.136mm，固有粗糙度存在。仅该scene，不外推SR；真实球3D/TCP/连续关节反馈仍缺，不能唯一归因外参/控制器。视频帧/SHA/日志/模型身份验收见outputs/analysis/maniskill20872_jitter_20261104/final_audit.json及docs/MANISKILL20872_JITTER_AND_VIDEO_DIAGNOSIS_20261104.md，仿真均已退出，模型服务仍ready。


## 2026-11-05T05:03:22+00:00：ReLAC论文叙事与已有结果冻结（只读分析，无新模型实验）

用户要求研究现有实现/数据/经验并按指定CVPR2027模板写首版论文。新增 `docs/RELAC_PAPER_STORY_AND_EVIDENCE_20261105_CN.md` 和 `papers/relac_cvpr2027/`，包含正文/补充材料、实际结果矢量图、图表设计、逐条件CSV与来源SHA。原模板12文件完整保留，活动cvpr.sty/BST逐字节一致。

直接重算：旧Full21480全100条件10000条7532成功=75.32%（Clean88.78/Random61.86）；最终appearance+ramp42960为7602/10000=76.02%（88.02/64.02）。ManiSkill四worker1600唯一ID重算1170成功=73.125%（589/800 Clean、581/800 HardRandom），与summary各任务一致。旧68/71条件阶段高分不再代表全套。

最终42960 Refine-Off的100个最终有效attempt已独立检查run exit0、原生30条分母/成功率、seed唯一及渲染错误日志，2264/3000=75.4667%（Clean88.6667/Random62.2667）；相对同权重Full30的76.20%，综合-.7333pp、Random-2.2667pp。旧21480 Refine-Off则+.8667pp，不能普遍主张关Refine改善。该文件审计不补回历史语言/RNG严格配对；小差值无多训练seed显著性保证。

当前Summary无显式progress，Plan仅8/16/32的moving+局部单位方向；Grounding角色为每臂Object/Goal。Guided Read已实现但没有本次冻结的闭环分数，不能归属76.02%。最新抖动/精度记录、legacy midtrain缺失槽增强、achieved/commanded差别及near-plane问题均保留边界。未修改模型/训练/数据/部署、未启停作业或操作硬件。

下一步：完成相同增强/预算的Vanilla、同容量无EA、EA-only和guided对照；独立manifest确认，再做目标真机0/5/10/20示范成对评估。真实任务SR/Piper完整套/显式progress等未取得证据处保留TBD。详细分析与源路径以上述新文档及 `evidence/results_snapshot.json` 为准。


### 2026-11-05T05:22:17.998328+00:00：ManiSkill20872去噪/数值精度/训练阶段抖动归因完成

同原录像场景、同7原观测/5真机快照、八任务96 train+48 test窗口，10/20/30步×BF16/FP32动作累积936配对及52局部探针完成；16k/20k/20872同48窗口×10/20步288比较完成。16000条/2671589训练动作全部扫描，144训练/部署拼图/状态/提示词/帧与mask契约一致。原始同批GT粗糙度均值train.3104/test.3035mm；预测10/20/30步train5.7004/4.2764/4.7949、test5.7929/4.2192/4.7754mm。20步高频改善约25/27%，整体位置RMSE变化区间跨1，30未再改善。

确认全局stats+BF16绝对action的x/z格点2.707/2.919mm；末步FP32在此前状态/网络预测完全相同时使8 train探针粗糙度均值6.1046→4.4906mm，同scene实际TCP1.1221→.8985mm且成功。纯专家量化对照.5069→.7006mm，两组成功，证明精度因素但不宣称根治。训练16000→20872时默认10步train定位10.3543→7.2091mm、test17.6180→16.4574mm；粗糙度6.1782→5.8076、5.9265→5.9261mm，区间均跨1。20步训练推进有6.4/10.2%粗糙度收益；不能称继续训练无效，也未证明额外epoch可根治。25个闭合变化窗口中位误差1action、部分3–8步；RoboTwin已有静止右臂预测也有回摆，成功不等于无噪声。

final_audit全14项通过、11视频完整、原12基线/最终96动作逐元素复现。原5901服务PID118631/GPU6+2/10步BF16已恢复、token文件和原落盘逻辑保持，恢复2输入逐元素一致；未改共享模型/训练/server源码、未训练新epoch/未执行真机。下一步独立可选末步精度+连续轨迹验收，再明确恢复点/LR做+1epoch受控对照；抓空仍需物体3D/TCP及中途反馈。完整报告[MANISKILL20872_DENOISE_TRAINING_JITTER_DIAGNOSIS_20261105.md](MANISKILL20872_DENOISE_TRAINING_JITTER_DIAGNOSIS_20261105.md)，证据outputs/analysis/maniskill20872_denoise_precision_20261105/。


### 2026-11-05 Piper21952评估按用户要求结束

67/70完整条件6700条，Clean87.3824%、Randomized86.7879%、综合87.0896%。stack_bowls_three两域专家规划筛seed过慢（Clean8/10、Randomized45/63），put_bottles_dustbin Randomized初始化066_vinegar不稳定（0条）；三个缺失条件不补零、部分73条不混入完整平均。专用调度、两仿真及两模型已停止，日志和36段可解码录像保留，Sidecar-Off继续。停止快照及原因见docs/ROBOTWIN_PIPER21952_FULL100_AFTER_PATCH_20261104.md用户结束章节。后续不再自动补测。


### 2026-11-05T08:37:54.748489+00:00：Piper21952/Aloha42960训练输入动作诊断完成

按用户要求对齐ManiSkill指标，各10条实际训练轨迹、每轨迹8窗口、10/20/30步、seed42/BF16/Full/cache关闭，共480次32×20生成、960臂窗口。Piper读archive，Aloha回到实际Clean-50 EARSIGLite reader；160输入状态/指令/标签与三模式一致检查通过，62视频验收。原Piper4失败case目录无逐步action/状态轨迹，新视频明确离线专家图像+预测/GT曲线、8窗口拼接，不是闭环rollout或新SR。

全物理臂均值：Piper10/20/30位置误差8.569/8.374/8.524mm、高频误差1.761/1.490/1.542mm；Aloha4.257/4.235/4.376mm与1.090/.856/.957mm。ManiSkill对应HF1.890/1.403/1.548mm。三者20步更平稳、30未再改善。近静止GT窗口Piper60/Aloha68个，20步目标粗糙度3.565/2.256mm，RoboTwin同样有残余回摆；反转次数不可单独排序，Aloha幅度小但反转更多。训练源/归一化/任务与budget不同，不把差异唯一归因epoch；阶段optimizer更新10436/10976/21480，不是epoch1/2/10倍计算。

仅outputs/analysis独立脚本和文档，原模型/训练/数据/server未改，5901不操作。GPU1余量变化后仅退出自有CPU预加载，Piper/Aloha顺序复用GPU3/4，最终两模型正常退出；其他作业保持。旧失败归因仍需带观测/action/执行反馈重跑；ManiSkill追加epoch收益需受控续训。完整报告docs/ROBOTWIN_TWO_CHECKPOINT_ACTION_JITTER_20261105.md，全部数据outputs/analysis/robotwin_two_ckpt_jitter_20261105/。


### 2026-11-05T09:38:28.114546+00:00：官方发布Alpha10740完整动作/接口诊断完成

用户指定assets/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random，实际文件checkpoint_step_10740.safetensors，SHA2cab63b550ff45a52fbde4adc40ee2bdb7d4bafe5fa0dd6879e41e22ca2ff95f与发布验收一致。原版joint_self_attn、无Sidecar，复用上轮Aloha同10轨迹/80窗口、BF16/seed42/CFG1/cache/compile关闭、32点、10/20/30步。因2026-10-16已记载官方默认xyzw数组解释与本地wxyz重排区别，分别保留两种接口：共480生成、960臂窗口、66视频完整验收，160输入合同/同源图像与XYZ/夹爪/文本一致检查通过。

原版配套数组解释下10/20/30位置误差5.963/5.812/5.906mm、旋转.866/.844/.857度、高频1.136/.838/.921mm；20步更平稳、30未再改善。同Aloha20步4.235mm/.523度/.856mm高频比较，官方拟合稍差、高频同量级；不能纯归因模块或epoch。官方68近静止GT臂窗口20步粗糙度2.101mm、HF.689mm，说明原版也有残余回摆。

直接套本地物理重排的官方探针20步为26.744mm/29.545度，不能当默认官方成绩；此对照定位的是检查点与接口配套差异，不是证明官方训练错，也不是本地三套训练错。本地Aloha Lite重排、Piper离线准备6D、Mani独立pose转换当前均未发现该顺序混用。min/max完全一致也不证明旋转编码一致（旋转stats固定±1）。官方实际原训练数据逐条来源仍未提供，不将兼容性结果冒充原生成功率/真实TCP验收。

新脚本仅outputs/analysis/official_alpha_jitter_20261105；原默认部署/训练/数据不改，GPU3/4顺序复用，两个自有临时worker均已退出，其他作业不动。主结果summary_legacy.json；summary.json明确为物理重排探针；final_audit通过。完整报告docs/OFFICIAL_ALPHA10740_ACTION_JITTER_20261105.md与VIDEO_INDEX_ALL.md。后续本地方案保持已核验的配套链路，训练充分性仍需受控续训，执行/near-plane/实际接触问题继续未决。


### 2026-11-05T14:26:43.743978+00:00：Piper21952真机服务5901已完成（GPU4单卡）

用户明确先实际单卡尝试，失败才分卡。GPU4首次因另一临时16.25GiB进程占用OOM；临时进程退出后单卡权重加载成功，但本次staged验收误读压缩H5图片导致退出，已留证。最终正式Flask适配器直接启动PID213374，独立HTTP验收按训练decode_rgb解码，4次真实归档观测全部通过，32×20有限、同输入重复逐元素一致，原图/JSON/NPY与网络返回一致，11个分析记录文件完整；已有6项接口回归通过。GPU4验收后进程24536MiB约23.96GiB，非allocator峰值；热身后约1.0–1.25s。原API token不变，5901旧ManiSkill已停止替换，其他作业不动。

部署适配器仅增强逐请求原图/模型拼图/状态/归一化80维状态/任务文本/完整32行action/时间戳/record_id及失败记录，并提供可选min-free-gib（此次0、旧默认35），不改模型、10步BF16/CFG1、训练、数据或客户端动作协议。单卡能否部署以实际结果判断，不因过大经验门槛自动分卡。未进行机器人运动，不能将预测chunk当实际执行日志；TCP/相机外参/实测夹爪/时间轴和模型高频误差仍待现场对照。下一步真实双臂客户端用5901和原token采集执行反馈，与record_id配对。报告docs/PIPER21952_REAL_ROBOT_GPU4_DEPLOYMENT_20261105.md；证据outputs/real_robot/piper21952_flask/acceptance.json、memory_after_acceptance.json、inference_records/。


### 2026-11-05T15:51:14.814129+00:00：Piper真机已失能，坐标与低速动作离线诊断完成

用户现场授权固定动作及双臂低速复位，已实际完成；随后用户明确离场要求失能，左右六轴enable均false，未断电/急停，后续仅离线。失能后Z回落约4cm，不能沿用零位状态。原ROS mode0/auto_enablefalse仅反馈，无活跃模型控制循环；未来失能仍须当次确认。

确认原identity工具配置与训练SAPIEN joint6框架差Ry(-90°)。109帧实证固定关系，扩至10任务320姿态：原朝向误差约90°；零位固定平移/固定工具几何不能全轨迹对齐，最大约20mm。新增无硬件依赖kinematic_frames.py，经实测关节→simFK→训练EEF，位置最大.000377mm/旋转.000061°，160个3°局部GT IK中135通过（非SR）。2589真实反馈FK位置均值.0735/max.617mm，动态CAN不同步保留。模型/训练/原Kai0/原client主程序未改，新模块未接入模型实际执行，错误输入的2轮现场推理未下发。

真机/仿真限位不同，部分训练姿态J6>120°不能直接复制；本条place_container_plate在限位范围但J5接近上限。零位腕部J4/J6平行、近奇异，离线模型小EEF目标也可对应46°/72°关节变化，必须同时门控EEF和关节增量。宽范围IK只分析、不执行；当前严格残差和单初值非全局可达性证明。明天需接入专用1%低速后端、复位后新图只推理、首1–2目标有界检查，不能沿用原100% PosCmd驱动或直接整32行执行。报告docs/PIPER21952_REAL_ROBOT_FRAME_AND_MOTION_AUDIT_20261105.md，证据outputs/real_robot/piper21952_place_container_plate_20261105/。


### 2026-11-06 PatchWAM42960 Full20去噪完整速测

50任务双域各30条3000条完成及独立原生日志审计通过：Clean88.1333%、Randomized64.0667%、综合76.10%；同权重Full10为87.8667/64.5333/76.20%，20步净少3成功、综合-0.10pp，无支持提高去噪步数改善SR的证据。固定输入纯生成约1.7倍耗时，当前优先10步。端口恢复后全套约7h39m，约392条/h；初始端口失败空转不隐去。详见ROBOTWIN_PATCHWAM42960_FULL_DENOISE20_30EP_20261105.md。All-Token-Reset未启动。


### 2026-11-06 最佳PatchWAM42960 All-Token-Reset启动

用户授权完整50任务双域各30，10步/cache .99/max3/Eager/无视频保持。复用19组诊断的read_refine后全部15token置零，Write保留；部署两fixture48个tap调用实证零token但Write hidden残差RMS0.002029–0.002899，非动作单位，不等价Sidecar-Off。实际跨机wire及32端口检查通过，21路4090仿真初始化，完整结果待。详见ROBOTWIN_PATCHWAM42960_ALLTOKENSRESET_30EP_20261106.md。


### 2026-11-06T03:51:57.828793+00:00：Piper平滑客户端离线完成，等待新运动授权

用户已明确停止移动，下一次移动先请求确认；当前无运动控制进程，双臂保持使能，不自动失能/断电/急停。已参考指定Kai0 smoothing脚本及真机文档30Hz控制/2Hz推理/50步/100%SDK。新增独立smooth客户端与无硬件轨迹模块，模型IO保持：10组EEF20位级一致、2组同图/状态/prompt的32×20输出位级一致。原模型/训练/server/normalizer/图像与提示词不改。

修正旧bounded逐帧截断带来43.27mm均值/130.73mm最大跟随误差的问题：完整32点提前IK规划，后台网络/IK与30Hz控制分开，模式只设置一次，关节Gaussian/五次边界过渡、速度加速度jerk重定时；实际跟随落后时共同暂停手臂/夹爪时钟而非推进掉后续点。14CPU回归和10真实保存chunk完整离线回放通过，真机--help/--replay通过且hardware_connected=false。默认控制30Hz、动作时间轴名义10Hz、SDK20%、关节25°/s/100°/s²/2000°/s³、线速.10m/s；这些是待现场验证配置，不是已测正常速度。保留原预测，执行规划目标误差默认<=3mm/2°，可收紧；这不是修改模型输入/原始输出。完整chunk模式不保证2Hz换块，latency裁剪不照搬24。

尚未跑新版真机；禁止在用户确认前运行--execute、使能/复位/运动。实际电机跟随、碰撞/接触/抓取及平滑效果仍待单chunk验证，不把离线规划10/10当SR。源文件、参数、命令、证据见docs/PIPER21952_REAL_ROBOT_SMOOTH_CLIENT_20261106.md与outputs/real_robot/piper21952_smooth_client_20261106/。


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


### 2026-11-06T07:16:16.381009+00:00：Piper部署/自测简明操作交接

按用户要求新增benchmarks/real_robot/piper/README.md（21952/GPU4/5901与公网37217）、client_repo/RUN_PIPER.md（ROS/相机环境、状态/使能/零位复位、shadow/完整chunk测试、停止/失能与日志）。旧README保留并添加历史入口提示，旧12000/5902脚本不作为当前启动方式。真机~/client_repo/RUN_PIPER.md及配套脚本同步，原README先备份。

新增显式arm_power.py status/enable/disable，仅所选操作发送相应使能/失能包，不发送运动/复位目标、不自动反向操作；3项假SDK测试通过，三动作分别验证无包或仅指定EnableArm/DisableArm。复用已实测reset_to_zero.py，只将日志目录改为logs/resets/每次时间戳；脚本不自动使能/失能。固定动作helper以实际真机版本归档，不启动其main。所有脚本AST解析通过，真机--help通过。模型与执行算法未改。

SSH已恢复连接；ROS master、三相机和mode0/auto_enablefalse反馈驱动进程仍存在；仅只读状态探测时CAN接口up但无新执行臂反馈，不能声称本轮测得使能状态或完整硬件链路正常。上次明确失能的12轴false记录仍是最后有反馈的状态。未发送使能/失能/复位/运动。实际相机启动需独立kai0_ros1+~/catkin_ws/devel环境，不能只source客户端activate.sh；已只读rospack验证相机/piper包和roslaunch路径。后续人员先供电并运行status，按手册现场操作；宽松阈值版仍待运动验收。


### 2026-11-06T12:56:41.078371+00:00：ROS启动权交接给现场用户

用户因重复启动报错，明确要求停止之前由助手启动的真机进程。已核对驱动DisableArm仅在enable_callback、无退出失能回调；对既有Piper roslaunch及roscore发送SIGINT，6个所属launch/master/rosout/双臂反馈进程全部退出。相机launcher此前已退出，本次未发现活跃相机进程。未发送任何使能/失能/运动指令，GPU模型服务未操作。真机日志~/client_repo/logs/ros_stop_handoff_20261106.json。后续由用户按RUN_PIPER.md自行启动ROS/相机/驱动；勿继续沿用“旧ROS仍运行”的历史描述。


### 2026-11-06T13:05:48.697079+00:00：操作员复位起始偏差误拒绝修正（未执行运动）

用户手动reset_to_zero报left measured joints outside physical limits。读取真机logs/resets/20261106_210208/reset_events.jsonl：左q=[.173,-2.005,1.782,.527,17.535,.432]，右[0,-2.086,1.045,.393,21.202,.419]，两臂全部enabletrue、ctrl_mode0、arm_status0/err_code0。只读status核验数值同日志，未发送动作。旧复位把URDF标称J2>=0/J3<=0当作实测起点只能偏差0.1°的硬条件，因此失能下垂后约2°偏差被误拒绝；原脚本在模式握手/目标发送之前退出。

新增纯CPU reset_joint_plan.reset_start：允许起始偏出标称界限最多3°，仅首目标投影至合法边界，后续从合法起点以原quintic轨迹回零；原始实测q不修改，超过3°详细报关节/上下界/偏差并拒绝。不放宽输出关节限位，不修改推理/模型坐标。当前记录对应左最大2.005°/右2.086°初始修正，真实URDF FK预估首目标位移8.6876/4.5125mm；这是一段有限小修正，不声称连续轨迹的首命令等于越界实测值。所有输出目标均在标称范围，SDK20%和原30Hz/限速保持；需现场由用户运行复位验证，尚未执行此修正版运动。

纯CPU回归8通过（5复位起点/路径/大偏差拒绝+3生命周期假SDK），真机两文件仅AST语法解析通过、没有执行main。旧脚本备份于210208记录目录；reset_to_zero.py/reset_joint_plan.py与RUN_PIPER.md已同步真机。复位日志现在包含起点边界修正deg/mm及范围。当前机器人使能状态来自用户手动enable，勿沿用历史“已失能”的描述；后续仍由用户自己复位/测试/失能，本轮仅远程读取与代码同步。


### 2026-11-06T13:14:12.946628+00:00：用户要求复位提速（只同步脚本）

只读最新reset日志已见两臂六轴0、err_code0的reset_complete，先前3°起点容差修正版已由用户实际运行成功，此项复位起点误拒绝在该姿态范围得到实证解决。按用户要求仅将reset_to_zero.py最短轨迹10→3秒、关节路径限速15→30°/s、末端路径限速.08→.16m/s、SDK20→40%；五次平滑/30Hz/跟随暂停/零位到达确认/起点3°修正保持。SDK参数与reset_plan记录一致。小幅回零计划最短3秒，大幅由路径延长且实际可因跟随暂停更久；不影响推理动作频率或模型输入输出。

本机与真机脚本/RUN_PIPER.md已同步，旧版备份scripts/reset_to_zero_before_speedup_20261106.py；真机仅AST解析通过，未远程执行脚本、未发运动或使能失能指令。新版提速参数尚待用户现场验收，不能把旧低速成功当新版实测。源码SHA256 47f81a55cb591bee7c3bfb6e09202030cbc2bebb0e5f2e2cefa722570395ba00。


### 2026-11-06T13:52:46.628748+00:00：用户现场IK残差误拒绝与5mm/5°验收阈值

用户报告full target IK rejected(3.289mm/1.960deg);no rows dropped。读取~/client_repo/logs/manual/20261106_210735_execute/client.log，最新错误确为Row4 arm0；读取最后request与当前actions_0.npy，用相同真/仿URDF与q=全零/实测gripper做纯CPU离线规划精确复现。默认3mm/2°内部留5%余量，IK实际需<2.85mm/1.9°且solver_success，故两个残差都未通过。这是客户端可执行近似轨迹验收阈值，不是Piper硬件故障；不能据此断言预测错误/训练不足、或证明目标不可达（数值求解/关节限位/奇异均可能相关）。

用户授权提高阈值后改CLI与build_trajectory默认为5mm/5°，内部IK4.75mm/4.75°，错误信息显示实际IK阈值。对同一原始32行actions重放完整规划通过：最大平滑knot误差4.962251mm/1.477334°，规划1.1406秒，轨迹11.471943秒，关节max速度23.8972°/s、加速度87.7037°/s²、jerk1910.1753°/s³。原始action数组不修改、不丢行；放宽的是执行规划近似精度，不修改模型输入/输出/训练/服务器。FK反馈10mm/10°与此为两个独立参数，运动限速/关节限位保留。5mm近似是用户选择的精度折中，离线通过不保证精细接触/抓取成功。

15项完整chunk控制CPU回归通过（tests.log）；真机仅导入检查CLI/planner默认均5/5，不运行main、不连SDK或发送动作。代码及RUN_PIPER.md已同步，旧两源文件before_5mm5deg备份保留。证据本目录request.json/actions_0.npy/simulation_piper.urdf/comparison.json/两版回放轨迹。日志目录存在76request/57chunk_complete且轮次多次从0重启、动作文件被覆盖，不能直接当单次试验统计；本次仅用最后request与当前action0精确复现保证配对。今后每次启动重新定义带时间戳RUN_DIR避免覆盖。用户现场继续操作，本轮没有远程执行机器人动作。


2026-11-06 14:46 UTC：All-Token-Reset全部100条件3000条完成且原生日志独立复核通过（exit0、完整30条、30唯一seed、计数一致、无指定renderer错误），2260成功=75.3333%；Clean1330/1500=88.6667%，Randomized930/1500=62.00%。Full10为76.20%（87.8667/64.5333），综合-0.8667pp、Clean+0.80pp、Randomized-2.5333pp。没有整体提升证据；Write-Off75.1333%仅少6条成功，AllReset与Off差异不能据不严格配对的小差值作确定因果。PlanReset另99条件2251/2970=75.7912%，最后cabinet随机域19/30待完成，不混入本最终成绩。证据final_independent_audit.json。


### 2026-11-06 Grounding-guided15000标准Full10评测启动

源包43ed6312…77b8f9再次RAM完整校验，15000optimizer/30000micro中间权重，关键模型源码与训练快照一致。两副本完整Sidecar，guided strength0.5/mix0.5，三tap真实调用及固定输入/跨副本/真实wire/32端口身份通过；4090已启动22路初始化，目标50任务双域各30，共3000。10步/cache .99 max3/Eager/sync32/no video，与近期Full10对齐。尚无新SR；预算及旧GAS实现不同，不直接归因机制。详见ROBOTWIN_GROUNDING_GUIDED15000_FULL10_30EP_20261106.md。


### 2026-11-07 Grounding最终21480启动

用户允许baseline98条件收尾同时并行。最终Grounding21480optimizer/42960micro（另预热2000）完整包SHA815a49bb…326a8ba核验，两副本Full10/指导read0.5/mix0.5、重复/跨副本/wire/32端口通过；20路4090仿真初始化，目标3000条无视频。Grounding15000完整3000最终76.9667%（Clean89.9333/Random64）；baseline仍部分，最终模型新SR待。详见ROBOTWIN_GROUNDING_GUIDED21480_FULL10_30EP_20261107.md。


### 2026-11-07 Grounding逐任务趋势分析

共同96条件：Grounding15k77.5347%、最终21k76.6319%、baseline21k75.9028%。15k→21k34提高/40下降/22相同，净少26次；最大5下降项共少27，其余91净多1，说明净损失集中但不是可剔除项。最终对baseline净多21，microwave Clean单项多13，其他95净多8；不能称普遍提升。baseline15k仍排队，待同训练步趋势检验，当前不足确诊过拟合。详见ROBOTWIN_GROUNDING_CHECKPOINT_TRENDS_20261107.md。


### 2026-11-07 baseline10000替换15000并立即启动

用户明确取消等待baseline15000，立即测试10000optimizer/20000micro。指定SHA4b0b21fc…758387及结构源校验通过，独立硬链接目录只含10000，原配套保持；两副本0/6、2/4完整无Sidecar Full10/10denoise/cache/Eager无视频、固定输入/跨副本/wire/32端口通过，21路4090仿真初始化覆盖8GPU。当前Grounding收尾保留，15000 queue终止取消。10000步更接近用户比较预算，但不凭step声称官方batch/数据/GAS等已全匹配。正式3000条结果待；详见ROBOTWIN_BASELINE_AUG10000_FULL10_30EP_20261107.md。


### 2026-11-07 Grounding10000 Full10立即并行启动

用户授权与baseline10000并行。源SHA b2cda94d…e6d5da3/24862363126bytes再核对，指定10000独立硬链接无新RAM缓存。只释放已完成Grounding21480闲置模型，baseline92条件收尾保持。两副本7/0和1/7的Full10、真实Guided三tap0.5/mix0.5、重复/跨副本/wire/32端口通过，13路4090新仿真初始化。目标3000条无视频；正式SR待。10000joint步数相同但Grounding额外预热/旧GAS/非逐输入配对限制保留。详见ROBOTWIN_GROUNDING_GUIDED10000_FULL10_30EP_20261107.md。


2026-11-08 07:18 UTC：baseline10000与Grounding10000均全部100条件3000条完成并独立原生日志审计通过。baseline10000：1323/1500 Clean88.20%、833/1500 Randomized55.5333%、2156/3000综合71.8667%；Grounding10000：1268/1500 Clean84.5333%、846/1500 Randomized56.40%、2114/3000综合70.4667%。同joint10000步Grounding综合-1.40pp，Clean-3.6667pp、Randomized+0.8667pp；不能据此把结构作用单独归因，Grounding预热/旧GAS/历史语言与有效seed非严格配对仍存在。新Grounding21480补70已于00:22 UTC接续，65/100条件4550新增条完整，合并同65条件6500条4976成功76.5538%；同条件原30为77.0769%，差-0.5231pp，非全套最终。24路活动，11queued，活动批次另632条，不混入完整100条平均。下一步继续补齐并汇总完整10000。


## 2026-11-09T08:46:13.502536+00:00：Grounding15000完整补测最终完成

2026-11-09 08:40:58 UTC，100/100条件、10000/10000条，final_independent_audit passed；真实native前缀/尾部、RNG恢复来源、100唯一seed及renderer错误核验通过。Clean4447/5000=88.94%，Randomized3190/5000=63.80%，总7637/10000=76.37%。原30条2309/3000=76.9667%，变化-0.5967pp（Clean-0.9933、Randomized-0.20pp）。98条件原30+70，dustbin/bigbin Randomized各独立修复版100，不能把全部变化只归因样本扩大或宣称一次连续native100逐输入相同。结果文件comparison.json/final_independent_audit.json归档，未替换旧30成绩。

08:44 UTC并行Baseline10000补测22running/78queued，已新增432条有效记录，尚无整条件完成70，不报全套SR；实时renderer失效中止和有效前缀恢复保持。Grounding21480最后修复dustbin read_prefix85/100、49成功，无新renderer错误，剩15条；bigbin已验收68/100，其余98条件保持，仍待完整100条件收尾。


### 2026-11-09T12:51:59.871129+00:00：按用户明确要求释放3份已完成模型及Piper真机服务

已停止Grounding21480两副本480539/480540、Grounding15000单卡副本542564，以及Piper21952 Flask213374（GPU4/5901）。保留最佳Guide15000副本542563/GPU6/63200–63215，当前Baseline10000两副本441012/441013（628xx）继续服务，不能按旧30条完成状态误杀。

逐PID/start_ticks/命令/进程组/无活跃连接核对后对4个独立进程组TERM，包含各33个Torch编译辅助进程，共136个进程退出；无须KILL，无目标遗留。确认保留3个主服务及监听仍存活。实测空闲显存合计增加98.66GiB：GPU0/1/2/4/7释放，GPU3/5/6未作此轮清理；其他用户/容器的GPU计算不操作，所以整卡利用率不一定下降。旧记录、权重、token文件及视频全部保留。详细计划和前后显存/结果在/remote-home/jinminghao/OpenWAM/outputs/maintenance/release_idle_eval_and_piper_20261109T125008Z。源评测目录和Piper服务目录已写service_release_20261109.json，后续不能复用已退出PID。旧CPU桥接/监控未在本次授权范围内清理。


## 2026-11-10T08:15:48.860770+00:00：新Guide速测与Baseline10000收尾已实际启动

两模型完整单卡加载成功：Baseline10000 GPU3/PID710226；新gradient-recovery15000 GPU0/PID710227，无split、未用GPU7。各固定2输入×2重复逐元素一致；Baseline保持与原10000 canonical一致，新Guide真实三tap/前序grounding/strength.5/mix.5及cache/denoise10检查通过。每模型16独立session，本机及4090两端endpoint身份与真实32×20动作wire验证通过。

08:14:54 UTC Baseline收尾controller4122538/report4122539；99条件保留，最后一项恢复原有效前缀82，只补18条。08:15:09 UTC新Guide controller4122749/report4122750开始，当前{'running': 16, 'queued': 84}；新仿真初始化中，不把固定fixture检查称任务成功。对两个run的常驻Popen父监督710027仍存活，记录真实退出码/信号、异常重载上限5次及每次独立目录；当前未发生新的模型退出事件。之前05:23退出的最终信号或宿主原因仍无证据，不能因本次恢复而称已经确定解决。

Baseline21480全部原权重/30速测/百条部分及755有效新前缀保留，其队列明确stopped_by_user；完整38条件2839/3800=74.7105%，部分755条519成功单列，不构成完整全50任务成绩。所有旧snapshot/result均未删除或混入新Guide结果。


### 2026-11-11T12:42:59.040080+00:00：新Piper21200真机shadow请求HTTP500（具体后端异常待Traceback）

真机最后shadow目录logs/manual/20261111_202944_shadow的error为http://210.45.70.21:47380/api/inference返回500，目录无actions/response；并非旧37217服务或IK/SHA错误。共享服务器记录outputs/real_robot/piper21200_grounding_guide_flask/inference_records/8a7e02f03e164ea2b17a3c137c3b030f含原始三图、request、model_input、normalized_state、prompt，error.json仅通用Inference failed/500。record_meta标明正确21200 SHA d2700d...c116、GPU7、后端PID43582；本机无该PID，实际运行在用户另一台GPU服务器。输入schema正确、20维state、Place the gray bowl onto the green plate.，尚无本请求成功action证据。旧execute/client.log的15.187° IK错误是旧历史，不能混作本次500根因。当前异常可能在模型生成/结果转换，但没有完整后端堆栈不得断言OOM/模型预测错误等具体原因。已向用户请求另一台GPU服务器启动终端中Inference failed后的完整Traceback；本轮只读，无新的HTTP推理、机器人动作、服务重启或阈值修改。


### 2026-11-11T12:58:28.526789+00:00：Piper21200 OOM归因与用户授权接替单臂服务（加载中）

用户提供完整异常：T5 attention softmax分配64MiB失败，79.25GiB卡仅余59.50MiB，本服务总23.95GiB/torch23.30GiB/reserved未分配156.79MiB。是模型文本编码尚未生成action时真实显存不足，不是IK或SHA/原始action错误；其余约55GiB为其他占用，未确认归属不停止。新serve_piper_flask失败记录增加exception_type/detail/traceback，启动器把终端输出tee到SERVER_LOG；原API错误返回不变。2项HTTP无GPU测试通过，原venv缺flask时应沿用outputs/real_robot/http_deps，不改环境安装。

用户授权替换本机ManiSkill旧服务。核对PID724797/startticks1988113319/命令后TERM退出（无需KILL），wrapper724796无重启逻辑，旧日志/状态保留，5901释放。GPU1/3回收旧policy/T5；GPU0仍供RoboTwin补测23路，GPU4–7高负载及无法确认归属的显存不动。新增Piper服务可选--split-text-encoder，默认单卡保持；复用benchmarks/real_robot/maniskill_split_placement.py原helper，把BF16 T5直接CPU→可见GPU1并对输入/输出转移，其他参数GPU0。此处物理GPU1为policy、物理GPU3为T5，模型权重/config/Guide .5混合.5/归一化/三图/EEF20/10步生成保持。

监督948536/模型948538，端口5901，stage=loading；输出outputs/real_robot/piper21200_grounding_guide_flask/split_gpu1_3_20261111。已启动固定真实失败输入的两次HTTP验收等待服务，尚未通过前不声称部署完成。测试只发HTTP，不发送机器人目标；没有使能、复位、运动或失能。模型新双卡源码已通过2项HTTP路径回归。后续验证ready/newSHA/placement、完整32×20、重复一致、每步IO记录、外网37217及真机读取health。当前远端另台GPU服务47380未操作，需真机切回本服务器37217。


### 2026-11-11T13:08:11.573693+00:00：本机分卡显存争用失败，改提供另一台GPU7/2启动器

本机新Piper948538于2026-11-11T13:02:01Z因真实OOM退出(returncode1)：主体放置时可见GPU0仅余267.81MiB，本进程已6.87GiB；停止ManiSkill后空出的GPU1/3在约7分钟CPU准备期间被多个外部NVML进程3512447/3513172/3517949等占用，NVML PID不在本容器可见进程表，未确认归属、未终止。不是初始释放未生效；初始释放后GPU1/3曾有23167/19813MiB可用，失败后仅约7/5GiB。本机5901目前无服务；旧ManiSkill已停，不声称Piper已完成替换。原失败日志保留，HTTP等待测试已终止，0模型轨迹执行。

用户明确保留GPU0补测；未停止补测或新增占用。为避免CPU准备后再次空间不足，新增可选--wait-for-capacity：CPU权重准备完成后按目标dtype逐参数统计主体/T5各自大小，加每卡2GiB运行余量，复用现有wait_for_capacity等待，才开始放置；不会反复加载权重。该等待功能仅部署层、默认不启用，不改模型数学。随后用户转为要求另一台机器物理GPU7放主体、GPU2放T5，故本机等待版监督只准备文件、没有启动，不存在自动恢复5901的新任务。

新增start_piper21200_split_flask.sh，默认MODEL_GPU_ID7/TEXT_GPU_ID2，导出CUDA_VISIBLE_DEVICES7,2，调用原启动器--split-text-encoder --wait-for-capacity；前者在进程内逻辑cuda0，后者cuda1。单卡脚本保留；新脚本bash语法和--help检查，不加载模型或发送动作。2项HTTP无GPU回归此前已过，本次GPU7/2实际验收由用户启动后进行，不把旧ManiSkill分卡成功当新Piper新设备对照。SERVER_LOG及逐请求error.json已保存完整堆栈，需新进程生效。


### 2026-11-11T15:05:12.533394+00:00：Kai0式滚动融合适配完成（未运动验收）

用户先要求研究Kai0平滑，明确允许滚动融合覆盖旧chunk剩余动作，并要求先备份再改。已在任何新平滑代码修改前建立benchmarks/real_robot/piper/backups/before_rolling_20261111T144126Z及真机~/client_repo/backups/同名目录，含当前server/model源码、checkpoint config、实际真机client及URDF，双SHA清单验证；不复制权重和token，旧live client SHA与备份一致。

从真机当前日志确认根因之一：最近35.27秒146次二值暂停/继续，计划加速度99.52°/s²而下发命令差分峰值1000.61°/s²（不是电机实测加速度）；chunk停稳后到新轨迹ready另约2.8–3.5秒。不是仅仅control_hz太低；控制节拍中位33.35ms。原目录混入26次启动，原图/action被同名覆盖；最后3请求按record_id和state/rawaction精确配对，不能把旧轮次当前文件当一一对应。任务Place the mouse onto Cyan mat.，原始左EEF相邻步最大30.7–39.6mm，模型/场景/目标理解问题仍未排除。

新增独立agilex_inference_openwam_temporal.py与rolling_trajectory.py，不覆盖baseline、不改Kai0/model/server。推理与spawn IK持续并行；在关节14维上旧未来轨迹与新轨迹以五次权重融合，按已执行路径秒数对齐延迟；夹爪/双臂共同时间轴。跟随门控改两级低通路径速率，避免二值冻结。分配动态余量：规划V*.6/A*.35/J*.35，融合验V*.8/A*.5/J*.5及笛卡尔限速，窗口默认1.5s不可行则加长，仍不可行保留旧轨迹并记录；不强行瞬跳，不自动失能。默认30Hz/action5Hz/SDK15%，pose精度10mm/10°保持现场设置；可mode full_chunk保留32步但用新平滑时钟，原脚本仍完整保留。完整32原始输出不修改，滚动执行本来允许部分覆盖，用户已明确授权。固定checkpoint SHA仍不拦截，只验20维/32步协议并记录身份。

最终22项CPU回归通过（16.28秒）；三组实际state20位级一致、rawactions不改，32行IK规划通过；两个保存chunk边界融合通过，各约3.1ms。相同保存参考/记录lag扰动回放，命令加速度峰值1000.61→110.93、P99 859.09→89.61°/s²；这是固定信号离线对照，不是闭环任务或实际电机效果。真机禁止全部运动/使能/失能API的guarded shadow通过95观测/29.54Hz/max年龄.19234秒，完整32步规划，无电机控制调用。当前未执行新版运动、复位或失能；下一次运动仍需用户新确认。

用户关心server差异：查Kai0 serve_policy/WebSocket包装器只转发policy.infer，主要平滑在client；Kai0是14维joint/50步/224CHW，不能复制其输入预处理/固定夹爪偏移到OpenWAM的EEF20/32步/384x320三图；当前训练输入/归一化/实测q→simFK/图像颜色和相机布局保持。旧Broken pipe日志无堆栈，可能人工终端中断但未唯一归因，不吞掉中断继续运动。详细文档docs/PIPER_KAI0_ROLLING_SMOOTHING_AUDIT_20261111.md，证据outputs/real_robot/piper_smoothing_audit_20261111，启动与回退RUN_PIPER_TEMPORAL.md，已同步真机。延迟裁剪基于规划时钟仍属控制近似、动态跟随/接触/对象目标与实际成功率待现场验收。


### 2026-11-11T15:25:36.853779+00:00：用户现场反馈滚动融合可能过强（只读分析，未改代码）

用户已自行测试新版，反馈shake/stack更准但反复、夹取后难进入lift。读取真机logs/temporal/20261111_230921_execute的独立run：stack run_20261111T151546919043Z采用rolling/30Hz/action5Hz/SDK15/初始blend1.5s/clocktau.3；7次成功融合窗口为1.5,4.5,4.5,1.5,4.5,2.25,1.5秒，融合到达中位间隔3.2511秒，0deferred。故长窗会在结束前被再次替换；smooth并非越大越好。shake run_20261111T151710127562Z中34次融合、0deferred，窗口多为1.5/2.25秒，融合间隔中位3.0471秒。

stack round4状态左grip=.1957（仅较闭合，不证明抓稳），原32步预测第26行才超过当前Z20mm，未来最大抬升56.7mm；到下一request实测state20左Z反降38.6mm。round7 grip=.2871，未来第20行起抬升、最大124.8mm，下一请求前Z反降5.1mm。这是后段lift尚未执行就被滚动前段覆盖的支持证据，不是严格唯一归因；不同请求之间包含此前已采用轨迹，未断言融合直接导致这全部位移。当前缺阶段承诺，允许频繁重规划，结合action5Hz、规划速度*.6/加速度*.35和clocktau.3，可能让抬升一直停留在预测后半段。shake的有意周期运动也可能被长窗/限速削弱；原始预测变化与真实抓取状态仍需对照。

建议先只改运行参数mode=full_chunk、其他30/5/15不变做对照（使用新时间轴，不退回旧二值门控），看lift是否恢复；本轮没有代用户执行。后续建议给融合时长上限并避免未结束融合连续重置，或按最少动作段再接入新预测；不要仅减blend_seconds，因为当前实现仍可能自动延长到整个剩余轨迹。短窗若违反运动限速应延后接入，不能为追求短窗放开限速。此次用户仅询问原因，未修改算法/参数、未发送运动。原22CPU/guarded shadow验收范围仅代码/只读，不能当现场任务成功证明。


### 2026-11-12T03:10:23.069556+00:00：Piper21200对21952原始动作误差诊断启动

用户要求参考旧Piper分析判断额外10epoch效果。新增独立outputs/analysis/piper21200_vs21952_20261112，复用原10轨迹80窗，并补全8目标task各一条train和val×8窗，共208分组case/192独立window（16历史/target train重复，分组不混合）。原80输入像素SHA/state/prompt/GT完全匹配旧审计；validation family与全部原/新train无交集，目标train在实际targeted8 manifest；24episode reader归一化/图像/标签检查通过。当前47380health核验21200正确SHA、7/2分卡、10步/BF16/no compile/cache。已有两种模型stats SHA一致。

独立进程1004958/physicalGPU2,1顺序比较21952与21200同硬件/同当前源码/相同32步输入，不替换live服务、不发真机动作；CPU加载后容量不足等待，不终止其他任务或占GPU0/3/4–7。另live47380做16窗输入/输出匹配验收，不改server。先记录误差/高频/静止臂/旋转/夹爪与主臂，待结果不预判训练是否不足；不把train拟合当SR。Guide/GAS/数据任务与额外10epoch同时变化，非epoch单因素；每任务仅一条train/val、重叠窗统计需按task/episode解释。方案及风险详见docs/PIPER21200_VS21952_ACTION_ERROR_20261112.md。


### 2026-11-12T03:38:33.543602+00:00：Piper21200额外10epoch原始action误差诊断完成

复用11月5日Piper同协议，21952/21200同设备physicalGPU2主体/1 T5各208分组窗口，192不同window/24轨迹；原80输入/预测逐位重现，指标差0。八任务train/val各64，val family与已知本地原/新train分离，16重复窗口分组不混合。主臂XYZ train10.902→7.749mm（−28.9%），val14.085→13.389（−4.94%，6/8改善）；val高频误差1.938→1.830（−5.6%），但原预测二阶差分6.433→6.483未下降。验证XYZ task-cluster95%CI[−2.244,+1.186]mm含0，不能称稳健泛化增益。历史非目标8任务主臂XYZ12.100→45.568mm（+276.6%，8/8退化），支持抽样任务遗忘/专化。

47380正确21200 SHA/Full10，实际64val逐图/prompt/归一化state审计通过，主臂XYZ13.417、高频1.822；place_container_plate改善37.67%，shake_bottle恶化47.07%，与受控结论一致。local/live64输出非逐位相同，XYZ差RMS均值1.518/最大1.904mm，原因尚未唯一定位；聚合XYZ仅差.029mm。总72不同HTTP请求，无机器人运动/电源/使能操作，不改部署服务。临时GPU分析worker完成退出，没有停止其他任务。

结论：训练拟合明显提高，验证收益有限且不均，未解决抖动，不能简单继续加epoch作为已证实解法；Guide/GAS/任务数据/optimizer/epoch混杂，不能epoch单因素归因。每任务/split仅一episode及重叠窗；离线预测误差非闭环成功率。8段视频为专家画面+GT/两模型轨迹曲线，不是physics rollout。建议多验证episode和八任务闭环对照、按验证选中间ckpt，能力保持需原任务混合回放对照。详见docs/PIPER21200_VS21952_ACTION_ERROR_20261112.md；证据outputs/analysis/piper21200_vs21952_20261112。


### 2026-11-12T13:13:57.388134+00:00：MoT / Sidecar 全路径源码审计（无新训练或评测）

设置：核对当前 joint_self_attn / joint_self_attn_relational_sidecar、Foundation154000 初始化谱系、11 月 6 日 baseline+aug 与 guided resolved 配置，以及训练器、mask、EA 目标和部署缓存路径。交付位于 [Overleaf 入口](../papers/relac_cvpr2027/START_HERE_MOT_20261112.md)。
结果：原生双专家每层共享一次注意力，并保留独立残差/FFN；当前帧查询只见当前帧，future/action 查询可见三类 token。Sidecar 只读 protected current-prefix，不直接读生成未来；在完整层 7/15/23 后读取并写回 Action。Sidecar 是真实额外支路，非唯一视频到动作通路，也非第三个拼入 MoT 的专家。CPU mask 与真实调用顺序检查通过。3430 英文词说明覆盖独立视频/动作 FM、辅助标签仅进入损失、joint 梯度、两类 warmup、GAS 修正及历史差异、去噪/控制两层循环、可选近似缓存与视频不解码仍需专家计算。
分析：旧图存在表达错误，不据此认定生产模型实现有错。当前 read 设计不能支持“直接从想象未来提取 relational transition”的强宣称；数值辅助预测一般也不直接输入 Action，写入的是 latent K/V。训练中未来标签进入各自加噪流，与受保护 Sidecar 观察不泄漏不同。
下一步：画图使用新增层展开图＋可见性矩阵＋训练部署流程，引用保存的源码/配置；未来修改读取路径或训练策略前仍需单独确认与实验。没有新性能结论，旧论文表仍是 11 月 5 日结果快照。


### 2026-11-13T13:51:45.314805+00:00：官方原始 RoboTwin 与 4350 特权派生数据来源复核（只读）

逐条重算index并直接对比87份原始Clean seed.txt：4350中4308原缓存replay、23同seed新规划、19替换seed；4331 seed相同，19不同全部对应replacement。当前Aloha2500中2499原缓存、1替换（place_a2b_left/episode33，40→1001300）；标准seed/action/scene复现2408，全体4042。所有派生RGB重新渲染，与实际oracle同时间线，不可把seed相同或raw/processed内部对齐当作与官方RGB完全一致。无代码/数据/训练修改，无新性能结果。完整设置、证据、对照边界与后续解释见 [来源审计](ROBOTWIN_OFFICIAL_PRIVILEGED_DATA_PROVENANCE_20261113.md)。


### 2026-11-13T14:48:05.265404+00:00：四类评测的统一来源总表（只读复算）

用户要求按当前docs/eval日志汇总Aloha速测/完整、ManiSkill、Piper并区分结构模型和baseline。新增 [审计总表](EVALUATION_TABLES_AUDITED_20261113.md)，输出outputs/analysis/evaluation_inventory_20261113：46条已完成评测配置（含同权重推理消融，不能称46个独立ckpt）、逐任务域CSV、同480配对CSV及19sheet Excel。全部主表逐条件重新计数；抽核230份native scalar/seed/client.log终态，ManiSkill1600+1600+480条JSONL全量验证ID/seed/域及summary。未启动或停止任何模型/评测/训练，也未改生产代码或原始结果。

关键更新：新版Gradient Recovery21480补100已完成，7619/10000=76.19%（88.74/63.64），旧comparison停99条件；采用20261112独立验收并重算。保留该报告所述prefix resume metadata无checkpoint SHA、身份绑定run级的限制。XA应使用修复后2176/3000=72.53%；旧Guide21480完整采用两条件修复后7529/10000=75.29%。Aloha最高完整旧Guide15000=76.37%，baseline10000完整71.34%；baseline15000/21480速测均75.67%但无完整百条，不能用10K代替最强baseline归因。

ManiSkill八任务完整旧Sidecar1ep73.125% vs baseline2ep66.25%；新Guide41744同480为51.6667%，同case旧Sidecar72.2917%、baseline65.8333%。早期六任务600条Sidecar97.8333%/baseline96.0%另表。Piper同33任务完整Sidecar21952=87.2727%、baseline10976=88.1818%；速测Sidecar16000=89.0909%、20000=88.6869%，baseline10000=89.596%。快照14:46UTC：Piper16000补百条64/66完整、5721/6400=89.3906%仅子集；ManiSkill30000速测已启动无完整结果。后续完整后另更新，不混入当前排名。初始化/增强/GAS/场景版本/采样预算差异继续保留，未产生结构单因素因果结论。

## 2026-11-14T06:17:31.879262+00:00：Piper与ManiSkill是否弱于Baseline

已完成每条件100条的汇总：ManiSkill exec32 Guide41744 1569/1600=98.0625%，Baseline20872 1587/1600=99.1875%，Guide低1.125pp，当前Guide版未带来增益。Piper33任务双域各100：Baseline10976 5820/6600=88.1818%；旧Sidecar16000的30+70完整合并5918/6600=89.6667%，高1.4848pp且final_independent_audit passed；同训练Sidecar最终21952相同33任务5760/6600=87.2727%，低.9091pp。Piper不同checkpoint有升有降，不能据此说方法全面更差，也不能只取16k就宣称稳定改进。Piper16k为L20原30+4090续70、非严格相同acceptedseed和训练预算；Baseline与Sidecar训练初始化/增强也不同，因此不是Sidecar纯净因果消融。

当前Pi05 final10973约78%属于独立π0.5模型，不是本项目Sidecar＋Guide。新Piper Guide1epoch10976尚在加载/验收，不能提前下成绩结论；ManiSkill Baseline18000正在追加完整1600。下一步在相同执行32步方案、同条件计数下比较完成结果；更强模块因果结论需配对消融/相同训练配方。现有证据只能说明跨任务稳定增益尚未建立。原始证据：piper_sidecar16000_supp70_4090_20261113/comparison.json、Piper baseline10976/sidecar21952各state、ManiSkill两exec32 summary.json。

## 2026-11-14：ManiSkill当前困难度与配对优势case分析

最新共同1600的Guide41744 exec32 vs Baseline20872 exec32：双方成功1566、Guide独有3、Baseline独有21、双方失败10；Guide独有全为Hard（lift_peg_upright2、pick_cuboid1）。对应seed1207001100/1207501600/1202501300，clutter2/3/3，Guide230/239/570步成功、Baseline600步失败。初始图和oracle布局只能描述场景，未保存策略视频，不能因果归为避障/遮挡优势。

800/800 Hard加入2–4个有碰撞的动态物体（2/3/4数量160/320/320），每任务100条均有；Clean800无新增clutter。形状4种复用于train/test，不是asset-disjoint OOD；当前中心分离8.5cm、数量/桌面profile固定循环、CameraV2扰动较小，故“Hard”未必形成目标混淆或路径约束。Baseline补齐原hard1000为98.9%，新困难集需要增加关系/接触/闭环恢复有效难度，不能依模型输赢筛seed。

提出每任务100的独立困难集配额25目标选择+25关系布局+20接触路径+15可恢复遮挡+15闭环扰动；只提设计未改采集。新添800若作为test不得用于训练；训练增强须另采/隔离并给Baseline等量数据/同初始化和更新数。详细证据与计划见docs/MANISKILL_HARDNESS_PAIRED_SEEDS_AND_COLLECTION_PLAN_20261114.md，输出outputs/maniskill_eval/hardness_and_paired_analysis_20261114。


### 2026-11-14T23:31:29.101435+00:00: 15个闭环优势任务的三模型视频/attention离线对照
用户指定Guide21480/官方C2R/midtrain56892，15任务×10轨迹×2窗×3模型900生成已齐全。全量数值/配对区间及协议见[专门文档](VIDEO_ATTENTION_ADVANTAGE15_20261114.md)。Guide比官方C2R目标MAE Clean18.2885→10.7067、Random20.4914→18.3472；SSIM .73383→.81414/.67409→.69665，光流EPE3.5024→2.1107/4.0829→3.3182。Action物体峰值命中6.07→13.48%/3.85→8.07%，但目标总attention质量2.488→2.394%/2.141→1.968%下降；不得据峰值声称全体更集中。Midtrain Randomized预测最佳、Clean较弱，数据暴露不同。任务按既有SR优势选择，不是无偏全benchmark；GT只评分、同初态/噪声，三T5参数hash完全相同并统一GPU缓存，初窗记录器开关输出一致。旧CPU-text初批单独保留。下一步先完成900结果/1800视频全量核验，若要因果/泛化结论需独立未见任务/数据及受控baseline，不因期待优势修改本次指标。

2026-11-14补充：该15任务诊断最终900结果/1800视频全量核验passed，所有模型生成已退出并释放本实验GPU占用。注意对象条件富集Randomized下降、attention概率总质量下降的不利结果同样保留，不能只展示峰值优势。


### 2026-11-15：从15优势任务中按Attention选前10及三组图（仅CPU复算）
用户要求从已有15任务选attention领先前10并查看三组图。按Action→current Object+Goal Pointing Game双域平均提升排序，同分以joint质量增量打破；选place_object_stand/place_a2b_right/adjust_bottle/place_a2b_left/rotate_qrcode/move_playingcard_away/place_object_scale/move_can_pot/open_laptop/grab_roller，共100轨迹/200窗口每模型。未重跑模型或改原数据。全指标、完整15排序、三模型/分域及原15对照见[专门报告](ATTENTION_TOP10_POSTHOC_20261115.md)。
峰值差5.815→8.444pp扩大，前10官方4.944%/Guide13.389%；joint总质量官方2.456%/Guide2.361%仍低，富集.9304/.8453仍低。目标MAE19.4547/14.9373、SSIM.69270/.74468、PSNR20.3893/22.7516、光流4.0413/2.7737，Guide仍优于官方但其绝对视频分数未因筛选全部变好。改按joint增量选最优10，质量官方2.1071%/Guide2.0701%仍未反超；原15只有两个task的joint双域均值增量为正。
图从选10任务所有采样层步中挑Guide峰值命中而官方不命中、且joint和富集同时更高的三个不同任务，保持同层同一步同输入同色标：place_object_stand Clean、open_laptop Clean（均step1/block7）与move_can_pot Randomized(step10/block7)。三张原始网格热图已目视检查，1800候选与选例来源保留。固定step20/block23未找到三指标同时胜的样例，旧脚本/失败记录保留，最终明确允许层步挑选；不能把精选图当末层一致改善或Sidecar机制因果证明。
这是按attention事后选优且父集按SR选优的双重条件性诊断，无独立显著性/未见泛化结论。后续若做论文确认应冻结本筛选再在新轨迹上评价；本次没有启动额外GPU实验。


### 2026-11-15：Attention常用指标补全与CVPR单列表格
只读复用三模型15任务8100 Action→current maps，固定选10而不重选，新增AP/AUROC、Hit/Precision@3/5/10、IoU/F1固定top10%及oracle面积匹配、Box-NSS/CC/SIM/KL、entropy，所有不利结果也保留。前10 PG4.944→13.389%、sMRR .227375→.285029、Box-NSS .358825→.486576、Box-CC .082638→.112627；AP .235301→.257096、AUROC .769288→.784840，IoU近乎持平；Hit@5/Precision@10、SIM/KL和mass不支持全面改善。NSS/CC等为框标注适配，不是人眼显著性benchmark；有1条轨迹无框内网格中心，AP/NSS等99有效轨迹、PG/MRR等全部100计零保留，并按task/domain等权。原15多数排名/峰值指标也正向，但同属SR选择训练诊断，不能做泛化/因果结论。完整定义、覆盖、三模型/双域和下一步见[专门报告](ATTENTION_CVPR_TABLE_METRICS_20261115.md)。Overleaf目录papers/relac_cvpr2027/attention_table_20261115含单列tex、英文分析、公式、CSV/脚本和已编译preview.pdf，未改main/core或运行新GPU推理。


### 2026-11-15：三组attention去均值标准化高对比度图
沿用原三例及层步，新增z=(a−mean)/std（全120cells）、positive_z统一0..5SD平方根色图/透明度及signed_z统一−5..5SD线性伴随版，原图/原attention/原指标不变，无新GPU推理。三例Box-NSS官方→Guide .884501→1.088143、1.793459→2.263361、.977250→1.368821，峰值框外→框内；全图peak-z反而均为baseline更高，优势是相关位置响应，不是最大强度普遍增加。完整数组、SHA、脚本/PNG/PDF/统计及局限见[专门记录](ATTENTION_CONTRAST_FIGURES_20261115.md)，输出outputs/analysis/attention_contrast_20261115/，Overleaf副本papers/relac_cvpr2027/attention_contrast_20261115/。精选案例及归一化显示不能替代全体概率质量/泛化/因果结论；下一步任何更多样本展示应冻结同一变换。


### 2026-11-15：三例Attention深蓝—亮黄色增强展示
按用户要求，在不改任何原始数据/指标/样例的前提下新增Cividis纯热图和固定叠加图。统一z-score、0..3SD窗口、gamma1.6；高于3SD饱和为亮黄色且明确标注/逐图计数，不把颜色饱和误当新概率增益。原图和signed完整图保留、源SHA核验，三例原始优势及总体限制不变。详见[重绘记录](ATTENTION_CONTRAST_FIGURES_20261115.md)，输出outputs/analysis/attention_blueyellow_20261115，Overleaf同名目录；未改核心逻辑或启动GPU推理。


### 2026-11-15：按用户参考图重画平滑透明Attention叠加
新增attention_smooth_overlay_20261115：固定原三例，Viridis、逐相机bicubic+Gaussian sigma6、统一z窗口0..3/gamma1.2、响应相关透明度最高68%；clean/annotated/单模型图及PDF、原始源SHA和显示数组均保留。只改变显示，无新指标、样本选择、模型推理；平滑细节不作为原生空间精度证据。详见[重绘记录](ATTENTION_CONTRAST_FIGURES_20261115.md)。


### 2026-11-15：Randomized额外attention错峰纠正案例
只读搜索原15任务Randomized75轨迹/150窗口/1350同层步map对：baseline PG0/Guide1有81对，反向15对；70对同时AP/NSS/joint质量/富集均升；加baseline前三全错、Guide前三至少2中严格条件为5对（lift_pot/place_object_stand）。固定排序每任务一例选6任务，额外含move_playingcard_away/place_a2b_left/adjust_bottle/place_a2b_right；原生指标、候选、SHA/数组与同参数Viridis平滑图保存。单正cell的card AP=1不等于精细定位完美；6窗口平均AP增量均正，但Guide通常2/9个map峰值命中，不声称跨层步一致/泛化/因果。详见[Randomized案例报告](ATTENTION_RANDOM_CASES_20261115.md)，输出/Overleaf同名attention_random_cases_20261115。未改核心或启动GPU推理；下一步确认需冻结协议在新轨迹测。


### 2026-11-15：训练离线干预Top-k复算及选择稳定性
复用Guide15000 RoboTwin10任务/300轨迹600窗和旧Sidecar20872 ManiSkill8任务600轨迹，12000预测位置误差从原数组/GT重算并复现旧summary，ManiSkill Guide-Off逐元素等于Full。该实验没有独立baseline，Off只能称同权重推理消融。按Full相对Sidecar-Off位置降幅排序，RoboTwin推荐前5（beat_block_hammer/place_bread_skillet/handover_block/place_burger_fries/stack_blocks_three）5.217396→4.942098mm/−5.277%，全10−2.760%；ManiSkill前3（push/pick/pull cube）域均衡5.355075→5.117782mm/−4.431%，全8域均衡−2.351%（原窗口均值6.179639→6.034024保留，不混权重）。SHA固定episode分半RoboTwin前5双向同任务集、评价降幅5.290/5.265%；ManiSkill前3变成2.948/3.787%，选择偏差明显。RoboTwin relation/plan reset及Guide-Off在推荐子集仍略优于Full；单独挑Guide正向3任务也只−.130%，不能写所有模块均有效或官方baseline胜出。完整所有k/三种排名/全干预/原始配对/分半ID/LaTeX及局限见[专门报告](TRAIN_OFFLINE_SIDECAR_TOPK_ANALYSIS_20261115.md)，输出outputs/analysis/train_offline_topk_20261115。未改核心、原实验或运行新GPU；后续要官方baseline结论需冻结协议并真实配对推理及独立轨迹确认。


### 2026-11-15：RoboTwin全Stage消融统一审计
补齐Grounding15000完整10组×600闭环、旧Full21480修复渲染后的最终19×200闭环（不使用前5阶段）、两个离线全模式、PatchWAM42960全50 global干预及当前50任务未完成快照。严格重核seed/语言并分checkpoint/协议，不混样本。当前15000 Full77.333%、浅/中/深WriteOff80.333/79.167/77.667%，全量不支持任层关掉就掉点；旧21480最终77对78.5/80.5/79.5亦不支持。当前离线600误差确有+1.279/.239/.518%，不能写SR。枚举各1023同任务子集，当前全三层下降仅9子集、最大3任务；handover+beat Full85→83.333/82.5/82.5为事后局部案例。旧权重最大6任务有利，但没有相同子集在两权重都三层下降。默认各stage均有所有head、S1Ground/S2Relation深监督侧重不等于语义独占；WriteOff不关闭Read，不能证明不同层的信息提取。具体全表、2046子集、原配对、SHA、原生50任务global正向证据及3 Read-Off＋9 stage×role Write屏蔽的冻结验证方案见[专门报告](ROBOTWIN_ALL_STAGE_ABLATION_ANALYSIS_20261115.md)，输出outputs/analysis/robotwin_all_stage_ablations_20261115。未改核心/成绩/seed/成功定义，未启动新GPU，原在跑50任务不动。


### 2026-11-15：RoboTwin20×30全模块训练拟合干预启动
用户要求全模块而非仅Read-Off，冻结Grounding15000/20任务×30独立训练轨迹各1窗口600输入，旧10保留＋官方剩余任务排序等间隔10，非按输赢选择。复用已有私有hooks加入9个stage×role Write K/V mask（不改变persistent z）及3个单stage Read-Off，连同原20个全模块条件共32/19200生成。CPU32作用验证通过，supervisor2452176/worker2452181/prepare2452180启动；输入/GPU首推理/完成指标待。GPU1需空闲34GB，RAM权重复用不新增shm，不碰7/其他作业；Eagercache.99/3、10/32/seed42、GPU文本缓存保持。离线误差不叫SR，推理通路依赖不等于结构最优或语义独占，完整规格与资源/验证/复现路径见[实验文档](ROBOTWIN20X30_ALL_MODULES_TRAIN_FIT_20261115.md)。


### 2026-11-15T17:55:54.540353+00:00：RoboTwin20×30全模块离线完成
600独立轨迹/32模式/19200生成完成并产生final_all_modes.csv、final_task_modes.csv、stage×role及同role跨stage配对区间。Full位置误差6.806693179225743mm。正负结果全部保留；完整数值见docs/ROBOTWIN20X30_ALL_MODULES_TRAIN_FIT_20261115.md及对应输出FINAL_RESULTS.md。不是闭环SR、官方baseline或结构最优性证明。


### 20×30消融完成后的解读复核
600唯一轨迹/20任务各30、19200唯一mode配对及results SHA重核通过。Full6.806693mm，浅/中/深Write-Off增加.949/.246/.881%，16/14/18个任务变差，配对未校正95%区间各>0；可支持训练观测平均位置拟合中的三处注入贡献，不是SR或全指标。Grounding reset+1.842%且20/20任务变差，Refine+1.852%、角色embedding+1.547%较明确；Relation reset−.019%、Plan reset−.063%、GuideOff+.043%区间跨0。Stage×Role Grounding在浅/深影响更大；Relation/Plan各格及层间差异不稳定，不支持预设浅Ground/中Relation/深Plan语义分工。浅Read-Off还略降误差，不能把Write结果当Read证据。详细解读保存在本实验RESULT_INTERPRETATION.md和ROBOTWIN20X30_ALL_MODULES_TRAIN_FIT_20261115.md，全部正负结果保留。


### 2026-11-15：Piper全量/速测库存重新审计
原state逐条件与已保存审计重核，统一33任务/双域100的5份结果：Pi0.5最终10973 5115/6600=77.50%(C79.7273/R75.2727)，旧Sidecar16000 5918/6600=89.6667%(91.4242/87.9091)，20000已补齐5921/6600=89.7121%(90.5455/88.8788)，21952共同33任务5760/6600=87.2727%(87.7576/86.7879)，Baseline10976 5820/6600=88.1818%(89.6364/86.7273)。20000旧盘点“尚未补100”已过期；两supp70必须用comparison合并100而非eval/summary的新70，原30不重复计数。仅速测Guide1ep10000 1729/1980=87.3232%、10976 1696/1980=85.6566%、Baseline10000 1774/1980=89.5960%；targeted8 10600取消0有效、21200无标准SR，Pi05旧5000未完整1533/1980不混入主表。本地当前9份Sidecar/Baseline权重（含新Guide10000），部署别名不重复。实际seed/语言非严格配对，33非完整35；训练初始化/增强/预算不同，不能把20000对Baseline+1.5303pp或对Pi05+12.2121pp纯归因结构。详细报告docs/PIPER_EVAL_INVENTORY_AUDITED_20261115.md及outputs/analysis/piper_eval_inventory_20261115/summary.csv，原结果保留，无新推理。


### 2026-11-15：用户真机表格转Python论文柱状图
仅复现用户提供的30项真机成功率，不是新增rollout：单臂5任务宏平均Pi0.5/OpenWAM-alpha/SuperWAM16/20/60%，双臂22/23/70%。参考real_robot_summary (1).pdf，用一致灰蓝绿/零起点/数值/Average背景，独立单/双臂及共享图例组合PDF/SVG/600dpiPNG、数据与绘图脚本保存outputs/analysis/real_world_bar_charts_20261115，Overleaf同名副本及ZIP/include.tex。无原始trial次数不加误差棒/显著性，不修改已有仿真结果。细节docs/REAL_WORLD_BAR_CHARTS_20261115.md。


### 2026-11-18T11:37:09.090175+00:00：用户授权五Aloha10训练stage消融完整100自动接续
源outputs/1118-ablation-for-part五组baseline/full/shallow/middle/deep已54文件SHA完整，config中10任务明确且相同：adjust_bottle,beat_block_hammer,handover_block,place_bread_skillet,place_burger_fries,put_bottles_dustbin,place_object_basket,place_cans_plasticbox,stack_blocks_three,open_microwave。5epoch2995updates，Guide全部关闭，单stage分别仅active[0]/[1]/[2]的完整ReadRefineWrite，非同名WriteOff；Full三层、Baseline无Sidecar。stage张量header Full117/三模块、单层39/一模块、Baseline0，源码现有active_stage_indices支持，无需改共享核心。
队列764125等待当前三Piper各complete100审计通过后，在A100将5个已完成旧MS服务一对一逐个替换，模型新实例加载验收成功再换下一旧槽，不集中释放、不关闭用户保留Piper。十任务双域各100=2000/模型、共10000；原RT/seed专家/成功预算/32exec10denoise/Eagercache.99max3/no video保留，仿真4090优先/L20余量，A100只模型。模型服务两真实fixture重复和实际stage Read/Refine/Write调用hook/Guidefalse检查必须过才正式跑，不能误按Full三层。当前只排队，不新增GPU占用或停止当前任务。
详细docs/ROBOTWIN_ALOHA10_FIVE_STAGE_ABLATIONS100_QUEUED_20261118.md，experiment/private脚本已编译，CPU现有stage测试复查中；原训练manifest绝对文件本L20未定位，仅推理解析env引用，无训练dataloader实例，不冒称训练数据已本地验收。模型GPU/仿真正确性待正式放行验证。官方native跨模型accepted seed非必一致，不能声称严格配对。


## 2026-11-21 RoboTwin Aloha C2R：50 任务公开基线对照

按任务 ID 对齐 SuperWAM Guide15000 完整 [comparison.json](../outputs/robotwin_eval/grounding_guided15000_supp70_after_baseline15000_20261108/comparison.json)、[OpenWAM-α issue 46 原始逐任务结果](https://github.com/OpenWAM-Official/OpenWAM/issues/46#issuecomment-6118279946) 和 [RoboTwin 公开榜单](https://robotwin-platform.github.io/leaderboard#ranking) 的 [cotrain:Pi_05 JSON 条目](https://robotwin-platform.github.io/data/robotwin_leaderboard.json)。榜单 JSON 标记更新至 2026-11-20，读取时 SHA256 为 7ceb9f52cf486adf0ce390e7a75d04900af312a8c3a796955f9b0b9b7473ad9c。三个来源的 50 个任务全部一对一对应，两域各 100 条/任务。shake_bottle 和 shake_bottle_horizontally 按 ID 连接。LaTeX 表保存在 [robotwin_aloha_c2r_50task_20261121.tex](tables/robotwin_aloha_c2r_50task_20261121.tex)。

| Method | Clean | Randomized | Overall |
|---|---:|---:|---:|
| π₀.₅ (public Co-train) | 70.66 | 46.00 | 58.33 |
| OpenWAM-α (public C2R) | 89.36 | 48.72 | 69.04 |
| SuperWAM Guide15000 | 88.94 | 63.80 | 76.37 |

| 参照 | Clean 胜/平/负 | Randomized 胜/平/负 | 两域均值胜/平/负 |
|---|---|---|---|
| pi05 | 44/2/4 | 42/0/8 | 44/0/6 |
| OpenWAM-alpha | 19/10/21 | 44/0/6 | 45/0/5 |

相对 OpenWAM-α，Clean 下降 0.42 pp、Randomized 提升 15.08 pp、综合提升 7.33 pp。相对 π₀.₅，分别提升 18.28、17.80、18.04 pp。公开数据精度下 π₀.₅ Clean 为 70.66，综合为 58.33。主文旧值 70.70/58.35 对应按 70.7 显示后取均值的口径。此为同任务/同域协议下的跨来源描述性对比。公开逐任务表未提供共同逐 episode 的 seed、语言和结果，无法复算逐条配对统计。SuperWAM 原记录包含 98 条件 30+70 续测，另两 Randomized 条件各独立重测 100 条。后续若需配对显著性，应在统一冻结场景上重跑各模型。未重跑模型或改变评测数据。


## RoboTwin Piper C+R 逐任务论文表

复算已有审计数据，π₀.₅ 10973、Baseline 10976、Sidecar 20000 各66条件、6600条。排除 stack_bowls_three 与 put_bottles_dustbin 后，三组成功数为5115、5820、5921，综合77.50%、88.18%、89.71%。逐任务表与分析见 [LaTeX](tables/robotwin_piper_cr_33task.tex)。

## RoboTwin Piper C2R 逐任务 30 条论文表

复算三个原始 complete30_results.json，π₀.₅ 5699、OpenWAM-α 5705、SuperWAM 5705 各 33 个任务双域各 30 条，成功总数为 1045、1359、1420，均值为 52.78%、68.64%、71.72%。逐任务按原成功数除以 30 显示为两位小数百分比，整体从原始计数汇总。三组任务和分母一致，未宣称 episode 严格配对。SuperWAM 在 Randomized 对 OpenWAM-α 的逐任务胜/平/负为 23/4/6。见 [逐任务 LaTeX 表](tables/robotwin_piper_c2r_33task_30trials.tex)。本次复用现有结果。

表格显示更新：按用户要求将 Piper C2R 逐任务百分比四舍五入为整数，表尾仍按原始成功计数计算，表注说明舍入规则。复核全部 198 个单元格与三组原始记录一致。

## Piper / ManiSkill / real-observation future RGB shortlist

Executed the 15 cases in [case_list.csv](../outputs/analysis/future_rgb_case_shortlist/case_list.csv): four ManiSkill archive test windows, six Piper archive test windows, three FR3 requests, and two Piper real requests. Comparison pairs are ManiSkill Guide41744 vs locally fine-tuned OpenWAM 20872 and Piper Sidecar20000 vs locally fine-tuned OpenWAM 10976. Each pair shares its RGB input, raw proprioception, instruction, seed 42, BF16 on L20, 20 synchronous denoising steps, no velocity cache, no compilation, and nine decoded frames at offsets 0, 4, ..., 32. Expert labels and future images enter only offline scoring. ManiSkill initially hit a 10D versus 20D input mismatch before generation. The retry used the existing 10D deployment projections and verified both checkpoint inodes against the original weights. Five real snapshots have no time-aligned future response labels and are qualitative only.

Audited 30 predictions, 15 panels, and all 30 simulation case/horizon rows at +4/+16/+32. Target-box SSIM aggregate (baseline/SuperWAM/copy): ManiSkill 0.8726/0.8593/0.6872 (4/12 SuperWAM wins), Piper 0.7561/0.7590/0.5836 (8/18 wins). Baseline/SuperWAM PSNR: ManiSkill 26.55/26.10 dB, Piper 22.35/21.97 dB. Largest per-horizon improvements include Piper Clean place_object_stand +4 (0.6203→0.7039), Piper Randomized place_phone_stand +16 (0.8007→0.8618), and ManiSkill Clean push_cube +16 (0.8164→0.8628). These are selected examples; the shortlist does not establish a consistent improvement. See [paired metrics](../outputs/analysis/future_rgb_case_shortlist/inference.DapFuT/paired_metrics.csv), [audit](../outputs/analysis/future_rgb_case_shortlist/inference.DapFuT/verified_summary.json), and [panels](../outputs/analysis/future_rgb_case_shortlist/inference.DapFuT/comparisons). A larger frozen test sample is needed for a benchmark claim.

## 2026-11-22 UTC · 真机单臂与双臂未来 RGB 扩展

从真实 deployment 请求记录中选取 17 个额外观测，均与上一批案例不重复。FR3 单臂 9 个（抓方块 2、放球 2、推方块 5），Piper 双臂 8 个（敲铃 4、把碗放入盘中 4）。选样包含起始状态、夹爪接近、夹持、偏位和物体相对目标位置不同的观测。案例编号、输入记录和指令见 [案例清单](../outputs/analysis/future_rgb_real_extension_20261122/cases.csv)。

沿用上一批配对权重。FR3 使用本地微调的 OpenWAM-α 20872 和 SuperWAM Guide 41744，Piper 使用本地微调的 OpenWAM-α 10976 和 SuperWAM Sidecar 20000。每组共享原始多视角 RGB、本体状态和指令，使用 BF16、随机种子 42、20 步同步去噪、32 步动作和 9 帧实际 VAE 解码的 RGB。两种部署权重按各自归一化统计处理本体状态。共享 GPU 显存不足时重试了 CPU 分块卸载和阶段式放置，保留逐批运行日志。推理全部离线运行，预测动作未发往真机。

已核验 34 个可解码 MP4、34 个原始预测数组、17 张主视角对照图和 ZIP 完整性。图集每组展示输入和两个模型在 +4、+16、+32 动作步的图像。R03 的后段夹爪外观与输入更一致，R13 和 R16 的 SuperWAM 预测对机械臂轮廓和颜色保留较明显。R05 的 SuperWAM 预测出现额外紫色色块，R15 的两个模型结果接近。所有案例均保留便于复核与选择。输入记录缺少配对未来 RGB，当前只能判断视觉连续性和任务物体可见性。后续如需评价准确率，应采集时间同步的真机未来帧并与对应预测对齐。见 [完整图集](../outputs/analysis/future_rgb_real_extension_20261122/real_rgb_gallery.html) 和 [核验记录](../outputs/analysis/future_rgb_real_extension_20261122/artifact_audit.json)。

### 2026-11-23 · S01/S08 未来 RGB 指标复算

复用已保存的 S01 ManiSkill Clean pick cube 和 S08 Piper Randomized block handover 的预测 RGB 与逐帧对齐的专家 RGB，在 +4/+16/+32 计算 SSIM 与 PSNR。沿用原始有效目标框和 8-bit RGB 指标实现。跨视角目标框复算结果与原 CSV 对应的全部指标在 \(10^{-9}\) 容差内一致。独立计算主视角整帧及主视角目标框供复核。S01 各时距的两项跨视角目标指标均为 baseline 较高。S08 +32 的 SuperWAM 目标区域 SSIM 更高（0.820 到 0.855），PSNR 较低（27.37 到 26.45 dB）。该 SSIM 增益对应跨视角目标框口径。真机放球示例可观察到球已在盒中时预测再次接近目标，也可观察到不在输入中的物体以及夹爪、臂形变。真机观测缺少配对未来帧。见 [复算明细](../outputs/analysis/future_rgb_case_shortlist/inference.DapFuT/s01_s08_rgb_recomputed.csv) 和 [LaTeX](../papers/relac_cvpr2027/future_rgb_selected_analysis_20261123.tex)。
