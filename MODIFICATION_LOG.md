# Modification log

## 2026-10-24 — 简化真机client为继承原infer.py的单文件适配

用户认为token/config/几何模块拆分过多，要求按原infer.py直接替换为绝对EE。新增
benchmarks/real_robot/infer_openwam.py继承原Infer，复用现有ROS/FK/IK资源；仅补当前EEF10
输入、绝对TCP变换与HTTP响应适配，保留必要运动门槛，不调用旧相机delta apply或reset。
单文件参数集中顶部，私有交付版本嵌入凭证且权限600，项目源文件不含秘密；不改服务器认证，
不修改原RobotWorkspace或训练核心。3新测试+6旧测试通过，硬件未验收，公网502映射待确认。

## 2026-10-24T08:57Z — ManiSkill绝对EEF Flask server / RobotWorkspace client

用户要求沿用UniVLA Flask+真机client部署方式，但ManiSkill checkpoint输出绝对base-frame
EEF10，不能复用相机系delta累加。新增benchmarks/real_robot服务、共用启动脚本、独立几何模块、
ROS2 dry-run默认client及未标定配置模板；复用现有模型loader/normalizer/L形预处理/engine，
不修改模型、训练、数据或现有server。仅Sidecar33880部署GPU7；baseline21180仅启动选项。
Flask依赖安装独立outputs target，不影响训练环境；认证、busy拒绝排队、32×10契约与七轴/IK
安全门槛测试6项通过。两原生ManiSkill fixture认证HTTP推理及重复一致性通过，未做硬件运动。
标定/工具TCP/实测夹爪/ROS/碰撞场景/急停及sim-to-real有效性仍待真机验证，详见专用部署文档。

## 2026-10-23T14:42Z — checkpoint24000真实写回范数与Action对照

用户要求区分gate参数、gate相乘残差与真实hidden变化。仅扩展WriteProbe的测量输出：
保留旧ratio/pre_addition_ratio，追加原生dtype残差L2/RMS、hidden/projection L2、
真实delta及变化元素比例，不改生产write表达式。探针7项及BF16舍入新增1项测试通过。
独立GPU5/6流程复用旧25GT窗口与32Action FM窗口，固定输入及CPU/CUDA RNG，
不做optimizer更新或修改训练。产物与边界见docs/SIDECAR24000_TRUE_WRITE_RATIO_20261023.md。

## 2026-10-23T08:43Z — isolation2K step24000复用诊断入口

用户要求与旧42960诊断对照。仅诊断工具：sidecar_gt_diagnostics支持plan可选GPU及
scales、summary按实际倍率汇总；sidecar_gradient32支持plan可选checkpoint_dir，
旧默认保持。新增Full/Off汇总回归，联合11项通过。独立快照与bootstrap在
sidecar_isolation2k_step24000_diagnostics_20261023，GPU5/6启动，GT25窗口及梯度32batch
复用旧输入，aux使用新checkpoint真实.5。不改模型/训练/数据核心，不写回权重。
结果与限制见docs/SIDECAR_ISOLATION2K_24000_DIAGNOSTICS_20261023.md；加载不当作效果。

## 2026-10-16T04:20Z — 用户要求扩展多GPU标准评估

双域adjust_bottle smoke真实Clean1/1、Random1/1通过；用户随后要求尽快、多GPU并行。新增serve_parallel.py（16个独立PolicyServer/WAMPolicy缓存、共享原engine、predict互斥，仅sync）和parallel_eval.py（100个原生task/split动态作业、17 workers、每项100条、严格coverage/失败保留），standard_eval增加共享pool端口/PID/config/slot/token校验与并发FD扫描容错。复用原checkpoint/推理参数/原生专家seed筛选/RT/成功判据/400等各任务预算，不改模型、训练、数据；GPU0/7模型，仿真跨0–7，不终止其他GPU作业。

此前已完成ffmpeg系统binary PATH shim（不覆盖旧Conda）、独立仿真环境复制与仅副本pth修正、五个本机构建cuRobo.so安装（旧.so hash备份/构建清单保留）。GPU0共享模型加载与完整10000条队列已启动，但不等于所有worker开始rollout或全量分数完成。详细证据和未完成门槛见docs/ROBOTWIN_STANDARD_EVALUATION_20261016.md。

## 2026-10-16T03:46:00Z — 独立 RoboTwin 标准评估链路

用户已确认仅修改评测层，并进一步要求复制到OpenWAM、不影响旧DiT4DiT评测。

- `eval_policy_wrapper.py`：ROBOTWIN_TEST_NUM除原eval_policy上限外，同步适配上游main唯一的test_num=100赋值，保证原生_result.txt使用实际分母。仅在显式设置时内存AST替换，源文件不写；上游结构不符则提前拒绝，默认不设置时原main保持。
- 新增`standard_eval.py`：复用single_eval/native evaluator，固定seed0/unseen/RT/原步数预算，隔离run目录；记录权重实测SHA256、配置/adapter/runtime hash及diff、环境版本；新服务使用readiness token，复用服务核对PID/端口所有权/checkpoint/GPU；验收完整连续episode计数、seed、原生结果和exit状态，失败episode仍计分，缺失或分母错误不通过。不完整结果不算全量50任务成绩。
- 新增`copy_robotwin_runtime.py`：独立复制现有runtime，资产软链接物化为普通文件，不共享inode，源/config逐文件SHA256、bulk assets逐文件size并记录清单；不复制旧data/eval_result。原RoboTwin源码、环境、资产不修改。另启动仿真Conda环境的普通文件副本`.venv-robotwin`，完成后仅修复副本editable cuRobo路径。
- `.gitignore`增加本地`.external/`和`.venv-robotwin/`；新增评估说明与13项CPU验收（首版12项已通过，追加NaN拒绝后与原18项联合复验中）。没有模型/训练策略/训练数据变化，不新增研究效果结论。
- 本机为L20/GLIBC2.31，cuRobo预编译.so不兼容；本地toolkit12.4、torch2.7.1+cu128的独立缓存编译仍待验收，不开启planner fallback。模型服务完整权重加载、原生normalizer和80D→20D已确认，尚无闭环结果。

## 2026-10-13 UTC — OpenWAM-alpha / EA-RSIGv3 bootstrap

用户要求：独立同级目录搭建 OpenWAM-alpha，迁移现有 EA-RSIGv3 功能与逻辑，复制 DiT4DiT AGENTS.md，HF大文件只走镜像。

- 克隆官方 OpenWAM，upstream commit 4d7f642b841913ea3c176010b692b1de3d5ef180。
- 逐字复制 DiT4DiT/AGENTS.md；保留原隐患快照并建立本地隐患追踪。
- 创建独立 .venv，不修改现有 DiT4DiT 或 4DWAM 环境。
- 核对 checkpoint 架构、原 EA 模块和官方训练/部署接口后作新增扩展；验证与限制记录于专门分析文档。

## 2026-10-13 UTC — 新增 EA joint-self-attention 扩展

理由：Alpha joint hidden可能含future/action信息，现有EA需部署观测-only语义；native14D/40步与官方80D/32步合同不同，不能静默误配。

- 新增注册variant joint_self_attn_ea_rsig_v3，保留官方基线variant；独立no_grad clean观测第18层、原EA core、动作context追加、训练-only future残差、显式aux loss及graph清理。
- 原EA模块仅重定位loss分组helper；复用已有Wan几何bridge，保留许可。
- 新增schema5 reader读取源parquet/三视频，不改源数据；labels与deployable context分离，验收horizon/anchors/columns/action semantics，输出本地自有stats。
- 新增model/data配置与offline训练入口，foundation warmstart仅放行EA新增键和4个native政策头形状适配，EA重载仍strict。
- 部署policy/engine传递当前EEF/arm mask并拒绝oracle标签；未启用编译/cache或CFG分支。
- 新增镜像下载器，用户明确批准mirror返回Xet CDN直连，trust_env=False禁止VPN代理；revision/size/hash验收且可续传。
- 增加real tiny Wan gradient/leakage/checkpoint回归；尚在运行，无完整预训练/闭环成功结论。详见迁移分析与setup日志。

2026-10-13 UTC 读取合同复核：原 DiT4DiT qpos/逐步delta state/action gripper 使用 >0.5 的 binary 0/1，而 EEF context 不做此变换。新reader初稿采用连续min-max，已在验收前修正为旧规则：policy夹爪二值0/1、identity部署stats、proprio二值化及action输出投影，EEF context仍原始读数；改新stats缓存身份，保留旧调试产物。native数组顺序[L6,Lgrip,R6,Rgrip]与DiT内部重排不同但读/训/部署一致且不改物理语义。源Parquet与标签未改。

2026-10-13 独立环境安装完成，锁定torch2.7.1+cu128，pip check通过；49 focused CPU项通过、2官方GPU集成跳过。补充EA runtime dtype/device传播覆盖，否则新EA child未被原backbone-only设备分发覆盖。真实50episode/7134window metadata和3sample图像/normalizer初检通过；binary夹爪修正后专项测试和预检仍在进行。完整权重下载及真实foundation验收未完成。

2026-10-13 增加Aloha qpos评估client的opt-in ea_fk：复用已验证FK实现，复制小型URDF/config/训练合同，核对URDF SHA与kinematics version；由当前native drive qpos产生20D EEF与2D arm mask，不读取object/goal oracle。默认官方client不变；独立benchmark helper避免导入训练模型/DeepSpeed依赖到仿真client。source-row FK与payload回归已启动，尚不构成闭环证据。binary专项首轮仅测试误假设proprio返回2D，已改为接受原API的1D/2D张量，不改runtime接口。

2026-10-13 数据/客户端文本合同复核：新reader的原始instruction在内存中使用官方RoboTwin format_prompt_for_inference统一包装，与既有benchmark client逐字一致；源tasks.jsonl不改。避免初稿raw训练prompt与官方client包装prompt不一致。binary修正后真实source预检已通过（ea_data_binary_preflight.json），EEF与130D targets逐元素保持源当前行；尚非全量视频审计。

2026-10-13 环境完整import check通过；binary预检通过，当前行EEF/target逐元素相等。原依赖/基线49项、binary修正后model7项与source-FK项已通过，client mock缺ping已修正待重跑。添加EA部署薄入口，明确禁用cache/compile默认路径并沿用上游checkpoint loading。下载后安排一次offline真实foundation CPU AdamW短测，16threads/160GiB内存门；下载与排队本身不计验收成功。

2026-10-13 最新证据：完整镜像主权重和8个上游文件hash/size通过；真实foundation加载2085 tensors、4个native政策头重置、新EA73 tensors。完整CPU FP32 AdamW一步总loss3.9434447，video/action/EA梯度有限，视频alpha由0更新到-9.9988e-5。client/FK及旧接口12 passed。完整模型保存/官方部署严格重载/两步无oracle推理正在测试，不称闭环成功。

2026-10-13 补充交付完整性：上游.gitignore忽略AGENTS.md和整个assets目录，显式放行原样AGENTS及assets/ea_robotwin小型URDF/config/合同快照，避免后续代码搬迁遗漏部署FK依赖。Aloha helper已拒绝actual-joint标签冒充drive-target；增加该拒绝分支专项检查。完整往返脚本按官方loader真实签名移除不支持的dtype参数，保存前转BF16匹配部署精度；只终止自有尚未执行该旧调用的测试进程，使用全新v2输出目录重跑。

2026-10-13 新增部署边界回归：使用真实ObsPreprocessor/WAMPolicy条件构造/JointInferenceEngine，检查三相机canvas位置、20D EEF与2D arm mask传递、5视频帧/40动作时间合同，以及oracle/空arm/nonbinary arm/nonfinite EEF/missing EEF拒绝；仅mock模型generate与schedule，模型本身仍由完整foundation往返独立验收。新FK拒绝合同及源行/payload专项3 passed。

2026-10-13 单步官方分布式验收启动：现场nvidia-smi确认5/6空闲，CUDA_VISIBLE_DEVICES=5,6/NPROC_PER_NODE=2，官方torchrun->Accelerate->DeepSpeed，BF16/ZeRO2，CPU初始化、真实adjust_bottle、batch1/rank、seed42、max_steps1、save_steps1、WANDB禁用，输出outputs/setup/official_gpu_smoke，仅短测不启动长期训练。CPU完整往返继续运行；两项完成需终态及实际报告/checkpoint证明。

2026-10-13 完整往返目录审计发现短测脚本遗漏checkpoint finetune路径的tokenizer relay：Wan save_assets仅从可读model_path复制，而foundation配置保留上游占位路径。正式trainer已有copy_ckpt_artifacts，短测复用该函数，不改共享加载逻辑。向正在测试的v2自有输出目录补齐相同tokenizer资产，保留现有真实更新权重；重载终态仍须实际验证。

2026-10-13 v2重载先于tokenizer补齐已经以FileNotFoundError终止，保留失败日志与已更新完整权重，未重跑AdamW。新增独立smoke_ea_deploy.py复用官方严格loader、merge_deploy_cfg和JointInferenceEngine，允许对任一已保存EA run离线重复部署检查；从真实当前源行提供EEF/arm/proprio且不传oracle，检查40x14有限值与binary夹爪。补齐tokenizer后用此独立入口复验。部署adapter回归6 passed，覆盖实际preprocessor/policy/engine边界。

2026-10-13 官方双卡BF16/ZeRO2首轮在AdamW更新OOM：前向/反向已执行，但PyTorch默认foreach在扁平optimizer shard上申请11.27GiB临时sqrt，GPU只余9.27GiB。核对安装版torch/optim/adam.py后，单纯foreach=false的single-tensor路径仍会为该巨大flat shard分配sqrt。新增可选training.adam_foreach/adam_fused，默认null保留官方其他variant行为；EA入口显式foreach=false/fused=true，使用PyTorch原生fused AdamW就地核函数避免分母大临时量，不改模型、AdamW算法、超参或优化器state精度。保留首轮失败日志，在GPU5/6确认释放后重测。

2026-10-13 部署真实开环已生成成功报告ea_full_deploy_v2.json：BF16完整strict reload、官方JointInferenceEngine、当前观测无oracle、两步生成40x14有限动作、夹爪0/1、更新后的alpha精确保留。RoboTwin源码get_left/right_arm_jointState确认为get_drive_target，joint_action.vector拼接该值；新FK client与源训练drive-target输入语义一致。推理成功不构成闭环或速度结论。

2026-10-13 用户询问适配是否保证实验效果：明确不作保证。新增局部数值保真检查，在相同native14头/权重/输入下关闭EA conditioning/residual，要求新增循环的视频/动作预测逐元素等于未改官方joint-forward；仅验证工程循环未引入额外变化，不证明80D->14D、帧/布局或EA融合的效果等价。效果需同数据/预算、多seed、闭环对照，单步与tiny检查不替代实验。

2026-10-13 局部原forward parity 1 passed：同native14头/权重/输入、tiny Wan关闭EA condition/residual，新循环的视频和动作预测逐元素等于原joint-forward。源EA当前全文仅helper import路径不同、原helper函数一致、AGENTS一致；最新比较在source_contract_comparison.json。审计脚本最初误用仓库外层路径和相对import替换字符串，已依据真实package路径和diff修正，未修改EA模块。

2026-10-13 最终工程验证：官方双卡BF16/ZeRO2/完整6048.9M可训练参数/fused AdamW更新一步、最终保存、进程exit0；loss约1.3338。输出official_gpu_smoke_fused/2026-10-13_04-16-38，2162 tensors/24,869,359,726 bytes，alpha=+0.0001001358。此官方产物又在物理GPU5经strict loader+JointInferenceEngine两步无oracle推理通过，40x14有限值、夹爪0/1、alpha精确保持，exit0，测试GPU释放。source/raw数据未修改；README/分析/隐患更新工程完成与性能未知边界。记录official_gpu_train_verification.json及ea_official_gpu_deploy.json，不声称闭环、长期稳定或效果等价。

2026-10-13 训练耗时问答：核对双卡首步9.76秒/global batch2，排除checkpoint保存混入；交叉核对论文附录B的Clean2Random 10,740更新/Full118,655更新，均global batch256。现场汇总现有Clean50任务/2500episode/557651窗口，5epochs在当前microbatch吞吐下线性外推约157.5天，首步不是稳态排期证据。公式、官方与当前样本暴露量区别、micro/optimizer-step计数及测量范围记入docs/2026-10-13_OpenWAM训练吞吐与预算估算.md；未启动新训练或改变核心代码。

2026-10-13 UTC：用户授权 GPU5/6 batch 容量与更新时间实测。新增 scripts/benchmark_ea_batch.py，仅对官方 trainer.log_step 收集逐步时间/显存/损失，复用原始训练循环、BF16/ZeRO2/完整模型/fused AdamW，grad_accum=1、save_steps=0；数据只读 adjust_bottle，输出 outputs/batch_benchmark。无核心架构/优化规则变更；最大 batch 与稳态吞吐须等待真实更新/OOM 边界，不以预估代替。

2026-10-13 UTC：连续容量探测发现原单优化器组在batch1和batch2的第2次更新均ZeRO2 FP32 gradient partition转换OOM（11.27GiB），撤销对一步smoke可持续性的暗示。容量测试使用现成action_lr=video_lr=learning_rate=1e-4配置生成等值三优化器组，缩小临时分片；不改模型/loss/每参数AdamW超参数，待实测。测试脚本新增同进程真实batch sweep；调用安装版DeepSpeed.set_train_micro_batch_size，保持grad_accum1，rank采用同seed全局随机索引的互斥分片，官方训练循环/更新路径不变。输出sweep_groups；仅测试入口，不改生产trainer。

2026-10-13 UTC：三等值组仍在第2步9.31GiB转换申请OOM，reserved未分配约10GiB、allocated约67.4GiB；仅粗分组不足。benchmark入口增加按200M元素有界优化器组，参数顺序/覆盖/唯一性与lr/betas/wd/eps/fused/foreach逐项assert不变；ZeRO最大临时梯度转换约<=0.4GiB，AdamW算法不变，生产核心无改动。新测sweep_bounded启用PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，逐档实际batch；未通过前不宣布持续训练问题解决。

2026-10-14 UTC：按用户指定OpenWAM-alpha_EA-RSIG-Lite_2026-10-14.md重建独立Lite路径；授权范围为实现准备和CPU验证，禁止本轮实际四卡调试。新增ea_rsig_lite架构/模块/reader，保留官方80D policy+state head和33源帧/9视频帧/32 action、联合FM原目标与注意力mask；当前帧VAE patchify一次+轻量投影，不执行观测DiT，不插入主序列token，不调用Video Residual。15x512 EA latent只经cross-attn+zero-init out在mixed block0之后给Action hidden加残差。辅助loss名义权重.025/.01/.05，支持warmup/joint/action_only及A/B/C；warmup冻结原主干，B joint监督可达共享patch embedding，性能/硬件均待验证。

数据契约审计发现原始RoboTwin-v6 endpose是wxyz且相对oracle TCP沿local X少0.12m；官方reader接口按xyzw解释。新增LiteRoboTwinSource仅在读取边界转换四元数，模型内仍官方col-based Rot6D+绝对EEF；TCP context由当前观测endpose+已知0.12m刚性偏移生成，不取oracle EEF作为模型输入。新增部署配置显式wxyz，client在边界与控制器相互转换，原默认xyzw路径不变；尚需真实控制闭环验证。Plan按raw oracle重新生成8/16/32，每view bbox按自身图像尺寸归一化，延用角色ID/valid/无可观测Goal屏蔽，source HDF5只读，sidecars与EEF统计输出outputs/ea_lite/data。

四卡准备：新增Hydra配置/默认CHECK_ONLY启动器、独占四A100资源门槛、诊断和保存后计划退出脚本；max_steps按micro计数，默认acc8/global32/20opt。keep_final_resume_state仅显式开启时保留full resume状态，原默认清理行为不变，支持未来同max_steps计划两次恢复。trainer/reduce_step_metrics额外透传EA loss与mask/门控诊断，Baseline原有四指标运算保持。新增CPU真实tiny Wan防错/梯度/保存恢复测试与真实Foundation CPU载入检查；运行结果未出前不记通过。已终止上一日自己挂起的旧双卡benchmark PID359451/403897/403908，保留所有失败日志，未操作其他作业。

2026-10-14 UTC Lite 准备验收：Foundation CPU实际完整加载2089 tensors、85新EA tensors、80D heads零重置，总参数12420900941、C warmup trainable13687328；50任务2500episode557651源帧的原始Plan8/16/32与Clean EEF统计生成完成，官方窗口555151，所有sidecar/source元数据及stats hash预检通过，实际首/中/末三窗口和相机bbox网格检查通过。最新CPU回归62 passed/1 anyio热导入warning（20.70s），覆盖tiny Wan checkpoint开关/FP32与BF16 identity/因果/当前条件一致/两步梯度/两次CPU full-state save-restore及旧V3兼容。部署YAML已按实际OmegaConf直接加载修正为独立配置，action窗口键num_frames=33；新增未来Lite离线推理检查脚本，未执行GPU推理。A/B/C实际CHECK_ONLY config resolve通过；官方joint架构/backbone与原配置文件无diff，AGENTS与源逐字相同。新增专门准备文档并更新思考与隐患，明确新旧合同与CPU/GPU证据边界。本轮无任何四卡/GPU训练或推理；容量、吞吐、全模型部署与闭环/方法效果保留为待验收。

2026-10-14 UTC 跨服务器交接（用户明确要求追加到原方案并准备脚本）：原方案第1–14节字节保持，末尾追加第15–22节，覆盖实现合同、旧OOM方案与更正、CPU证据、三类搬运资产、新机环境/路径/预检、四卡5→10→20恢复协议、单机多卡预算、部署与未通过门槛。修正install_ea_environment.sh默认Python/uv为可迁移命令，并用锁文件过滤旧editable绝对路径；新增relocate_ea_lite_manifest.py只重定向路径且保留源size/mtime与label/stats hash。原四卡入口默认不变，新增EA_NUM_GPUS/EA_GPU_NAME参数及单机multigpu薄入口，preflight按显式卡数/型号检查，仍默认CHECK_ONLY；不改变模型、loss或训练算法，未扩展为多机。新增package_ea_lite_handoff.py打包工作区、sidecars/统计和小证据，不含权重/raw/venv/.git/Cosmos gitlinks，输出SHA清单。13项纯CPU迁移/启动测试通过（6.18s），原模型62项CPU结果作为历史证据保留；无GPU分配/训练，也未在目标服务器实际安装或通信验证。

2026-10-14 UTC 启动加速：按用户要求将反复数据发现/审计移出日常启动。新增cache_ea_lite_startup.py离线复用已验收manifest/labels/stats，保存指令/scene/图像尺寸为manifest.ready.json（50tasks约2.8MiB），去掉startup_metadata后与原manifest完全相等。官方RoboTwinDataset仅增加optional prepared_metadata（默认None仍原路径），Lite读取预备长度与元数据，跳过启动全量glob/HDF5探测与指令扫描；窗口、动作、图像、normalization/masks/prompt计算不改。prepared数据首次访问每条轨迹检查source size/mtime，sidecar按需hash。preflight新增full/fast，独立审计默认full，训练入口默认EA_DATA_CHECK=fast和manifest.ready.json，快检0.343s；缓存缺失失败而非自动生成。19项CPU启动/迁移测试通过（含冷依赖导入553.40s），官方reader32 passed in3.70s/1模型集成项未重跑。只改数据初始化/校验时机，无GPU测试、无端到端启动提速量化；主文档追加第23节，更新完整交接包，保留旧包和历史证据。


## 2026-10-15 02:26:34 UTC — 空闲四卡Lite大batch容量测量

用户授权GPU0–3从bs4向上短测并跳过重复数据预检。现场确认四张A100-80GB各仅4MiB占用/81150MiB空闲；先启动现有debug_ea_lite.py的C joint真实全参bs4、accum1、20次AdamW更新、save0，复用manifest.ready.json，跳过独立preflight，不修改模型/loss/参数组。

为避免每档反复加载完整模型，复用benchmark_ea_batch.py已有DeepSpeed动态batch扫描，新增可选EA_BENCH_BATCHES和EA_BENCH_STEPS_PER_BATCH控制起点/档位/次数；新增可选EA_BENCH_PRODUCTION_LOADER=1，调用原trainer.build_dataloader与Accelerate分片、真实worker预取，每档真实batch长度断言。原随机同步reader sweep作为未设置新开关时的历史路径保留；不启用有界参数组，不改AdamW超参或主训练循环。语法编译通过；新的扫描路径与容量/速度仍待GPU真实更新验证，不把导入或首步当通过。输出outputs/ea_lite/capacity_20261015，其他卡和其他作业不操作。


## 2026-10-15T02:54:48.732039+00:00 — 用户授权Clean50 Lite C joint五epoch正式训练

用户明确要求GPU0–3、bs64、acc1/global256、Clean全量5epochs，并将checkpoint间隔指定为2000updates。仅通过CLI覆盖training.num_epochs=5/max_steps=null/save_steps=2000，保留原EA权重.025/.01/.05、video/action LR1e-5/base1e-4、BF16/ZeRO2/fused AdamW/checkpointing、seed42及关闭color jitter。独立数据预检跳过；manifest.ready与reader原检查不变。用户指令对本run覆盖旧“仅短测、不长期训练”的范围限制。

使用现有benchmark_ea_batch.py的非sweep路径（SWEEP=0、GROUP_ELEMENTS空），官方trainer原循环+逐步loss/显存JSON，不挂额外梯度hooks，不启用有界optimizer组；nohup后台torchrun PID823163，输出outputs/ea_lite/clean50_C_joint_bs64_5epochs_20261015。每2k保存权重+full-state，保留最近2组；正常结束另存最终权重，保留已有full-state。启动阶段尚不计训练成功；bs64短测显存余量极小，不擅自降batch/改loss或中止用户正式训练。


2026-10-15T02:56:46.269427+00:00 正式训练启动修正：初次nohup PID823163在命令返回后消失、日志空，未计任何更新；改为新输出目录内的launch_tmux.sh+tmux独立会话ea_clean50_bs64_20261015，PID825005，二次独立ps确认存活。保留失败记录；参数为用户指定5epoch、bs64、acc1、save2000，原模型/loss/data不变。


### 2026-10-15T03:20:40.433424+00:00：用户授权纠正正式SFT学习率并开启ColorJitter

用户先授权将本地自行降低的骨干学习率纠正回官方1e-4，随后明确要求开启ColorJitter。修改configs/train_ea_lite_4gpu.yaml action_lr/video_lr为1e-4；保留三个等学习率优化器组，避免历史单组ZeRO2临时显存问题。configs/dataloader/ea_rsig_lite.yaml enabled改true，幅度0.2/0.2/0.2/0，复用官方reader clip一致增强实现，无核心逻辑改动。旧配置备份在新输出目录*.before.yaml，旧run日志/指标保留。新run为outputs/ea_lite/clean50_C_joint_bs64_5epochs_lr1e4_jitter_20261015，从同一Foundation重新初始化，bs64/acc1/global256/5epochs/save2000/原EA权重保持，prepared启动且跳过独立重复预检。已解析配置，真实更新与新增强下容量/速度待验证；旧run未到2000步无权重checkpoint，不能把日志保留称为权重保存。增加增强不改变窗口数或10845调度更新，可能增加CPU开销。下一步结束旧run、tmux持久启动并确认四rank真实更新。


### 2026-10-15T03:54:06.257243+00:00：用户授权Baseline跨集群训练包与Slurm流程

目标/home/mingfeihangroup/xiaoming，incoming上传、projects/OpenWAM解压、ckpts存Foundation；分区mhan0035、单节点4×A100，不设置time。新增configs/train_alpha_baseline_clean50.yaml与scripts/cluster下baseline launcher、sbatch、一次性路径准备、复用旧installer的环境入口、独立打包器，无核心模型/数据逻辑改动。Baseline为官方joint_self_attn/80D，数据沿用现有wxyz适配+prepared reader、auxiliary=false，因此不添加EA模块/损失/输入；bs64/acc1/global256/5epochs/LR1e-4/ColorJitter开启/save2000、fused AdamW/BF16/ZeRO2/等LR三组与当前配对预算。源数据/当前训练不改写。

用户后续明确要求保留EA标签，数据包包含2500个Clean HDF5逻辑35,943,837,132 bytes、全部EA labels/stats/ready manifests及指令/scene信息，不包含MP4/PKL回放。代码包排除venv/git/log/历史权重，Foundation单独包。打包器dereference并仅写regular-file，PAX精确纳秒mtime，流式每文件和归档SHA256；已用软链接输入完成GNU tar解压roundtrip，实字节/无link成员/纳秒时间/hash通过。Hydra参数解析与Shell语法检查执行中/结果见交付记录。目标gnode06目前用户报告drng，可能排队，目标CUDA/NCCL/实际训练未验证；bs64按80GB档，40GB需另配。完整说明docs/BASELINE_CLUSTER_TRANSFER_20261015.md。

2026-10-15T04:04:37.742739+00:00：按用户要求通过hf-mirror下载OpenWAM-Alpha-Sim-RoboTwin-Clean2Random，放在Foundation并列目录。revision 9bb966823547bc959800b45e9bb4005e9c2a3db3，9文件均通过上游大小/哈希验证；主权重24813767464 bytes、SHA256 2cab63b550ff45a52fbde4adc40ee2bdb7d4bafe5fa0dd6879e41e22ca2ff95f。复用下载器新增--repo与1–16并发分段续传；8连接直连镜像返回的获准CDN、requests.trust_env=false，保留旧下载前缀，最终完整SHA校验后清理本次临时分段。下载边界/字节拼接/Range拒绝共3测试通过。证据位于新目录mirror_inventory.json、download_verification.json、asset_verification.json；没有修改训练配置或加载模型。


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


### 2026-10-15T09:01:37.765669+00:00：目标集群ensurepip缺失的环境安装修复

用户在(base)执行cluster安装器，系统python3.10缺ensurepip，旧python -m venv失败并留下半成品。仅修改scripts/cluster/install_environment.sh：先找uv，缺工具时明确提示在活动环境安装uv；不完整.venv改名备份后用uv venv --no-python-downloads --seed创建，不依赖系统venv包；健康环境复用，单独缺pip时uv补pip，继续原锁定依赖安装主体。无模型/数据/训练配置变更、无sudo或系统包修改；本机正在训练的.venv未改动。真实/usr/bin/python3.10无ensurepip的隔离恢复验证通过，失败文件保留、pip/activate及UV_BIN交接通过；主体Torch安装用stub隔离，目标完整安装仍待用户执行。说明ENVIRONMENT_ENSUREPIP_FIX_20261015.md提供无需重传数据的命令。已交付原43GB大包保持不变，另提供小安装补丁。


### 2026-10-15T09:22:49Z：Hanhai CUDA module 与独立 Python 环境衔接

用户确认目标集群 source /etc/profile、module load cuda/12.8、nvcc 检查成功；旧 DiT4DiT Slurm 同样加载 cuda/12.8，但旧 cosmos Conda 不用于 OpenWAM。复用既有 OPENWAM_CLUSTER_SETUP 入口，新增 scripts/cluster/setup_hanhai.sh，在 /etc/profile 与 module 初始化期间关闭 nounset，之后恢复严格模式，并设置 PYTHONNOUSERSITE=1；baseline sbatch 与训练参数不改动，train_baseline.sh 仍选择项目 .venv。迁移文档提交示例显式传入 setup、gnode06 和 gpu:a100:4。PyTorch cu128 依赖的 nvidia-* Python 运行库保留，不因加载系统 CUDA module 手动卸载。Shell 语法检查通过；未在本机加载目标集群 module、未启动或停止训练，目标计算节点的驱动兼容性、CUDA 扩展编译和 NCCL/真实训练仍待提交验证。原迁移大包不改写，目标服务器需另行创建或同步新增 setup 文件。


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


### 2026-10-16T03:17:18.137160+00:00：按用户要求绘制当前 EA-RSIG-Lite 架构图

参考用户提供的docs/image.png与实际Lite bridge、V3 core及forward/loss实现，新增docs/figures/OpenWAM_alpha_EA_RSIG_Lite_architecture_20261016.svg及3600x2600 PNG、图注说明、绘图脚本与imagegen提示词记录。图中明确当前干净首帧VAE+patch输入、EA Ground/Relation/Progress/Plan、15x512 tokens、block0后的Action-only Q/KV交叉注意力及零初始化残差，以及训练专用130D标签/loss隔离。先用内置image_gen生成视觉参考，因连线歧义，最终使用独立SVG脚本固定拓扑；resvg-py仅安装在/tmp独立绘图环境，未修改训练.venv。原始docs/image.png保留。最终SVG XML和PNG尺寸/完整性检查通过，并人工查看连接方向；这只是现有实现的架构说明，不新增模型/数据/训练策略或训练结论，不启动或停止实验。


### 2026-10-16T08:37:31.209655+00:00：用户授权 Multi-Layer Relational Sidecar 独立框架搭建（进行中）

原因：旧 block0/clean patch Lite 保留供已有训练验证，新方案需要在原MoT block7/15/23后读取受保护当前帧，跨层维护15×512关系状态并分层写回Action。用户已明确授权实现和MyWAM备份，不另改旧训练或评估作业。

新增模块 relational_sidecar.py（模块与架构分别独立文件）、独立model/data/train/deploy配置、离线Aloha准备入口及20-update诊断启动器。原主干FM只增加默认不使用的显式 forward_fn 参数，EA输出在一次loss调用内局部返回，避免模型级缓存；旧Lite/module/launcher不覆盖。加入registry导入。标签从用户指定4350集合的raw/aloha重建，保持绝对EEF80D/32动作/9视频/8-16-32和wxyz边界，goal grounding同时mask goal_valid。运行时H×W直接对应L形画布；beta零、projection非零初始化；warmup/action_only/joint显式区分；compile/cache关闭。

改动范围含模型、辅助监督数据构建、配置、启动/部署和测试。实现决策及未完成验收见 docs/RELATIONAL_SIDECAR_IMPLEMENTATION_20261016.md 与原规划第9节。旧版代码本地压缩快照已完成，远端分批上传进行中；CPU结构测试、源数据重建进行中，当前不宣称通过或效果提升。四卡A100/ZeRO2容量吞吐、完整Foundation新模块训练与闭环尚待硬件验证。


### 2026-10-16T09:09:45.620044+00:00：MyWAM备份CI兼容性修复（独立分支）

用户要求检查推送后run failed。确认两次旧版备份CI的真实失败为107项lint债务及Transformers最新版/torch2.7.1的hf_storage收集错误。独立工作树只作等价排版/import清理、测试lambda等价def，并新增CPU-CI约束5.19.0/0.41.0/Ruff0.11.9，feature/fix分支也触发CI；不跳过原测试、不取消lint。源训练工作树和环境保持。Ruff通过，AST排除imports后仅测试lambda存在差异；远端复验待run结果。详见docs/CI_FAILURE_ANALYSIS_20261016.md。


### 2026-10-16 UTC：CI第二轮可迁移性修复
原因与证据：远端38878693936的两个失败。将旧Aloha FK配置从服务器绝对路径改为仓库相对路径，在共享AlohaEEF入口定位；增加异cwd验证。修正旧BF16测试fixture的Tensor类型判断。无策略数学/权重/动作合同改变，原始备份保留。详见docs/CI_FAILURE_ANALYSIS_20261016.md。


### 2026-10-16 UTC：新Sidecar数据和CPU链路验收、双卡短测启动
指定4350集合中Aloha2500轨迹离线准备完成，原始HDF5只读；50任务150真实增强reader窗口、EEF动作/状态往返和A/C数据一致通过。真实Foundation CPU继承2089 tensors/heads不重置。新Sidecar CPU用例通过，组合40pass/1旧fixture错误已修。现场5/6空闲A100两卡启动独立2更新warmup、完整状态保存短测，不改变正式4卡配置，不操作其他作业。设置与未验证范围见独立交接文档。


### 2026-10-16 UTC：Inductor非必要启动池
双卡首次启动现场可见每rank一个torch/_inductor/compile_worker/__main__.py --workers=32子进程，伴随GPFS I/O等待。读取当前torch async_compile.py源码确认TORCH_WARM_POOL=0只跳过import-time AsyncCompile.warm_pool；新Sidecar训练入口设置此变量，模型forward/loss/精度/优化器不改。shell语法及AST核对通过；当前已运行进程不会因此动态改变，不重启已有训练。未宣称消除全部冷启动时间；依赖导入和权重加载仍存在。GPU梯度更新/保存恢复仍待真实验证。


### 2026-10-16 UTC：启动I/O隔离验证
双卡两次真实更新、全量状态marker保存已通过，CPU importtime正在独立测量。原.venv约15GB，位于GPFS，计划复制到独立/dev/shm/openwam-sidecar-runtime-20261016.*目录作本机临时只读运行副本；不安装/升级/改写原环境，不复制原始HDF5。当前tmpfs空闲约482GB、主机可用内存约830GB、cgroup内存无有限配额，副本约15GB，非永久部署产物。新launcher用选定python -m torch.distributed.run代替torchrun shebang，确保OPENWAM_VENV实际生效；其余分布式参数不变。shell语法通过，实际新环境完整启动/恢复仍待验证，不能宣称提速结果。


### 2026-10-16T13:17:09.200360+00:00：用户授权新Sidecar四卡正式10epoch训练

使用共享盘.venv，GPU0–3，指定4350集合内Aloha50任务2500轨迹，prepared manifest不重建。joint全参，ColorJitter .2/.2/.2/0、BF16/ZeRO2/checkpointing/fused AdamW、base/action/video LR1e-4、seed42沿用wrist020正式方案。旧Lite bs64曾近80GB，本次新增三层模块采用bs32/acc2/global256，既有小区间训练不能保证新batch容量；不声称已验证joint最大batch。epochs10/max_steps null，save4000micro=2000updates，最近2组+最终完整状态保留。

新增独立配置、正式入口及launcher；原trainer/旧Lite启动器不改。入口不装grad hooks，只保存轻量per-rank指标。CPU权重与optimizer准备完成后、DeepSpeed大规模GPU迁移前四rank同步；rank0写handover/cpu_ready.json，至少90秒并等待四张卡均free>=70000MiB才放行。初始CUDA/NCCL仍会产生少量显存，不把此阶段称为完整GPU迁移；用户自行结束旧进程，本agent不发kill。门槛逻辑模拟验证了90秒与最后一张卡未释放时持续等待，Ruff/shell检查通过。

启动记录：outputs/sidecar/aloha50_C_joint_10epochs_20261016T131709Z/launch_record.json；tmux=sidecar10e_20261016T131709Z；日志=outputs/sidecar/aloha50_C_joint_10epochs_20261016T131709Z/train.log。当前准备启动，首次joint更新/显存吞吐/保存恢复和闭环仍待真实结果。

### 2026-10-17 UTC：用户授权 ManiSkill 六任务原版 baseline 10 epoch

目的：按用户要求，在指定20260922六任务集合训练原版OpenWAM baseline，每卡bs64/acc1/global256，GPU0–3，10epochs，绝对EEF，Foundation warm-start。先读20261016 Franka pipeline与docs/思考与隐患.md；源LeRobot action7是delta，不能当作绝对EEF，完整集合必须按derived manifest取补采aggregate轨迹。

独立新增openwam/maniskill_eef_contract.py、dataloader/maniskill_absolute.py、scripts/prepare_maniskill_baseline_data.py、train_maniskill_baseline.py、train_maniskill_baseline_4gpu.sh及两份maniskill配置；不改既有模型、trainer、RoboTwin reader或旧实验。仅新入口动态注册reader；log_step包裹只记录有限指标和峰值显存。基于原Panda CPU delta controller重建基坐标panda_hand_tcp绝对command target，xyz+rotation6D+grip占80D中0:10，其余mask false，无RoboTwin工具偏移。action[t]对应观测t到t+1，不把next-achieved pose充当command。构造输出outputs/maniskill_baseline/data_absolute_eef_20261017/，保留原HDF5只读直读RGB；存numeric NPZ/stats/带hash和源size/mtime的ready manifest，无EA输入/辅助loss。

训练沿用默认dual_system joint_self_attn、AdamW1e-4/.9/.95/wd.01、BF16/ZeRO2、gradient checkpointing、33原始帧/stride4/32commands、384x320、seed42、5%warmup/cosine/min.01。CPU初始化、等LR三参数组和fused Adam沿用已验证A100显存实现；不改变学习率。用户要求仓库默认配置，本版ColorJitter遵从仓库默认关闭（不同于先前RoboTwin显式开启实验）。保存2000updates、最近2组及最终完整状态。新增check_maniskill_controller.py、check_maniskill_baseline_data.py、check_maniskill_expert_replay.py进行实际数据/控制合同验证。当前构造和检查尚在进行，GPU更新及完整物理回放结果待后续如实追加。

2026-10-17T05:09Z追加：6000轨迹/542009窗口准备成功，原记录success各任务1000/1000。54真实窗口及时序/单臂mask/RGB源像素/尾部padding、64样本shape检查通过（34.46秒）；实际PandaWristCam控制器18轨迹/1614步复核通过。完整物理replay仍被容器Vulkan/URDF渲染材质阻塞，明确留作闭环评估前门槛，不当成回放成功。05:09:08Z已在持久tmux启动GPU0–3四卡torchrun，配置bs64/acc1/global256/10epoch；启动门槛通过，正加载模型。run=outputs/maniskill_baseline/six_task_bs64_10epochs_20261017T050252Z，数据/配置代码hash在launch_record.json。后续真实更新结果继续记录专门实验文档。

2026-10-17T05:20Z启动验收追加：四rank均完成8次bs64/acc1/global256真实更新，全部loss/grad norm有限且grad norm>0，无OOM；总训练预算21180updates/10epochs。原版baseline6021.2M trainable、Foundation结构0override。除头两步初期均速12.94s/update；NVML最大80963MiB且GPU0free190MiB，保留用户指定batch但不宣称长期/保存稳定。完整证据outputs/maniskill_baseline/startup_verification.json及专门实验文档；run持续运行，未操作其他实验。


## 2026-10-18T06:25:13.393341+00:00 — 双轨RoboTwin复现实验准备

用户明确授权独立官方源码/资产/Conda环境重建及Sidecar20k在现有环境完整评测，GPU按0–3/4–7分组；不修改模型/训练/数据。复用现有standard/parallel/serve入口，新增显式deploy/policy配置、runtime及任务子集参数，默认旧行为保留；复用服务严格比对配置hash。新增镜像资产下载器，固定revision、支持断点、上游size/SHA256与本地逐文件比对。Sidecar现有实现拒绝DiT cache且不支持原compile路径，使用其原有部署配置与wxyz训练合同；历史模型的cache/compile开关差异单独记录，另做同配置控制，不能将历史分数称完全相同部署的公平对照。Sidecar权重只暴露用户指定20000文件，保留原训练目录。当前依赖下载/模型加载中，不称闭环通过。


### 2026-10-18T16:28:03.303620+00:00：按用户授权切换新环境Sidecar与独立加速验收

用户明确要求停止旧环境Sidecar及四路关闭优化原模型对照，保留新官方环境原版五任务轻量诊断，并将大部分GPU转向新环境20k Sidecar，探索cache/compile同时开启。旧三master已SIGTERM并确认无running项，产物保留为incomplete；旧19000/19500闲置模型释放，19400官方模型/原生诊断不动。先复用旧Sidecar已加载模型在新Conda/新RoboTwin做两个2条链路smoke（不并入正式成绩）。

新增仅显式运行时安装的benchmarks/robotwin/sidecar_fast_runtime.py：默认训练/部署/架构源码不改；编译对象是完整Sidecar forward，含7/15/23三处read/write，禁止复用原版foundation-only编译循环。沿用Base.generate原生联合video/action velocity缓存（0.99/max3、每generation reset），其近似跳步会改变输出，须单列加速结果且验收。check_sidecar_fast_runtime.py先以两真实RGB/正确wxyz state固定输入比较eager/缓存/compile/二者，记录CUDA同步耗时、完整动作、缓存统计和实际生成kernel；compiled对各自eager参考数值容差atol0.005/rtol0.01并非严格bitwise。尚未验收通过，不能宣称可用/提速。原文件不覆写，GPU0单独验证中。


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


### 2026-10-19T02:30:34.355454+00:00：32k独立GPU5/6评测

用户明确授权32k cache+Sidecar FFN评测；评测checker仅新增可选strategies（默认不变），本次限定ffn并保留原数值门槛；模型/训练数学不改。固定32k SHA、独立A100 runtime与sm80扩展，过程与限制详见docs/ROBOTWIN_SIDECAR32K_GPU56_20261019.md。未知/空/重复strategy自检查通过，真实GPU检查与闭环待完成。


### 2026-10-19T08:26:30.353305+00:00：32k推理消融准备（未启动GPU实验）

用户要求对adjust_bottle/place_shoe/beat_block_hammer两域做完整、关闭和局部EA推理消融。新增benchmarks/robotwin/sidecar_ablation.py与serve_sidecar_ablation.py，仅独立评测进程配置full/off/first_write/last_write；不改训练/架构/默认部署，不写权重。off复用已有sidecar_enabled=False，局部组只保留block7或23写入，三处关系读取更新保留。已有五项真实tiny CPU检查通过，新增编译重置回归及stage调用检查复验中；未据CPU宣称32k真实数值/成功率验收。

主要实验统一关闭cache，原FFN数值容差不变；off无分支kernel须单独验收，不能误报编译执行。六个条件共享固定专家manifest/指令/seed，四组先同前20条再至100条，总2400rollout。和旧native协议成绩分开，不用旧部分结果充作配对full。完全关分支仍是共同训练后的主干，不是无EA训练baseline；token混合不能当语义能力完全分离。本机5/6各余约11–12GB，无法加载模型，未自动排队抢卡/终止其他作业；待明确可用资源。方案与边界见docs/SIDECAR32K_INFERENCE_ABLATION_20261019.md。


### 2026-10-19T08:28:57.819433+00:00：消融CPU验收完成

`tests/benchmarks/test_sidecar_ablation.py`最终6项通过（150.22秒，包含共享盘导入等待），实际tiny模型覆盖四组输出、write/stage调用、权重不变、配置guard及编译重置不恢复write。两个运行时入口语法检查、git diff --check通过。四组cache关闭配置检查通过。尚未加载真实32k模型做本次消融GPU数值检查、未构建本次固定专家manifest、没有闭环成功率；需可用GPU资源后执行。

### 2026-10-19T09:17Z ManiSkill Sidecar 独立训练适配

原因：用户要求落实六任务ManiSkill数据上的Sidecar训练代码、执行指令与说明文档，进行baseline控制变量对照。此前只有绝对EEF baseline reader，RoboTwin Sidecar reader及旧ManiSkill125D标签不能直接使用。
变更：新增maniskill_sidecar_contract、ManiSkillSidecarDataset、离线准备器、独立dataloader/train配置及训练入口/四卡脚本。复用既有baseline轨迹精确映射、absolute-command EEF80D/10有效维、统计/RGB/文本、原trainer指标记录和block7/15/23 Sidecar数学；只新增loss-only130D监督。用原T+1世界TCP/物体轨迹重建8/16/32局部方向，分割bbox仅front/hand有效，track1及第三视角无效；物理contact阈值1e-6N，near .1m，goal映射.5m。独立入口纠正部署说明JSON中RoboTwin坐标描述，不改模型权重/forward。默认joint、bs32/acc2/global256、10epoch、每4000micro=2000update保存，ColorJitter关闭以对齐当前ManiSkill baseline。原baseline、现有Sidecar架构/训练核心及正在运行进程不改。
验收：实施中；需全量离线数据核对、真实窗口/分割抽查、单臂tiny模型梯度与配置/脚本检查。无GPU训练或闭环效果结论，不启动正式训练。bs32四卡在ManiSkill上的实际容量/吞吐、保存恢复待用户执行短测。

2026-10-19T09:20Z 保存边界更正：检查公共trainer后确认542009窗口/bs32/四rank的轮长4235micro为奇数，acc2的固定4000micro保存可能处于未完成累积。独立Sidecar配置改为save_steps=4235（每轮末，约2118updates）；保留公共trainer不变。说明文档明确轮长/GPU数改变须复核，不能将2000updates间隔描述为精确。本次单臂tiny初测4项通过，测试进一步改用实际action_is_pad掩码后复验。

### 2026-10-19T09:50:30.358939+00:00 ManiSkill Sidecar 交付验收

全量构造与独立reader验收通过：6000轨迹/542009窗口、全部label/derived SHA和baseline身份、54原RGB/动作/状态/mask/文本窗口、原分割bbox与原姿态局部plan、32样本batch。新增文件Python/bash/whitespace检查通过，最终CPU5项通过（188.18s）。配置比较仅batch/acc/save_steps/output不同，其余训练字段和图像处理与ManiSkill baseline相同。
独立入口额外验证实际sharded轮长的保存同步边界，默认4235micro末保存；resume沿用原完整状态加载，但恢复trainer_state中真实opt_step，防止奇数轮末部分累积导致global_micro//acc少计。相关CPU检查已通过，真实GPU恢复尚未验收。导出描述JSON修正为Panda/base/TCP，不更改Sidecar主干/forward或公共trainer源文件。
数据：outputs/maniskill_sidecar/data_absolute_eef_20261019/manifest.ready.json（约138MiB标签+manifest，引用原baseline numeric/stats及源RGB）。说明：docs/MANISKILL_SIDECAR_TRAINING_20261019.md。证据：outputs/maniskill_sidecar/verification_20261019/acceptance.json和data_checks_20261019.json。未启动GPU短测/长期训练，未改现有baseline进程/数据/配置；四卡容量、吞吐、GPU保存恢复及闭环效果待实际执行。


## 2026-10-19T14:10:21.890139+00:00：用户授权RoboTwin结束后自动接续ManiSkill

监督进程PID2193441，脚本scripts/supervise_maniskill_after_robotwin.py，状态/日志/spec位于`outputs/maniskill_sidecar/handover_after_robotwin_20261019T140623Z`。现场状态waiting_for_robotwin_completion，PPID1，独立会话，不依赖当前对话存活。当前RoboTwin仍正常训练，未终止/修改它。

放行条件：固定本机boot与原torchrun/四rank PID start_ticks；原进程全部退出后，四rank最终microstep均42960、最终Saved final日志和对应完整safetensors header/size必须满足；然后等0–3各A100-80GB且free>=70000MiB，确认MASTER_PORT29886可用后只启动一次。若前序异常未到终点，则记录predecessor_incomplete_no_launch并退出；不误把崩溃/临时空卡当完成，不kill任何其他作业。通过持有flock和launched.json防同一接续重复启动。

接续执行用户原命令：CUDA_VISIBLE_DEVICES=0,1,2,3、CHECK_ONLY=0、bash scripts/train_maniskill_sidecar_4gpu.sh；MANISKILL_SIDECAR_OUTPUT_DIR在实际接续时生成outputs/maniskill_sidecar/joint_<UTC>，train.log写入该目录。保持现有joint/10epoch/bs32/acc2/global256/每4235micro保存/ColorJitter关闭，从Foundation新训练，绝非接RoboTwin权重继续训练。默认manifest为已验收6000轨迹/542009窗口的独立ManiSkill Sidecar ready；原baseline数值和原HDF5依赖保持。

已验证并复用现有`/dev/shm/openwam-sidecar-runtime-20261016.3vRKd9/venv`（总runtime约7.5GB），没有新增环境副本；Torch2.7.1+cu128/Accelerate1.15.0/DeepSpeed0.18.9/h5py3.16.0/torchvision0.22.1+cu128均从本地环境实际导入，核心依赖导入6.68秒，CHECK_ONLY配置解析exit0，代码/manifest与现有验收hash一致。若该本地副本消失，回退共享.venv；不安装包、不改原环境。模型权重/数据/输出仍在共享盘，不宣称6.68秒等于正式训练启动时间。

监督逻辑7项CPU测试通过，包含合成子进程完整接续、等待显存、防重复、前序失败不启动、四rank与权重完整性和PID复用检查；未实际提前启动GPU训练。该ManiSkill Sidecar的真实Foundation四卡显存/更新及完整恢复仍待接续后验收，既有未完成风险保留。新训练失败时记录maniskill_failed/returncode及train.log，不自动反复启动。
# 2026-10-19 UTC - OpenWAM ManiSkill baseline 六任务评估入口

- 17:39 UTC运行验收：双模型/12路真实闭环均启动，六任务首批共32条终态通过，首视频H.264检查通过；600条最终SR待完成，结果持续写入gpu56_100正式根。详情见专用评估文档，未以早期32/32外推模型最终效果。

- 最新规格：按用户追加改为每任务100条/共600条，GPU5/6各一模型+6仿真、12独立端口、每任务50+50分片；双模型Inductor缓存隔离。薄client改用已有benchmark prompt模块，修复误引训练包的pandas依赖；模型前做仿真环境依赖预检，不安装任何包。联合8项检查通过，真实模型闭环仍待验收。

- 并行追加：用户指定GPU5/6尽快评估，复用现有shared-engine server为12个独立策略端口；每任务50条分成25+25互斥shards，GPU5/6各6仿真。复用刚验收的六任务专家报告；原专家脚本只增加可选输出路径，不重复实现专家gate。分片与pool联合7项检查通过。正式权重/模型/预算/判据不改，权威结果根新增`parallel12`。

- 原因：当前Franka baseline训练的是绝对base-frame command EEF10，旧DiT4DiT delta7客户端不能直接使用；用户授权迁移必要评估实现。
- 变更：新增`benchmarks/maniskill/{single_eval,run_eval}.py`及README，复用现有官方model server、normalizer、transport、图像与EEF合同；绑定14K checkpoint快照，使用既有六任务test seeds、双控制器专家gate、H.264视频、逐episode/汇总和失败记录。
- 验证：CPU4项通过；独立源专家检查六任务双控制器共12回放成功；新runner模型加载和300条评估已启动，效果尚未形成完整结果。模型、训练、原始数据及DiT4DiT源码不修改。
- 运行合同与未解决门槛：`docs/MANISKILL_BASELINE_EVALUATION_20261019.md`。



### 2026-10-20T02:33:16.661422+00:00：最终42960权重GPU5/6独立标准评测

用户明确授权最终checkpoint_step_42960.safetensors（不是32k、不是消融）。权重固定到outputs/robotwin_eval/sidecar42960_gpu56_20261020T022957Z/checkpoint_step_42960，24862363126 bytes，SHA256 501addbed687e6d7587af60ab4480b9c79eaa2c8867d723b74d54e0acc9deb55；weight只读hardlink，config/stats/contract/tokenizer独立物化。42960micro=21480参数更新。

本机A100 GPU5/6初始各约81GB空闲，使用两份模型、每模型3独立同步端口/互斥计算锁，六路sim均限制在GPU5/6，不操作0–3上的ManiSkill或其他进程。模型沿用已验证本地RAM venv，仿真用官方Conda及此前独立A100 RoboTwin/sm80扩展，五模块hash复核与已验收一致；process-only现有gpucomp预加载及NVIDIA ICD修复保留，无驱动/依赖/模型源码改动。通用fallback TORCH_EXTENSIONS_DIR仍由旧runner指向共享目录，本次用已安装sm80库，不触发/清理通用JIT。

评测完整Sidecar，10步、32动作、CFG1、sync、wxyz自有stats、384×320、joint velocity cache .99/max3及Sidecar局部FFN compile；每份新权重须两真实fixture、原atol=.005/rtol=.01和真实kernel门槛通过才放行。保留官方native专家筛seed、seed group0、unseen、RT32spp/depth8/oidn、原动作预算、无planner fallback。50任务两域各100条，共10000；任务固定无重叠两分区，优先瓶子/锤子/鞋子/扫码等。每端口独立动作buffer，缓存每generation reset；缓存近似误差仍须闭环评估，不把FFN匹配其cache参考当cache等价完整计算。

当前模型加载，队列等待numerical gate，尚无正式42960成功率；进程/命令、快照与独立监控都在新输出根。实时文档docs/ROBOTWIN_SIDECAR42960_LIVE_20261020.md只读取本次两queue，只验收完整exit0/100条/无errors；异常/部分仅观察进度，不与32k、其他机器合并/择优。未来有渲染异常需保留证据、排除异常未完整项，不降低协议冒充修复。


### 2026-10-20T03:53:18.972628+00:00：按用户授权利用GPU4/7扩容最终42960评测

现场GPU4/7各约40191MiB空闲、总A100-80GB；未知namespace原40GB占用不处理。新增GPU4同一42960模型PID2462558，端口21820/21821，复用现有serve_checked_ffn及完全相同checkpoint/deploy，独立gpu4/inductor；CUDA放置门槛33000MiB，尚须真实FFN数值验收和PONG。GPU7拟新增2路sim，逐任务free>=14000MiB且第二路延迟45秒；不向GPU4叠加sim，目标3模型8路（当前仍2模型6路）。

输出内expand_gpu4.py/PID2463380复用已验收expand_gpu6.py的freeze_source/exit_code/verify/save，并将helper.OUT绑定本次42960输出。只在GPU4验收后暂停本次GPU5原调度器，原三standard_eval/native客户端继续原PID，原生百条不中断；替代队列expanded_queue54接管其50个task/mode，五worker含原GPU5三个slot与GPU4两个slot，GPU6原50个不动，总100唯一条件。源三子进程终态及真实exit status记录后才回收暂停的旧调度器；不要手动SIGCONT旧调度器造成重复派发。

监控已改为读取原子queue_layout.json，未提交接管前仍读原gpu5/queue+gpu6/queue，提交后仅expanded_queue54+gpu6/queue；旧监控源文件保留watch_results_before_expansion.py。模型/训练/数据/RT/预算不改，不操作0–3的ManiSkill。独立输出脚本语法、自带100条件唯一性/重复拒绝，以及目标Python3.10真实exit7僵尸退出码检查通过；系统Python3.8不支持该helper的waitstatus_to_exitcode，控制器明确使用本地3.10，未修改系统或原helper。当前source三job PID核对存在，全部原episode保留。验证产物expansion_preflight.json。

新增卡长期容量、两路真实闭环仍待实际加载/场景创建，free瞬时满足不能保证未知作业不增长。保留日志、失败不计有效百条；无自动降低RT/动作预算或结束外部进程。


### 2026-10-20T03:58:51.913926+00:00：GPU4模型验收通过，最终42960扩至3模型/8个评测父进程

GPU4两真实fixture四个匹配cache参考比较max_abs_error全0.0、真实4个Inductor kernels，原门槛通过；warm cache+FFN约0.3327秒/chunk，不是整episode吞吐。模型仍完整三处Sidecar写入，不改变cache/动作预算/RT。GPU4当前free约15751MiB；GPU7新客户端尚在权重检查/初始化，free约40192MiB，不能据此提前保证两sim完整renderer峰值已验收。

03:57接管提交：旧GPU5调度器2439689仅SIGSTOP，原GPU5三outer PID2442123/2442126/2442125、GPU6三outer PID2442127/2442124/2442122均保留且存活。新增GPU7 shoe/Randomized PID2466152、dual_shoes/Clean PID2466329已启动，两新父进程目前初始化，不提前称已完成新episode。新权威队列expanded_queue54与gpu6/queue恰好100个唯一条件、8个running、errors为空，监控无报错。原source快照保留且不再统计冻结gpu5/queue；原三job真正退出并记录状态后才回收暂停调度器。

实际隔离子进程自检也已通过：暂停仿真stub父进程后，三子进程继续并以0/7/0退出，真实退出码完整读取，不触碰当前评测PID；证据adoption_selfcheck/result.json。扩容验收expansion_gpu4_acceptance.json、实时新状态见原实时文档。后续关注GPU7两sim真实动作、峰值及外部显存变化；尚无本次新增通道的完整百条结果。


### 2026-10-21T04:09:39.851793+00:00：新增 RoboTwin Sidecar 隔离 warmup 训练版本

用户明确授权在联合隔离与冻结 backbone 两种方案中选择最小合理实现。采用 joint 主干 FM 持续训练、Sidecar 前2000 optimizer updates（acc2=4000 microsteps）读取 detach 特征且关闭全部 action 写回，之后恢复完整联合；避免静态冻结参数未注册到 ZeRO2 优化器后再解冻的问题。新增独立配置/薄 launcher，10epochs预算含warmup、bs32acc2/ColorJitter/数据合同不变，Sidecar标称LR5e-5 vs backbone1e-4，整体EA loss含deep统一乘0.5。

触达：RelationalSidecarArchitecture 增加默认关闭的隔离进度与辅助总scale；共享trainer在每microstep向支持的architecture传递已完成opt_step；optimizer_groups增加可选sidecar_lr且保留其余模块原LR；旧正式launcher增加配置名环境覆盖，原默认不变；新增隔离配置、launcher与CPU验证。无新增模型tensor/state_dict键，推理eval走完整分支；不修改现有训练/评估进程及历史权重。

前向/梯度隔离不代表全局梯度裁剪后优化轨迹逐位等同baseline；原cosine绝对floor1e-6意味着LR比例末尾趋向1，Sidecar不超过backbone。GPU ZeRO2阶段切换/完整恢复/闭环与效果提升尚未验证。设计、启动、验证与风险见 docs/ROBOTWIN_SIDECAR_ISOLATED_WARMUP_20261021.md。

验收补充：CPU相关测试两批41/41、33/33通过（重叠不累加）；新入口共享盘环境CHECK_ONLY exit0，配置/验证摘要已存docs/evidence/sidecar_isolated_warmup_20261021/。shell语法、git diff --check通过；GPU训练未启动。


### 2026-10-21T07:10:02.036250+00:00：为既有 Slurm baseline 服务器交付隔离 warmup 代码与精确配对数据

用户授权打包替换目标/home/mingfeihangroup/xiaoming/projects/OpenWAM，并将训练数据放/home/mingfeihangroup/xiaoming/datasets。新增独立cluster/sidecar_isolated_clean50.sbatch、train_sidecar_isolated.sh和仅增加逐rank指标的entry，复用现有Foundation、.venv、配置和trainer，不改变模型/训练数学。保留Slurm CUDA_VISIBLE_DEVICES，不套用源服务器0–3卡及90秒handover；新增package_sidecar_transfer.py复用归档writer，打包当前manifest的50任务2500条HDF5、匹配标签/统计/prepared metadata，保留PAX纳秒mtime、解引用文件并校验标签hash。旧baseline和训练进程均不操作。

打包Python3.10测试发现原writer的w|gz不接受compresslevel；修复同一writer为显式gzip.GzipFile(level1)+tar流，保留原hash/PAX/源变动检测。新增归档mtime/hash/解引用、Slurm分配保持、有限指标和数据合同拒绝测试，与原迁移和累积计数共12项通过；实际CHECK_ONLY解析及shell语法通过。目标服务器/GPU未连接验证，完整数据包生成与目标传输校验仍需交付记录。迁移/备份/解压/预检/短测/正式sbatch见docs/SIDECAR_ISOLATED_CLUSTER_TRANSFER_20261021.md。

交付完成 2026-10-21T07:33:43.341432+00:00：/remote-home/jinminghao/OpenWAM/outputs/transfers/sidecar_isolated_20261021T071002Z；代码1,641,685 bytes、数据23,448,238,134 bytes（50任务2500条配对HDF5/标签）；解压代码51项CPU测试、实际单轨迹重定位/reader、全归档逐文件hash/纳秒mtime/整包SHA与gzipCRC通过。未传输/连接目标/提交训练；目标四卡仍先短测。最终清单与命令见SIDECAR_ISOLATED_CLUSTER_TRANSFER_20261021.md及包外README_TRANSFER.md。


### 2026-10-21T09:39:17.976543+00:00：用户授权42960 checkpoint写回诊断（GPU4/7）

新增benchmarks/robotwin/sidecar_write_diagnostics.py与collect_sidecar_diagnostic_inputs.py、3项CPU测试；复用官方manifest/评测wrapper及FFN数值门槛，实例内write beta0→finally恢复，保留read。新增A实际BF16残差与FP32加法前参考分布、B同输入同seed生成/同噪声单forward重放与EEF物理差异，计划18对闭环。生产架构、训练、现有正式评测不改，不使用旧off整支路绕过。权重固定hardlink同SHA，先CPU载入并以GPU4文本缓存+GPU7模型减显存。输出/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar42960_write_diagnostic_20261021T092505Z；阶段与限制见SIDECAR42960_WRITE_DIAGNOSTIC_20261021.md。目前3项CPU测试通过，场景采集/后续GPU实验未完成。


## 2026-10-21T10:15:38.256967+00:00 — 42960写回诊断离线验证完成及后台闭环收尾

原因：用户要求用GPU4/7判断Sidecar写回的实际幅度、仅关闭write对动作与小规模闭环的影响。已有实例内hook未修改核心训练/模型；18真实初始观测、无cache与当前cache共36组A/B完成，三项CPU测试通过、GPU FFN四项数值对照max误差0。新增输出内finalize.py负责18对闭环完成后的配对/首态一致性校验、结果文档与本次模型退出检查；--check已通过，未停止其他作业。当前闭环未完成，不声明SR收益。完整结果见docs/SIDECAR42960_WRITE_DIAGNOSTIC_20261021.md；原训练交付包与checkpoint文件不变。


## 2026-10-21T13:15:35.707555+00:00 — 42960写回诊断全部完成并复核

原计划18对/36rollouts完成：Full13/18、WriteOff14/18，Full-only0、Off-only1；18对初始完整输入哈希一致。A/B幅度见专门诊断文档，未发现本小样本write净收益，未外推Sidecar训练整体效果。检查本次模型与控制器已正常退出，未停止其他作业。未改训练/核心模型/原checkpoint或交付归档，未额外启动重训。


## 2026-10-21T14:17:54.921886+00:00 — 启动42960无更新GT诊断

用户授权实验一/三实测。仅扩展benchmark WriteProbe的scale参数（默认原行为）、新增sidecar_gt_diagnostics.py、collect_sidecar_expert_gt.py和两项CPU用例；共5项通过。60组Clean训练内窗口推理与36组tap表征统计完成；真Randomized专家GT采集GPU4/7已启动，v6 oracle实例内hook不改外部源码。无optimizer/核心训练逻辑/原权重/训练数据更改。原gate缩放逐调用finally恢复，源标签SHA与数据stat检查。结果、单位、数据范围和实验二方法见SIDECAR42960_GT_DIAGNOSTICS_20261021.md。


## 2026-10-21T14:56:06.449540+00:00 — 完成新场景GT推理诊断与真实梯度短测

实验一/三：6新seed专家轨迹、24窗口+1重复控制，125组五倍率推理完成，GT位置/姿态/时序/seed不重叠验收通过。新增sidecar_gradient_probe.py实例捕获活Action/Video/EA loss，冻结主干参数但保留反传路径，统一prepared mask设备，单batch真实探针通过；新增真实tiny架构梯度测试通过，前5项回归保持通过。无optimizer、核心训练修改、源权重/数据覆盖或新训练。结果和限定范围见SIDECAR42960_GT_DIAGNOSTICS_20261021.md；仅新benchmark与实验输出改变。


### 2026-10-21T17:25:06.653433+00:00：32 Batch 只读梯度诊断
用户明确批准跨任务/双域32批诊断；新增 benchmarks/robotwin/sidecar_gradient32.py，复用真实六条专家HDF5及已有单批活loss分解。只在独立诊断进程固定两个FM抽样，保留随机数消耗并断言调用；按原42960加权Action/Video/EA计算梯度，按Read Projector、Read、Refinement、Plan role_tokens[9:15]、三Write Projection/β记录逐批norm/cos和有符号gate统计。sidecar_gt_diagnostics.py新增独立flag分派，不走倍率扫描；sidecar_gradient_probe.py增加分组统计。新增专门单测。生产网络、训练/2K warmup、数据manifest、原checkpoint与已有训练/评估进程均不改。不建optimizer、不称Adam真实更新。

32批完成验收：全部请求组Action梯度非零、EA→Write结构性零/None、Sidecar权重严格未变，10测试通过，PID3081703正常退出。结论和下一步单一Stage2路由候选已记录docs/SIDECAR42960_GRADIENT32_20261021.md；未改生产训练/网络/当前2K方案。原始JSON与CSV在/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar42960_gradient32_20261021T172128Z。
# 2026-10-22 UTC - ManiSkill完整Sidecar 25410同协议评估

- 用户授权沿baseline逻辑评估Sidecar。复用原six-task客户端/EEF10桥接/seed清单，不改模型、训练和数据核心；两模型统计SHA相同，更新数12708对14000明确记录。
- 评测入口增加显式Sidecar模式/独立仿真卡映射/协议一致性gate/完成后的对照汇总。新增ManiSkill Sidecar服务wrapper，复用现有FFN runtime及检查器；检查器仅新增optional native fixtures，原RoboTwin默认行为保留。
- 回归14项通过；GPU6单模型、GPU5共12sim，启动600条评估，权威根`sidecar25410_six_task_100_replan8_max200_matched_20261022`。真实数值/策略闭环尚待验收，未宣称SR或模块收益。
- 细节与限制：`docs/MANISKILL_SIDECAR25410_EVALUATION_20261022.md`。



### 2026-10-22T09:20:56.846718+00:00：新增正常读写/冻结WAM更新的2K Sidecar warmup
用户明确授权新训练版本。保留旧isolation/joint，新增backbone_warmup_updates=2000配置与入口，两warmup互斥。新模式不改前向/read/write/损失；以WAM叶子gradient mask+原生AdamW step-pre-hook冻结参数/动量/衰减，保持ZeRO分组静态、激活反传可达Sidecar；2K后恢复全部原有可训练参数更新。日志ea_backbone_frozen_warmup，边界复用已恢复opt_step。新profile沿用旧warmup的LR/aux/增强/数据/10epochs，只变阶段策略；未叠加EA-heads-only、Gate初始化/倍率或第三阶段。cluster launcher增加可选profile、默认不变。CPU50测试通过，真实ZeRO2微型测试继续；未启动正式训练/停止已有任务。详细比较与风险见docs/ROBOTWIN_SIDECAR_FROZEN_BACKBONE_WARMUP_20261022.md。

2026-10-22T09:24:45.484493+00:00 最终验收：CPU51pass；两卡tiny BF16/fused AdamW/ZeRO2/acc2、阶段切换及阈值前/边界/后checkpoint恢复后下一更新逐位一致，两rank pass、exit0。新配置resolve与shell语法通过。仅微型工程验证，未启动全量正式训练/未证明效果提升；详见对应validation.json与专门方案文档。


### 2026-10-22T09:52:26.647874+00:00：frozen-backbone2K基于旧isolation交付包的增量迁移
按用户指定GPU-8A100新增独立Slurm脚本，单节点4GPU/32CPU/10天、Slurm分配不覆写、不绑定gnode06。实际对照旧包eccfdbb8...生成15文件增量（6替换9新增、33785bytes），不打包环境/权重/数据/原始根日志。目标根修改/风险记录采用追加，旧方案保留。旧包解压+本增量实际回归52pass、配置resolve、Slurm桩/安全归档/hash验收通过；没有连接目标服务器/传输/提交作业。交付/remote-home/jinminghao/OpenWAM/outputs/transfers/sidecar_frozen_backbone_delta_20261022T094829Z，SHA256 d8b40e4004a02ec3bc8301c6c419b73ed566d08ce527c29c2e0f4909fb59717d。


### 2026-10-22T13:42:33.785223+00:00：按用户澄清保留完整WAM反向，仅跳过前2K参数更新

原因：初版helper在WAM叶子参数上清零梯度，虽然保留Sidecar激活反传，却没有完整保留用户要求的WAM真实参数梯度。用户明确选择先实现正常读写/完整反向的warmup，不叠加其他实验。

修改：移除sidecar_warmup.py中的叶子梯度清零hook；保留原生AdamW step-pre-hook，WAM正常前向、反向、累积、归约和全局裁剪后，仅在optimizer执行前跳过WAM组，参数、动量、step和decay均不更新。Sidecar正常Read/Refine/Head/Write并接收Action/Video/EA梯度，达到2000 optimizer updates后恢复joint。沿用现有独立profile/启动脚本、LR、损失、Gate初始化、ColorJitter和10epoch预算；不加heads-only或第三阶段。永久冻结模块不变。

工程验收：53项CPU测试通过，检查全部真实梯度与joint一致、共同clip后仍一致、Sidecar一次更新与joint逐位一致、WAM权重/Adam不动、1999→2000边界及恢复模型/完整Adam状态一致。GPU5/6真实tiny Wan/ActionDiT、BF16/fused AdamW/ZeRO2/acc2缩阈值2通过：两rank均捕获非零有限WAM反向梯度，warmup仅Sidecar变、joint均变；1/2/3更新处保存重载后下一更新逐位一致。测试进程exit0。Hydra解析及三个入口shell语法通过。证据docs/evidence/sidecar_full_backward_warmup_20261022/validation.json。

边界：WAM重新参与global clip，Sidecar裁剪后更新可能不同于初版；正常反向不节省显存。全局scheduler继续推进、10epoch内WAM少2000次更新、Stage2 EA主导风险保留。GPUfixture不含全量Foundation、真实数据或LR scheduler；未启动正式训练、未停止已有ManiSkill四卡作业、未证明闭环收益。09:48历史传输包未重新打包，仍保留旧叶梯度清零逻辑，迁移文档已标明。


### 2026-10-22T13:50:26.592578+00:00：启动GPU0–3 Aloha50完整反向／WAM延迟更新2K正式实验

用户明确授权替换其GPU0/1/2/3旧ManiSkill实验，并要求新作业先完成加载再结束旧作业。使用已有本地runtime环境、原Foundation与已准备Aloha50/2500 manifest，快速CPU预检及配置解析通过；四rank新进程已启动CPU加载，复用现有cpu_ready/gpu_release门槛。输出/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z，launch.json封存PID启动时间/命令/源SHA与旧进程身份。配置bs32×4、acc2、10epoch、ColorJitter，Sidecar5e-5/WAM1e-4、Action/Video1、EA scale .5。前2K正常读写/完整反向、仅WAM不更新，之后joint。尚未确认真实GPU更新，不将已启动进程当成训练成功。旧进程待CPU-ready后仅按已验证PID身份结束；GPU4–7不操作。进一步交接结果以专门训练记录和输出handover为准。


### 2026-10-22T13:57:58.024694+00:00：GPU0–3新warmup正式训练已接管且完成真实更新
新Aloha50/2500、10epoch、ColorJitter实验已完成CPU加载后按授权结束旧ManiSkill torchrun2430422；旧全部子进程退出，33880完整恢复状态保留。新四rankDeepSpeed运行，micro12/optimizer6，三loss有限、warmup=1、write gates已更新。输出/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_full_backward_warmup2k_10epochs_20261022T134733Z；详见专门训练记录与startup_validation.json。旧0–3作业已由新作业替代，GPU4–7不操作。尚未验证真实run的2K切换/新checkpoint/闭环效果，微型验收不替代后续效果。


### 2026-10-22T16:05:41.917766+00:00：记录42960最新成绩并按用户要求停止评测
20完整条件2000条成绩1057/1100 Clean96.09%、481/900 Random53.44%、1538/2000综合76.90%，官方同条件78.10%。含8个中止条件累计2401条，partial不入正式均值，72条件未启动。全部原始结果/日志/权重保留。先冻结派发并保存带PID/start_ticks/PGID身份的快照，再结束53个本评测进程/22组；TERM宽限后仅清理本作业残留，全部无活跃PID、8服务端口关闭、GPU5/6各1MiB。GPU4/7未知其他作业保留；新0–3四卡训练PID3501138仍存活、micro1172/opt586、loss有限。canonical状态明确stopped_by_user/interrupted_by_user，不把用户中止当模型失败。证据docs/ROBOTWIN_SIDECAR42960_STOPPED_20261022.md、/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/sidecar42960_gpu56_20261020T022957Z/user_stop_20261022T160226Z/final_record.json及termination.json。未新启动评测、无全50任务最终或新warmup效果结论。


## 2026-10-24T16:38:08.527192+00:00: Multi-simulator Sidecar mid-training — authorized implementation

User requested a current-code backup, canonical dataset preparation under /remote-home/jinminghao/datasets, and an additive Sidecar mid-training pipeline spanning RLBench Franka, ManiSkill Franka, and RoboTwin Aloha/Piper. Backup is complete: local snapshot3737261, remote0bf6aef0212184703803ff7e3aacaa919d6aaf2e, identical tree702163ce79c323a1f232679cf0d471d271dac2b3, branchbackup/pre-multisim-midtrain-20261024T162442Z. Original working branch/index and running jobs preserved.

Scope: immutable accepted-source inventory; ManiSkill old Clean5000+B/C/O/D/M1000 each+hard10000; preserve physical-family splits; absolute EEF20 -> Foundation80 slots, true arm masks, 32 actions/9 video frames, regenerated130D8/16/32 targets, explicit image codecs and geometry; one offline prepared numeric/media dataset with train-only statistics; new isolated loader/config/entry/launcher, tests and documentation. Reuse current full-backward/WAM-update-delayed2K implementation; no Sidecar network changes and no existing baseline removal. Source RGB hardlinks may avoid duplicate payload storage but must be read-only; all runtime paths reside beneath the new dataset root.

Required considerations: RLBench currently has8204 accepted visual episodes rather than20000; distinguish planned quotas from available data. Unknown goals/contact/absent arms must be masked, never false negatives. Source action commands and achieved states are distinct; wxyz vs xyzw, column Rot6D, RoboTwin local-x TCP offset, corrected-vs-legacy JPEG codecs, native time axes and train/test family leakage remain explicit. No full training launch is authorized by this setup task; verify loader/optimizer/save-resume and resource availability before any later formal training.


### 2026-10-24T17:23:38.653984+00:00: Multi-sim implementation/engineering evidence
Added independent multisim_sidecar_contract, prepared mixed reader with per-epoch source coverage and aligned epochs, accepted-source offline converter with source command/time checks and preparation fingerprints, preflight, training profile and launcher. Preserved current Sidecar/full-backward2K optimization math. Current frozen selection52204, initial/final-revision real10-episode smoke passed;27 CPU checks passed including mixed-embodiment loss/warmup update and train-only stats; source parity6 cases passed. Full conversion and one-shot audit remain active, not a ready release or GPU/quality validation. Guide and evidence:docs/MULTISIM_SIDECAR_MIDTRAIN_20261024.md;docs/evidence/multisim_sidecar_midtrain_20261024/verification.json.


### 2026-10-24T17:48:07.194757+00:00：midtrain恢复契约/工程短测与CI边界

补齐新midtrain恢复元数据中的world-size、batch、accumulation与计划micro/epoch预算，拒绝跨world-size或改计划的伪resume；新混合数据回归覆盖此约束。新reader/训练入口/检查器/tests导入排序整理，pytest fixture通过插件显式注册；27项相关回归通过，原模型/原trainer/原单源数据逻辑未改。正在运行的prepare脚本及指纹依赖保持冻结，5项导入排序延后。

GPU5/6各约70GiB空闲后启动独立Foundation工程短测PID3798274，10条真实来源smoke、bs1/acc1/8微步、WAM延迟2更新，检查完整读写反向与保存/重载。启动记录outputs/midtrain_audit_20261024/foundation_smoke/launch.json，尚未验收完成；原0–3训练/其他服务不停止。全量构建3795413继续。

GitHub功能分支初次CI确认为失败而非上传失败：tests 2258 passed/5 failed，失败分别是旧HTTP测试缺Flask及旧远程评估测试依赖未入库的outputs/final_record；不是新增multisim测试失败。全仓ruff的370项在改动前backup commit逐文件复现，另有新prepare脚本5项导入排序待冻结结束清理。不将其报为CI绿灯，也不为本任务批量改旧模块/隐藏失败。详见outputs/midtrain_audit_20261024/ci_initial_*与lint_backup_comparison.json。


### 2026-10-24T17:51:50.656134+00:00：WAM warmup与optimizer offload的必要限制

实查当前Accelerate _prepare_deepspeed在CPU optimizer offload时调用map_pytorch_optim_to_deepspeed，创建新DeepSpeedCPUAdam，不复制原AdamW的step_pre_hook；该hook正是当前“完整反向但WAM不更新”的实现。因此新midtrain入口在prepare前显式拒绝WAM warmup+optimizer offload组合，避免静默变成WAM同步更新；默认offload=none完全不变，原单源入口不改。10行测试覆盖cpu/none及warmup=0；不以CPU offload绕过本轮显存问题。

第一次双卡真实Foundation短测前两次Sidecar更新/完整反向通过，第三次（WAM首次更新）在ZeRO flatten申请9.31GiB时OOM，尚无checkpoint。第二次仅设置PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，PID3800695，其他模型/数据/优化逻辑相同，当前加载中；日志foundation_smoke_expandable/train.log。全仓CPU suite此前2220 passed/18 skipped/21 deselected；新增offload guard随后单独回归，不把旧suite当新增分支覆盖。


### 2026-10-24T17:57:11.267195+00:00：双卡Foundation工程短测容量结论

第二次仅使用expandable_segments的同配置短测亦在WAM首次Adam更新失败，这次exp_avg_sq申请9.31GiB而实际free5.79GiB，缓存仅78.8MiB，确认现有双卡空余容量不足，不能归因纯碎片。两次前2步完整反向/Sidecar更新的全部metrics严格相同；不是数据/形状/nonfinite错误。两个torchrun均已退出，本次显存释放；不再同容量反复重试，不终止其他作业、不改默认四卡训练语义。保存/恢复未验收，须更多可用显存后完成。证据outputs/midtrain_audit_20261024/foundation_smoke_expandable/result.json。


### 2026-10-24T18:02:16.864924+00:00：离线转换并发4→16，保持构造源码指纹

原4worker在共享盘I/O等待为主且CPU/内存余量充足；仅核验并结束本任务原CPU parent/worker和验收watcher，保留冻结selection与逐条numeric/proof，未动GPU或原始数据。原准备脚本SHA d094e6f2、组合指纹3096f6cf保持不变，新16worker PID3802485/验收3802486复核复用旧结果。恢复阶段数十秒内完成旧缓存检查，之后新增转换从9600到11900，测得18.24条/秒；这是当前ManiSkill区段，不外推为全量固定ETA。证据outputs/midtrain_audit_20261024/parallel16_restart.json、parallel16_throughput.json、full_prepare_parallel16.log。正式release仍未发布，继续全量与验收。


### 2026-10-24T20:50:14.604681+00:00：52,204全量数据正式验收及CI修复

全量numeric/media构建和train-only统计完成；manifest SHA6531627b、stats204c49cb，train39816/val6161/test6227、独立物理家族29101。全数numeric hash/media stat/ID与冻结selection/配额/家族split通过，真实全量mixture及启动CHECK_ONLY通过。RLB来源仍4093已验收家族，未漏新增。数据BUILD_SOURCE.json验证精确构造文件等于a9e282c6对应本地75219033快照的组合指纹3096f6cf；CI格式整理发生在builder退出后，旧数据指纹不冒充新文件SHA。原raw、原GPU训练及checkpoint不变，未启动正式midtrain。

用户要求核查GitHub失败并继续修复，远端a9e282c6已存在，失败为CI而非代码上传。根因：3个HTTP测试缺Flask dev依赖、2个队列测试依赖本机outputs历史fixture，以及375项lint（370旧存+5新脚本排序）。补Flask dev依赖、队列测试在tmp_path生成封存历史及SHA、pytest fixture改显式插件注册、格式/导入整理。运行所需环境注册import保留，路径设置后的3个import用局部E402说明；不放宽全局检查/不skip失败测试。37文件变更前备份与计算AST比对位于outputs/midtrain_audit_20261024/ci_repair，除了测试fixture/dependency，计算AST保持一致（导入排序/fixture注册与等价sigmoid命名函数单独归一化比较）。

本地全仓CPU2221 passed/18 skipped/21 deselected，与CI同版ruff0.11.9全仓通过。后续需远端CI实测绿灯；Foundation联合更新/保存恢复GPU短测仍因双卡现有空余容量不足而待四卡资源，不能以数据/CPU检查冒充。


### 2026-10-24T20:57:51.687499+00:00：GitHub CI修复远端验收通过

feature/multisim-sidecar-midtrain提交7a8022ee已回读确认，tree7b75d08a与本地e9d3dd9d一致；Actions40131709993的lint/tests均success，远端2265 passed/16 skipped/21 deselected。Flask dev依赖、独立queue fixture和格式问题已解决，没有skip失败测试/放宽全局lint。原备份分支不变。全量52204数据验收完成，当前仅剩完整Foundation联合更新/保存恢复GPU短测待可用四卡，已向用户询问资源窗口，未结束当前0–3原训练。


### 2026-10-25T05:16:39.134801+00:00：用户确认OpenWAM内独立完整原始/训练归档与默认绝对EEF

按用户新指令，新增datasets/multisim_sidecar_archive_v2_20261025，完整物理复制五个指定原始source tree（含回放/元信息、原ManiSkill未选入训练的原始样本），训练配额仍单独选取，不通过hardlink/symlink替代独立副本。保留MS/RLBench test家族，不删除原来源。新增archive_multisim_sources.py，冻结SQLite逐文件清单、源不变检查、独立inode检查、写后SHA回读与原来源不可用时的全量verify；GPFS用原子mkdir排除重复写入，断点只复用经证明的目标。两个CPU回归通过：独立副本在移除测试源后可验证/能检出损坏，内部符号链接被实体化/循环拒绝。数据目录加入gitignore避免TB数据误提交。

用户最新明确RoboTwin按OpenWAM默认绝对EEF：保持endpose[t] proprio和endpose[t+1:t+33]绝对动作监督，取消上一轮“默认全改FK控制目标”的建议；不是旧DiT4DiT delta动作。命令与实测原始字段均保存。先前命令语义讨论已据此明确，后续必须验证训练/推理同坐标系、TCP、wxyz/Rot6D、夹爪与归一化。独立raw拷贝、回放code/assets依赖闭包、旧EORT test协议归档、训练manifest相对路径及源清理范围仍未完成；不可把任何部分进度称可安全删除原目录。


### 2026-10-25T06:13:50.522706+00:00：RoboTwin 默认绝对 EEF 契约验收与完整归档/训练选择分离

按用户明确要求继续当前 OpenWAM 的绝对实测 EEF：endpose[t] proprio、未来 endpose[t+1:t+33] 动作；没有引入 delta 或默认替换 FK command。12 组 Aloha/Piper×base/clutter×首中末帧通过真实部署反归一化/EEF20→16/quaternion 往返，最大位置误差 <8.5e-8m、旋转 <1.6e-7rad、夹爪一致。此为编码接口证明，非原生物理回放或成功率证明。证据已存 docs/evidence/multisim_archive_v2_20261025/robotwin_absolute_eef_contract.json。

新 multisim reader 增加可选 selected_for_midtrain 过滤，避免把完整归档中未选训练样本隐式扩入训练；val/test 保留完整可读，旧清单默认兼容。archive+selector 15 项回归通过。复制 helper 显式记录杂乱源 execution-view 外部代码/资产链接：代码/资产在 replay 下独立存一份并记录原链接，不能把别名重复数万份，也不跳过原始 episode payload。native A/B、replay 依赖和 training numeric 四任务独立状态库，当前仍 BUILDING；不删除任何来源，不把部分 SHA 证明当可清理许可。详见更新后的 MULTISIM_MIDTRAIN_ACTION_AND_STORAGE_AUDIT_20261025.md。


### 2026-10-25T15:28:13.175236+00:00：用户要求四卡A100/global512的1–2 epoch与500-update完整反向warmup

用户明确改用最新500步方案。只修改独立 configs/train_multisim_sidecar_midtrain.yaml 的 backbone_warmup_updates:2000→500，isolation_warmup_updates保持0，正常Read/Write和Action/Video/EA完整反向，WAM前500次optimizer更新跳过参数/Adam状态更新；之后联合。旧Aloha/ManiSkill与2K实验配置不改。新增薄入口train_multisim_sidecar_4a100.sh：每卡32×4卡×acc4=global512，明确max_steps=null、num_epochs=1/2；Slurm模板显式gpu_8a100 QoS且不固定节点。24项相关回归已通过，目标四卡完整联合更新/保存恢复仍待实际资源，未宣称GPU验收完成。

最终清单检查发现production验收文件外引用的540 RLBench+32 MS-hard视觉样本，补充212完整pilot attempt/9400文件/70,741,015,728字节独立复制且写后SHA回读完成；此前五目录复制完成不意味着accepted source依赖闭包已完成。新增发布流程在全数独立文件/身份/split/统计检查、四组12真实窗口和全量numeric哈希通过后才发布归档manifest.ready.json。原来源不删；原生回放闭包仍未完成。

参考用户80小时/Aloha549775窗口×10epoch，新混合7282176窗口/epoch，global512为14223 updates/epoch；同窗口吞吐1epoch105.97小时、2epoch211.93小时，不能因累积翻倍而再除2。详情docs/MULTISIM_ARCHIVE_V2_4A100_HANDOFF_20261025.md，证据outputs/archive_v2_20261025/training_time_estimate.json。


### 2026-10-25T15:40:07.630969+00:00：独立归档训练清单发布与global512实数据核查

正式manifest.ready.json已发布，SHA a96d7f13dcb243f9429303a667d76d02151098a83c2946d996a31b21bf4a07aa。全部52204条numeric哈希与已完成写后SHA回读的物理复制ledger一致；全部numeric/media当前大小、mtime、独立inode检查通过，保留29101家族原split，12真实窗口通过。未额外等待一次相同全量串行重读作为启动前提；copy-time哈希证明与当前stat/身份核对范围明确记录training_release.json。Python/io/h5py读取拦截旧dataset根后，四来源12窗口仍通过；这是prepared loader独立性证据，不是系统调用沙箱或原生仿真回放。global512实际mixture长度7282176、每epoch14223更新/56892微步。当前用户选择1epoch，新入口及Slurm模板按500optimizer-update WAM延迟更新，旧训练不变。完整Foundation工程短测正在GPU5/6加载，尚不声称联合更新/保存恢复或目标四A100 bs32通过；原生回放闭包仍待验，来源不得删除。


### 2026-10-25T17:24:12.501131+00:00：用户授权40k独立分叉，联合阶段EA heads-only训练至原10epoch终点

原因：用户要求保留原训练逻辑，同时检验共享Sidecar主要服务Action生成。新增可关闭aux_heads_only_after_warmup，默认False；仅training joint且warmup结束后，对三个EA heads调用的tokens/features输入detach，原tokens继续跨tap与Write，Action/Video路径和全部loss权重不改，中间deep supervision同路由。head参数532493，占Sidecar24290323的2.1922%；detach不冻结heads，但不保证关系语义或OOD保持，需后续GT/闭环验证。旧配置默认行为不变。新增ea_aux_heads_only训练指标只在启用时记录。

独立40k fork：outputs/sidecar/aloha50_heads_only_from40000_to10epochs_20261025T171338Z/runs/from40000；原run3501138继续，不终止。完整状态13文件110179810280字节及部署资产/40k权重共21文件135063633621字节均物理复制、写后SHA回读、独立inode验证通过。初始40k权重移到新root/initial_checkpoint免受分支训练自动清理，并记录relocation hash；原路径完全不写。仅复制的config改aux路由与resume/output/finetune记账字段；原2K warmup历史、bs32/acc2/world4、1e-4 WAM/5e-5 Sidecar、cosine与10epoch预算保持。来自40000micro/20000opt/epoch9，继续到42960/21480，共2960微步/1480更新，不重新warmup，不再训练额外10epoch。

41项CPU tiny真实Wan/ActionDiT工程检查通过，包括FP32/BF16+checkpointed前向逐位一致、三tap及deep辅助梯度只到heads、Action/Video至共享和Write保留、500边界、optimizer恢复与输出隔离守卫；不冒充真实40k四卡恢复验收。新增专用resume入口复用原CPU/GPU handover和metrics，强制目标为新run精确40k状态、world4及原预算，并在真实restore后输出resume_verified。当前只有5/6空闲，0–3原run仍训练；新分支将CPU预加载并等待0–3自然释放，不抢卡或杀原实验。真实更新和最终SR尚未验证。


## 2026-10-26T02:28:29.828612+00:00 — 用户授权下一轮完整RoboTwin共享EA梯度退火

用户明确“按刚才方案把下一个实验接上”。保留原2K full-backward/WAM仅跳optimizer更新、Foundation/Clean2500/global256/10epoch/LR/ColorJitter。新增默认关闭的aux_shared_gradient_scale和aux_gradient_anneal_updates；只对三个tap送入EA heads的tokens/features做前向恒等梯度缩放，含deep supervision；原tokens继续Write/后续tap。联合后500 optimizer updates线性rho1→.01，heads、Action/Video监督不缩放；旧硬heads-only默认与行为保留且禁止冲突配置。无新增参数，不改旧数据/实验。新增独立config和快环境4卡入口，复用formal gate，允许等待前序正常完成marker以防失败后误接续。当前heads-only自然完成后才释放新模型到GPU0–3；不终止旧实验。工程测试/启动证据稍后记录专用实验文档，当前不预称SR提升。


### 2026-10-26T02:38:11.028179+00:00：共享EA梯度退火新实验已真实CPU就绪并安排接续

用户已授权，独立root outputs/sidecar/aloha50_ea_grad_anneal_10epochs_20261026T022844Z，实际run outputs/sidecar/aloha50_ea_grad_anneal_10epochs_20261026T022844Z/runs/2026-10-26_02-36-51。监督3948883/torchrun3948895，2026-10-26T02:36:52Z四rank权重/数据/原scheduler已CPU准备完成；实际合同549775 windows/world4/bs32acc2/2K WAM warmup/rho .01/ramp500均验收。与原full-backward实际config差异仅新增EA路由默认/目标与ramp、输出及同manifest解析路径，无额外LR/数据/Video改动。56 CPU工程回归+6 gate/监督检查、GPU5/6双rank BF16/ZeRO2累积及五边界保存恢复检查通过，GPU短测已退出。

0–3原heads-only继续，未杀前序；正常exit0+四rank42960/21480+完整最终weights及显存释放后自动接续，不错误要求最终optimizer marker。当前**新正式run尚无GPU真实更新/正式2K边界或SR结果**，这些继续待验收；supervisor持续核验有限loss/rho，首更新写startup_acceptance。fast runtime复用旧shm环境，全部新产物在共享盘。专用docs/SIDECAR_EA_GRADIENT_ANNEAL_FULL_TRAIN_20261026.md与独立root engineering证据。1%候选、语义保持、clip间接影响、Vanilla/near/EEF回放等限制不撤销。


## 2026-10-26T04:19:57.699625+00:00：Heads-only42960与原warmup42960复用既有离线诊断完成

用户要求参考旧方案比较写回、40k后loss和实际Action精度。完整日志40001–42960（2960微步）同step/LR但增强未逐bit配对：Action+1.128%、Video−.188%、EA−.0189%；末500Action+0.980%，未见训练目标明显改善。最终beta绝对值小约1.064/.532/.505%，Read投影从40k的L2移动更少、Write输出仍约.16–.17%，不据weight norm推效果。

复用原bootstrap/WriteProbe、相同25GT（24 heldout六episode+1 seen校验）、32固定FM样本，GPU5/6各一模型、10step/seed42/eager/no-cache/Full-Off，不做optimizer或改生产代码。两版各50生成和32FM对全部完整，重复逐位相同、off真实delta零、参数/输入hash不变；加载gate与最终safetensors一致。进程退出、GPU5/6已释放，0–3新训练保留。独立证据outputs/robotwin_eval/sidecar_heads_only_vs_warmup42960_20261026T040447Z及docs/SIDECAR_HEADS_ONLY_VS_WARMUP42960_DIAGNOSTICS_20261026.md。

真实write-r三层原.1848/.1645/.2639%、新.1907/.1674/.2627%，没有明显增强；Full/Off归一化Action变化Clean .379→.391%、Random .343→.340%。Full32步专家XYZ Clean7.0419→7.0879mm（略差）、Random14.9150→14.7271mm（略好）；32步旋转两域略好，gripper均略差。配对Action FM Clean+7.269%、Random−3.267%，均只有6/16批更优，非全面改善。Random Write的XYZ误差影响原+ .0262mm→新− .0430mm，但关Write时新模型也好.1186mm，不能将全部.1879mm改善归因Write。

晚期detach未明显损害此批Contact/Moving/方向，但Random presence/track按既有GT mask的accuracy仅54.2%/50%且两版相同，Contact F1=1不能说明全部关系可靠。新增发现限定这批GT可见性/有效性定义，尚未证明物体真实不存在或任务失败原因。窗口重叠、不报SR或显著性、不外推早期soft退火；保留near/EEF物理回放/匹配Vanilla/worker RNG边界。下一步依原计划做最终模型配对闭环，新完整soft实验继续，不叠Gate/网络/LR修改。


## 2026-10-26T13:23:07.940932+00:00 — 用户授权四组2K→3K更新控制实验与0–3连续接续

用户明确要求实现A原配方/B现有1%EA退火/C WAM Ramp/D Write LR×2，依次GPU0–3、每组1000 optimizer updates，下一模型CPU权重及CUDA上下文就绪后才停止明确的当前torchrun。统一S=用户指定accel_state_step_4000（micro4000/opt2000/epoch0），独立物理复制21文件86894380606字节且逐文件SHA写后回读/独立inode通过，冻结于/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_four_arm_1k_20261026T131106Z/common，不覆盖原run。所有新输出独立。

最小opt-in optimizer hook：C WAM lr原cosine×(.1→1/300updates)，post-hook恢复原LR避免递归scheduler污染；D保留所有原ZeRO组和master/moments，使用克隆Write片段与moment/step、相同AdamW functional在2倍LR上算参数更新，普通step只推进一次原moments，post-hook在ZeRO同步前只拷回Write master。不是梯度乘2或模型输出放大。所有参数、数据/增强/loss、bs32acc2/10epoch/21480-update scheduler保持。

专用入口复用正式trainer与gate，恢复共同full-state，验证真实scheduler T_max81624/last_epoch8000；在4500/5000微步存weights，6000存weights+fullstate，随后同步正常退出，不改max_steps重建cosine。记录每rank实际batch/图像增强指纹，对B/C/D逐步核对A；初始Sidecar master/Adam指纹核对，防恢复不一致。正式旧run不被全局代码热改；仅新入口启用。

24 CPU检查加入口/heads-only/gate回归，以及GPU5/6双rank BF16/ZeRO2/acc2四模式实测通过：master更新与独立真实LR参考逐位一致、Adam moments不变动多次、原group布局保留、保存恢复下一步逐位一致。完整真实S四卡恢复/首更新待A实际接卡验证。实现文件sidecar_lr_screen.py、train_sidecar_four_arm.py、supervise_sidecar_four_arm.py；不新建环境、不下载、不改数据或原版架构。


### 2026-10-26T13:43:49.817949+00:00 — 五组1K短训已接卡，新增Main-task Gain×2受控候选

用户授权四组后又要求将Main-task Gradient Gain×2–4设计为第五组1K筛选。本次选择温和E_gain2，与A同EA1/Write LR/WAM LR，仅在2K更新后训练态对Write输入z做前向恒等、反向2倍；其余tokens/head/EA路径保留，不新增参数，默认1和eval行为保持。可能通过Read影响WAM及全局clip，Adam更新不保证翻倍；不外推为必有收益。E单独监督接D，避免重启已运行主队列，不与B/C/D叠加。

四卡A真实恢复4000micro/2000opt、原21480更新scheduler及首次联合更新已验收；13:41Z四rank4074/2037、有限loss、最近20微步中位6.62s。旧3948895已按核验身份停止，公共独立S副本保留。主监督4006566，E跟进4012262，离线诊断4012263。31项Gain/路由/LR/入口检查和3项跟进脚本检查通过（部分重叠），GPU5/6双rankBF16/ZeRO2/acc2 Gain模式保存恢复下一步一致；B–E全模型真实更新尚待队列执行，不预称性能提升。

自动诊断复用旧GT/Full-Off探针、50生成+32固定FM，逐组6000端点和固定文件哈希，GPU5/6有余量才启动，无外部作业终止；合并实际训练batch指纹、loss分段和动作/真实写回/关系指标。已有12k分析器重放和端点固定脚本测试通过，新3k结果仍待生成，未启动配对闭环。详细docs/SIDECAR_FIVE_ARM_1K_SCREEN_20261026.md，独立root outputs/sidecar/aloha50_four_arm_1k_20261026T131106Z。

继续保留near/EEF物理回放/匹配Vanilla、GT小样本及当前原数据依赖等边界；1K只筛选，不按gate或辅助准确率挑赢家。任何队列失败保留证据，不自动改变预算/超参、重建scheduler或广泛杀进程。


### 2026-10-26T16:41:46.643062+00:00 — 按用户要求B–E只保留+1K最终权重，继续五组连续队列

用户明确取消后四组中间权重，保持依次跑完。专用短训入口保存条件仅对A保留4500/5000，对B/C/D/E仅6000；末端完整accel_state_step_6000保留供获选方案续训，原训练数据/LR/loss/1000更新预算不动。不删除已有A或其它checkpoint。按当前每份24862363126字节，避免8份中间文件、共198898905008字节磁盘写入；不是GPU显存节省。

B已在旧代码上CPU就绪，不能靠改磁盘脚本假装热生效。因此核验其尚无GPU授权/训练日志后，仅终止其预加载进程并归档日志/标记，重载B；A训练torchrun4006583持续。新监督4026489附接A并启动B4026490，E4012262/诊断4012263保留。原监督4006566单进程暂停，保留A作为其未回收子进程的真实内核exit status，待新监督读到A退出码后终止原监督；不暂停GPU训练rank，不以完成marker替代exit0。新增附接仅用于本次保存策略交接，身份与启动tick核验。

7项工程检查通过，含真实子进程exit0/exit7附接、原身份守卫和诊断端点固定；AST保存条件核查通过。16:40Z新监督报告A5676微步/2838更新，仍相同PID且有限loss；B正在重载CPU，后续C/D/E自动接续，离线诊断队列无失败。完整B–E端点保存与实际配对batch验收仍待运行，不报告性能结论。证据checkpoint_policy.json、engineering/endpoint_only_handover_tests.log、engineering/endpoint_save_policy_check.json及更新后的五组执行文档。near/EEF回放/匹配Vanilla、小样本、旧数据依赖等未解决事项继续保留。


### 2026-10-27T08:30:44.110910+00:00 — 用户授权E后续A/C各1K，保留各自3K完整优化轨迹

本轮明确3K→4K optimizer updates，即6000→8000微步，顺序E自然结束→A→C；不执行报告中额外的3K→5K或F/去decay/结构修改。专用短训入口以plan可选source/start/target复用原逻辑，默认2K→3K不变，续训模式只在8000保存权重+完整state。A/C各恢复本轮自己的accel_state_step_6000，保留不同Adam历史/RNG，原21480总更新cosine不重建；验证scheduler last_epoch12000/T_max81624，C进度3000时factor=1，不重新ramp或warmup。

独立root /remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_AC_extend1k_20261027T082947Z；各3K权重硬链接固定、config/stats/contract/tokenizer复制，原110GB fullstate只做稳定文件身份清单并引用，不重复复制两份。旧run已结束不发生自动清理，不在源目录训练或覆盖。原/续训config唯一区别为输出路径和权重骨架路径；6k源13文件完整。12项CPU合同/恢复LR/端点/身份检查通过，真实四卡3K恢复及首更新待新A接卡验证。

新监督只在E真实exit0、6000/3000完整状态后释放A到GPU；现在可CPU预加载，A更新到7400时预加载C，A满8000保存并正常退出后才接C。数值batch每微步、增强抽六步与新A比对；A/C初始optimizer本就不同，不再错误要求两者相同hash。后续复用相同25GT窗口50生成+32FM和Loss对齐分析。全程只最终保存，原3K与新4K不混。关键限制：C稳定不等于SR变好，matched Vanilla/near/EEF回放与配对闭环仍待；不按单一loss自动启动10epoch长训。


### 2026-10-27T08:56:27.150503+00:00 — A实际续训已接卡与报告复核/性能候选审计

E于08:43:14Z正常结束且完整3K已保存，原离线诊断继续。A在0–3由自己的3K状态真实恢复，metadata6000/3000、epoch1、skip1704、scheduler12000/Tmax81624、首更新3001有限；08:50Z已3010更新，未中断E。源A/C的13文件完整state身份均未变。C按原3000进度接续时不重新ramp，端点8k微步/4k更新仍待队列验收。三份监督4123250/4125884/4125885分别负责A→C、原协议GT/FM诊断、2K→4K连续Loss图。

完整阅读deep-research-report (1).md后已记录docs/SIDECAR_AC_CONTINUATION_AND_NEXT_OPTIMIZATION_20261027.md。历史原run4K权重在step8000诊断快照中仍在，但本轮共同S后的A4K尚需生成，不能当严格本轮Control。gate真实optimizer组2 wd=.01已审计；A纯decay .04938%、D beta .09873%，直接作用不足解释beta大幅收缩，不调整A/C decay。F静态vector gate可折入可训练Wout，主要优化重参数化；scalar转vector还涉及ZeRO/Adam迁移，前向保留不等于完整恢复保留，本轮不实施F。

用户追问batch等涨点方法已分析：优先A/C、开发seed选checkpoint、有限离线插值候选；条件性后期Video/WAM LR、语义保持增强，global512后置。新发现未来acc2→4 resume会被基础trainer按global_step/acc误算opt_step（6000/4=1500而实际3000），scheduler/样本预算也需处理；当前A/C强制acc2不受影响，未修或启动512，未来改变累积前为必查项。当前执行器确为预测32/消费32，无默认ensemble；若测horizon16/8需独立协议、SO3/gripper处理及所有baseline同配。没有新增训练trick、数据修改或评估协议变更。继续保留near/EEF回放、matched Vanilla、闭环小样本与同起点归因边界。


### 2026-10-27T09:23:38.867547+00:00 — 用户授权C 4K后立即续原10epoch，评估并行；每2000次更新保存

用户在本轮明确要求：A/C各自3K→4K短对照照常完成，C到4K后不等待收益诊断结论，默认继续原10epoch预算，评估并行；若后续发现问题再考虑切换。这替代本文件及此前计划中“需先评估再启动长训”的本轮执行门槛，不代表已确认C提升SR。

新增独立队列root `/remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_C_full_from4k_20261027T092219Z`，GPU0–3。复用专用入口的显式full_training模式，仅允许8000微步/4000optimizer updates→42960微步/21480更新。C短训到7400微步时预加载CPU权重骨架；骨架复用已固定C3K权重（硬链接，未复制环境或110GB状态），仅用于提前构建模型。必须等C4K完整状态标记、13文件、配套权重及短训torchrun真实exit0均通过后才授权GPU，随后通过原Accelerate/DeepSpeed恢复完整4K model/master/moments/RNG/scheduler。恢复counter与原cosine last_epoch16000/T_max81624、C factor=1均强制核对，warmup/ramp不重启，未改网络/loss/EA梯度/数据/增强/batch256/decay。A/C短对照的默认入口行为保持不变。

原4K输出与正式续训目录隔离。按用户最新要求，save_steps=4000微步且accumulation=2，即每2000次真实optimizer更新保存权重+完整state；末端42960微步/21480更新额外最终保存。沿用原keep_last_k_ckpts=2滚动保留，仅作用于新正式run，不删改旧3K/4K或评估输出。32K微步权重完成保存后仅硬链接固定一份weights/config/stats/tokenizer供历史最佳时点对比，不另复制optimizer，也不产生额外训练保存。

必要GPU/ZeRO恢复存在不可消除的交接时间；通过提前CPU加载缩短空窗，不声称零耗时。当前真实C4K恢复和首次4001更新仍待队列，工程测试与控制流模拟不等于GPU/SR证据。待评估结论仍保留near-plane、EEF replay、匹配Vanilla、少量GT/闭环样本等边界；不引入新trick或自动超参搜索。

工程验收补记 2026-10-27T09:24:46.822810+00:00：20项CPU合同/真实子进程守卫回归/完整队列模拟通过，Ruff与编译通过。监督PID4137756已启动且状态waiting_for_C_preload_threshold；前序训练/离线诊断/Loss监督均核验存活，未提前加载额外GPU模型或停止现有作业。真实C4K恢复仍待执行。


### 2026-10-27T14:25:10.048560+00:00 — 用户授权保留A/C，先GitHub备份再移植PatchWAM C2R增强

原因：只用Clean训练的外观泛化候选；用户要求按PatchWAM参数做最小接入，不中断当前短训和C正式续训。GitHub原版本备份分支backup/pre-patchwam-c2r-20261027T140234Z、远端66bb8d2056c84c55757f1d3c7a43edc0bced57ad，tree8b99554366c67bf534657bf2f2d33811a09ad1d1与本地完整快照相等。直接git push的VS Code凭据失效，已通过连接GitHub App完成，不导出token、不改旧分支。

具体改动：固定官方PatchWAM dea19d21182a26a8ee16efc2c4125ee7aecf44fb，完整源码1.8MB在.external/PatchWAM；appearance.py按MIT字节原样vendoring，新增PIL三相机clip适配。EARSIGLiteDataset/LiteRoboTwinSource增加默认null的patchwam_augmentation，只在train且启用时接入；新recipe逐项匹配官方p=.8、photometric、AdaIN p=.5和Fourier p=.5及全部细参数，关闭旧jitter并拒绝双开。不改模型/action/EA/mask/归一化/几何/数据文件。缺失相机由HDF5存在性识别、排除统计/增强且保留黑槽，真实黑像素不排除。当前multisim reader的旧缺失黑槽问题仍未解决；本修复保护范围仅新Aloha增强路线。

独立训练配置及scripts/train_sidecar_patchwam_c2r_4gpu.sh沿用当前C的2K full-backward/WAM延迟更新、原300-update ramp、global256、10epochs、4000微步=2000更新保存；不叠报告的100-step ramp/结构/额外3D监督。默认从Foundation新开独立run，不覆盖旧A/C，不声称已实现共同2K state短训分叉。GPU资源尚待用户指定，本轮无新GPU模型/训练启停。

验收：32项CPU回归、Ruff/shell/Hydra通过；12seed×3相机×9帧独立上游oracle逐元素相等；真实三任务窗口所有非图像字段相等，关闭新开关与Git备份旧reader的图像/监督/Python及Torch RNG一致；真实OmegaConf/registry构造50reader549775窗口，2worker3批共6样本输入合同通过。官方tensor类原样；OpenWAM采用既有resize后增强/PIL uint8量化，非PatchWAM整条数据管线逐像素复现。热缓存9样本单线程reader中位旧.095s、新.491s，强制增强约.398s/样本；不是GPU稳态step-time/SR验证，后续需观测loader等待。

证据/remote-home/jinminghao/OpenWAM/outputs/patchwam_c2r_implementation_20261027T140234Z；分析与启动docs/PATCHWAM_C2R_AUGMENTATION_20261027.md。颜色语义任务、强噪声/可见性、CPU吞吐、clip统计耦合仍有风险，不承诺涨点。继续保留near-plane、EEF replay、matched Vanilla、有限GT和真机标定边界；旧C与续训监督均在运行，未给它们打开新增强。


### 2026-10-27T14:56:05.214509+00:00 — 用户改为PatchWAM增强＋100-update WAM ramp，从Foundation完整10epoch，替换C长训接续

用户明确授权：当前C的3K→4K额外1K短训及评估保留，暂停执行原C4K续训10epoch；新实验从原始Foundation开始，Sidecar按原初始化重新构建，前2K正常forward/backward/read/write但WAM不更新，此后100次更新窗口LR倍率.1→1再joint。新训练计数0→21480更新/42960微步，不从C继续，不延长成“再10epoch”；数据/EA/模型/bs32acc2/global256/10epoch及每4000微步=2000更新保存保持。

最小代码：OpenWAMTrainer把training.sidecar_wam_ramp_updates传给现有SidecarLRScreen，缺省仍300，新增强配置显式100；optimizer组、moments和cosine保持，post-hook恢复scheduled LR，不用梯度放大替代LR。正式入口CPU合同增加真实augmentation启用、source/resume/counter/ramp字段；JSON metrics增加已有optimizer hook的scheduled/effective LR轨迹，供2K边界实测。原C在内存的代码/配置未热改，默认300回归通过。

队列root /remote-home/jinminghao/OpenWAM/outputs/sidecar/aloha50_patchwam_c2r_ramp100_10epochs_20261027T144939Z；scripts/supervise_sidecar_patchwam_after_c.py复用原launcher、CPU-ready GPU gate及C完成状态验收。新torchrun4168821、监督4168818已启动CPU预加载，加载Foundation checkpoint_step_154000.safetensors；仅等当前C真实exit0且8000微步/4000更新完整state+权重后授权0–3，C离线GT/FM诊断仍原GPU5/6队列并行。原C长训监督4137756在无child/无GPU授权时按身份核验停止，旧root不删改模型与数据、只写cancelled并链接新root；没有停止当前C、旧A/C诊断或未知其他GPU作业。

验收51项CPU测试、Ruff、fast preflight、Hydra resolve通过，含100/300真实Adam更新与恢复、训练工厂传参、默认短训launcher不变、fresh源/zero progress/augmentation/R100合同、必须C真实exit0才放行新训练的队列模拟。当前真实新GPU首更新和2K后100步曲线仍待未来执行，不能据配置通过称已训练或收益提高。官方增强CPU开销/颜色语义及near/EEF replay/matched Vanilla等既有边界继续考虑；不新增100步以外的结构/损失trick。完整说明更新docs/PATCHWAM_C2R_AUGMENTATION_20261027.md。

按用户要求已展示并保留三任务对比图，另生成同场景多seed及0/16/32帧对比，保存到outputs/patchwam_c2r_implementation_20261027T140234Z/；保留官方p=.8，seed42未增强也展示，所有非图像字段核对不变。这些是数据图像效果，不是策略SR实验。

验收补记 2026-10-27T15:01:01.391132+00:00：四rank CPU预加载于14:57:16Z完成，真实cpu_contract核验Foundation来源、resume=null、completed_optimizer_updates=0、WAM warmup2000、ramp100、PatchWAM augmentation实际启用、global256全部通过。新监督4168818及torchrun4168821按start-ticks核验存活；原C短训/诊断/Loss监督也均存活，当前约3630更新；原C长训监督已停止且从未生成子模型。GPU release与predecessor_verified尚不存在是按计划等待C短训结束，并非新训练已经更新。证据engineering/final_scheduling_acceptance.json。


## 2026-10-28T13:06:23.538558+00:00 — 用户授权bitdistill迁移与2K权重8卡新finetune

新增独立8卡PatchWAM启动脚本和配置：加载指定2K完整模型weights，新optimizer/scheduler/counter=0、10epoch、batch32×8×acc1/global256；用户明确直接联合训练，无2K延迟更新，无额外WAM ramp；保留标准5%LR warmup/cosine和EA1。每10000真实更新保存，最终另存weights。复用原cluster metrics入口，不改模型/数据/正在运行实验。打包工具复用现有PAX/流式hash归档，write_archive新增默认兼容的compress开关，仅大权重用plain tar；复用manifest SHA完全相同的已完成2500轨迹归档。两份权重独立自包含目录，原2K统计与训练清单绑定；只携带官方Clean2Random，第二版本等用户说明。不复制optimizer或环境。迁移文档docs/BITDISTILL_TRANSFER_AND_8GPU_20261028.md，目标/mnt/100T/lixiangyu/cuigm/bitdistill/OpenWAM。


## 2026-10-29T01:39Z — bitdistill首轮H100八卡启动的部署修复

用户授权立即在空闲整机8卡上启动上传的2K weights-only新10epoch；选择aigc24。未改模型、数据或训练core源码。实际处理：(1)项目内libcuda.so指向现有真实driver，TRITON_LIBCUDA_PATH/LIBRARY_PATH持久写入项目env，真实CudaUtils编译通过；(2)只对该训练设置HDF5_USE_FILE_LOCKING=FALSE，默认只读API的NFS errno37复现及禁锁验证通过；(3)zero-backbone-warmup不生成ea_backbone_group，control诊断hook在首step要求此标记，故用现有CLI覆盖training.sidecar_lr_screen=null。20步CPU parity证明与合法标记control的权重、Adam states及warmup LR逐位一致，不改5%LR warmup/cosine或优化器数学。原包装脚本备份、原配置及失败run保留；未向其它实验启用这些训练覆盖。

当前run outputs/sidecar/patchwam_warmstart8_aigc24_20261029T013934Z，父PID1709151，2K SHA49b6c013…8383835b，global256=8x32acc1，新optimizer/step0、num_epochs10、save10000/20000及最终产物沿原配置。启动验收与历史失败索引见docs/BITDISTILL_WARMSTART8_TRAINING_20261029.md；八rank首个有限loss更新尚待真实日志，不以父进程存在当训练已成功。


2026-10-29T01:47Z验收补记：aigc24当前run八rank共同完成5个真实更新、loss/grad有限且rank归约一致，total=.2973007858，video=.2159739435，action=.01763792895；原8x32acc1/global256、10epoch/21480和1074标准LR warmup保持。真实CUDA allocated峰值47.92GiB。当前仅启动验收，训练与后续checkpoint继续，见专用H100文档及run/startup_acceptance.json。


### 2026-10-30T02:22:18.753244+00:00：官方Clean2Random起点的Sidecar2K + 低LR联合5epoch（用户授权，配置/调度）

用户要求本地保留配置并同步bitdistill aigc24八卡，已有10epoch实验完成后串行执行。新增独立两阶段配置及接续器，不改core model/trainer/optimizer或旧实验。阶段1从官方RoboTwin微调10740权重初始化Sidecar，stage=joint/backbone_warmup_updates=2000/isolation=0，full backward+全局裁剪后仅Sidecar AdamW更新；acc1严格2000步退出。阶段2重新加载该final权重，新optimizer/counter，5epoch；Video/Action/base 2.5e-5、Sidecar1.25e-5，均降至此前1/4；标准5%LR warmup+cosine，原PatchWAM/EA/直接Action Write保持。不叠仅Action结构消融。阶段1按原策略全部2089张量逐位不变验收才接阶段2；原实验21480 final及八卡空闲门槛先通过，不抢占其它作业。

官方与数据stats SHA不同但EEF min/max完全相同，实际min-max映射保持，其他moments不能据此称全文件相同。复用只读HDF5禁锁和项目CUDA链接；lr_screen=null规避既有zero-warmup兼容问题，不宣称全局修复。新实验weights-only保存，减少NFS完整optimizer状态IO，代价为不能精确resume；所有旧权重/输出保留。NFS锁缺失以节点socket互斥，仅限本节点控制器，不保证外部排他；新的GPU容量/真实2K冻结验收/5epoch完成/闭环收益尚待运行。证据与完整配方docs/BITDISTILL_C2R_TWO_STAGE_20261030.md。


### 2026-10-30T13:36:30.219453+00:00：用户授权旧warmup2K→XA联合10epoch（增量实现中）

修改前完整源码已推送GitHub Jamee11/MyWAM backup/pre-alignment-20261030，24328162a20dabb950c6bbf4c1ed44951673cb03；排除下载缓存/环境/权重，505代码/配置/文档文件留存。用户明确使用最初传输的Sidecar-PatchWAM-Warmup2K/checkpoint_step_4000（2000 optimizer updates），排除今天官方C2R→2K。新opt-in cross_appearance配置新增student Action block8→FP32 EMA teacher block20、512 MLP、delta[0,.2)、名义原图/增强图配对；保持旧默认路径无新增训练参数/损失。原有EA/Action/Video与gate×1保持；新增loss按平滑EA标量目标0.8、系数上限0.5、200update渐入，不把标量对齐冒充梯度对齐。读出使用显式返回，避开checkpoint重算副作用。

新增保留增强前clean clip选项（默认false）；XA增强中等亮度/对比/噪声，禁Hue/AdaIN/FFT避免颜色语义变化，不改几何和EA labels。10epoch、原1e-4/Sidecar5e-5/global256；8×16acc2给FP32 EMA留显存，实际吞吐/显存尚待验收，不承诺一天完成。新配置按optimizer5000间隔保存且保留final，未改旧配置计步。独立停止条件仅用于smoke，不截短cosine。weights-only导出不含EMA/optimizer，不支持精确resume，禁止误走resume入口。当前实现测试/远端部署尚未完成。

2026-10-30T14:06:35.472420+00:00增量修正：真实unified EEF padding支持[B,T,80]；teacher FP32 EMA直接引用+逐算子BF16 autocast/cache关闭，避免整模型BF16临时副本导致OOM；按optimizer计步导出附完成marker。用户最新资源约束将中途诊断迁回本地A100，H100仅新增一个8卡训练，不启动额外H100评测。

2026-10-30T18:02:00.409017+00:00用户最终要求串行接C2R：XA launcher改用torchrun standalone+loopback local-addr自动分配端口，消除10步退出后的固定端口EADDRINUSE；新增可选C2R完成依赖（8rank10740、final保存日志和safetensors完整验收，仅作为启动条件，不作XA初始化）。16×acc2若仅OOM则降8×acc4，global256保持；通过10updates后自动正式10epoch。增加CPU-only八rank通信连续两次自检，默认旧版训练launcher未改。

2026-10-30T18:02:54.460933+00:00用户最终覆盖指令：取消10步调试/验收，C2R完成并释放8卡后直接XA正式10epoch。controller显式--skip-preflight，production不传任何stop_after_optimizer_updates/max_steps截断；普通finite日志与报错检查保留。之前八H10010步未成功完成，不宣称已通过。


### 2026-10-31T18:40:41.937858+00:00：midtrain最终权重→ManiSkill archive完整train split，PatchWAM 1epoch

用户明确授权实现并在本地四卡启动。复用既有PreparedSimDataset与ManiSkill baseline日志/标准Sidecar trainer；新增独立ManiSkillArchiveDataset，仅选maniskill_franka/train，不使用多源混采epoch。16000 episodes/2671589 windows，末批补27窗口至2671616；4×32×acc2/global256，1epoch=10436 optimizer updates/20872 microsteps。载入midtrain checkpoint_step_56892，fresh optimizer/scheduler/counters，不重复WAM延迟更新；正常Action/Video/EA梯度，WAM1e-4、Sidecar5e-5、标准5%LR warmup/cosine，不叠加XA/梯度退火/Write放大。复用完整PatchWAM，禁旧ColorJitter，真实front+hand增强、缺失视角保黑；绝对controller-target EEF、80D与未出现手臂mask、原统计保持。

改动：openwam/dataloader/multisim_sidecar.py仅新增默认关闭的PatchWAM可选支持；新增maniskill_archive.py、独立config/入口/四卡脚本及现有测试中的子集/末批/动作与黑区域回归。原六任务ManiSkill/多源midtrain/Aloha流程保留。每4000micro（2000更新）存完整state，保留最近2份与最终weights。无需zero-warmup screening hook，sidecar_lr_screen=null。真实首批GPU前后向与吞吐、最终保存、闭环收益待启动实测；不把CPU检查当SR。


## 2026-10-31T18:43:47.891178+00:00: 原始warmup2K→完整PatchWAM，三阶段完整监督

用户明确批准在XA之后同一8卡串行启动。新增默认关闭的stage_supervision_weights，配置[.2,.3,.5]，三阶段均监督Ground/Relation/Plan；Ground/Relation预算乘1+旧deep_supervision，Plan保持1，避免重复累加旧deep项。保留旧默认loss、3tap、全部参数和推理路径。新增独立10epoch配置，8×32acc1/global256，旧LR/增强、每5000更新weights-only保存；不加XA、不重做2K、不从XA最终权重续训。复用已有standalone入口与队列，队列新增可选launcher/前序目标更新数/独立控制端口，等待XA21480最终保存并8卡释放后才启动。新增系数/梯度/权重兼容/配置/串行调度CPU回归。部署使用独立快照，不混入当前工作区其他ManiSkill改动。验证与部署结果后续记录专用实验文档。


### 2026-11-02T08:53:05.303482+00:00：archive ManiSkill八任务held-out评估适配（用户授权）

用户要求当前微调最新checkpoint，每任务100 Clean/100 Random，共1600；明确允许Clean从未参与训练的val+test取样。核查midtrain launch/saved contract与finetune source_snapshot/preflight manifest SHA完全一致，均为a96d7f13...4a07aa；训练入口显式split=train，历史/微调loader都过滤split。全部16000 ManiSkill train与4000 val/test的ID/family/numeric/media/physical seed无交集；归一化来源train_only_present_arm_state_and_command，prepare脚本仅split=train进入统计。证据outputs/maniskill_eval/archive_suite_20261102/training_exclusion_audit.json和四份读取代码。

新archive_protocol选Clean test优先62/63+val38/37各100，HardRandom仅test每任务D25/M75；保存1600原生env ID/domain/hard_index/reset_kwargs/seed/600步预算，不复用旧六任务ColorDistractors协议。新archive_eval复用原native_action/robot_state/相机与WebSocket，增加原生delta vs绝对EEF专家回放及独立rollout；新run_archive_eval复用已有共享引擎隔离端口，保留失败日志和单次分片重试、严格覆盖后才汇总SR。

必要部署适配：当前20D原生双臂统一契约只出现一只臂；派生部署副本仅取原stats前10维、scatter/gather槽0:10，让另70维保持inactive，与训练mask一致；80D模型结构/权重不改，原config/stats副本保留。serve_sidecar仅增加archive类型与当前原生fixture支持，旧六任务默认分支保留，必须通过同cache/eager与FFN验证才开放端口。未改训练/数据/标签。

新archive原生无RenderSystem模式在URDF RenderMaterial构建处发生segfault，两次日志保留，不算策略失败；已改为即便纯物理回放也初始化SAPIEN渲染上下文，使用已有gpucomp预加载与单卡可见性，待实测。GPU模型容量/新八任务完整expert gate/1600闭环仍未验，不能称评测已完成或有SR。Clean为held-out val+test不冒称纯test，HardRandom含物理clutter和相机/外观扰动，跨域并非逐scene配对。


2026-11-02T08:56:29.205605+00:00: 17项回归通过，含部署原生10D→模型80D归一化往返及缺失手臂inactive mask。新增显式front+hand/None multiview配置，避免原multisim训练手工拼接但部署默认单视角导致的错配。render_backend=sapien_cuda（即便obs_mode=none）解决先前URDF材质无RenderSystem崩溃；Clean/hard D/hard M首三场景原delta与绝对EEF回放均成功，最大TCP差2.21–4.47e-6m。仅是控制桥接，不是模型SR。

固定当前最新checkpoint_step_20000（10000参数更新），完整safetensors头2229张量及数据长度一致。后台协调器PID 704658，输出`/remote-home/jinminghao/OpenWAM/outputs/maniskill_eval/archive_step20000_100clean100hard_20261102T085552Z`，先执行八任务三域共24场景控制回放，再加载完整Sidecar并等GPU0至少33GiB空闲；当前训练/未知GPU作业不停止。模型数值/FFN门槛和1600policy rollout未验；GPU1最多四路，实际首批显存需监测。


### 2026-11-02T10:12:45.432907+00:00：用户授权ManiSkill完成后接一次Piper微调（连续2epochs）

用户明确先暂停评估，Piper用midtrain最终56892权重初始化，不用ManiSkill微调权重；fresh optimizer/scheduler/step0，一次运行2epochs，不是两次微调。复用ManiSkill已验证的绝对EEF archive子集读取、完整PatchWAM、联合梯度、WAM1e-4/Sidecar5e-5、bs32×4×acc2/global256、常规5%LR warmup/cosine，不重复WAM2K延迟更新。

Piper实际train9566 episodes/35tasks，Clean1988+Random7578，1404781窗口/epoch，补147至1404928；每epoch5488更新，共10976更新/21952 micro。val1172/test1262不训练；保留双臂20D→80D、三视角、源数据next-achieved绝对EEF robotwin_endpose_reference，继续使用原midtrain统计，不改动作或标签。每4000micro=2000更新保存，最近2完整state及final weights；独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z。

最小改动：ManiSkillArchiveDataset新增可覆写source_group默认原ManiSkill；Piper子类只换group；独立配置/入口/启动脚本复用现有formal CPU preload handover与已有completion_errors/same_process保存验收；formal只补单subset PatchWAM实际开启的日志识别。新监督器提前CPU加载，等ManiSkill四rank20872、final保存标记/完整safetensors头长度、原torchrun身份退出，才写release marker；GPU0–3各>=70000MiB后交给DeepSpeed，不结束当前训练。20旧/数据检查+2新接续模拟通过，真实Clean/DR/Fresh各1条已读通，两臂mask/3相机/归一化一致。真实GPU接续及完整Piper训练仍待验。

评估PGID704658及其模型进程已按用户要求SIGSTOP并记录pause.json，未删除1600清单/权重/回放结果，暂停期间不自动恢复。未来恢复须先恢复模型子进程并等端口ready，再恢复协调器，避免其24h readiness计时把暂停时间当超时；不能直接盲目SIGCONT整个组。


### 2026-11-02T12:49:26.101059+00:00：用户授权ManiSkill迁机评估入口与手册

新增scripts/eval_maniskill_archive.sh统一目标机路径/模型Python/仿真Python/物理GPU/并发配置，默认100条每任务每条件=1600，双卡默认4路、同卡默认1路；CHECK_ONLY仅路径与本机plan生成，不动GPU/已有任务。使用最终ManiSkill20872与配套config/stats/tokenizer，不自动恢复当前暂停评估。新增docs/MANISKILL_ARCHIVE_EVAL_PORTABLE_GUIDE_20261102.md，含环境、最小数据清单、迁机路径、正式/小规模/同卡/双卡命令及结果。

必要可移植性适配：archive_eval.prepare跨文件系统硬链接EXDEV时只复制，不动原权重；runner允许MANISKILL_GPUCOMP_LIBRARY指定目标驱动自有库，显式错路径报错。按已有真实RoboTwin渲染错误风险，新增worker日志OIDN/ErrorDeviceLost/VK_ERROR_DEVICE_LOST/非法CUDA内存拒绝计分门槛，exit0也重试一次，第二次仍错则无最终SR。仅新启动进程采用此代码，现有暂停队列的内存代码不会自动更新，不冒称所有旧评估已修复。训练/数据/模型计算/1600协议不改。

22项评估回归通过；最终20872真实路径生成1600 plan的CHECK_ONLY通过，同卡默认workers1。未执行目标机pip安装或GPU FFN/闭环，不声称同卡峰值与目标驱动全程验证。24原生专家控制回放仍只证明本机控制桥接；全流程目标机依赖闭合与1600 SR仍须实跑。环境实测版本已记录docs/evidence/maniskill_archive_eval_portable_20261102/environment_versions.json。


## 2026-11-03T04:14:37.213175+00:00: Grounding-guided Read与4A100单作业两阶段训练

用户批准实现跨stage预测Grounding先验，只偏置Relation/Plan视觉Read，Ground/Summary及原WAM/Write不变。默认关闭，无新参数，旧权重严格兼容；目标/参考物按两臂对应，predicted presence/track置信度与现有arm mask控制低置信/缺失回退均匀；prior混50%均匀，strength前1000更新0→.5，eval使用.5。增加两独立配置，先Foundation起点全反传但主干不更新预热2000参数更新（4000micro；保留十epoch scheduler horizon），保存后重建optimizer/scheduler/counters，进行完整10epoch21480更新。4×batch32/acc2/global256，完整PatchWAM、原EA/三tap，XA关闭。单个mhan0035 Slurm作业顺序运行，阶段交接检查4rank目标步数、完成marker和safetensors头/长度。变更集中于module Read mask、architecture局部prior传递/配置、独立启动与测试，不替换默认入口。CPU两批63/28项通过（有重叠），单A100 BF16 tiny warmup冻结/严格重载/0-.25-.5强度反传通过；完整模型Slurm正式运行与性能未验。目标路径经用户确认/home/mingfeihangroup/xiaoming，mhan0035为分区。


### 2026-11-03T04:53:10.919000+00:00：用户授权ManiSkill八任务实物打印道具（P2SC按P2S Combo）

只新增独立制造文件/生成器/检查，不改训练模型、动作、仿真或原始数据。按归档Franka20K/Hard10K源码与八任务真实test HDF5交叉核查几何：40mm cube、50×30×36mm cuboid、D40sphere、240×50×50mm双色方peg、50×50×15mm槽（40方口/5底/5壁/10深）；保留灰色stack底块。13封闭STL/14geometry3MF（明确毫米、双色peg部件）、两种平面marker、外观PDF/PNG和打印说明。四种hard障碍从实际seed/index重建并核对HDF5 extents一致。

STL逐个重载单连通/封闭/绕向/正体积/尺寸(.002mm)通过；14个3MF由trimesh重新读入维度通过；4项槽截面/球体体积/3MF单位组装检查通过。生成器assert与证据留在assets/printable_maniskill_p2s_20261103；交付ZIP /remote-home/jinminghao/OpenWAM/assets/ManiSkill_P2S_Props_20261103.zip，SHA256 e108b98f73bfb812420f5f451016f1d82b7166f2fef914ced2a7b9b6668f4ae6。

新实物边界：P2S机型/256成型及0.4默认来自官方规格，用户未确认耗材/是否改喷嘴，PLA仅暂定；未实际Bambu Studio切片或打印，球体支撑/分半胶缝、peg高件/双色与接头强度仍需制造验收。仿真cube64g/cuboid54g/球33.51g/peg600g与PLA填充不同，摩擦.3也不能保证；不声称实物动力学/真机控制成功。Push/Pull目标用薄平面SVG而非厚盘，Pick空中无碰撞goal不可用物理支架/球直接替代，peg立起不添加插孔。暂不改几何做配重孔/装配销，避免叠加未验证接触变化。


### 2026-11-03T07:27:28.640605+00:00：绿色目标改为可夹持中空口＋PushCube打印标记（用户授权）

用户确认36mm开口候选：D50球面/1.6法向壁厚/内球D46.8，上方截去球冠，口内36mm/外40.072mm，成品H39.952mm；保留球心z25而非包围盒中心。正放与口朝下打印几何STL/3MF、绿色；无凸把手/支架，口背向相机减少显示改变但腕相机/姿态仍不等价。Push/Pull按原radius100mm提供D200H.6齐平红白5环3MF、同尺寸单片STL及内径200/外210/H1.2可移除画圈模板；原SVG/所有旧制造文件保留。未修改仿真/训练。

6项口径/解析壳体体积/薄盘环区分解/模板截面检查通过，逐STL与3MF重载通过，preview已目视；交付/remote-home/jinminghao/OpenWAM/assets/ManiSkill_HollowGreenGoal_PushTarget_v2_20261103.zip。尚未Bambu Studio切片/实物/夹爪适配，名义孔径与真实孔差、薄壳强度、支撑清理未决；原目标无碰撞，实体球不可占机器人最终goal空间；.6mm薄片仍改变推拉台阶/摩擦，优先控制动力学时用画圈后移除模板或薄贴纸，不冒称打印物理等价。


## 2026-11-03T08:01:43.643655+00:00：原版WAM+PatchWAM十epoch四卡消融

用户明确要求再提交原版OpenWAM、不使用完整Sidecar的10epoch PatchWAM训练，mhan0035分区等待新增节点、不要绑定gnode06。只新增train_alpha_patchwam_baseline_10epoch_4gpu.yaml与baseline_patchwam_clean50.sbatch和配对配置/原版反传测试；继承现有完整PatchWAM配方，模型选原joint_self_attn、relational_sidecar=null、auxiliary=false，不新增模型/损失/数据逻辑。Foundation154000起点、新optimizer/scheduler/counter，无Sidecar-only预热；bs32×acc2×4/global256、1e-4/5%warmup/cosine、10ep21480更新、save5000/final、weights-only保留5份。独立baseline代码快照固定当前Grounded归档的共同代码，不改运行中1310504或旧默认baseline。只申请分区/GPU4/CPU32，不设节点、依赖、reservation或优先级。与Sidecar的主干更新预算一致，但Sidecar另有2K辅助预热计算，不能称总计算完全相同；需相同闭环协议评测。文档docs/PATCHWAM_BASELINE_10EPOCH_CLUSTER_20261103.md。


### 2026-11-03T09:58:02.216498+00:00：Piper完成后串接原版OpenWAM→ManiSkill baseline 2epochs（用户授权）

用户明确baseline直接微调、每卡bs64/acc1、普通ColorJitter且不启用PatchWAM、同midtrain ManiSkill train。沿用历史baseline官方Foundation154000初始化，不使用Sidecar midtrain/Piper权重；模型joint_self_attn，真正不创建Sidecar/EA模块。Action+Video FM原权重1，LR1e-4、cosine+5%LR预热，全局256，2epochs共20872参数更新/20872micro，常规2000更新保存完整state、保留最近2与最终权重。数据仍16000train/2671589窗口，补27至2671616/epoch，val/test不训练，归一化/80D左臂mask/绝对controller target/图像布局保持。

PreparedSimDataset新增默认True的auxiliary开关，baseline=False不从npz解码targets/不输出EA字段，旧Sidecar/Piper默认True不变；ManiSkill子集from_config透传。普通ColorJitter brightness/contrast/saturation .2/hue0，PatchWAM显式false。新独立config/entry/四卡shell复用原版模型与已有formal CPU handover；supervise_piper_after_maniskill只新增spec可选launcher/输出变量/label/launch_args/延迟预加载阈值，旧默认与正在运行的Piper进程不改。

独立输出 /remote-home/jinminghao/OpenWAM/outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z，冻结完整解析config，队列在Piper达到10896/10976更新时才提前CPU加载，等四rank21952/final保存标记与safetensors完整长度、原进程退出、GPU0–3各>=70000MiB才放行。按用户要求不自动恢复暂停评估，不结束任何旧训练。23旧/数据/交接回归+2新baseline配置/延迟预加载检查通过；真实base/hard两窗口80D/mask/无EA字段通过，Foundation2089张量头无Sidecar且长度完整，冻结启动解析通过。bs64虽旧六任务baseline验证过，新archive数据实际GPU峰值/首更新与长期吞吐仍待正式接续，不能称已通过。

解释边界：此baseline Foundation直训2epoch+ColorJitter vs 当前Sidecar midtrain后1epoch+PatchWAM有初始化、预算、增强多因素差异，不能单独归因为Sidecar结构；如果需要结构归因，后续另做matched protocol。保留已有near/EEF、真机坐标、held-out评估与渲染完整性未决，不改数据来规避问题。


2026-11-04T08:48:11.323767+00:00：按用户明确要求修复Aloha补70整组重跑粒度。新增opt-in native_episode_resume，仅接入两个当前实验的私有run_native/report，不改官方checkout、共享默认评测、模型或训练。按首次renderer错误前完整累积记录保留成功和失败，原生test_num/指令池仍70，恢复episode/seed/计数/清缓存位置；新增每episode指令与Python RNG日志、来源字节哈希与递归验收。真实官方eval函数68+2 CPU测试与连续70的seed/指令/计数一致，3项通过；历史无RNG日志标legacy边界，剩余仍官方unseen生成，不宣称逐字复现旧不中断轨迹。已完成条件保持原结果；实际GPU接续尚待启动验收，不能把CPU测试当已补完。


## 2026-11-04T09:06Z：单臂ManiSkill20872真机服务临时T5分卡（用户明确授权）

原因：GPU5/6分别约11.4/16.3GiB空闲，无法沿用单卡35GiB准入。只新增Flask部署opt-in --split-text-encoder及独立run_maniskill_flask_split.sh；默认单卡启动、原launcher、模型/训练/数据/权重/client/归一化/完整Sidecar/eager无cache/10 denoise/CFG1/32×10接口保持。分卡helper复用现有eval serve_split.py的直接CPU→T5卡放置与输入/输出设备转移，作用于本次模型实例，避免T5经主体卡暂存；CUDA_VISIBLE_DEVICES=6,5表示主体6、T5 5。分卡模式按实际余量设置两卡allocator预算并在CPU加载后复查，未知作业不停止。单臂部署副本按既有archive_eval.prepare生成，原config/stats/权重不写入。依据docs/思考与隐患.md保留真机几何/工具点/网络/磁盘增长等未决；GPU加载与真实HTTP推理验收待完成后记入专用部署文档。

2026-11-04T09:16:06.954513+00:00: 首次CPU载入20872成功，但GPU6动态余量降至约14GiB触发原复查退出；未放置GPU、未干预其他作业，失败日志保留。仅临时split模式增加加载前后15秒轮询等待容量，避免CPU完成后因瞬时余量变化丢弃模型重读；原单卡fail-fast与35GiB默认不变。第二次启动身份见outputs/real_robot/maniskill20872_flask/process.json。

2026-11-04T09:28:53.912954+00:00: 用户最新明确改为GPU2完整单卡部署；仅TERM本轮split PID4149625，保留日志/manifest及临时opt-in代码，不再使用分卡。现有同权重27GiB单卡评估已有验收，当前GPU2约27GiB空闲；新增可选--memory-headroom-gib覆盖allocator保留量，原单卡默认4GiB/35GiB门槛不改。本次显式26GiB准入、1GiB allocator余量、上限26GiB，推理/模型/权重/HTTP协议保持。为避免共享文件系统反复慢读，将部署副本配套和权重只读复制到独立RAM目录，复制流SHA/大小记录gpu2_ram_checkpoint.json；token复用10月原token。真实单卡推理待验。

2026-11-04T09:29:27.895695+00:00: GPU2单卡启动4154999；使用既有Flask入口、不传split标志。显式--wait-for-capacity允许容量变化时保留CPU模型等待，不改变旧默认退出行为；仅容量helper允许不检查第二卡。实际命令/唯一进程身份/log记process.json。

2026-11-04T09:31:28.137971+00:00: 用户最新改为GPU2加GPU5/6两卡。按实测余量选择主体GPU2/T5GPU6，仅停止本轮等待中的单卡PID4154999，沿用已验证split helper/同一RAM权重SHA，CUDA_VISIBLE_DEVICES=2,6，主体min16GiB/cap18GiB，T5 cap12.5GiB。无模型/训练/数据/推理数学/接口变化，token原值与完整输入输出记录继续。当前唯一服务进程见process.json，其他作业不操作。

2026-11-04T09:35:43.665784+00:00: 所选GPU2/6实时余量约14/16GiB；仅调整这两卡的职责为主体GPU6、T5GPU2（CUDA_VISIBLE_DEVICES=6,2），避免主体GPU2的16GiB准入持续等待。旧等待进程4155785尚未构建模型，已按身份TERM；复用同一启动脚本和RAM权重，主体min15/cap15.25GiB、T5 cap12.5GiB，与先前GPU6主体已加载路径相同，无模型数学变更。


2026-11-04T09:40:47.026106+00:00：用户授权Patch42960完整100验收后接Piper21952全35任务×双域×100=7000。已挂queue_piper_after_patch100，计划2份L20模型/32独立会话、4090目标24路按8192MiB余量启动，不提前停Aloha；取消未执行的Full第二副本等待项但保留其现有评估。Piper显式三视图/无视频/官方协议，新增可选100条episode恢复与RNG记录，默认70恢复不变。当前仍等待Patch，不宣称新评测已开始；部署与完整7000结果待实际验证。见ROBOTWIN_PIPER21952_FULL100_AFTER_PATCH_20261104.md。


2026-11-04T09:43:12.121061+00:00: 最终部署验收通过：GPU6主体/T5GPU2、5901、PID4157435；三次原生归档HTTP请求均有限32×10，push重复逐元素一致，原始请求/双图/响应保留一致，旧token不变，原配置/统计不变。服务持续运行，无机器人执行；源码/状态证据与实验结论已记录docs/MANISKILL20872_REAL_ROBOT_GPU26_DEPLOYMENT_20261104.md，并更新原启动文档、思考与隐患和实验分析。


2026-11-04T14:35:17.659031+00:00：按用户明确授权新增独立benchmarks/real_robot/infer_openwam_clean.py，交付OpenWAM内单文件给机械臂平台复制。复用原Infer相机话题/ROS控制/convert，严格8任务菜单、仅Reset/轮数/任务交互，移除EXECUTE/逐轮回车；用户最新指定默认32步，可改16。训练slot0016真实TCP复位，IK/FK显式fr3_link0、从URDF推导工具点；完整前缀预求IK后一次连续轨迹，累计50ms名义时轴+0.5rad/s重定时、夹爪同轴触发，IK失败/姿态到达检查与中断保持。参考infer.py/convert.py原样；共享infer_openwam曾写回后按用户改交付路径恢复原版，备份与哈希留outputs/real_robot/clean_client_20261104/delivery.json。无模型/权重/server/训练修改，无硬件执行。13项离线测试和参考FR3复位数值IK验证，说明docs/MANISKILL_CLEAN_CLIENT_20261104.md。


2026-11-04T14:43:19.443672+00:00：用户反馈新版真机动作过快并抖动，明确要求0.5s/action；仅把干净客户端ACTION_DT从.05改为.5，保持32步、帧/TCP转换、复位和速度上限。名义整chunk16s，夹爪事件随累计时间同步。更新6项控制回归的时轴/重定时验收；未操作硬件，现场抖动与控制器响应仍待用户复测，不宣称已根治抖动。


2026-11-05T04:35:02.165885+00:00：按用户明确要求进行ManiSkill20872抖动归因：原视频场景10/20/30 denoise、同权重BF16 vs独立FP32动作ODE累积（网络仍BF16）、完整train GT统计及96train/48test配对，保留原输入/seed42。新脚本仅outputs/analysis/maniskill20872_denoise_precision_20261105，未改共享model/training/server源码。因显存不足，仅身份核验后退休本轮5901进程4157435，临时同权重诊断进程接5901（常规请求仍10步），其他作业不动；FP32探针首次因inactive70槽dtype报错，失败日志保留，v2改同BF16随机样本的FP32容器/前向边界cast，不能算实验结果。所有模式记录权重版本不变、固定基线必须与旧动作逐元素一致。后续独立checkpoint阶段仅加载已有16000/20000/20872比较，不是训练；该阶段普通机器人请求会503，结束恢复原服务启动路径。当前仍在分析，不预先归因训练不足或宣称改善。


## 2026-11-05T05:03:22+00:00 — ReLAC论文说明与CVPR2027初稿（文档/论文配套文件）

原因：用户要求串联现有理论动机、数据生成、ManiSkill/RoboTwin实验与真机部署，并严格按 `outputs/author-kit-CVPR2027-v1-latex (1).zip` 写可审阅初稿。

改动：新增中文论文说明 `docs/RELAC_PAPER_STORY_AND_EVIDENCE_20261105_CN.md`；新增 `papers/relac_cvpr2027` 的正文、独立补充、Bib、TikZ/PGFPlots图、图表设计、模板原件、证据导出/文稿校验工具和CSV/JSON。append更新实验分析与隐患清单的限定文件审计范围。官方样式/BST未改；没有修改任何模型架构、训练策略、数据构造、已有评测或部署核心，也未启停GPU实验/操作真机。原工作区其他改动保留。

证据：已有结果重算、原生日志独立审计及模板/PDF检查见论文 `evidence/`；完整方法/局部空间引导/未来progress和扩展plan与待补实验均分别标注，未知数保留TBD。输出正文/补充PDF与源码交付包，不提交或发布到外部。


2026-11-05T05:22:17.998328+00:00：完成用户授权的ManiSkill20872抖动归因。所有新探针/回放/分析脚本仅outputs/analysis/maniskill20872_denoise_precision_20261105/，共享模型、训练策略、训练数据、原部署源码和client未改。936去噪/精度配对+52局部探针、288既有权重比较、全量训练标签与输入契约检查、10同scene回放完成；14项最终验收通过。确认BF16 action末步数值问题与剩余生成高频，20步有收益，训练推进的定位收益不等于抖动根治；未启动新训练。原5901 launcher恢复PID118631/GPU6+2/10步BF16、原token文件和落盘逻辑，2原输入逐元素复现；最终96权重恢复输出一致。专用结果与下一步docs/MANISKILL20872_DENOISE_TRAINING_JITTER_DIAGNOSIS_20261105.md，同步更新实验记忆、风险及R21/R24排查记录。


### 2026-11-05T08:37:54.748489+00:00：Piper21952/Aloha42960训练输入动作诊断完成

按用户要求对齐ManiSkill指标，各10条实际训练轨迹、每轨迹8窗口、10/20/30步、seed42/BF16/Full/cache关闭，共480次32×20生成、960臂窗口。Piper读archive，Aloha回到实际Clean-50 EARSIGLite reader；160输入状态/指令/标签与三模式一致检查通过，62视频验收。原Piper4失败case目录无逐步action/状态轨迹，新视频明确离线专家图像+预测/GT曲线、8窗口拼接，不是闭环rollout或新SR。

全物理臂均值：Piper10/20/30位置误差8.569/8.374/8.524mm、高频误差1.761/1.490/1.542mm；Aloha4.257/4.235/4.376mm与1.090/.856/.957mm。ManiSkill对应HF1.890/1.403/1.548mm。三者20步更平稳、30未再改善。近静止GT窗口Piper60/Aloha68个，20步目标粗糙度3.565/2.256mm，RoboTwin同样有残余回摆；反转次数不可单独排序，Aloha幅度小但反转更多。训练源/归一化/任务与budget不同，不把差异唯一归因epoch；阶段optimizer更新10436/10976/21480，不是epoch1/2/10倍计算。

仅outputs/analysis独立脚本和文档，原模型/训练/数据/server未改，5901不操作。GPU1余量变化后仅退出自有CPU预加载，Piper/Aloha顺序复用GPU3/4，最终两模型正常退出；其他作业保持。旧失败归因仍需带观测/action/执行反馈重跑；ManiSkill追加epoch收益需受控续训。完整报告docs/ROBOTWIN_TWO_CHECKPOINT_ACTION_JITTER_20261105.md，全部数据outputs/analysis/robotwin_two_ckpt_jitter_20261105/。


### 2026-11-05T09:38:28.114546+00:00：官方发布Alpha10740完整动作/接口诊断完成

用户指定assets/OpenWAM-Alpha-Sim-RoboTwin-Clean2Random，实际文件checkpoint_step_10740.safetensors，SHA2cab63b550ff45a52fbde4adc40ee2bdb7d4bafe5fa0dd6879e41e22ca2ff95f与发布验收一致。原版joint_self_attn、无Sidecar，复用上轮Aloha同10轨迹/80窗口、BF16/seed42/CFG1/cache/compile关闭、32点、10/20/30步。因2026-10-16已记载官方默认xyzw数组解释与本地wxyz重排区别，分别保留两种接口：共480生成、960臂窗口、66视频完整验收，160输入合同/同源图像与XYZ/夹爪/文本一致检查通过。

原版配套数组解释下10/20/30位置误差5.963/5.812/5.906mm、旋转.866/.844/.857度、高频1.136/.838/.921mm；20步更平稳、30未再改善。同Aloha20步4.235mm/.523度/.856mm高频比较，官方拟合稍差、高频同量级；不能纯归因模块或epoch。官方68近静止GT臂窗口20步粗糙度2.101mm、HF.689mm，说明原版也有残余回摆。

直接套本地物理重排的官方探针20步为26.744mm/29.545度，不能当默认官方成绩；此对照定位的是检查点与接口配套差异，不是证明官方训练错，也不是本地三套训练错。本地Aloha Lite重排、Piper离线准备6D、Mani独立pose转换当前均未发现该顺序混用。min/max完全一致也不证明旋转编码一致（旋转stats固定±1）。官方实际原训练数据逐条来源仍未提供，不将兼容性结果冒充原生成功率/真实TCP验收。

新脚本仅outputs/analysis/official_alpha_jitter_20261105；原默认部署/训练/数据不改，GPU3/4顺序复用，两个自有临时worker均已退出，其他作业不动。主结果summary_legacy.json；summary.json明确为物理重排探针；final_audit通过。完整报告docs/OFFICIAL_ALPHA10740_ACTION_JITTER_20261105.md与VIDEO_INDEX_ALL.md。后续本地方案保持已核验的配套链路，训练充分性仍需受控续训，执行/near-plane/实际接触问题继续未决。


### 2026-11-05T13:18:39.637213+00:00：按用户授权定点修复DeepSpeed梯度累积平均

原因：本地DeepSpeed0.18.9、绕过engine.forward的架构compute_loss路径没有GAS输出hook，acc>1时梯度求和未平均。此前源码已备份GitHub f66209cdf9ab7bc416263467083abf9b7b8e0aa5。用户本轮明确要求先修复本地此项。

改动：复用官方0c9ed80的openwam/train/utils/grad_accumulation.py及其测试；唯一训练循环改动为accelerator.backward(scale_loss_for_backward(accelerator, loss))，加一处helper import。仅DeepSpeed0.18.3–0.19.5且GAS>1时loss/GAS；acc1、其他版本及非DeepSpeed保持原loss。日志loss、优化器/LR、warmup/Sidecar梯度路由、数据和模型架构不变。未引入任何速度preset、cache、offload或kernel优化，SVAE独立训练器未改。

验证：官方12项GAS回归+原6项training_utils测试共18 passed（CPU，3.36秒），覆盖版本范围、acc1原对象返回、避免重复缩放、acc4累计梯度与全batch均值一致、现有scheduler/指标日志。证据outputs/analysis/upstream_training_audit_20261105/local_gas_fix_validation.json。真实四卡同batch梯度/一步更新/长期效果未测。当前baseline进程936088继续运行，本轮不重启或修改远端冻结实验；旧进程已导入代码不会热更新，且本地baseline原本acc1。之后新进程使用修复；旧acc>1 checkpoint续训须标记优化语义切换。


## 2026-11-05T14:20:43.685971+00:00 — Piper21952逐请求记录增强与5901单卡部署

用户要求双臂Piper21952部署5901并保存输入输出，明确先实际单卡尝试、失败再分卡，不将经验显存阈值当必要条件。复用benchmarks/real_robot/piper/serve_piper_flask.py，新增可选min-free-gib（默认35兼容；此次显式0）、请求record_id/时间戳/模型与统计SHA、原图实际编码、实际模型拼图/格式化prompt/归一化80维状态、完整32×20动作和错误记录。保留原三视图、绝对EEF20、原10步BF16/CFG1、认证和模型计算；token原文件不变。不改训练/模型/数据构造。

已有6项接口回归全部通过。GPU4首次遇其他临时16.25GiB占用导致OOM；第二次实际单卡模型放置成功，但独立部署验收包装器误读压缩H5图像，导致进程退出，属于本次验收脚本错误。现在改为正式适配器直接启动，HTTP验收独立进程按训练decode_rgb解码，避免验收异常退出服务。正式进程213374，加载/网络验收最终结果见docs/PIPER21952_REAL_ROBOT_GPU4_DEPLOYMENT_20261105.md及outputs/real_robot/piper21952_flask/acceptance.json。旧ManiSkill5901按此次替换部署授权已停止，其他作业不操作。

最终验收补记（2026-11-05T14:26:43.743978+00:00）：正式PID213374在GPU4单卡5901运行，4次真实HTTP生成及落盘一致检查通过，已有6项回归通过；验收后进程约23.96GiB，无需分卡。详见专用部署文档与acceptance.json。


### 2026-11-05T15:26:53.228231+00:00: independent RoboDojo bootstrap
User requested a separate simulation data/annotation/evaluation stack. Added integrations/robodojo/download.py: pinned hf-mirror-only dataset/model download, resumable HF cache, size and LFS SHA256 verification. Selected stack_blocks/arx_x5 HDF5 (one task, 100 episodes), dataset revision 1127bda94f172d757386945af3eb3a6754d1a4e6, model revision 2c1302294e3ba8319bbdb2c803b7a27de9292d03. Official simulator cloned into independent integrations directory; no existing model/trainer/loader changes. Downloads and isolated conda setup are in progress; annotation and simulator acceptance remain unverified.


### 2026-11-05T15:29:26.487164+00:00: actual episode audit and runtime installation

Independent Python3.11 environment created at integrations/robodojo/env. setup_runtime.sh reuses official install functions with this prefix, without creating/reusing named environments or modifying shared project dependencies; runtime install currently running. Pinned submodules checked out: XPolicyLab 5d0be1499634d3176258c8f2e31f5fe816497b0a, IsaacLab afca7b09d60d8beb9c1cb28b43066499940b969b, CuRobo d17b54ce32cba095c0b000c4c58777075d11de0e.

Actual episode0 SHA b5a7bca9b023ba6c65b3b81b52fbb2c0e87764cd8711be7f9a661fffd33a8cfc verified, 267 frames/25Hz. All 801 camera frames carry XPL-RGB1 marker. Official pinned decoder exported nine first/middle/last RGB previews to outputs/robodojo_setup/episode_0000000; head first frame visually inspected. Shared OpenWAM RoboDojo _decode_jpeg lacks marker handling, so do not use it unchanged for current release. This is a newly confirmed compatibility gap, not fixed globally in this task.

Joint/gripper action[:-1] exactly matches state[1:]. EE poses differ up to 0.0001154 in raw components; final joint padding differs up to 0.0002056. Preserve native targets rather than assert strict equality or replace action by shifted state. No object poses/contact/segmentation were found in full HDF5 inventory. Camera extrinsic source getter declares camera-to-world; projection axis/frame conventions still need geometric validation.

Audit script integrations/robodojo/audit_episode.py successfully ran against the actual verified source. Evidence: outputs/robodojo_setup/episode_0000000/audit.json. Simulator assets added as separate mirror-only pinned download mode; started because git-lfs is absent. Data, model, assets downloads and runtime installation remain live/incomplete, not accepted as finished. Next: complete dependencies and assets; determine observable 3D reconstruction/simulator state acquisition for trustworthy labels; keep identity/visibility/contact validity explicit and reuse existing targets_from_oracle after semantic validation.


### 2026-11-05T15:30:22.099495+00:00: 用户纠正完整数据范围（覆盖此前单任务选择）
用户明确“一份”指一种完整仿真数据格式，而非一个任务。目标恢复为完整 data/RoboDojo 原生仿真 HDF5（官方标称约523GB，最终以固定revision完整分页清单求和为准），而非depth/real/LeRobot的多份重复数据。选择HDF5是因为保留三视角JPEG、标定、原生state/action，便于新增标注和复用现有读取逻辑；紧凑LeRobot视频版不是本次选择。stack_blocks仅作为已有首例审计样本，不再限制训练或标注范围。
下载器data前缀改为data/RoboDojo，保留revision、mirror和哈希验证。已确认并停止自有单任务下载进程9137，保留所有完成文件及断点缓存，原清单备份到outputs/robodojo_setup/initial_single_task_manifest.json；启动完整下载，日志outputs/robodojo_setup/download_data_full.log。完整数据所有任务均需纳入后续标注/训练接入验收，单任务样本不构成完整验收。


### 2026-11-05T15:31:58.194730+00:00: full corpus inventory replaces approximate website size
Full recursive paginated pinned manifest contains 14000 files: 3500 HDF5 episodes and 10500 preview MP4s, 35 released training tasks. HDF5 total 1,836,760,238,434 bytes (~1.84 TB decimal), previews 14,437,117,183 bytes. This contradicts the website's approximate 523 GB label; actual revision metadata is authoritative. Current project filesystem has ample capacity. Full download remains running, no scope reduction. Evidence outputs/robodojo_setup/full_corpus_inventory.json.

Added task_catalog.py and ran successfully against pinned mirror tree + official task YAML: 35 task records, 34 matching configs; dlc has no matching task config/source in this simulator checkout and needs semantic investigation. Catalog records candidate category/selection labels only, never claims episode grounding/contact or ready training targets. Runtime SceneManager/LayoutManager exposes object pose and bounding-box interfaces and camera capture supports segmentation, but original HDF5 does not contain the seed/initial object layout. Arbitrary eval layout + same actions cannot be assumed to reconstruct the demonstration. Need obtain/reconstruct original state or use explicitly validated visual reconstruction.

Added local .gitignore to exclude installed environment and nested downloaded official repos from accidental source staging. No existing shared model/loader/trainer changed. Runtime pip install and dataset/model/assets download PIDs were confirmed alive in this turn; download completion, annotation and simulation acceptance remain pending.


### 2026-11-05T15:33:33.812760+00:00: visual reconstruction geometry groundwork
Confirmed current HDF5 head camera uses a camera-to-world transform and points in front have negative USD camera Z. Added isolated geometry.py for USD/OpenGL-to-optical projection and calibrated multi-view triangulation, with behind-camera/degenerate/inconsistent-correspondence rejection. Does not produce object identities, orientation, contact or pseudo-oracles from EEF. Ran mathematical roundtrip for three synthetic 3D points using the actual episode0 three-camera calibrations: maximum recovery error 3.16e-16m; inconsistent correspondence rejected. Evidence outputs/robodojo_setup/geometry_roundtrip.json. This verifies linear algebra only; camera convention still requires real image correspondence validation, and no real object reconstruction or training labels have been accepted.
Original demonstration initialization/metadata availability asked asynchronously; installation and downloads continue independently. Confirmed all four existing workers alive; model partial file grew from 4.7GiB to 5.3GiB in this turn, assets progressed through additional eval layouts, runtime pip proceeded beyond open3d. No worker restarted due to a log pause.


### 2026-11-05T15:34:35.948889+00:00: real-image camera geometry check
Inspected episode0 head and both wrist frame0 RGB. Manually selected approximate yellow and purple block top-face correspondences across head and respective wrist cameras. Triangulation yielded yellow (-0.35934,-0.06620,0.78683)m with residuals 0.218/0.394px and purple (0.23802,-0.08506,0.78965)m with 0.508/0.867px. Evidence records source hash, source pixels and camera names in outputs/robodojo_setup/real_landmark_triangulation.json. Supports axis/calibration consistency on these two landmarks; no independent metric truth, no full orientation/contact, not object centers, not accepted training labels. Full task coverage remains pending. Download workers still live; asset/runtime logs progressed, checkpoint continuing.


### 2026-11-05T15:35:05.790230+00:00: bounded parallel mirror download
Serial asset transfer would require many thousands of individual metadata/download roundtrips. Updated independent downloader to configurable ThreadPoolExecutor (data 4, assets 8), with main-thread atomic manifest snapshots and unchanged per-file size/SHA checks. py_compile passed. Confirmed data PID10822 and assets PID10467 alive, deliberately stopped only those own workers, retained completed files/incomplete caches and original logs; restarted full data/assets with same pinned revisions into same cache. New logs download_data_full_parallel.log/download_assets_parallel.log. Before switch first arrange_largest_number episode0 completed verified; episode1 had begun. Model and runtime worker unchanged. Prior state was progress, not a stall-triggered restart. Completion still pending; parallel download not yet fully validated.


### 2026-11-05T15:37:55.814621+00:00: isolated marker-aware dataset adapter and native annotation frames
Added integrations/robodojo/source.py. CurrentReleaseDataset subclasses shared RoboDojoDataset and overrides only _frame using pinned official decoder, leaving existing baseline untouched. Inherited training targets remain achieved future states (not silently replaced by native action). annotation_frame separately reads original state/action arrays and three RGB/K/camera-to-world views at one original timestep, without TCP offsets/resampling or invented object truth. Reviewed shared _frame/_build_sample/calibration implementation before adding adapter. Source sample compatibility test is running in tool session42796; not yet claimed passed. A preliminary check was deliberately stopped because its constructor omitted required formal provenance arguments; corrected run supplies dataset_root/task_name and uses one BLAS/OMP thread.

Downloaded official config.yaml and normalization_stats.npy through mirror independently of ongoing large checkpoint transfer. Sizes and available LFS hashes checked; SHA evidence outputs/robodojo_setup/model_small_artifacts_check.json. Config SHA 8b05f4365dc020daf07c9fce1f61b653a7f6d16053baf1e7238b7b48403c67ca; stats SHA 48bc266e0390f341c86dc3712501788c2bfdb75e44f005e41cc3e5820ace36a3. Released stats metadata covers35 tasks and declares pooled action_state, link6, env/world wxyz->per-arm base. Current-release training statistical compatibility still requires validation; no new statistics were substituted.

Parallel data worker has verified arrange_largest_number episodes0/1/3 and continued, assets traversed additional task layouts; runtime pip install still active, model partial ~7GiB. No full corpus, simulator runtime, full checkpoint or annotation completion claimed.


### 2026-11-05T15:39:27.509179+00:00: reviewed oracle-to-label conversion entry point
Added isolated prepare_labels.py reusing existing targets_from_oracle for130-D grounding/relation/8,16,32-plan labels. Requires reviewed oracle NPZ with source+oracle SHA correspondence and explicit link6_world_wxyz endpoint; checks raw source observed EE agreement, applies existing goal-valid grounding masks and refuses all-untracked output. Writes separate NPZ+provenance, preserving source HDF5. Does not fabricate object/contact labels and does not apply RoboTwin's +0.12m TCP offset to RoboDojo link6. Explicit distinct contract robodojo_ea_rsig130_link6_v1, not presented as an accepted existing training manifest. py_compile passed; real-oracle end-to-end conversion remains pending because recovered annotations are unavailable. Runtime/test status: source compatibility process12960 remains live in filesystem wait (cxiWaitEventWait), no timeout-triggered restart; official runtime installer progressed to pinning numpy1.26.0 in independent env.


2026-11-05T15:39:38.922529+00:00: Source adapter check completed assertions and wrote outputs/robodojo_setup/source_adapter_check.json: 10 downloaded episodes discovered; sampled32x80 actions and9 video frames, shared proprio/action/masks exactly unchanged, marked JPEG RGB correct against baseline channel reversal, original action preserved in annotation_frame. This tests one sample with normalization off, not the full corpus or normalized training.


### 2026-11-05T15:43:01.891215+00:00: label converter semantic smoke test
Ran 40-frame synthetic fixture with +0.1m object relation, known local+x motion, zero goal validity and three visible bbox views. Generated130-D labels; assertions passed for exact relation, all three plan directions, final8-frame future validity, virtual-goal grounding masking, and existing-output refusal. Result outputs/robodojo_setup/synthetic_label_check_20261105T154249/result.json; PASS printed. Synthetic data is isolated under outputs and explicitly not a demonstration/accepted training source. Does not close missing real annotations.
Normalized real-source comparison remains live in session55386/PID13143, observed in cxiWaitEventWait; no failure/restart inferred. Runtime installer reached PyTorch2.7cu128 dependency downloads. Current full data manifest18/14000 files verified; assets1055/15365. Counts refer to manifest entries, not task coverage or completion.

Normalized source check session55386 exited0: released min-max stats accepted, sample32x80 finite, action/proprio/masks exactly match baseline; evidence outputs/robodojo_setup/normalized_source_check.json. Full corpus not tested.


### 2026-11-05T15:44:45.098379+00:00: full corpus coverage inventory
Added and executed audit_corpus.py over complete3500-episode pinned manifest. Snapshot21 episodes marked SHA-verified and physically present with expected size;0 real label provenance files. Counts do not infer task coverage or readiness, and synthetic fixture cannot match expected original source hash. Report outputs/robodojo_setup/full_corpus_coverage.json. Added integration README with full-scope download/environment/audit/conversion commands, explicit native link6 contract and pending acquisition/evaluation. Existing baselines unchanged. Live model partial ~11GiB; runtime cuBLAS download active, data/assets advancing.


### 2026-11-05T15:47:08.418877+00:00: native simulator platform incompatibility and isolated fallback probe
Host Ubuntu20.04.6/glibc2.31, RTX4090/driver570.86.10, Vulkan binary present. IsaacSim5.1/IsaacLab official pip install requires glibc>=2.35 (https://isaac-sim.github.io/IsaacLab/v2.3.1/source/setup/installation/pip_installation.html). No docker/podman/apptainer/singularity binary or Docker socket discovered; unshare -Ur fails Operation not permitted. Do not replace host libc or silently downgrade simulator.
Downloaded focal proot/libtalloc .deb packages using apt-get download and extracted locally only; local proot /bin/true succeeds, establishing ptrace execution available despite user namespace restriction. Started official UbuntuBase22.04.5 rootfs download plus SHA256SUMS for local proot fallback. Artifacts excluded from staging. This is a probe, not validated GPU/simulator support; native installer remains active on compatible Torch dependencies, no premature restart.
Also read dlc episode0 HDF5 remotely by pinned hf-mirror range reads: instruction is Arrange the letters to spell RoboDojo in a row,656 frames, same source robot/camera-only schema. No corresponding task class/config found in pinned simulator; not safe to alias automatically. Evidence outputs/robodojo_setup/dlc_remote_schema.json.


### 2026-11-05T15:48:43.226355+00:00: isolated Ubuntu22 + CUDA probe passes
Verified official UbuntuBase22.04.5 tar SHA256242cd8898b33ea806ef5f13b1076ed7c76f9f989d18384452f7166692438ff1a against downloaded official SHA256SUMS and extracted only under integrations/robodojo/rootfs. Added run_rootfs.sh using locally extracted proot/talloc, project/dev/proc/sys/driver bindings and guest system libs; no host libc replacement or global package install. Probe exited0: guest ldd/Python reportglibc2.35, nvidia-smi lists8 RTX4090, libcuda cuInit=0 and cuDeviceGetCount=0/count8. Evidence outputs/robodojo_setup/rootfs_runtime_probe.log. Resolves execution of newer userspace plus CUDA initialization only; does not yet prove IsaacSim installation, Vulkan rendering, CuRobo or benchmark success.
Started guest-only apt build/render prerequisites, session35839, log rootfs_system_deps.log. Existing native Torch installation still live and downloading1.1GB wheel; no overlapping Python env mutation. Once terminal, install simulator steps within guest so pip sees supported glibc. Model partial ~14GiB, full data/assets workers continue.


### 2026-11-05T15:50:49.517868+00:00: guest apt root-id correction
Initial guest apt update stayed alive before fetching; local proot help documents -0 for guest package management/faked privilege operations. Updated run_rootfs.sh to -0 and explicitly run guest apt with APT::Sandbox::User=root (inside local guest). Intentionally reconfigured own update worker; proot TERM did not finish old apt, retry correctly refused its live lock. Stopped only original apt-update PID13588 with SIGKILL (no dpkg/package transaction was running), verified process gone, retained lock files and original logs. New session93134 acquired lock normally and fetched jammy/security InRelease plus package indexes. This is a successful package-manager compatibility correction, not an observation-timeout restart or deleted-lock workaround.
Evidence rootfs_system_deps_initial.log/rootfs_system_deps_rootid.log/rootfs_system_deps_rootid_retry.log. Guest prerequisite installation ongoing. Native Torch download and data/model/assets remain live; transient mirror EOF on arrange_largest_number episode26 handled by existing resumable downloader, no new worker spawned for that event. No simulator readiness claim.


## 2026-11-05T15:51:14.814129+00:00 — Piper双臂现场有限动作和离线运动学映射

用户授权读取真机client_repo、固定小动作、双臂1%低速复位，以及明确同意坐标转换；后要求离场失能并仅离线。新增独立scripts/fixed_joint_probe.py、reset_sim_initial.py用于当次有限动作，保留原Kai0和client主程序；失败不自动disable/急停。双臂零位与开爪完成后按用户明确请求失能，左右六轴反馈false，无后续运动。

发现原feedback_from_tool=identity和训练SAPIEN关节坐标相差Ry(-90°)，两套URDF几何使简单零位平移在轨迹中仍有误差。新增inference/kinematic_frames.py（本地benchmarks/real_robot/piper/client_repo及真机同路径），纯XML/SciPy FK和局部有界IK，实测关节映射仿真绝对EEF、输出逆解后计算真实EEF；不导入ROS/SDK、不发命令，未接入实际模型执行。10任务320姿态/160数值IK及2589真实遥测离线验证，细节见专用FRAME_AND_MOTION_AUDIT文档。原模型/训练/采样与server未改；原robot.json仍未核验，临时零位探针配置标注不用于运动。


### 2026-11-05T15:52:23.753419+00:00: Sidecar effector width integration correction
Reviewing EARSIGLiteDataset.__getitem__ exposed an adapter mismatch: EA context requires each arm [xyz3,rot6d6,gripper1], but initial isolated converter wrote raw world wxyz7 into effectors. Corrected only new prepare_labels.py to reuse generic arms_to_eef20 in native world frame, reshape(T,2,10), preserving raw(T,2,7) under explicit eef_pose_world_wxyz. No RoboTwin TCP offset/base transform introduced. Old synthetic artifacts preserved; no real accepted annotations exist. New synthetic regression session50172 checks shape/identity Rot6D/gripper/native origin/unchanged130-D targets, currently running. py_compile passed.
Guest apt successfully resolved dependencies and began ~913MB build/render prerequisites. Native installer finished Torch wheel download and moved to torchvision/torchaudio/triton, still live; no overlapping Python package install in same prefix. Full data and assets download continue.


### 2026-11-05T15:54:33.078182+00:00: effector regression passed; independent annotation sample wrapper
EEF correction regression session50172 exited0/PASS: synthetic(T=40,2,10) world link6 features preserve position/gripper and identity Rot6D; raw7D poses retained; targets exactly unchanged. Evidence outputs/robodojo_setup/synthetic_effector_check_20261105T155400/result.json.
Added annotated_dataset.py wrapping caller-provided CurrentReleaseDataset, reusing ea_effectors(2,10),ea_targets(1,130),ea_arm_present(2),8/16/32-plan and9 video-anchor fields used by existing EARSIGLiteDataset. Verifies provenance, source/label hashes and timeline/shape; absent labels raise instead of claiming partial data as ready. Label arrays LRU8, source hash checked once per reader process. No shared dataloader/model/registry edit. Wrapper regression against isolated synthetic fixture starts0/7 running tool handle from this turn; no real annotation acceptance claimed.
Guest apt has progressed into X11/build/render dependencies; Torch installer actively writing packages in independent prefix, model partial15GiB, full data/assets workers live.

Annotation wrapper regression session37938 exited0/PASS: synthetic sample starts0/7 produce matching frame labels,2x10 EEF,1x130 targets,2 arm flags,correct plan/anchor fields,unchanged base action. Evidence synthetic_effector_check_20261105T155400/attached_sample_check.json. Does not verify real annotations or full training.


### 2026-11-05T15:56:45.182184+00:00: native install terminal; guest simulator install started
Original native runtime session88915 exited1 after successful Torch2.7cu128/vision/audio installation. IsaacSim5.1 placeholder failed to find a compatible wheel, matching verified glibc2.31 platform issue. Confirmed terminal before launching guest-only setup_runtime.sh isaacsim; log outputs/robodojo_setup/rootfs_isaacsim_install.log. Guest apt remains fetching system prereqs independently, no second pip writer shares prefix.
Checkpoint header parsed from partial file:2089 BF16 tensors,12,406,754,092 parameters (~24.81GB weights), video11.385B/action1.021B. Header-only evidence checkpoint_header_inventory.json, not whole-file integrity. Important correction: prior du-based “~14–15GiB downloaded” measured allocated disk blocks, not logical received bytes after downloader retries/truncation. Actual checkpoint partial stat was8,294,236,160 bytes at this probe. Use logical file size and final hash, never du, for future progress. Small range probes through pinned mirror both returned206 and correct Content-Range (0–7,100000–100007 of24813767464); evidence checkpoint_range_probe.json. Resumption supported by endpoint; active downloader not restarted.


### 2026-11-05T15:58:01.968101+00:00: original annotation-source search
Pinned dataset root API lists Assets/ckpt/data plus README/git metadata, with no separate original state/layout directory exposed. Full asset manifest includes Eval_Layout8070 files and Traj235 pickles. Source inspection shows Traj consumed by imitate_sorting_sequence/make_kong/play_tic_tac_toe for support-arm/opponent scripted trajectories, not a demonstrated original-state archive across3500 episodes; do not mistake these for full training oracles. Checked local data-processing scripts/assets for an existing generic detector/segmentation labeling pipeline; none identified in project scripts.
Fetching official RoboDojo repository history into isolated checkout to inspect whether original collection/replay state export existed in earlier public commits; pinned working tree/submodule versions remain unchanged. Log outputs/robodojo_setup/official_history_fetch.log. Guest pip now resolves isaacsim5.1 under glibc2.35; actual wheel installation/rendering still pending, guest apt and full downloads remain live.


### 2026-11-05T15:59:37.702179+00:00: public collection history absent; visual proposal path started
Official history fetch completed:58 reachable commits. Full changed-path inventory contained no collection/replay/demo/training generator, and no dlc/letter/spelling task; pipeline_utils/save_file are generic helpers. Current official tree remains pinned. This search did not recover original per-episode object state/layout.
To progress acquisition independently of unanswered original-metadata question, selected GroundingDINO tiny for reviewable2D proposals (official Transformers docs https://huggingface.co/docs/transformers/model_doc/grounding-dino). Existing project .venv has Transformers5.19/Torch2.7.1; no shared dependency installation. Added optional grounding model download mode, pinned a2bb814dd30d776dcf7e30523b00659f4f141c71, hf-mirror only, existing size/LFS SHA verification, excluding duplicate pytorch_model.bin in favor of safetensors. Started download log grounding_model_download.log. Detection/association/pose/contact quality still untested and not accepted oracle labels.


### 2026-11-05T16:00:56.806394+00:00: RGB proposal entry point; supported IsaacSim wheel resolves
Added propose_boxes.py: local verified GroundingDINO safetensors/processor, explicit text query, pinned official RGB decoder, per-frame/three-camera pixel boxes/scores and visual overlays, source SHA/model revision, accepted_for_training=false. No remote model execution, no shared dependency changes. Uses installed Transformers API reviewed locally, disables optional custom kernels. py_compile passed; inference not run yet (model download still387,973,120/689,359,096 bytes at snapshot; other9 files verified).
Guest IsaacSim pip resolver has now selected isaacsim_extscache_kit5.1 cp311 manylinux_2_35 (3.02GB), demonstrating supported wheel selection under isolated glibc2.35. Actual install/rendering remains pending. Guest apt prerequisite transfer nearing graphics packages; dataset/assets/model downloads remain active.

Grounding model download session11692 exited0; all10 selected files SHA-verified including689359096-byte safetensors. Started real episode0 proposal test on GPU5 for frames0/133/266 x3 cameras; log outputs/robodojo_setup/propose_boxes_episode0.log. Output remains explicitly proposal-only pending inspection.


### 2026-11-05T16:04:40.332618+00:00: real RGB grounding proposal experiment completed
GroundingDINO tiny pinned a2bb814dd30d776dcf7e30523b00659f4f141c71, FP32/eval/inference-mode on GPU5, custom kernels disabled, RGB marker-aware decode. Explicit query: a cube. a wooden block. a purple block. a yellow block.; thresholds0.25/0.25. Episode0 verified source, frames0/133/266 xhead/left/right:9 successful inferences,50 raw proposals total. Source/model hashes and parameters recorded in grounding_proposals_episode0/proposals.json;9 PNG overlays. Session28909 exited0.
Visually inspected head first/last: first frame proposals cover all3 visible blocks but duplicate boxes and mixed class-token strings; last frame contains scene-sized false positive purple block(score0.27), stack detected as a group rather than3 individual bodies. Therefore proposals are not accepted labels; cannot infer object identities, full poses or contacts. Next: class-query separation/dedup + task-dependent review/visibility/tracking; need verify across task types before any large-scale pseudo-label construction. Current limitation is actual observed error, not merely speculative.
Checkpoint HTTP resumption inspected in installed HF implementation: received chunks reset retry allowance and correct206 appends from resume_size; latest logical size10,286,530,560 bytes at snapshot. Do not restart a live worker because transientEOF occurred. Guest apt now unpacking packages; guest IsaacSim3.02GB wheel transfer remains live. README now documents mandatory guest commands for this host's glibc.


### 2026-11-05T16:07:12.153945+00:00: focused proposal dedup experiment and inference placement reuse
Observed first experiment duplicate/mixed class strings and huge background false positive. Added opt-in NMS/area postprocessing to propose_boxes.py while retaining raw boxes/scores/labels and selected indices; defaults preserve prior behavior. Started same episode/frames/cameras with single block query, NMS0.5 and task-specific maxarea0.1, separate output grounding_proposals_episode0_generic; pending session34320. Area setting is specific to tabletop blocks and not a universal filter for all tasks.
Checkpoint fine-grained header counts clarify BF16 module inventory: DiT4,999,787,712; text encoder5,680,910,336; VAE704,688,668; action~1.021B. T5 already included in checkpoint (no additional weights assumed). Existing benchmarks/real_robot/maniskill_split_placement.py supports CPU->separate text GPU and return routing, reviewed for reuse when actual checkpoint inference is possible. No duplicate placement adapter added, no existing service changed.
Guest apt has moved from unpacking to configuring system dependencies; IsaacSim wheel download and full artifact downloads remain live.


### 2026-11-05T16:09:24.814790+00:00: generic detection comparison and guest package fix
Generic block/NMS0.5/maxarea0.1 experiment session34320 exited0. Kept counts head/left/right: frame0=3/3/3, frame133=2/0/2, frame266=1/2/2. Reduced duplicates but wrist miss and stacked-body ambiguity remain; no automatic annotation acceptance. Output grounding_proposals_episode0_generic/proposals.json preserves raw proposals/selected indices.
Guest apt session93134 ended100: x11-common postinstall invoked missing runlevel/policy-rc.d, cascading unconfigured X/SDL/ffmpeg deps. Added guest-only policy-rc.d exit101 to prevent daemon startup in userspace and started dpkg --configure -a (rootfs_dpkg_reconfigure.log). No host service starts. To keep guest ldconfig/package operations away from host driver files, future wrapper bindings now use37 local copies of active570.86.10 driver libraries, manifest hashes under ignored driver_libraries/. Host nvidia-smi lists8 devices and CUDA/GLX aliases still point570.86.10; new copied-driver guest probe exits0/glibc2.35/cuInit0/devicecount8. Old rootfs driver-binding process ended with apt; active simulator pip retains original read-only-use bindings until its terminal state. Host system libs were not intentionally modified.


### 2026-11-05T16:11:41.146894+00:00: guest package configure recovered; Vulkan diagnosis
Guest dpkg reconfigure session17288 exited0 and dpkg --audit output is empty. Build/render prerequisites now configured. Vulkan native probe exits0/enumerates8 RTX4090; isolated guest probe exits1(ERROR_INCOMPATIBLE_DRIVER), even though copied-driver CUDA initialization still returns0/count8. ldd of guest NVIDIA GLX resolves all dependencies. Loader debug shows Mesa EGL loaded; guest had only50_mesa.json vendor config while host has10_nvidia.json too. Copied official active host NVIDIA EGL vendor JSON into guest only and started new Vulkan probe rootfs_vulkan_probe_egl_vendor.log. No system driver changes/downgrade.
Compared original episode0 two triangulated landmarks to55 currently downloaded stack_blocks eval layouts: closest summed XY discrepancy~0.098m, not a matching original scene. This is evidence against assuming episode0=evalseed0; incomplete available layout search does not prove no match in full assets. Do not use eval layouts as original demonstration truth without correspondence evidence.
Snapshot checkpoint logical received13,631,488,000 bytes, IsaacSim wheel partial1,392,508,928 bytes; both workers confirmed live. Size is logical stat, not allocated blocks.

Vulkan EGL-vendor correction probe session82300 exited0: guest Vulkan1.3.204 instance and NVIDIA devices enumerated (rootfs_vulkan_probe_egl_vendor.log). Root cause was absent NVIDIA EGL vendor JSON; copied active config resolves this scoped startup issue. Missing DISPLAY/XDG warnings are headless surface warnings, not actual IsaacSim render verification. Simulator wheel/install/render acceptance still pending.


### 2026-11-05T16:14:09.596967+00:00: official partial doctor and smoke asset prioritization
Ran pinned official doctor in guest with explicit skip-conda/skip-Isaac/skip-policy while install is ongoing. Summary8PASS/4WARN/4FAIL, not readiness: absent robot/object/material directories and unresolved config path check. Official task inventory54 runnable configs, distinct from35 released training tasks. Evidence official_doctor_partial.json/log.
To enable actual simulator acceptance before serial asset queue reaches the end, factored existing per-file HF download/hash routine into fetch_verified (same checks), added independent priority_assets.py for robot/block/room assets (~2.36GB,2132 files), plus selected eval seed0 material0122/0564 transfer. Full asset worker remains live with unchanged scope; priority work shares HF cache locks but writes separate priority manifests, never overwrites full manifest. No existing worker restarted, no duplicate checksum implementation. Relevant source pose/masking/RGB risks retained.
Priority manifest/log priority_assets_manifest.json/priority_assets_download.log, selected materials priority_materials_manifest.json. Full simulator launch still awaits installation/IsaacLab/CuRobo and complete referenced assets; partial directory presence alone cannot count as full readiness.

CuRobo pinned setup review: default USE_PYBIND=false uses cuda.core runtime compilation; nvcc build is deprecated opt-in. Host exposes old CUDA11.6 but no nvcc on PATH; do not preemptively replace host toolkit or install an unnecessary toolkit before testing pinned cu12 runtime. Priority file helper has completed real block metadata/USDZ transfers with SHA checks; full worker remains active.


### 2026-11-05T16:16:37.863777+00:00: training HDF5 prioritized across all tasks
Full data downloader had completed first100 arrange_largest_number HDF5s and moved to300 redundant preview videos before next task. Added stable ordering putting all3500 HDF5s before10500 previews; no exclusions or scope reduction. Confirmed own data PID12149 live, deliberately stopped it for ordering change, preserved source files/incomplete caches and backed up manifest download_manifest_before_hdf5_priority.json. Restarted same full pinned/mirror download with4 workers; log download_hdf5_first.log. Full asset/model/priority workers unchanged. This avoids delaying cross-task training data for previews already represented by RGB in HDF5.
Snapshot checkpoint logical16,619,929,600 bytes; IsaacSim wheel1,950,351,360 bytes, both active. Real annotations remain0 accepted episodes; no change to semantics based only on proposal box counts.


### 2026-11-05T16:18:46.409194+00:00: official frame check passed; temporal visual annotation next
Pure contract audit compared pinned official dual_x5.yml to shared arx_x5_calibration: both arm translations and normalized wxyz base rotations exactly match. Released metadata declares same world->per-arm-base/link6 contract. Evidence official_frame_contract_check.json; does not prove runtime robot FK/calibration or original object state.
Frame-independent GroundingDINO proposals have measured misses/duplicates; use reviewed visible initial seeds plus temporal segmentation rather than inventing per-frame object truth. Existing Transformers has Sam2VideoModel/Processor; reviewed official video docs https://huggingface.co/docs/transformers/model_doc/sam2_video and installed API. Started pinned facebook/sam2.1-hiera-tiny revisionde431c4043854a71d8101e17995dfe596bf101a5 through hf-mirror, safetensors only (duplicate.pt excluded). Shared dependencies unchanged, output tracking_model_download.log. Segmentation/tracking/3D validity remains untested and no real accepted labels yet.


### 2026-11-05T16:20:51.128441+00:00: real temporal segmentation test started
Tracking model session21123 completed verified artifacts. Added track_masks.py using installed official Sam2Video API; verified model/source hashes, native RGB decode, explicit reviewed first-frame positive points, CPU video/state storage and GPU5 inference. Stores all native-frame masks, object IDs, presence probabilities, boxes and first/middle/last overlays; accepted_for_training=false. Shared local-model integrity check factored into download.verified_local_manifest and reused by detector/tracker. py_compile passed.
Episode0 seeds manually reviewed on exported images: head yellow(154,229)/purple(433,234)/brown(126,278); left wrist only visible yellow(232,350), right wrist only visible purple(218,365). Points and source SHA in episode0_tracking_seeds.json. Cross-view IDs by visual appearance for this example, not a universal identity solver. Unseeded invisible objects are not invented. Running session97438/log tracking_episode0.log on all267 frames per3 cameras. No tracking accuracy/3D/contact conclusions before inspection.


### 2026-11-05T16:21:18.628406+00:00: all robot artifacts verified; official local path generation
Priority manifest now118/118 robot artifacts SHA-verified. Found2 official *_tmp.yml templates; backed up any existing generated targets under outputs/robodojo_setup/robot_config_originals with SHA manifest before running official update_embodiment_config_path.py inside independent RoboDojo checkout. Native base transforms remain official, no shared project config edits; log robot_config_paths.log, execution handle40306. Full source template preserved. Room/material/remaining full assets and IsaacSim install still ongoing.


### 2026-11-05T16:22:11.910380+00:00: path preflight improved and launch CWD corrected
After robot path generation official partial doctor improved8PASS/4FAIL->11PASS/1FAIL. Remaining env.global_configs import failure traced to invoking doctor from OpenWAM cwd: direct guest import from RoboDojo cwd exits0, no missing package or source fix required. Re-ran same partial doctor from official repo cwd with separate report official_doctor_cwd.json/log. Prior failed reports preserved. Skips remain explicit and cannot prove Isaac/runtime/policy readiness.
Checkpoint logical20,384,317,440 bytes and IsaacSim wheel2,281,701,376 bytes at snapshot; both live. SAM2 real tracking process still loading/processing with live handle97438, no timeout restart.


### 2026-11-05T16:23:13.531125+00:00: partial official doctor passes; SAM2 actual frames progressing
Correct-cwd official doctor session47763 exited0,12PASS/4WARN/0FAIL. Explicitly skipped conda/Isaac/policy checks, and directory checks do not cover complete asset references. Therefore only paths/config/task inventory preflight passes, not actual simulator readiness. Evidence official_doctor_cwd.json/log.
SAM2 real episode0 worker97438 has produced head frames0/25/50/75/100 with stable initial3 IDs and moving purple-object boxes; raw per-frame masks stored. This is verified forward progress, not yet accuracy acceptance. Full three-view/end-of-episode inspection pending.


### 2026-11-05T16:25:43.939082+00:00: actual SAM2 three-view tracking complete
Session97438 exited0. All267 native frames per3 cameras(801 camera-frames) produced masks/presence/boxes. Head yellow/purple nonempty267/267, brown238/267; left wrist yellow172/267, right wrist purple96/267. Predicted presence tracks empty masks, but confidence is not independent accuracy. Evidence tracking_episode0/tracks.json and diagnostics.json, per-frame NPZ and9 snapshots. Visually inspected head133:3 correct distinct target boxes despite moving gripper; head266:3 separate stacked block boxes, improving DINO's group box. These qualitative checks are limited to inspected views/frames, not full ground-truth accuracy or accepted training labels.
Next acquisition gate: calibrated3D reconstruction and identity/visibility validation across task types; masks do not establish full pose/contact. Source episode hash and reviewed seeds retained. Checkpoint logical21,464,350,720 bytes/IsaacSim wheel2,483,027,968 at snapshot, both active; no restart.


### 2026-11-05T16:28:39.947893+00:00: sparse texture reconstruction insufficient; aligned depth sample probe
Added reconstruct_mask_points.py, same-ID masked SIFT/ratiotest0.75 and existing calibrated triangulation/max2px reprojection. Real first/middle/late5frames x2 pairs: only yellow frame0 one point and frame50 duplicated SIFT orientations at same pixel pair. Deduplicated coordinate pairs and added source SHA consistency; rerun in separate mask_points_episode0_unique. Other cases yield0 matches, confirming this sparse route cannot supply full poses/plans. Inspected wrist133:large yellow cube near camera is real, not a background-mask drift; large scale/viewpoint change impairs sparse matching.
Started hf-mirror range-read probe of official depth episode0 only, checking all native EE arrays, firstJPEG and calibration identity against RGB release and sampling first depth frames. No second full-format download initiated. If aligned and metric conventions verified, depth may provide annotation evidence while keeping RGB HDF5 as selected full corpus. Probe result depth_alignment_probe.json pending. No inferred pose/contact accepted.


### 2026-11-05T16:31:45.708641+00:00: checkpoint download accepted; aligned metric-depth sample positive
Official OpenWAM-Alpha-Sim-RoboDojo manifest has all9 selected files present with expected sizes and recorded per-file download SHA (LFS hashes agree); checkpoint_step_60000.safetensors24813767464 bytes. Evidence checkpoint_download_acceptance.json. This accepts artifact download, not inference or benchmark results; goal remains incomplete.
Depth range-read session64758 exited0. For same pinned episode0 all267 left/right EE state arrays exactly equal; each camera firstJPEG byte-identical, first extrinsic equal, depth267x480x640 uint16 contiguous. Scope only sampled release association, not all3500 episodes. obs_manager.py explicitly encodes image-plane meters*1000 into uint16. No second full dataset downloaded.
Head first depth plusSAM masks yields observed surface clouds480/426/492 points; all show Z~0.766–0.801m and XY width~0.03m, consistent with3.5cm cube geometry and tabletop~0.765m. Evidence depth_head_cloud_probe.json and cloudNPYs; not object-center/orientation/contact truth. Depth is a substantially stronger reconstruction source than sparse texture matching, but full pose fitting and alignment across full timeline/tasks still required.
IsaacSim guest session52668 exited1 after3GBwheel transfer: suitableTLSCA path invalid despite both bundled and guest system certificates readable on follow-up. Set guest wrapper PIP_CERT/REQUESTS_CA_BUNDLE/SSL_CERT_FILE to guest system CA, preserving verification; restarted only after terminal state, log rootfs_isaacsim_install_system_ca.log. No TLS verification disabled, no shared host package changes.


### 2026-11-05T16:34:53.911890+00:00: offline official checkpoint smoke launched
Added checkpoint_smoke.py, no sockets or robot control. Reuses build_server_from_config CPU load and existing maniskill_split_placement text routing rather than new architecture patches. CUDA_VISIBLE_DEVICES5,0 selected after free-memory check; reload-time availability checked again. Marker-aware native3RGB and shared calibrated EEF20 from episode0 observation; official prompt wrapper.10 denoise steps/CFG1/seed42/cache+compile+video-decode disabled, two reset repeats; save inputs/canvas/actions/result. Process session8591/log checkpoint_smoke.log pending. Scope one observation, not simulator SR or training validity. Shared trainer/model/data logic unchanged.
Official object description files inspected for size1 block variants6/9/12/15/18: captions repeat matte black/dark gray/subtle blueLED, inconsistent with observed yellow/purple/brown cubes. Do not treat these captions as reliable per-instance color/material semantics. Geometry metadata3.5cm is consistent with observed depth-cloud scale; semantic identity still requires rendered appearance/scene evidence.
Guest IsaacSim retry uses system CA verification and is resolving cached metadata; installation still not accepted.


### 2026-11-05T16:37:18.470174+00:00: per-episode auxiliary depth extraction and reusable unprojection
Added geometry.masked_depth_points for official uint16 image-plane mm->world surface points. Added extract_depth_tracks.py: derives pinned depth counterpart of selected RGB episode, range-reads only that episode, verifies complete EE/extrinsic timelines/intrinsics and first/lastJPEG correspondence, caches native depth frames atomically and emits masked surface clouds. Cache lives datasets/robodojo_annotation_sources/depth/stack_blocks/arx_x5/episode_0000000, not a second complete corpus. Provenance includes revision, original source/track hashes, explicit full_remote_hdf5_hash_verified=false and accepted_for_training=false. Per-frame depth cache permits interrupted extraction to resume; no fabricated object center/orientation/contact. Running session59932/log extract_depth_episode0.log.
Real first-head-frame geometry regression compares all3 clouds byte-for-byte to prior implementation and projects them back to exact masked pixels; invalid depth0/65535 exclusion included. Evidence depth_geometry_check.json (process handle7973). py_compile of extraction passed. Offline checkpoint session8591 has reached CPU model loading; installation retries/full dataset downloads still live.


### 2026-11-05T16:39:34.241810+00:00: independent unknown-contact validity support
Reviewed EARSIGV3._dual_track_losses: existing target slots10:12 are separate contact_valid and already mask contact loss. Added optional oracle track_contact_valid to new prepare_labels.py, validating binary(T,2) within object tracking validity, preserving default source-oracle behavior. Provenance records contact_supervised_arm_frames. This enables unknown contact to be masked while retaining measured geometry/other labels; no core loss/model/target width changed. Synthetic regression session68263 running, checks only contact-valid slots differ and world EEF/other targets remain unchanged. No contact inferred from gripper closure or proximity.
Depth extraction has completed head and reached wrist native frames, preserving actual per-frame data. First/mid/final head surface means move coherently with task, but surface centroids differ from physical object centers, especially partial visible stacked faces. Do not directly use mean surface points as object-pose teacher. Need shape-aware pose fitting/observability gates before real labels. Offline checkpoint model load and guest IsaacSim wheel transfer remain live.


### 2026-11-05T16:43:14.469471+00:00: depth episode complete, contact mask check passes, shape proposals
Depth extraction session59932 exited0 with801 camera-frame records and per-frame hashes/caches/clouds. This accepts aligned auxiliary surface processing for one267-frame episode, not original full depth-HDF hash or real pose/contact labels. Unknown-contact synthetic test printedPASS (contact_mask_check_20261105T164040/result.json): track validity/other130-D fields/EEF context unchanged, only contact validity off.
Added fit_box_surfaces.py experimental robust box-SDF least-squares with1mm spatial sampling, nominal35mm cube extent from asset geometry, explicit zero-start rotation assumption, residuals and scaled-Jacobian singular values.15 fits over5frames x3objects generated proposals, not accepted labels. Some surfaceRMS5–13mm is too large to treat as accuracy; robust median/p90/inlier2mm diagnostics added for outlier investigation. Shape symmetry and partial surfaces do not identify physical local orientation. Synthetic anisotropic-box fit test and separate real metrics run pending; previous artifacts preserved.
Official model22505 stilllive CPU loading; guest certificate retry successfully finished3GBkit download and progressed to1.345GB SDK wheel, no TLS bypass.


### 2026-11-05T16:44:08.757432+00:00: official checkpoint offline inference passed
Session8591 exited0. Verified official60000 checkpoint, real episode0 threeRGB observations/native calibratedEEF20, BF16 split actualGPU5(policy)/GPU0(T5), 10steps/CFG1/seed42, compile/cache/video decode off. Two generated chunks32x20 finite, exact repeat maxabs0. First14.527s including first-use work, second1.210s. Inputs/canvas/rawstate/actions/result saved under outputs/robodojo_setup/checkpoint_smoke. Original services/training unchanged; worker exited, no network service or robot execution. This closes offline load/generation smoke only, not closed-loopSR, all-task coverage or annotated training.
Shape-fit synthetic anisotropic-box center error0, surfaceRMS1.91e-17 (ideal synthetic geometry, not real accuracy). Real15fits median surface distance0.15–0.69mm; most2mm-inlier fractions0.92–1.00, but brown frame200 only0.67. Outliers inflate RMS5–13mm despite small robust core, so neither RMS-only rejection nor median-only accuracy claim is justified. Symmetric box orientation remains unidentifiable from shape alone, temporal consistency and independent runtime-ground-truth validation are still required. Evidence box_fit_synthetic_check.json/box_pose_proposals_episode0_metrics.json.


### 2026-11-05T16:46:21.159858+00:00: full native-frame box trajectory proposal experiment
Added optional rotation_hint to experimental box fitting and opt-in all-frames/temporal mode. For exact cube geometry,24 equivalent shape rotations are enumerated and nearest previous frame chosen. This is an explicit continuity convention, not texture/physical-axis ground truth; long occlusion and >45deg motion can remain ambiguous. Default previous sparse experiment behavior remains unchanged. Started native267-frame fit session96265, separate box_pose_proposals_episode0_temporal.json/log; no interpolation or invented cloud at invisible frames, no real training acceptance. No shared architecture/loss or baseline data modifications.
Guest IsaacSim SDK wheel had reached1,304,428,544 bytes of1,345MB, kit3.02GB download complete; installer live. Full data priority now processing build_tower after full first-task HDF5, complete corpus scope unchanged.


### 2026-11-05T16:48:04.883265+00:00: temporal shape-only orientation fails plan acceptance
Native-frame fit session96265 exited0, proposals267/267/238 for objects1/2/3 (brown29 missing). Median surface errors0.339/0.218/0.292mm conceal low inlier tails(min0.245/0.783/0.205) and maximum adjacent estimated rotations44.73/16.08/55.44deg. Therefore nearest-cube-symmetry convention alone is insufficient to certify object-local plan directions, despite low median surface residual. Evidence box_temporal_diagnostics.json and full proposal file. These trajectories remain rejected as training truth, no interpolation/negative contact fabricated. Next must validate independent orientation evidence (appearance/kinematic coupling/native replay oracle), not merely smooth these errors away. Original full goal unchanged.


### 2026-11-05T16:56:16.857691+00:00: explicit X5 TCP annotation contract and full-corpus endpoint audit
Reason: pinned Assets/Robots/x5/robot_config.yml declares ee_link=link6 and gripper_bias=0.145. At visually identified gripper-closing frames34/right and117/left, reconstructed cube-center displacement in native EEF axes is approximately[0.1430,-0.0012,0.0003]m and[0.1430,-0.0007,0.0002]m. Native link6 proximity therefore does not describe the gripper center. These observations support choosing the official bias for context, but do not establish contact truth or certify object poses.
Independent prepare_labels now explicitly accepts link6_world_wxyz or tcp145_world_wxyz review endpoints, verifies the oracle EE against observed geometry with the selected offset, and emits separate versioned contracts. TCP effectors reuse tcp_context_from_eef20(offset=.145); saved raw EEF, original action/proprio and released normalization retain link6. AnnotatedDataset and audit_corpus require the requested matching contract; defaults preserve the existing link6 integration. No shared trainer/model/dataloader changed.
Evidence: outputs/robodojo_setup/tcp145_check_20261105T165314/result.json verifies synthetic relative geometry/offset/raw-pose preservation; consumer_check.json verifies40-frame TCP label loading, default-link6 rejection, and endpoint-specific coverage. Full pinned corpus audit full_corpus_tcp145_coverage.json sees3500 expected episodes,172 download-SHA-verified,0 real annotation provenance. These tests do not prove real annotation readiness. Simulator install remains live, currently downloading official IsaacSim component wheels through guest system-CA-verified pip; complete dataset and assets workers remain live.
Next: complete simulator installation/rendering, recover independently validated object orientation and role/goal trajectories, then accept real grounding/relation/8,16,32-plan labels and test training/evaluation across the full corpus. Shape-only orientation remains rejected; contact remains unknown/masked.


### 2026-11-05T16:57:54.175224+00:00: temporal RGB-D motion experiment launched
Shape-only cube-axis continuity failed earlier real-episode diagnostics. Added isolated estimate_rgbd_motion.py to test a different source of orientation constraints: same-ID eroded-mask Shi-Tomasi features, adjacent-frame pyramidal Lucas-Kanade tracking with forward/backward<0.5px and destination-mask checks, official cached metric depth/calibration unprojection, merged three-view Kabsch rigid fit with deterministic3-point RANSAC/2mm threshold. Plan is to measure feature support and independently compare short-term motion before considering any orientation use. It emits relative motion proposals only, no absolute semantic axes, accepted label, role or contact. Existing reconstruction and training untouched.
Real experiment started session30022, log rgbd_motion_episode0.log,10 adjacent-frame pairs around stationary/grasp/motion/release candidates in verified episode0. Synthetic rigid transform with20% outliers running session71434. Both processes confirmed alive in filesystem wait; no timeout-based restart. Output and acceptance remain pending.


### 2026-11-05T17:00:26.076422+00:00: temporal RGB-D sample passes arithmetic, shows incomplete real support
Real motion session30022 exited0.10 adjacent-frame pairs x3 tracked objects yield23/30 non-null rigid motion proposals; early stationary blocks have roughly0.01deg/0.01mm steps/residuals, while several late occluded objects have insufficient feature support. Synthetic session71434 exited0: exact known rigid rotation/translation recovered with20/100 outliers rejected; fewer than6 matches rejected. Evidence rgbd_motion_synthetic_check.json and rgbd_motion_episode0.json.
Candidate-grasp kinematic comparison (not verified contact/coupling): frames50/purple,133/yellow,210/brown give RGBD-vs-EEF relative rotation discrepancies0.815/0.095/1.802deg with205/187/14 inliers. This supports testing temporal constraints but does not establish absolute object axes or full-plan acceptance; low-support late brown is materially weaker. Evidence rgbd_motion_kinematic_comparison.json. X5 TCP geometry values reproduced from actual source and existing center proposals in x5_tcp_geometry_check.json (2.33/2.12/8.85mm distances at the three selected closing candidates), still not contact truth.
Started full266 consecutive-pair experiment session36596, log rgbd_motion_episode0_full.log, output rgbd_motion_episode0_full.json. No missing motion is interpolated or accepted as training truth. Removed unnecessary heavy prepare_labels import from the new estimator; hashing uses Python3.11 hashlib.file_digest locally. Next inspect full timeline support/drift, cross-view consistency and initial asset-axis evidence before designing any valid plan trajectory. Full data/assets and guest IsaacSim processes remain live; simulator resolver now processing core dependencies.


### 2026-11-05T17:00:50.131797+00:00: full motion experiment Python compatibility correction
Full-pair session36596 exited1 before processing: existing project .venv is Python3.10.20, unlike the independent simulator env Python3.11. hashlib.file_digest introduced in3.11 was therefore unavailable. Replaced only the new estimator hash with streaming SHA256 (same result, no dependency on training modules), preserving the failed log. Restarted after confirmed terminal exit as session68116/log rgbd_motion_episode0_full_retry.log, same previously unwritten output. Earlier successful sampled experiment used the imported streaming helper and remains valid; prior note describing local file_digest was superseded.


### 2026-11-05T17:02:45.893889+00:00: complete episode temporal RGB-D motion evaluated, still not accepted labels
Session68116 exited0, all266 adjacent-frame pairs processed across3 cameras. Diagnostics: ID1: 265/266 valid pairs, max rotation 10.69deg; ID2: 141/266 valid pairs, max rotation 3.49deg; ID3: 221/266 valid pairs, max rotation 6.53deg. Median fitted inlier residuals0.0167/0.0487/0.0244mm reflect retained correspondence consistency, not independent pose accuracy. Yellow has one missing pair224; purple loses all support143–265 after being stacked/occluded; brown has45 missing pairs. Thus this route improves orientation constraints where features are present but cannot certify a complete native-frame trajectory, absolute axes or8/16/32 object-local plans. All outputs retain accepted_for_training=false; no interpolation/contact/orientation truth fabricated. Evidence rgbd_motion_episode0_full.json and rgbd_motion_full_diagnostics.json.
Actual frame0 unprojection from motion helper exactly matches existing geometry.masked_depth_points on480 masked head-camera samples (rgbd_unprojection_check.json). Synthetic robust-fit check and sampled candidate-EEF comparison remain separate evidence with their stated limits.
Next: combine observed shape/temporal constraints with verified initial asset orientation and examine occluded-state observability; validate against native simulator before accepting real labels. Official simulator session93908/PID22416 still alive building prerequisite wheels, full HDF5 PID21230 and assets PID12150 alive. Priority asset manifest2132/2132 verified (robots, blocks, room subset); full asset manifest10460/15365 and data191 files/~121.5GB verified at recent snapshot. Download/install not finished, full goal remains active.


### 2026-11-05T17:04:27.183250+00:00: rigid-coupling diagnostics and initial layout priors
Read pinned stack_blocks.yml (rotate_rand=false, Table plane) and official placement math. Table layout frame has identity rotation; placement uses inverse active.place.up.projection_circle.center quaternion. All5 size1 cube assets(6,9,12,15,18) share the same nominal initial quaternion,0.15072deg from identity. This is a pinned simulator layout prior, not proof the released recordings used this exact collection implementation/initial state.
Recomputed center-in-EEF consistency during visually selected candidate phases34:65/right-purple,117:149/left-yellow,194:227/left-brown. Median/p90/max rigid-center residuals in mm: purple0.579/2.240/2.917; yellow0.900/1.391/1.646; brown2.507/24.280/30.938. Brown outlier frames194–207 require investigation; never replace fitted object positions by EEF values or infer contact from closure. Evidence rigid_coupling_and_initial_pose_check.json, accepted_for_training=false. Launched head RGB+mask grid194/200/208/218 for inspection (session93130). Next separate segmentation/depth support errors from pose-fit ambiguity before using kinematic priors.


### 2026-11-05T17:06:28.939160+00:00: late-visible wrist object seeding added
Inspected exported head frames194/200/208/218: brown cube is largely occluded by the gripper from head, while left-wrist frame194 clearly sees its textured front/top faces. Original wrist tracker seeded only frame0-visible yellow; brown was outside that initial field of view. Therefore existing depth fitting omitted the useful brown wrist view, rather than showing all cameras are intrinsically uninformative.
Extended independent track_masks.py with optional per-camera frame_indices(default0 unchanged), using reviewed seed frame and official SAM2 forward+reverse propagation, de-duplicating seed output. All original outputs preserved. Manual point[320,330] on brown cube in left-wrist194 recorded in episode0_brown_wrist_seeds.json with original source hash. New tracker session95768 uses GPU5 and fresh tracking_episode0_brown_wrist, pinned local verified SAM2 weights. This remains tracking proposals, not contact/pose truth. Next inspect actual new masks before combining with cached depth and comparing fit/coupling errors.


### 2026-11-05T17:09:16.131655+00:00: cached-depth reprojection added and real regression passed
New independent reproject_cached_depth.py rebuilds observed surface clouds for revised/partial-camera masks, without re-reading remote HDF5 or overwriting original extraction. It checks source hash against tracking/cache provenance and every reused depth frame against recorded SHA; emits mask/depth hashes, parent-cache references and accepted_for_training=false. This is needed for late-visible wrist seeds while preserving the first extraction's exact source/tracker provenance.
Executed9 real camera/frame cases (all3 cameras at0/133/266): resulting point-cloud arrays are exactly identical to original extraction; no network. Session32418 exited0, evidence reprojection_regression/result.json. New wrist tracker95768 remains live in model import/load; guest pip22416 live with cumulative~19.48GB writes and increasing CPU, still installing components, no timeout restart.
Started one complete auxiliary depth episode download through mirror, session72085/log aux_depth_episode0_download.log, expected579453723bytes at same pinned revision. This permits whole-HDF5 LFS SHA verification and comparison with range-extracted cache. It is one annotation-evidence episode under datasets/robodojo_annotation_sources/verified_depth_episode0, not another complete training format or scope reduction. Full selected RGB HDF5 corpus downloads remain active.


### 2026-11-05T17:10:51.367962+00:00: complete auxiliary depth file/cache verified; late-seed identity drift found
Auxiliary download session72085 exited0,579453723bytes, LFS SHA 0793007848a654f09463153e80167497507aad4af80b104b9f091d3974ce163a. Complete comparison session80043 exited0: all267 JPEG byte streams in each3 cameras match selected RGB HDF5 exactly; all801 cached depth arrays match complete official depth HDF5; intrinsic/extrinsic and both native EE timelines agree. Evidence complete_depth_cache_acceptance.json. This closes remote-whole-file/cache-association uncertainty for this one episode only, not pose/contact accuracy or all-task alignment. Original immutable extraction provenance still states its original range-read scope; new acceptance records the stronger evidence separately.
Late-seed tracker95768 exited0 with267 unique frame outputs, including both before/after194. Seed-frame wrist194 correctly outlines visible brown cube. However reverse propagation to frame0 follows the yellow cube at its original bbox[198,310,264,382], demonstrating identity drift after brown exits the field of view. Therefore this track is rejected as a full-timeline identity annotation; source-model confidence alone is insufficient. Need explicit identity/visibility interval review and geometric/cross-view consistency before acceptance. Started cached-depth reprojection as surface proposals only (session82476); next compare actual candidate-grasp phase194:227 where brown is visible, without using early drifted masks as brown truth.


### 2026-11-05T17:12:32.702401+00:00: brown wrist view resolves candidate-grasp shape-fit inconsistency
New late-seed tracker emits all267 unique source frames exactly once (forward+reverse), and cached-depth reprojection82476 exited0. Neither accepts early reverse identity drift. Separate diagnostic uses only brown candidate-grasp194:227, fitting observed head+wrist surfaces directly, without EEF-position or kinematic priors in optimization.
33 fits reduce center-in-EEF residuals from prior head-only median/p90/max2.507/24.280/30.938mm to0.291/0.909/2.250mm. Initial fitted object rotation is0.960deg from identity; maximum adjacent fitted rotation2.174deg; cube-symmetry-adjusted deviation from independently recorded EEF relative rotation median/p90/max0.390/1.187/2.121deg. Median surface residual0.229mm, minimum2mm-inlier fraction0.9248. Evidence brown_wrist_fit_comparison.json and brown_wrist_pose_diagnostics.json. This is substantially better observed geometry for this phase, not ground-truth contact or full-timeline identity/plan acceptance. Outside this interval, new wrist masks may identify yellow and must not enter brown labels.
Next: explicit identity interval/visibility checking, cross-view reprojection and native simulator pose validation, then construct reviewed object/role/goal tracks and8/16/32 plans. Do not repeat only shape smoothing or infer missing object positions from EEF. Full3500 RGB HDF5 download/assets remain live; isolated guest IsaacSim installation still live in package extraction/install, last confirmed22416. No shared core training or baseline changes.


### 2026-11-05T17:14:42.632565+00:00: reconstruction-to-EA proposal assembly launched
Added independent build_oracle_proposal.py to bridge actual per-object pose proposals and explicit arm/object/goal role intervals into existing targets_from_oracle130-D arithmetic. It verifies source/pose/spec/tracker hashes, preserves native timeline, explicitly selects link6/TCP145, derives visible 2D boxes from named same-ID masks, and leaves missing object frames/unknown goals/contact masked. It writes oracle_proposal.npz, targets_proposal.npz, review_pending.json(accepted=false), and provenance/counts; it does not create training annotations or bypass prepare_labels review.
Real test session93707 consumes head+brown-wrist fits only for source frames194:227 of episode0, explicit left/brown role3, no goal/contact supervision. All other tracked frames/arms remain invalid, including known early wrist identity drift. Pose source provenance separately records original fit hash and both surface provenance files. Output real_oracle_proposal_episode0_brown is diagnostic only; full3500-episode scope remains unchanged. Next validate dimensions,25/17/1 expected8/16/32 valid plans, unknown masks, actual endpoint-relative geometry, and refusal of unaccepted proposal by production converter.


### 2026-11-05T17:17:12.758748+00:00: full released-corpus reader entry point and real proposal input correction
Added independent corpus_dataset.build_full_dataset. It requires the pinned35-task/3500-episode manifest, all downloaded verified source files and matching annotation provenance; then composes all task readers with released all-task min-max stats, marker-aware RGB, original33/4 temporal sampling, canonical80-D mapping and explicit EA endpoint. It checks discovered episode paths equal pinned task inventories and never silently trains only currently available tasks. Shared registry/trainer remains unchanged. Actual preflight test found241/3500 downloads and0/3500 annotations and refused constructing a partial dataset; complete construction remains untested until actual corpus is ready. Evidence full_dataset_preflight_check.json.
Real proposal session93707 exited1 before writing outputs: the single-brown fit experiment's records omitted object_id (implicit in that file's scope), while the new generic assembler correctly requires explicit per-record identity. Preserved failed inputs/log. Added explicit object_id3 to33 records in new v2 pose/spec files and matching hash; restarted only after confirmed terminal exit as64670/log real_oracle_proposal_episode0_brown_retry.log. No pose values or acceptance status changed; review remains false.


### 2026-11-05T17:21:47.164854+00:00: real source proposal arithmetic passes; IsaacSim installation exits0
Real assembler64670 exited0. Numerical check55041 exited0 on actual267-frame source:130-D finite targets;33 left tracked frames194:227;66 head/wrist object boxes;8/16/32-plan valid counts25/17/1. Relation at frame194 agrees with direct TCP145 inverse-rotation geometry to1e-6; unknown contact/goal and other arms/frames remain invalid. Both proposal and review remain accepted=false. Evidence real_oracle_proposal_episode0_brown/arithmetic_check.json. Production review-gate test running53994; this is not accepted real training data or full-corpus annotation completion.
Guest official IsaacSim installation session93908 exited0 after installing5.1.0 and official pin_runtime_deps; no concurrent pip workers remained. Started next official IsaacLab(no RL extras)+CuRobo stages sequentially in guest, session79236, log rootfs_isaaclab_curobo_install.log. Host/shared Python env unchanged. Installation alone does not establish runtime rendering/robot evaluation.
Prepared independent finite runtime_render_smoke.py using pinned IsaacLab AppLauncher/Camera/Cuboid APIs: static35mm native cube, actual RGB/image-plane depth, camera calibration, and unprojected surface error against known cube, then clean app close. Syntax compiles. Actual runtime test waits for dependency installation; no untested render success claimed. This verifies renderer/calibration when run, not original demonstration poses or benchmark success.


### 2026-11-05T17:23:08.988686+00:00: unaccepted real proposal is rejected by production converter
Review-gate session53994 exited0: prepare_labels called on actual source and real oracle_proposal with review_pending accepted=false raises the expected review-required ValueError and creates neither training NPZ nor provenance. Evidence real_oracle_proposal_episode0_brown/review_gate_check.json. Combined with arithmetic_check.json, this proves real-data proposal130-D arithmetic and separation from reviewed training output; it does not accept object semantics or full annotations.
Current remaining work: finish official IsaacLab/CuRobo installer79236 (alive, editable package metadata build), run finite native render check, native robot/official checkpoint evaluation, validate identity/pose/goal annotations and process all35 tasks/3500 episodes as downloads finish. Full data21230 and assets12150 still alive. Goal remains active, no full training readiness claim.


### 2026-11-05T17:27:05.269735+00:00: all33 brown wrist frames visually reviewed, broad task schema audit launched
Viewed brown_interval_visual_qc.png covering each source frame194–226. The same brown wood-textured cube is clearly visible throughout this interval, and projected fitted-cube edges closely follow observed boundaries. Recomputed projected convex-hull containment: minimum99.9622% of SAM-mask pixels lie inside projected full cube hull. Evidence brown_interval_visual_qc.json and image. Initial metrics writer failed on NumPy int64 JSON serialization after saving the image; retry casts box coordinates to Python ints and completed. This supports identity/visible interval in this camera only; early reverse drift, head occlusion, independent metric pose accuracy/contact and all-task annotations remain unresolved.
Added audit_task_samples.py and launched87808/log task_source_samples.log. It selects first pinned RGB HDF5 episode for every35 released task, reuses verified local downloads or mirror range reads, checks native state/action/camera shapes and first-quaternion/codec marker, and records actual task instruction. Four bounded workers, no complete second dataset or accepted labels. Scope is explicit one-episode schema sample per task, not a full3500-episode audit. This broadens source/annotation planning beyond the stack_blocks diagnostic while downloads and official runtime installer remain live.


### 2026-11-05T17:31:12.147632+00:00: pinned official batch adapter smoke launched independently
Read official XPolicyLab/OpenWAM adapter: get_action always delegates to get_action_batch, which requires engine.generate_batch. Current shared OpenWAM has no generate_batch, while the pinned XPolicyLab-vendored OpenWAM provides it. Do not change shared model/deploy logic to hide this incompatibility; use official vendored source for native eval, independent source adapter for training.
Added official_adapter_smoke.py selecting the pinned vendor via process-local sys.path, exact official Model observation/native-action conversion and batch API. CPU checkpoint load is wrapped locally only to reuse existing place_architecture for policyGPU5/T5GPU0 (CUDA_VISIBLE_DEVICES5,0), with current memory check after load. Official cache/compile/video disabled;10denoise/CFG1, no dummy model. Two repeats on actual source RGB/native world EEF0 are planned to verify32 native EE action dicts, unit quaternions and bounded grippers. No sockets/robot actions/shared source changes. Session1665/log official_adapter_smoke.log is active; no adapter success claimed until actual outputs.
Runtime79236 continues official IsaacLab core installation; sample audit87808 has3 local task schema samples complete and remains live on mirror-backed sources. Next complete these checks and run native finite render before official closed-loop evaluation.


### 2026-11-05T17:37:19.116557+00:00: adapter namespace isolation corrected; native pose-fit probe prepared
Initial official adapter1665 exited1 during imports: pinned vendor also has a benchmarks package, hiding the shared existing T5 placement helper's benchmarks.real_robot path. Loaded that exact unchanged helper by importlib file path instead, preserving vendor OpenWAM module selection. Restarted only after confirmed terminal exit as70262/log official_adapter_smoke_retry.log; now reached actual verified checkpoint CPU loading (26161 live). No shared source or package changes.
Extended finite native render smoke with built-in constant dome illumination and the existing fit_box estimator on rendered RGB-D surface points. It separately records known-cube center error, rotation error modulo24 cube symmetries and an explicit known_pose_fit_passed threshold(<3mm/<5deg); rendering success is not conflated with pose-fit success. Syntax passes; actual run still waits for installer completion/GPU capacity. This provides the independent native known-geometry accuracy check needed before accepting reconstructed demonstration poses, not proof of all-task annotation quality.
Source sample audit remains live and has7 task reports passed, including1510-frame fasten_screws; all3 first-camera JPEGs in those7 samples carry XPL-RGB1. Instructions confirm multi-stage memory/ordering semantics (cover_blocks) and dlc spelling task; do not simplify all tasks to a generic cube grasp. Mirror range requests experience server-disconnection retries, handled in the existing live worker; no official-host fallback or premature restart. Official runtime79236 still processing editable IsaacLab extensions; final pins/CuRobo pending.


### 2026-11-05T18:21:37.483337+00:00: user traffic concern confirmed and task proxy routing corrected
HF_ENDPOINT was correctly hf-mirror, but original task commands only removed ALL_PROXY/all_proxy. /proc audit confirmed HTTP_PROXY/HTTPS_PROXY and lowercase variants remained in actual download21230/sample25832 environments, so inherited proxy routing was not disabled. This was an implementation error; mirror choice alone does not bypass user proxy traffic. User explicitly requires bulk data downloads remain paused while environment/data checks finish.
Terminated both suspended task workers with SIGTERM+SIGCONT to deliver termination; current process inspection shows no task download/sample/render workers remain. No source/cache files deleted, no download resumed. Native render probe had independently exited with missing omni.kit.usd after dependency startup; native rendering remains unaccepted.
Added process-local mirror_network.configure_direct_mirror; download, sample-audit and depth extraction clear all six HTTP/HTTPS/ALL proxy variables before constructing clients. Runtime/setup wrappers now unset all six; README marks bulk acquisition paused and separates mirror from proxy routing. No global user proxy settings or unrelated processes changed.
Direct check direct_mirror_connection_check.json: HTTP200 from hf-mirror,103 response bytes,0.946sec, all active HTTP/HTTPS/ALL routes false, requests.Session.trust_env=false. Initial test incorrectly required an empty proxy mapping and stopped before networking because NO_PROXY appears as a non-routing 'no' entry; corrected test checks active routes only. Shell syntax passed. This proves this small task request bypassed inherited application proxy settings, not zero traffic for unrelated jobs or ISP-level routing.
Pending scope: no mass download until format/annotation route confirmed; finish offline/native environment verification and small metadata inspection. Compact mirror inventories establish v2.1 joint63.439GB, v3 joint119.761GB, v3EE65.499GB, all declared3500 episodes/35tasks. Current raw HDF5 is not a necessary choice for missing object-state labels. Preserve all previously acquired evidence and resumable files.


### 2026-11-05T18:34:18.848211+00:00: compact-format/replay audit and exact native URDF dependency correction
User explicitly paused bulk dataset transfers and requires environment/data validation without inherited proxy traffic. No bulk transfer resumed. Direct metadata inventories at pinned1127bda show complete35-task/3500-episode declarations: LeRobotv2.1 joint63.439GB; LeRobotv3 joint119.761GB; EE-LeRobotv3 65.499GB. EE features declare16D xyz+wxyz+gripper per two arms and AV1 three-camera video25Hz. Complete episode metadata(3500 rows/10.565MB) and task metadata(35 rows/4663bytes) downloaded/size+availableLFS-hash checked through mirror with trust_env=false. Actual first105.883MB data shard inspected by byte ranges only:1,098,317bytes read, schema only observation.state/action/time/index/task fields, no object poses, initial scene/seed or camera calibration. First1MiB probe stopped at cap; known footer1,032,781bytes plus initial64KiB explains total, retry cap2MiB remained metadata-only. Evidence compact_ee_metadata_schema.json and compact_ee_data_footer_schema.json. These compact versions do not magically provide oracle labels; state frame/action alignment still require numerical checks before adopting a reader.
Compared approximate observed3 cube centers in raw episode0 with all165 downloaded same-task evaluation layouts via best3-object assignment:0 layouts within3mm per object; closestRMS78.6mm/max105.9mm. Evidence recorded_vs_eval_layout_check.json. Evaluation layouts cannot be assumed original demonstration initial states. This is one-episode evidence, not proof no private original collection records exist.
Native initial probe1441 had terminal dependency-solver failure: official app requires URDF2.4.31, installedIsaacSim wheel only2.4.30. A separate copied app with2.4.30/no registry was tried(46301), preserving original source. Further source review shows IsaacLab converter explicitly enables legacy2.4.31 to preserve fixed-joint merging, so2.4.30 configuration cannot certify native robot behavior. Located exact official NVIDIA registry package2.4.31+107.3.3.lx64.r.cp311 using1858-byte compressed metadata and HEAD-confirmed17,480,710byte archive. Downloaded this environment component directly without proxy, verified size/ZIP CRC/declared version, recordedSHA and staged separately in ignored runtime_extensions. No training data or global libraries changed. Evidence urdf_2431_install_acceptance.json.
Intentionally stopped compatibility-only2.4.30 probe after exact dependency became available (local_2430_probe_stop.json); this was not timeout-based restart and old logs/config remain. Launched original official experience plus staged extension through --extension-folder, with registry auto-download disabled and all proxy variables removed. New log native_render_urdf2431.log; actual rendering/pose-fit/robot import remain pending.
Host-side pip check also found private-env dependency conflicts(pandas3.1.1 vsnumpy1.26; pytest9.2 vspackaging23; httpx2/idna; IsaacLab/IsaacSim Starlette pins). Host unsupported-wheel warnings reflectglibc2.31 and must be separated from guest checks. Do not claim runtime readiness from installed package lists.


### 2026-11-05T18:57:53.169998+00:00: native startup dependencies, loader and CUDA alias/index diagnosis
Private guest pip check confirms four actual metadata conflicts (IsaacLab/IsaacSim Starlette pins; pytest9/packaging23; pandas3.1.1/numpy1.26; httpx2/idna3.10). Host-only manylinux warnings were separately identified, not used to claim guest failure. These remain unresolved; no shared project Python installation changed.
Added run_direct_loader.sh using the existing private Ubuntu22 loader with process-local library search path; no host libc replacement. Probe direct_loader_probe.log reportsglibc2.35, correct env prefix,cuInit0/count8 in0.656s; direct_loader_torch_cuda_check.log proves actual Torch2.7.0/cu128 tensor operation on physicalGPU4. CuRobo exact official API imports pass(42.35s, curobo_api_import_check.log), not a planning-kernel/robot test.
Direct Kit startup made errors immediate rather than waiting under proot. Corrected --ext-folder argument from equals form to the canonical two tokens; Kit then recognizes staged URDF2.4.31 and reports its missing legacyomni.kit.pip_archive. Registry metadata+HEAD identified exact kitHash69cbf6ad/cp311/linux SDK archive43,517,202bytes. Direct no-proxy acquisition verified size/SHA/ZIP CRC and staged beside URDF, no package removal/SDK manifest editing. Package config has empty pip requirements and only local prebundle; registry auto-download remains disabled. Evidence pip_archive_install_acceptance.json. This is an environment component, not another dataset.
Full official experience then started but CUDA/Optix/PhysX reported initialization failures while standalone Torch worked. Actual /proc maps prove two distinct mapped driver files/inodes: copied libcuda.so and copied libcuda.so.1. Updated only the direct loader to use existing canonical host NVIDIA aliases, keeping private newer glibc/env libraries first; no driver files modified. canonical_cuda_alias_check.json proves both names share one handle; live canonical_driver_runtime_snapshot.json maps only host libcuda.so.570.86.10 and all6 proxy variables absent. New startup no longer reports prior CUDA initialization failures.
Canonical-driver probe reached Simulation App Startup Complete, then actual UsdStage::SelectPrims rejects logicalGPU4 (supportscuda0). Failed owned probes were intentionally stopped after observed errors; SIGTERM could not close their failed headless path, so SIGKILL was applied only to verified owned PID with logs preserved. Not timeout-triggered restarts or success evidence.
Added explicit renderer-gpu option. Current probe usesCUDA_VISIBLE_DEVICES4, logicalcuda0, renderer physical4, exact official URDF31+SDK dependency and disabled registry; output native_render_single_visible_gpu.log. Actual RGB-D/pose-fit/robot acceptance still pending. Source/model/trainer/physics implementation unchanged. Original proot runtime with copied aliases is not accepted as a renderer; retained for installer/guest checks.
Created docs/ROBODOJO_DATA_AND_REPLAY_READINESS.md consolidating complete-format sizes, actual compact schema, absence of recovery fields in checked samples and failed evaluation-layout association. All bulk data downloads remain stopped; no automatic65GB format switch or training start.


### 2026-11-05T19:17:47.043538+00:00: native render diagnostic instrumentation
SIGINT sent only after verifying owned42696 cmdline, to obtain an in-process traceback because system denied py-spy attach. Kit handled SIGINT and exited0 without traceback or RGB-D artifacts; exit0 is not render acceptance. Preserved native_render_gpu0_native_index.log and diagnostic_interrupt.json. Added only to isolated runtime_render_smoke.py: explicit scene/reset/step progress and SIGUSR1 faulthandler stack output, no system security/driver/physics changes. New instrumented test44689/session13139 uses same nativecuda0/official app/extensions with fresh native_render_gpu0_traced output, currently in extension startup. This is a diagnostic run after controlled stop, not an observation-timeout restart.
Started compact_video_probe.py/session66661 for first4frames of3views in first EE episode. Direct mirror requests trust_env=false, range-only206 responses,64KiB cache and2MiB hard budget per view; no whole video or corpus download. Probe outputs under outputs/robodojo_setup; actual alignment results pending.


### 2026-11-05T19:20:15.528412+00:00: compact RGB/seek samples verified; renderer shutdown loop identified
Actual AV1 decode through bounded mirror ranges succeeded for3views. First4frames/view: timestamps0,.04,.08,.12; RGB PSNR37.27–40.32dB against marker-correct native JPEGs, channel reversal gives dramatically larger error. Sparse seek100/300/577: actualPTS4.0/12.0/23.08; all3views independently nearest-match native frame100 and300. Tail577 closest to576 in3views, not silently claimed exact tail identity; source tail similarity check pending. Both probes exited0. Total transfer3473408bytes across6bounded view probes, trust_env=false, no whole video download or full acquisition resumed. Evidence compact_video_probe.json and compact_video_seek_probe.json. This strengthens compact-format suitability for this episode only; no missing oracle fields or per-episode calibration solved.
SIGUSR1 in-process stack succeeded on44689: all24simulation steps completed, then finally app.close -> Replicator.stop -> IsaacLab _app_control_on_stop_handle_fn loops in render while stopped. This proves a shutdown-callback loop; earlier lack of stdout was not proof of stalled physics/render. Exception preceding finally was hidden until cleanup; no acceptance artifact exists. After preserving stack log, interrupted only owned44689 and confirmed terminal0.
Reviewed upstream clear_instance() and test_simulation_context/test_spawn_shapes teardown. Independent runtime_render_smoke.py now saves/prints exception before cleanup and calls public sim.clear_instance() to unsubscribe STOP callback before app.close. No upstream simulator code changed, no lowered geometry thresholds. New test46866/session68912 native_render_gpu0_teardown runs same settings, exception/render result pending.


### 2026-11-05T19:27:17.097471+00:00: native RGB-D and known pose fit pass; official robot physics started
Teardown test46866/session68912 finished0 and saved failure.json: camera pose buffer contained zero quaternion. Source review proves CameraCfg.update_latest_camera_pose defaultsfalse and sensor initialization only allocates zero pose buffers; probe had set rendered pose without calling camera.reset(). Added public camera.reset() after setting the static view, preserving actual geometry/calibration checks and official sources.
Corrected test48483/session24762 exited0, result/capture/rgb artifacts present and no failure.json. native_render_gpu0_camera_reset/result.json:24steps,1524cube pixels, median known-surface error0.4995mm; fitted center error0.9590mm, cube-symmetry rotation error0.08453deg; all geometry thresholds passed. Viewed actual saved RGB, a correctly rendered red cube against lit background. This resolves native staticRGB-D and reconstruction-kernel accuracy on one built-in cube, not original demonstration truth or benchmark physics. Public clear_instance cleanup ends normally; GLFW warning persists but did not prevent these actual outputs.
Added isolated runtime_robot_smoke.py using unchanged official get_robot_config/ARX.usd, stiffness/damping/self-collision settings,200physics steps and small0.05rad joint1 target; pose changes limited to official probe prim path. Script validates finite body/joint state and actual command response. Session34369/PID49539 is starting; no physics acceptance yet. No shared model/trainer or official source edits.
CuRobo full collision-aware32-seed/CUDA-graph self-target baseline exited0 with3successes but current state equaled each goal, so this is only initialization/self-consistency. Started stronger fixed-start displaced-goal probe95808/PID49819; two targets offset joint1/joint3 from default start. Earlier generated-script syntax check caught an extra parenthesis before creating file; launch exited2 missing file, no kernels/data affected. Corrected script compiled before actual retry, old failed log preserved. Results pending, do not use trivial self-target zero errors as broad IK acceptance. Bulk dataset downloads remain stopped; no new data network calls in these runtime checks.


### 2026-11-05T19:29:15.782245+00:00: official X5 physics response and displaced-start IK pass
Native official X5 ARX.usd/get_robot_config smoke session34369/PID49539 exited0. native_x5_physics/result.json exists, no failure.200steps atdt.01, actual joint1 delta0.04999998584rad for0.05rad command; final error1.49012e-8rad, finite joint/body state. Original implicit gains/effort/self-collision settings retained. This accepts one articulation's actuator/physics response, not tabletop contacts, dual-arm planning or policy/task success.
Displaced IK session95808/PID49819 exited0; curobo_ik_displaced_probe.json records3successes including two nonzero FK-generated goal offsets from a fixed default initial state, self_collision_check=true/CUDA_graph=true and official config conversion reused. Largest reported position error1.95000e-7m, rotation3.23184e-8rad. Original self-target baseline remains clearly scoped. Tests do not establish world-collision planning, broad workspace coverage or control-loop task success.
Both independent runtime scripts compile. Render/robot artifacts lack failure.json and processes are terminal; no hidden task worker left running. Bulk data acquisition stays stopped. Next official task reset/observation/control-loop validation; resolve relevant private package conflicts if runtime reveals impact. Annotation route still depends on original scene recovery or explicitly agreed pseudo-label/new-oracle collection; do not quietly turn reconstruction into truth or resume1.84TB download.


### 2026-11-05T19:34:04.055784+00:00: official local policy service prepared for one native evaluation
Added independent official_policy_server.py reusing load_official_policy from existing successful adapter smoke: pinned vendor generate_batch, verified checkpoint offline, unchanged official Model, process-local CPU-load/T5 placement,10denoise/CFG1, no dummy. Uses official PolicyServer at127.0.0.1:59817 only. ActualGPU4/5 free capacity checked; other GPUs/jobs not modified. ready.json is written only after model loading and successful actual socket start. Initial50696/session8771 exited1 before checkpoint loading: main .venv lacks msgpack_numpy. The private simulation env already has pure-Python0.4.8; copied only its unchanged module+license/distribution metadata to ignored outputs/robodojo_setup/policy_runtime_deps with source SHA0a45a7430e2cefa2e74235c4c6a34a22ead2fb57a7de8b2631f45df977701d63. Reused through process-local PYTHONPATH, no baseline package installation or network. Retry32401 still loading; not ready until artifact/socket verified. Initial failure log preserved.
Next invoke unchanged official eval_client main with one environment/EVAL_NUM1 on downloaded stack_blocks evaluation layout and real local policy service, using private direct loader/no CVD remap for simulator, exact staged extensions/registryoff and official zero-delay render settings. This is one evaluation-case/environment check, not a claim of corpus annotation, replay of original demonstration or full benchmarkSR. No bulk data download resumed.


### 2026-11-05T19:42:13.835583+00:00: real policy WS handshake accepted; one official environment started
Server50946/session32401 successfully loaded verified checkpoint offline and bound127.0.0.1:59817. ready.json records physicalGPU4(policy)/5(T5), no dummy/cache/compile,10denoise/CFG1. Official WsModelClient in private runtime completed actual HELLO+reset; native_task_policy_handshake.json records instanceec2be77d1baf4fb2a0434ac435317668. Not relying on file readiness alone. No simulation inference/action yet at this point.
Added independent run_official_eval.sh invoking unchanged official eval_client/main.py with EVAL_NUM1,num_envs1,stack_blocks,arx_x5,seed0, exact staged extensions/registryoff/private loader/noCVD and official render_sync zero-delay settings. First session28859 exited2 before app startup: explicit --device was misparsed as registered --device_id by AppLauncher.add_app_launcher_args preparse. Removed redundant --device; default is actualcuda0 as logged, no official parser edit. Retry52613/session70629 now in actual Kit startup, run_id independent_envcheck_20261105_1942, log native_official_stack_blocks_retry.log. One case limits this environment check; full data scope unchanged.
Offline Sdf inspection of roomUSD: no external layers/URLs,16direct assetpaths.14relative files exist,2MDL identifiers resolve to installed SDK core/Base modules. room_asset_paths.json stores explicit scope (one direct layer, not recursive all tasks). Initial standaloneUSD probe lackedlibusd_tf; adding SDKbin only to that diagnostic loader's search path succeeded; no package/host-library changes.
Bulk data acquisition stays stopped, no new downloads. Native task reset/observation/world-collision/planning and actualpolicy rollout still await evidence; existing4private pip constraint conflicts and source oracle recovery are unresolved.


### 2026-11-05T19:49:37.719911+00:00: duplicate ICD/multi-GPU configuration corrected locally
Official native first case52613/session70629 logged an actual GPU foundation error: host has /etc/vulkan/icd.d/nvidia_icd.json(API1.4.303) and /usr/share/vulkan/icd.d/nvidia_icd.json(API1.2.155), both loadlibGLX_nvidia.so.0. Graphics table enumerated16entries with duplicateUUIDs and multiple active render GPUs. Preserved both host files; no global driver/system config changes. Sent SIGINT only to verified owned simulator to correct observed invalid configuration, not on wait timeout. Confirmed terminal0. Late-flushed log shows actual real-policy control advanced57/550 before exit; earlier pre-stop observation had no action lines. This is an interrupted configuration diagnostic, not a terminal episode or failure/SR datum. Existing local policy50946 remained available.
Changed only process-local run_direct_loader.sh to select current /etc NVIDIA ICD viaVK_ICD_FILENAMES; independent run_official_eval.sh now disablesrenderer multiGPU and selects activeGPU0 explicitly. Shell syntax passes. New case54547/session72015 with fresh run_id independent_envcheck_20261105_single_icd uses same official layout/policy/config and only intended runtime routing changes. Actual graphics startup table now has8uniqueGPUUUIDs, onlyGPU0 active, no duplicateICD error. /proc provesselected singleICD/noCVD (native_task_single_icd_environment.json). Full episode and cleanup still pending.
Two live task runtimes previously verified all6proxy variables absent(native_task_runtime_proxy_audit.json); data downloads remain stopped. Asked user asynchronously whether reviewed visual/geometric pseudo-labels are acceptable or simulation ground truth is required; no answer/approval inferred and no dependent annotation/data acquisition begun. Original35task/3500episode training scope retained.


### 2026-11-05T19:58:07.005261+00:00: one official real-checkpoint closed-loop case completes; task fails honestly
Corrected single-ICD/single-renderGPU native evaluation54547/session72015 completed normally, exit0. Exact official stack_blocks/arx_x5/layout0/seed0,EVAL_NUM1,num_envs1, original550control-step budget/reward/physics, real pinned checkpoint via official WSadapter,10denoise/CFG1/cacheoff/compileoff. Process-local routing/loader only; no shared OpenWAM or official task code edits. Data acquisition remained held.
Official _result.json at integrations/robodojo/RoboDojo/eval_result/RoboDojo/stack_blocks/OpenWAM/arx_x5/0_environment_smoke/independent_envcheck_20261105_single_icd: eval_time1,success_rate0,score15/100,layout0 successfalse; log says0success/1fail/0unstable. Control reaches550/550, no Python traceback/duplicateICD/CUDA-fallback error; SDK headlessGLFW and asset binding/MDLwarnings remain. One terminalcase is a functional closed-loop environment check, not a statistically meaningful success-rate reproduction or evidence task policy is solved. Prior57-step diagnostic interruption excluded entirely.
All3final MP4 videos fully decoded:551frames each,640x480,25Hz; SHA/bytes in outputs/robodojo_setup/native_official_episode_review/video_acceptance.json. Viewed head_six_frames.png: actual arms grasp/move blocks, without completing required3-block stack; the0/1failure is not hidden or substituted with another seed. Do not infer root cause or general model SR from this case.
Official client reset/HELLO and actual rollout show the source-vendor/transport/native-state/action path operates. Temporary local policy50946/session32401 was then SIGINT-stopped after verifying case terminal/result; exit0, both50946/54547 absent, GPUs4/5 released. Only owned processes signaled, checkpoint/source files and failed/interrupted logs/videos preserved.
Current remaining scope: four private pip constraint conflicts remain documented, broader task coverage/SR unverified, full one-format3500 acquisition paused, no accepted full EA-RSIG annotations/training. Pending user choice on visual/geometric pseudo-labels vs simulation truth; no answer/approval inferred. Next annotate only after that choice/source recovery, retain full35-task/3500 scope and independent baseline isolation.


### 2026-11-05T20:25:10.753681+00:00: offline storage/hash reconciliation and camera template audit
Current offline manifest+file-size inventory initially349verifiedHDF5/220,818,932,928bytes plus10full-size stack_blocks files without verification flags. Recomputed only those10SHA256(2,333,795,874bytes), all match pinnedLFS. Backed up originalmanifest and atomically updated only10verified_sha256 fields, retaining revision/all entries/source files/resume caches. No network or data content changes. Current359/3500verifiedepisodes/223,152,728,802bytes across5tasks;0formal annotation provenance. Evidence offline_hash_acceptance.json, manifest_before_offline_verification.json, offline_verified_storage_inventory.json, offline_verified_tcp145_coverage.json. Diskbytes are not proxy-traffic accounting; remaining3141episodes not acquired.
Local camera_template_audit examines all359verifiedepisodes/229750frames across5tasks without RGB reads. Fixed head calibration is identical; fixed link6-to-wrist models plus actual nativeworldEE poses reproduce stored camera matrices to max2.72707e-7m/3.48659e-5deg, intrinsic differences0. Cross-task shared-template bounds in camera_template_cross_task_summary.json. This is numerical reproduction of stored calibrations, not independent physical-camera accuracy, fullcompact3500 acceptance, pixel timing or object truth. Templates/proposals remain accepted_for_training=false.
Added independent mirror_range.py for bounded metadata reads:32KiBcache, per-file2MiB/shared32MiB budget,206/Content-Range/length enforced, HTTP200bodies refused, only mirror/previously-approvedCASbridge redirects, no official-host fallback, trust_env=false/all6proxyvars removed. Offline checks verify cache/budget boundary, HTTP200 refusal and official-host redirect blocking without network. Remaining-task calibration audit57910/session66521 reads only state/calibration arrays from pinned firstHDF5 for30remainingtasks, no complete HDF5/RGB arrays saved; currentlyactive with successes, stays within sharedcap and produces incremental remaining_task_calibrations.json. Scope is one sample per remaining task, not all3500.
Network entry-point review also found old task_catalog.py APIinventory still used environment-trusting requests.get; function now clears6proxyvars and usesSession.trust_env=false. It was not invoked in this turn, no additional proxy request occurred through it. Syntax passes, sharedproject/source baselines unchanged. Fullformat acquisition stillheld; userpseudo-vsGT question stillpending. Current taskconfigs also include5Articulation tasks,1Garment/1Fluid(overlapRigid), andmissingdlc; universalbox-fit is not an all-task semantic annotation solution.
# 2026-11-05T21:08:44Z RoboDojo只读数据核查结果归档

原因：完成下载暂停期间的数据选型依据，避免将紧凑格式直接当作已对齐、带物体真值的训练输入。新增outputs/robodojo_setup/audit_native_joint_fk.py及其结果（359条229750帧官方URDF/world-base FK，最大位置0.171707mm/角度0.017384deg，无拟合），仅离线读取已校验源state，不改数据、共享模型、训练策略或正式标签。运行正常退出0，本轮无网络请求。

复核此前已完成35任务schema和389条相机模型证据；记录EE v3实际视频缺帧（file040为12597对12599状态）以及v2.1对照无完成结果，禁止凭此启动下载/填帧或称标注已验收。更新docs/ROBODOJO_DATA_AND_REPLAY_READINESS.md、docs/ROBODOJO_SETUP_AND_ANALYSIS.md、docs/思考与隐患.md及独立README；保留原历史。完整35/3500目标不变，bulk保持暂停，正式标注0，路线选择未获用户答复。

### 2026-11-05T21:11:21Z RoboDojo紧凑格式读取偏移审计（无核心修改）

新增ignored outputs内audit_compact_reader_offsets.py，将共享compute_file_local_offsets原函数以AST提取，在已有3500条EE metadata上离线执行，比较发布from/to时间戳网格；源文件/元数据SHA及逐例结果保存。退出0：470条至少一视角起点不同（197/233/46，最大2/1/1帧），说明帧短缺有后续定位影响。更新选型/实验/隐患文档与独立README，不修改共享reader、正式数据、标签或训练。无新增网络；不据元数据直接推断所有实际视频损坏或根因。bulk暂停保持。

### 2026-11-05T21:13:49Z RoboDojo私有依赖使用审计（无包变更）

新增outputs内audit_runtime_constraints.py、runtime_constraint_use_audit.json/log，按独立loader对四项已知冲突分进程执行最小离线路径：Pandas实际失败，其余三项仅最小路径通过；pip check仍退出1。核对官方pin与主项目cp310/私有cp311区别、缓存无兼容Pandas轮子，防止盲目升级或复制二进制。更新数据就绪/专用实验/隐患文档；没有包安装、网络、GPU/app启动、源码/数据修改。原闭环验收保持单case范围，bulk暂停。



## 2026-11-06T02:26:40.219029+00:00：按最高分PatchWAM配方重跑修正GAS的Foundation总10epoch

用户明确授权修复本地/SSH服务器并训练，随后选择基础Sidecar+PatchWAM、Foundation起点同run预热2K再联合、预热计入总10epoch；不选重载旧2K再额外10epoch。复用已加入的官方GAS版本条件helper和shared trainer唯一backward改动，不叠加修复/加速。配置继承实际76.20%来源配方：4×32×acc2/global256、主干1e-4/Sidecar5e-5、5%warmup/cosine、backbone_warmup2000、WAM解冻100更新0.1→1 ramp，原EA/完整PatchWAM；无Grounding/XA/三阶段全监督。新增独立config/SBATCH/真实四卡小模型pre-step梯度探针，探针通过后同资源正式训练；总21480参数更新/42960micro，save5000/final、weights-only最近2。23项CPU检查通过（4.11秒），真实四卡对照待资源。新快照/输出保持旧作业，afterany:1310914资源衔接避免本线程超过8卡，不绑定gnode06。详见docs/PATCHWAM_GASFIX_BEST_RECIPE_20261106.md；未推断修复或增大acc必然提分。


2026-11-06 02:31 UTC部署补充：远端shared root原trainer经源码核查后只应用helper import和唯一backward条件缩放，原件备份transfers/patchwam_gasfix_20261106/root_before。旧运行快照未改。638源SHA与远端23CPU通过，已提交单个1318230（afterany:1310914，4GPU，无node绑定），实际四卡probe及生产待资源。


## 2026-11-06T03:51:57.828793+00:00 — Piper执行控制调试与独立平滑版

按用户授权完成1%/3%有限复位、完整32步5Hz/3–5%SDK控制及10chunk320目标更新；原bounded记录保留。修复SDK模式应答时序、float32日志序列化，用户同意以实测静止到位处理未归零完成标志。用户后明确停止移动，后续未再运动。

新增agilex_inference_openwam_smooth.py、smooth_trajectory.py；kinematic_frames.py仅增加可选控制IK权重/状态，state20/model_pose不变。旧逐帧求IK/握手/截短存在明显滞后；新full32后台规划、30Hz轻量控制、关节空间去高频/C2边界、物理动态重定时与手爪共同时钟替代。保留原bounded、原Kai0、robot.json和模型/训练/server。14回归、10完整chunk离线规划、实测输入10组和原模型输出2组位级一致、真机无硬件离线入口通过。已复制新文件但未运行新版--execute，下一次运动须用户确认。执行规划默认3mm/2°近似预算只影响命令，不改原预测；详细结果与待验证边界见专用SMOOTH_CLIENT文档。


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


### 2026-11-06T18:12:42.586776+00:00：SSH GAS 四卡前置探针退出重复销毁修复

1318230在acc1梯度/一步更新结果已保存后失败，4rank均在check_grad_accumulation.py:94的torch.distributed.destroy_process_group报pg is not None断言。Accelerate1.15.0 Accelerator.end_training已调用self.state.destroy_process_group；移除其后的唯一重复销毁调用，保留barrier和Accelerate正常退出。修改先落本地，再同步新GAS实验snapshot；远端root无该脚本，不额外新增。生产trainer、GAS loss平均helper、模型/数据、LR、global batch、预热/10epoch方案不变，旧Baseline/Grounding不改。重新提交前核对源码SHA和语法；四卡GAS1/旧2/修复2/4探针仍全部通过才允许正式训练，不跳过失败门槛。真实重新运行与生产step更新待核验，失败作业/日志保留。


2026-11-06T18:40:36.245898+00:00 补充：重复清理修复已部署GAS独立snapshot，唯一替代作业1319438当前Resources排队，真实四卡数值/正式更新尚未发生。两份既有10epoch最终21480权重按用户要求完成SFTP与16/17项SHA核验；只扩展输出目录内核验脚本以复用21480并保留15000证据，未改模型/训练/增强/评测核心。详细记录docs/SSH_FINAL_CHECKPOINT_EXPORT_20261106.md。


### 2026-11-07T03:42:26.518602+00:00：ManiSkill Sidecar20872后续1epoch排队与GAS验收

按用户明确授权，从已完成ManiSkill1epoch的checkpoint_step_20872权重继续新增1epoch，接在当前baseline完成后使用GPU0–3。全量16000train、PatchWAM、bs32×4×acc2/global256，WAM1e-4/Sidecar5e-5、5%LR warmup+cosine、无WAM延迟更新/无额外ramp；fresh optimizer/scheduler/counters，使用已授权GAS平均修复。新增10436updates/20872micro，独立输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/continue_from20872_patchwam_1epoch_gasfix_20261107T033909Z，不覆盖源权重。

复用已有通用监督器与ManiSkill配置/脚本。原ManiSkill入口仅新增EA_HANDOVER_DIR显式开启时选formal handover、CHECK_ONLY/默认路径保持；formal只增加可选EA_GAS_CHECK_DIR前置真实四卡probe，在旧作业结束和显存释放后、gpu_release之前执行，失败不放行。27CPU检查通过，源2229/Sidecar140tensor长度合同、norm SHA、16000条train划分、两条真实base/hard增强样本通过；实际安装18.9/1.15.0的acc2 helper缩放0.5核对通过。监督器1198184当前waiting_to_preload，达到前序20792才预加载；四卡probe/新GPU训练尚未验收，不宣称已开训。详见docs/MANISKILL_SIDECAR_CONTINUE_FROM20872_1EPOCH_GASFIX_20261107.md。


### 2026-11-07T09:08:24.065193+00:00：按用户指定旧Grounding预热2K权重启动独立GAS修复联合10epoch

已核对上一版Grounding是Foundation预热2000更新、weights-only重载新optimizer/scheduler/counter、额外joint完整10epoch21480更新，总23480更新。用户明确使用该Grounding目录下已有2K，不重新预热。新增独立train_sidecar_grounded_gasfix_warmstart_4gpu_10epochs配置，继承原Grounding joint模型/增强/EA/guide强度0.5+mix0.5/ramp1000和LR1e-4/Sidecar5e-5；backbone/isolation warmup为0，acc2/global256、10epochs、无resume状态、每5000更新及最终保存、保留最近2份且不写训练state。新增4卡mhan0035无固定节点sbatch，复用已修复重复清理的梯度数值检查入口和metrics trainer。实现先本地配置/契约测试，再部署独立旧GAS修复snapshot副本，不修改运行中1319438或原Grounding/Baseline快照。旧2K本身仍为sum语义，新mean仅应用后续joint，这是本轮显式选择，不能称预热也已修复。提交与真实更新待核验。


2026-11-07T09:15:50.305919+00:00 更新：新Grounding warmstart作业1320628已提交，当前PENDING/Resources；本地/远端各18项CPU检查通过，模型/增强/LR与原Grounding joint一致。已发现运行中1319438真实四卡GAS探针完整通过（旧acc2约1.998809、修复约.999404/acc4约.997711），新snapshot关键5文件SHA相同，故新SBATCH不重复GPU探针/短训而直接正式训练，旧源文件不改。旧2K使用旧sum、新joint使用mean，阶段边界明确；5%LR预热+cosine保持。详见docs/GROUNDING_GASFIX_FROM_SAVED_WARMUP_20261107.md。


### 2026-11-07T09:36:32.865569+00:00：用户授权停止无Guide实验，优先运行Grounding修复版

已核对squeue任务名：1319438无Guide GAS修复版RUNNING，1320628 Grounding warmstart修复版PENDING。按用户明确授权执行scancel1319438，仅停止自有此任务、不删除其输出；现1320628已获gnode06/4GPU并RUNNING，日志四rank正在从grounded_read_job1310504/warmup/runs/2026-11-03_12-29-11构建自包含模型，尚未核验真实optimizer step。其已有2K权重/newoptimizer/joint10epoch/Guide/PatchWAM/GAS mean/LR不变，不新增重复作业。本线程现只跑这一组4卡。两份10000 checkpoint既有SFTP队列和后置校验继续，不因资源切换停止；尚未全部回传完成。证据outputs/grounded_gasfix_warmstart_setup_20261107/prioritize_grounding.json及priority_switch_terminal.txt。


### 2026-11-07T09:58:16.631781+00:00：按用户要求导出ManiSkill train16k RGB精简数据

独立scripts/prepare_maniskill_rgb_train.py筛选现有manifest中ManiSkill train且selected_for_midtrain的16000条；HDF5 object copy只保留两路原gzip RGB，不有损重编码，独立复制原numeric NPZ与norm，更新manifest媒体路径/大小/mtime并保留动作和标签合同。原多仿真完整归档及训练loader不改；独立datasets/maniskill_train16k_rgb_only_20261107，数据实际完成后才写ready manifest。tiny lossless导出/仅RGB字段/NPZ字节一致/重复输出拒绝测试通过。最初fork worker18条后无进展，未删部分数据，停止自有导出保留_partial_fork_attempt，改spawn避免继承GPFS/HDF5原生线程状态重试；实际全量完成/验证待。


2026-11-07T10:05:53.362608+00:00：独立精简train16k导出已完成，datasets/maniskill_train16k_rgb_only_20261107；16000条/2671589windows，RGB+numeric实际内容约36.00GiB、GPFS du约73GiB。原图gzip像素/原numeric与norm不改，全部episode结构与NPZ哈希通过，manifest只有train，无源链接；额外32条分层像素/现有reader对照仍在执行，待validation.json。原archive不删，精简副本没有完整replay/重新提GT能力；跨机mtime校验仍须保留或核对SHA后重绑定。详见MANISKILL_TRAIN16K_RGB_ONLY_20261107.md。


2026-11-07T10:06:08.933072+00:00：最终独立验证通过：16000/train成员与原清单完全一致、2671589窗口；32条分层轨迹共192幅首/中/末相机帧逐像素一致，32个实际reader窗口的9帧拼图/动作/状态/mask/EA标签/指令一致，归一化字节一致。验证validation.json passed=true，状态validated_ready；关闭本次导出未验事项。无GPU训练/吞吐或完整replay验收，精简版不具完整回放数据。


### 2026-11-07T10:11:20.221188+00:00：用户授权精简ManiSkill16K及20872权重迁移GPU-8A100续1epoch

新增独立config继承原ManiSkill archive+Sidecar/PatchWAM，一epoch/fresh optimizer/scheduler/noresume、4×32×acc2/global256、mean GAS、LR1e-4/5e-5、无Grounding/无重复WAM预热。save_steps=10000micro即5000更新，save_optimizer_steps=null以保留最终checkpoint_step_20872文件名；不写训练state，保留最近2份，输出独立。新增GPU-8A100/4GPU/CPU32/mem240G/10天sbatch，不固定节点，保留Slurm GPU映射、不设置CUDA_VISIBLE_DEVICES。只使用已独立验证的maniskill_train16k_rgb_only_20261107，16000train/2671589windows、base/hard各8000、norm与源模型相同；精简RGB/numeric36GiB，不传原700G/replay/valtest。15项CPU配置/GAS测试通过，包内逐fileSHA+PAX纳秒mtime，SFTP后目标全量校验再放READY/提交；旧模型/数据/作业保持。远端依赖/实际GPU与step尚待验证，1T预算需计算数据+权重+打包临时副本+训练最近权重峰值，不私删旧文件。


### 2026-11-07T15:45:57.979315+00:00：按用户授权原地缩短1320986时限，保留排队身份

执行scontrol update JobId=1320986 TimeLimit=3-00:00:00成功，现72h，原SubmitTime北京时间11月7日19:16:09、作业号1320986、Priority4293685833、CPU32/4GPU/240G与训练配方均不变，Requeue=0，无取消重投。即时调度预测由11月8日02:49变00:49（gnode03）；仅预测，当前仍PENDING。同步本地及该独立snapshot sbatch的time行到3天，不改模型、数据、保存、LR、epoch，既有初次CODE_SHA对应原10天脚本、此单行变更单独以timelimit_update_1320986.json及terminal.txt留证。72h是作业硬上限，训练40h为估计，未实际开跑验速，不保证启动/完工时刻。


### 2026-11-07T16:05:38.772022+00:00：Piper21952八任务定向GAS修复微调监督已启动

用户允许按历史eval组织指定任务并等任意四卡；随后明确76%不低、加入click_bell并保留shake_bottle，最终8任务全部保留（plate/mouse/双碗/双块/shake/dual bottles/diverse bottles/bell）。独立train-only manifest2153条/271149窗口，补至271360/global256，每epoch1060更新，10epoch10600更新；5epoch及final保存。精确21952 weights-only/newoptimizer，PatchWAM/原合同/双臂/统计、原LR5%warmup保持，GAS mean修复，无重复2K或其他结构/加速改动。

新增supervise_piper_subset.py：CPU权重SHA/页缓存预热，动态选择任意4A100 free≥70000MiB/util≤10%连续两次，四卡GAS探针通过并重查空闲才启动。Piper入口新增显式PIPER_DIRECT_START=1选既有指标writer，原formal默认不变。21CPU回归与16真实增强样本通过；新监督PID1273023，输出/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_patchwam_gasfix_10epochs_20261107T160207Z。未停止现有作业，未拿GPU或实际首更新，CPU预热不是四rank模型部署；未来空闲/梯度/保存/SR待验。低SR排除被用户纠正，不能继续以6任务旧文件当最终计划，也不能以定向任务总体宣称全任务成绩。详见PIPER_TARGETED8_GASFIX_10EPOCH_QUEUE_20261107.md。


### 2026-11-08T09:00:07.467440+00:00：用户授权重新等待，修复pre-update OOM重试并核查Guide兼容性

此前1273023首次四卡probe passed：旧acc2范数1.998809、修复2 .999404、修复4 .997711；随后GPU4–7正式VAE前向OOM且未记录任何optimizer更新，进程退出后没有重试。原日志保留，未将其解释为GAS数值失败。

本轮supervise_piper_subset新增独立attemptNNN目录保存各次config/trainlog/launch/probe/runs；仅训练日志明确OOM且所有metrics无正optimizer_step时重新等待，probe资源OOM也等待。数值或配置失败、已更新后的失败仍终止，不悄悄从21952重置已有进度。空闲门槛改76000MiB/util<=10%连续两次（总显存仍A10080G），不停止任何已有任务；无资源预留能力，检查后仍可能被其他作业占用，重试处理该竞态。38CPU测试通过（9.01s），含完整OOM返回等待再启动路径、独立日志/默认入口/GAS/Guided strict加载/梯度路径。

新监督器1316194，根/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_patchwam_gasfix_10epochs_retry_20261108T085934Z；原8任务/2153train/10epoch10600updates/PatchWAM/GAS mean/LR/统计/保存不变，source21952不变，当前waiting_for_four_idle_gpus，不是正式开训。source_snapshot/preflight与旧失败目录保持。

Grounding Guide分析：guided_read_enabled/strength/uniform_mix/ramp均为配置属性，grounding_read_bias由现有预测grounding生成，不新增学习参数；既有测试严格加载旧→新且strength0时forward/loss/RNG/梯度一致（FP32/BF16），active时后两tap关系/plan读取受前tap grounding引导，保留uniform mix，Action梯度可到grounding head。故可加载当前Piper21952开启Guide做weights-only微调，无需重做Sidecar；推荐既有strength.5/uniform_mix.5/ramp1000从0平滑接入，不能保证Piper闭环提升或照搬Aloha收益。当前排队实验未启用Guide，本轮用户仅询问可行性，未擅自叠加。若后续授权，须在新实验明确修改配置并保持数据/预算等对照，推理配置也需保留Guide。


### 2026-11-08T09:02:01.713065+00:00：用户明确授权八任务Piper21952开启Grounding Guide微调

只停止尚无attempt/无GPU更新的旧等待监督1316194（命令与startticks核对），保留旧目录，替换为独立/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z。新监督PID1317213，same 8tasks/2153train/1060updates每epoch/10epoch/10600updates，bs32×4×acc2/global256，PatchWAM、GAS mean、LR/5%标准warmup/归一化/动作/三视图、5&10epoch保存保持；精确21952 weights-only/fresh optimizer，不重复2K预热。唯一算法配置新增grounding_guided_read enabled=true/strength.5/uniform_mix.5/ramp_updates1000，从0平滑启用，推理保存相同Guide配置。

配置对照断言除Guide和输出路径外完全相同，实际CHECK_ONLY解析通过；16项Guide CPU回归通过9.56s，含旧权重严格加载/零strength forward/RNG/梯度等价及active关系/Plan Read梯度路径。不新增训练参数、不重初始化Sidecar，不用GT做推理输入。新队列先CPU文件预热，再等任意4卡≥76000MiB且低利用，四卡GAS probe先验后才launch；pre-update OOM保留attempt返回等待。当前新GPU模型/实测更新/Guide长期Piper闭环收益仍待验，不能把Aloha收益外推，颜色prompt与强增强语义风险仍未解决，本轮不擅自同时改变增强。


### 2026-11-08T09:07:58.766591+00:00：用户授权midtrain56892→ManiSkill16K Grounding Guide2epoch、mhan0035

新增独立配置继承已运行ManiSkill修复版，唯一算法配置启用Guide(.5/mix.5/ramp1000)，精确加载指定midtrain56892而非ManiSkill20872，weights-only/fresh optimizer/scheduler、joint2epochs20872optimizer/41744micro，不重做2K预热。Sidecar/PatchWAM/meanGAS、global256、4×32×acc2、LR1e-4/Sidecar5e-5、5%LRwarmup+cosine、动作/归一化保持。每5000optimizer保存（新run按optimizer编号，区别旧ManiSkill micro编号），无训练state/keep-last2；不改在跑两组。新增mhan0035/normal单节点4GPU/CPU32/mem240G sbatch，独立代码snapshot/新输出；已读取未决颜色prompt+强增强风险，本轮用户只要求加Guide，保持原增强，不擅自同时修色。仅传24.86GB源权重及config/tokenizer/norm/两个合同，复用目标已验证16K数据；1T当前742.7G，考虑临时包和新权重保留预算，现有文件不删。按此前最多8卡，提交依赖afterany:1320986（现有ManiSkill1epoch完成后）再分配mhan0035，Grounding1320628保留。源码/CPU/GPU启动/源哈希和实际提交分别留证，完成前不声称已开跑。


### 2026-11-08T09:33:30.788397+00:00：midtrain56892源权重校验完成并提交ManiSkill Guide2epoch1324248

指定56892及8个必要配套文件SFTP上传完成、归档及9成员SHA/结构核验通过，无数据重复上传。首次检查因旧交付READY被清理而失败，已把验证证明迁入新任务独立目录并复核现有16K数据，保留失败证据、不恢复大包或旧目录，未放宽核验；本地/目标31CPU通过。新1324248已提交mhan0035/4GPU/CPU32/240G，afterany1320986以保持最多同时8卡，Grounding1320628保留。weights-only midtrain/fresh optimizer、Guide.5/mix.5/ramp1000、PatchWAM、meanGAS、LR/5%warmup不变，2epoch20872optimizer/41744micro，5000optimizer保存/最终20872、keep2、无state。此新最终编号和旧1epoch20872micro不同，源/输出独立。尚未新GPU重载/更新/SR，颜色增强语义风险保持未决。详见docs/MANISKILL_MIDTRAIN56892_GROUNDING_2EPOCH_REMOTE_20261108.md。


### 2026-11-08T09:44:11.537508+00:00：按用户授权隔离验证/修复Randomized干扰物范围累积

原因：官方Base_Task.get_cluttered_table的可变默认xlim/ylim会跨setup累积table_xy_bias，已证实影响put_bottles_dustbin和dump_bin_bigbin的Randomized。同seed的专家与policy重建范围不一致，旧补70进程历史不同，不能解释为seed固有无效。用户明确要求尝试处理使评测启动，并核查旧实验是否需重测。

新增独立outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation/bounds_fix.py及私有native入口。仅复制每次调用的xlim/ylim/zlim列表后传给官方原函数，不修改共享官方源码；保持原首调用偏移语义、专家/稳定性/seed/模型/Full10/cache/成功/动作预算和无视频。CPU150次调用、显式传入列表保护及异常路径检查通过。原/修复版真实4090场景对照已发出，先比较seed100049专家/模型重建稳定性与初始actor姿态，再启动修复版两个Randomized各独立native100（不混旧30）。controller1024546，等待实际验证；其余98条件原任务保持运行，旧成绩保留。首个probe因独立目录缺observe_queue导入路径失败，证据保留，已补父目录路径并启动attempt2；不修改模型或评测协议。

风险：该修复是显式场景协议修正，旧Randomized两条件不能直接宣称同一场景；修复后成绩单独版本。对本缺陷而言2/100条件可使全平均最多变化2pp、Randomized平均最多4pp（数学极值，非实测影响）；其他98条件不因此全量重跑。具体模型排序是否变动需这两条件真实新SR，后续比较其他checkpoint也需同修复版本局部重测。


### 2026-11-08T09:46:38.413521+00:00：真实物理对照确认，修复版两条件native100已启动

原版probe seed100049：expert稳定且成功，policy_rebuild报wineglass UnStableError。修复版仅复制clutter范围：expert稳定且成功、policy_rebuild稳定，两个场景初始具名actor姿态在1e-5绝对精度内一致。两个probe退出0（probe用自己的JSON记录环境异常，不作为策略成功率），详细scene_probe.json和validated_physics_evidence.json保留。真实对照支持此异常由范围累积引起，不再仅为CPU推断。共享官方源码SHA保持此前值，未加入跳seed处理。

已实际启动独立修复版put_bottles_dustbin Randomized PID1025830/GPU0/63035和dump_bin_bigbin Randomized PID1025831/GPU3/63034，各从官方100000开始完整native100，Full10/旧缓存参数/真实专家筛选/无视频。状态bounds_fix_validation/corrected100/state.json，后续自动单独生成combined_with_repaired_conditions.json（替换两条件、其余98沿用），不覆盖历史结果。controller1024546与reporter1025737。尚未报新SR；模型有效rollout计数待日志实际记录。

解决：当前失败条件的场景重建根因已通过真实对照确认并隔离修复。仍未解决：历史两Randomized条件的难度/场景可比性，需各checkpoint统一修复版局部重测后更新比较；其他98条件无须为本缺陷重跑。不能把数学最大2pp当实际效果变化，也不能据此宣称所有历史Randomized条件或总体排名失效。


### 2026-11-08T10:14:52.426411+00:00：统一修复入口和后续评测规范已落地

用户明确要求整个问题修复并保证后续其他ckpt评测规范，已新增共享benchmarks/robotwin/scene_protocol.py，bootstrap在任务首setup前默认安装clutter_bounds_fixed_v1、幂等且不改官方源。传统/remote/Piper/manifest入口统一；legacy仅全新进程显式复现旧结果。原私有hook改复用共享实现，已运行worker不热改。每runtime记录scene_protocol.json，standard_eval结果包含scene_protocol，旧结果仍legacy_or_unrecorded；manifest写入协议，两个受影响Randomized的缓存key新增版本以自动构建新cache（旧cache保留），误用旧manifest会要求重建，其余98条件缓存兼容。

静态扫描266个env文件的可变默认参数直接修改只发现get_cluttered_table一处；此检查不能证明不存在间接状态/物理解算差异。任务非零table_xy_bias仅dustbin/bigbin，范围影响2Randomized，Clean及其余98条件无须因本缺陷重跑。真实common_entry_probe未启用私有hook，仅使用默认共享入口，专家/模型重建均稳定、全部17actor实例姿态匹配，退出0且协议metadata正确。37项原CPU回归通过；新增结果版本与manifest检查后33项通过，Labtasker集成因本地缺可选labtasker依赖跳过1项；缓存key另用真实函数AST做CPU验证，不冒充完整Labtasker服务测试。

详细规范docs/ROBOTWIN_SCENE_PROTOCOL_FIX_20261108.md，包含单次native100正式口径、30速测/历史30+70分段界限、真实accepted seeds/指令/分母核验、独立会话和无视频、跨ckpt受影响两条件补测要求。未改变模型架构/训练、Full10/cache/compile设置或动作/成功/专家判据。

10:12 UTC阶段：排除两项修复重测，已有91完整100条条件，6966/9100=76.54945%，Clean4177/4700=88.87234%，Randomized2789/4400=63.38636%；不是全50任务最终均值。修复版dustbin1/3、bigbin13/17，低样本不可定性。50任务明细保存在outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/task_success_snapshot_latest.md；剩余原评测及修复版两路继续。


## 2026-11-08T10:41:44.322170+00:00 — 七checkpoint视频与公共attention离线诊断（120固定窗口）

用户授权比较七个指定模型并要求每任务增加轨迹取平均。仅新增outputs/analysis/video_prediction_attention_20261108的分析脚本与专用文档，不改训练/模型/生产服务。6任务×2域×5轨迹×2窗口=120，固定当前RGB/物理EEF20/指令/seed42/20步同步去噪，无未来或oracle输入；评分含目标RGB与2D外观流，公共7/15/23层attention与Sidecar独有头分开。先帧/窗口后轨迹汇总及配对bootstrap，完整保存结果，不筛有利样本。指标2项CPU检查通过；Guide与baseline_aug21480首窗口hook开/关视频和动作逐元素一致，跨模型初始噪声及物理状态摘要相同。GPU4/5/6独立顺序队列已启动，每模型120窗口，当前尚无完整均值，不能宣称改进优于参考；Foundation适配和官方reader历史四元数差异、训练暴露/预算差异、attention非因果等边界见docs/VIDEO_PREDICTION_ATTENTION_7CKPT_20261108.md。


### 2026-11-08T11:30:20.698213+00:00：按用户最新要求移除1324248的总8卡接续依赖

用户明确不再等待总同时8卡，只等待mhan0035可分配显卡。原地执行scontrol update JobId=1324248 Dependency=成功；Dependency=null、原jobid/SubmitTime北京时间11月8日17:32:07/Priority4293683858保留，Requeue=0，无取消重投。现PENDING/Priority，可独立参与mhan0035单节点4GPU/CPU32/240G调度，不再等待1320986结束；训练配方、权重、数据、epoch/保存不改，现有两组继续运行。UTC11:30实查MS1ep4085/10436（39.14%）、Grounding10ep7066/21480（32.9%），各4rank一致/近期有限，前者尚无checkpoint、后者已5000。新1324248仍未GPU重载/参数更新，资源/优先级等待不等于已开训。证据outputs/transfers/maniskill_midtrain56892_grounded_20261108/dependency_removed.json。


## 2026-11-08T11:33Z — 七模型离线评测并行及统计修正

仅分析目录：GPU7提前运行Midtrain，本机PID+startticks等待避免原GPU6队列重复加载；GPU5利用新增显存并行官方状态编码12窗口。训练/原模型/推理条件不变。bootstrap按control/domain/metric独立固定seed，修复其他模型进度影响已完成对照区间的问题，CSV原子写入；4测试及66真实对照区间稳定性检查通过。增加同120窗口当前帧复制参考、二维中位光流强/弱分层与分相机分析，保留全部原指标和不利结果，明确局部左腕收益集中在adjust_bottle、总体预测精度对增强baseline持平。专用文档记录版本与边界，七模型仍在运行，不据此标记全目标完成。


## 2026-11-08T12:03:53.525031+00:00 — 七模型视频/attention诊断全量完成与验收

7指定模型各120固定窗口全部正常结束；两官方状态编码敏感性各12，864份结果、1728段MP4逐份解码计数/尺寸、数组/输入/噪声/attention质量分解核验通过，缺失0。统计840窗口/420轨迹/98组均值，浏览页840视频与24辅助图链接；4 CPU检查和66对照CI稳定性通过。完整均值/配对区间PNG/PDF、12固定GT+七模型图与全部逐窗视频/热图已保存并打开核对。结果：Guide与Aug21480平均视觉和2D运动预测持平；仅当前帧内条件富集度上升，joint目标总质量未全面提高。Midtrain Randomized拟合最好但训练暴露不同；静态复制揭示整图SSIM背景偏差。最终结论与后续建议见docs/VIDEO_PREDICTION_ATTENTION_7CKPT_20261108.md置顶，原协议、历史过程和不利结果均保留。未改训练/生产模型，全部本次GPU评测队列已正常退出。


## 2026-11-08T12:36:23.497968+00:00 — 用户指定历史对照的逐任务与精选视频展示

仅新增分析导出脚本/6案例图片视频/CSV与专用文档，复用已完成预测，不改训练/模型/数据。48任务域对照含最终Aug21480，60候选按输出事后选6例，固定时刻与同GT ROI、输入/噪声核对，6视频逐一解码验证通过；区分5episode任务均值和单窗口效果，保留与最终强baseline不占优的上下文，不替代原七模型整体结论。


### 2026-11-09T09:16:25.703166+00:00：ManiSkill首轮20872权重 + Guide独立续训1epoch

用户授权，为比较同一起点无Guide与Guide续训，新增train_maniskill_continue20872_grounded_1epoch配置和GPU-8A100四卡48h sbatch；保留PatchWAM/GAS mean/batch/LR/保存周期，仅开启Guide(.5/.5/ramp1000)。快照独立、旧任务不改，提交1326397，尚PENDING。配置解析/脚本语法/部署SHA通过；未GPU验收。详见docs/MANISKILL_CONTINUE20872_GROUNDING_1EPOCH_GPU8A100_20261109.md。

### 2026-11-09T10:14:04.445867+00:00：Foundation ManiSkill Guide2K预热后2epoch，单Slurm作业

用户明确授权官方Foundation＋随机Sidecar、2K全反向/WAM不更新预热，保存后weights-only重开完整2epoch，两阶段同一作业。只新增两个继承配置和顺序Slurm脚本，复用现有warmstart、Guide、skip-update与GAS mean，不改核心代码或现有作业。目标独立快照及输出，1326551/mhan0035/4GPU，提交时PENDING/Priority。两阶段Guide与PatchWAM开启；warmup2000更新，joint20872更新，保存2000/后续5000及final，weights-only。bash语法、本地/目标Hydra解析与Foundation config merge、2089主干张量结构及140新Sidecar边界通过。颜色增强语义风险和GPU首次加载/更新/闭环验收保持未决。详见docs/MANISKILL_FOUNDATION_GUIDE_WARMUP2K_JOINT2EPOCH_20261109.md。

### 2026-11-09T11:40:53.955034+00:00：新增Foundation Clean ManiSkill 1K预热＋5epoch候选替换作业

用户授权只用Clean train，Foundation＋新Sidecar，Guide/PatchWAM及全反向WAM延迟策略保持；新增两个继承配置、单Slurm顺序脚本、独立4000条Clean清单，media/numeric存在与归一化SHA校验通过。warmup1000更新，joint13025，总14025；沿用全训练norm，颜色增强语义风险未解决。先提交并验证调度顺位，不能先停旧1326551再赌队列。详见docs/MANISKILL_FOUNDATION_CLEAN_GUIDE_WARMUP1K_5EPOCH_20261109.md。

Clean ManiSkill新作业1326656提交与目标配置/reader检查通过；确认mhan0035唯一等待任务后仅取消旧1326551，保留其输出及其他作业。新GPU更新待验。调度证据见transfers/maniskill_foundation_clean_5epochs_20261109/switch_before.json。

### 2026-11-09T11:57:09.198596+00:00：用户改回Midtrain56892＋完整ManiSkill2epoch，保留可恢复状态

新增独立fullstate继承配置与Slurm脚本，沿用Guide/PatchWAM/GAS mean，取消额外WAM预热，完整train16K共20872次更新。用户明确固定每5000更新保存，故采用原训练器save_steps10000微步/save_optimizer_steps=null；保存完整state、结束保留state、只留最近1份。复用既有resume发现器和retention，不改核心逻辑；最终41744微步权重与最近40000微步state的区别已说明。目标已有指定midtrain56892及配套资产，norm兼容。将先提交/核对队列，再替换Clean1326656，旧目录保留，其他任务不动。颜色增强/旧源GAS混杂/真实保存重载待验。详见docs/MANISKILL_MIDTRAIN_GUIDE_FULLSTATE_2EPOCH_20261109.md。

### 2026-11-09T12:05:56.077400+00:00：1326656原allocation内替换待执行阶段，midtrain完整2epoch/fullstate

用户明确保住当前四卡、不重排；当前1326656仍RUNNING/gnode06 GPU0-3。仅改独立快照pending第二阶段alias及薄包装，保留原文件备份；现有Clean1K预热继续，其权重不用于第二阶段，后续从midtrain56892重新开始full16K/2epoch。Guide/PatchWAM开启、每5000optimizer更新同步weights/state、keep1、无额外WAM延迟。以旧Clean环境变量模拟验证，实际Hydra合并/reader16000及显式source/output检查通过。额外1326694作为重复实验撤销；原1320628/其他用户作业不动。CPU watcher4100457记录阶段及新四rank首更新，当前后续GPU更新尚未验。详见docs/MANISKILL_MIDTRAIN_GUIDE_FULLSTATE_2EPOCH_20261109.md。

### 2026-11-09T12:11:54.660832+00:00：按用户要求复核实际衔接入口与完整训练逻辑

已用scontrol write batch_script提取当前1326656真正执行的Slurm脚本，确认两段串行srun、第一阶段1000权重存在/大小/config检查后才进入第二段，四卡allocation不释放。运行修改后的真实train_maniskill_archive_patchwam.py入口 --cfg job --resolve（CUDA_VISIBLE_DEVICES空，CPU预检），并故意提供错误Clean权重/manifest/output环境，解析完整实际入口输出，确认源midtrain56892、完整16K、独立新输出、joint、WAM/isolation delay0、num_epochs2/max_stepsnull/stopnull、Guide/PatchWAM、global256、EA共享梯度1/无head-only或gradient-gain、每10000微步=5000更新保存fullstate、keep1及结束保留state，全部断言通过。

薄包装新增仅config-only调用时跳过训练结束retention，不影响正常训练；防止--cfg预检被当作训练完成清理。目标已有checkpointing回归22项全部通过（3.69s），涵盖原状态/归一化/恢复位置等既有行为；这不等价于本新大模型已完成真实state写出重载。最终preflight JSON确认1326656仍RUNNING/gnode06，new_stage_gpu_update_verified=false；监督继续等待真实四rank首更新。证据transfers/maniskill_midtrain_grounded_fullstate_20261109/final_preflight.json、actual_batch_script_1326656.sh、actual_entry_dryrun.stdout、checkpoint_tests.log。

### 2026-11-09T12:53:28.347573+00:00：挂接Piper完整35任务baseline2epoch，4–7卡延迟CPU预载

用户明确保留当前Sidecar训练，结束后接官方Foundation原版WAM、Piper train9566/35任务、bs64×4×acc1/global256、2epoch10976更新、ColorJitter开/PatchWAM关。新增Piper baseline配置/注册入口/shell；复用已有监督/交接，仅新增可选gpus与free阈值并保留旧默认。当前10600更新前序锁PID/startticks，10440才CPU预载，核验四rank终点/最终文件完整/进程退出后等待GPU4–7各78000MiB放行。当前CPU配置/两真实样本/Frozen shell预检通过，18项回归通过；未CPU加载全部模型、更未新GPU训练。独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_baseline/full_train_colorjitter_2epochs_20261109T125111Z，源/配置快照与hash保留。初始化/增强/数据预算混杂及GPU峰值/状态恢复未验边界保持。详见docs/PIPER_BASELINE_FULLTRAIN_2EPOCH_AFTER_TARGETED8_20261109.md。

## 2026-11-10：首次交接OOM及重试修复（2026-11-10T12:03:50.467796+00:00）

前序Sidecar正常完成21200微步/10600更新，最终文件头/长度及四rank完成验收通过，10:56:49Z结束。baseline此前10:21:40Z已CPU准备，10:56:54Z GPU门槛放行（物理4–7均80049MiB空闲），说明交接触发和提前CPU加载实际发生。10:57:10Z在DeepSpeed model.to(device)阶段OOM，无任何metrics_rank*或参数更新记录。OOM报进程自身18.32GiB、设备余量23.19MiB，另有约61GiB非本进程占用；之后GPU4–7各62361MiB占用且高利用，但容器NVML仅列705982服务，无法识别其他占用PID。实际CUDA_VISIBLE_DEVICES=4,5,6,7的设备UUID探测与物理4–7对应，未发现设备编号映射错位。外部资源竞争是当前证据支持的解释，但不能确认具体作业/进程，不终止未知任务。

此前监督对child退出只报failed并退出，未重新等待，这是接续实现的缺口。保留原train.log、handover、failed run及status.first_failure.json，失败原formal源码从记录SHA精确恢复到first_failure_source，源码哈希新旧留证。独立retry_supervisor.py复用completion_errors/same_process/retryable_oom，只在前序确实完成且本baseline从未记录optimizer更新的OOM后重试；任何非OOM错误或已有更新立即停止自动从头重启。各次attempt/spec/config/handover/runs/log独立保存，不修改bs64/acc1/256、Foundation、数据、ColorJitter、损失或保存配置。追加的每rankdevice/localrank/UUID/free记录仅用于下次放行后的定位。

新控制器2602116，helper2602119，训练launcher2602130；retry_attempts/001已开始CPU加载，待物理4–7显存达到原78000MiB门槛后进入GPU。根status.json跟随当前attempt并通过active_attempt.json提供实际metrics路径；原失败材料不覆盖。小型assert检查通过独立输出/提前预载以及有optimizer更新后禁止重启。CPU回归覆盖原handover与OOM判断，真实新GPU首步仍待。

当前已错失一次启动窗口，不能再称首次交接成功；自动重试解决退出后无人等待，但不能替所有共享GPU用户做资源独占预留，未来放行瞬间仍可能有并发抢占。下一步观察CPU ready、placement_rank*和首个真实update，不将CPU预载/门槛放行当成已训练。


### 2026-11-10T12:20:05.164576+00:00：用户授权Piper train-only RGB导出并迁移GPU-8A100 baseline

复用prepare_maniskill_rgb_train.py，新增可选--group robotwin_piper，原默认ManiSkill/count/release_kind保持。Piper只筛train/selected，固定9566条/35任务/1404781窗口，保留三路RGB压缩数据和numeric/norm，原归档不改；两/三相机导出回归覆盖无关depth/state排除与像素/数值不变。目标完整Piper baseline沿用Foundation/原版joint_self_attn/ColorJitter/无Sidecar无PatchWAM/2epoch，4×64×acc1/global256，在GPU-8A100独立Slurm，不触碰现有任务。导出与远端启动仍待验，详见docs/PIPER_RGB_TRAIN_REMOTE_BASELINE_20261110.md。

2026-11-10：用户明确要求尽快保留GPU6/7。确认每卡约80GB空闲后，预留PID2636923每卡68GiB，实际总占用约71233MiB，持续计算利用率0%。不停止其他作业。仅为显存预留，非训练。独立release_for_baseline watcher在GPU4/5各>=78000MiB且当前baseline attempt CPU ready时核对PID/startticks并TERM本预留，避免阻塞原四卡训练门槛；共享资源不保证独占。脚本/ready/pid/log在原baseline输出gpu_reservation目录。

2026-11-10：按用户要求将GPU6/7显存预留命名eval_gpu_reserve，旧2636923已退出、新PID2638109已各分配68GiB，ready/pid/log核对通过；此名称明确reserve，不表示在做评估。自动释放观察器已绑定新PID/startticks，其他训练参数/任务未变。


### 2026-11-11T11:53:12.909512+00:00：用户指定续训Piper21200的独立启动器

新增benchmarks/real_robot/piper/start_piper21200_flask.sh，精确指向targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06/checkpoint_step_21200.safetensors。复用serve_piper_flask，不改模型/训练/采样/三图与EEF20接口；加载该checkpoint目录配套config（含Guide .5/mix .5）、stats、contract/tokenizer。默认GPU0/5901，可用GPU_ID/PORT覆盖，单卡minfree0按实际分配；沿用私有token、独立逐请求记录目录piper21200_grounding_guide_flask。镜像/离线配置与当前环境保持，不下载、不终止服务、不启动机械臂。bash-n及入口--help检查；不是新模型GPU加载/HTTP验收，不声称另一台服务器已部署。旧client硬编码21952 checkpoint SHA会拒绝新服务，接入时需配套更新，启动器不修改旧客户端校验。


### 2026-11-11T12:39:33.546317+00:00：按用户要求关闭日常固定checkpoint SHA门禁

已连接ubuntu@114.214.215.88，真机及项目smooth客户端将参考SHA更新为21200的d2700d749273d2ac9ee4a0950543a24eae6b94dc9e40d71ebbe6f4c5c00ec116，并注释固定SHA相等检查，今后正常换权重不因旧21952 SHA中止。保留健康请求/HTTP错误处理/服务实际SHA记录；未更改模型/输入输出/控制。远端实际pose_tolerance已由用户改为10mm/10°，本次仅替换一条SHA检查，保留远端10/10，不用本地5/5覆盖；旧远端源码.beforе_sha_disable备份（实际文件后缀.before_sha_disable_20261111）保留。两端AST语法通过，未启动推理或任何电机操作。仅当前smooth入口关闭此门禁，旧bounded历史main不改。


### 2026-11-11T12:58:28.526789+00:00：Piper21200 OOM归因与用户授权接替单臂服务（加载中）

用户提供完整异常：T5 attention softmax分配64MiB失败，79.25GiB卡仅余59.50MiB，本服务总23.95GiB/torch23.30GiB/reserved未分配156.79MiB。是模型文本编码尚未生成action时真实显存不足，不是IK或SHA/原始action错误；其余约55GiB为其他占用，未确认归属不停止。新serve_piper_flask失败记录增加exception_type/detail/traceback，启动器把终端输出tee到SERVER_LOG；原API错误返回不变。2项HTTP无GPU测试通过，原venv缺flask时应沿用outputs/real_robot/http_deps，不改环境安装。

用户授权替换本机ManiSkill旧服务。核对PID724797/startticks1988113319/命令后TERM退出（无需KILL），wrapper724796无重启逻辑，旧日志/状态保留，5901释放。GPU1/3回收旧policy/T5；GPU0仍供RoboTwin补测23路，GPU4–7高负载及无法确认归属的显存不动。新增Piper服务可选--split-text-encoder，默认单卡保持；复用benchmarks/real_robot/maniskill_split_placement.py原helper，把BF16 T5直接CPU→可见GPU1并对输入/输出转移，其他参数GPU0。此处物理GPU1为policy、物理GPU3为T5，模型权重/config/Guide .5混合.5/归一化/三图/EEF20/10步生成保持。

监督948536/模型948538，端口5901，stage=loading；输出outputs/real_robot/piper21200_grounding_guide_flask/split_gpu1_3_20261111。已启动固定真实失败输入的两次HTTP验收等待服务，尚未通过前不声称部署完成。测试只发HTTP，不发送机器人目标；没有使能、复位、运动或失能。模型新双卡源码已通过2项HTTP路径回归。后续验证ready/newSHA/placement、完整32×20、重复一致、每步IO记录、外网37217及真机读取health。当前远端另台GPU服务47380未操作，需真机切回本服务器37217。

### 2026-11-11T13:07:34.880918+00:00：本地Piper baseline后接π0.5全局64/48/32、完整2epoch

用户授权四卡4–7连续接续，明天北京时间14点重点跟进；轻量监督2743320已实际运行。只读复用openpi现成官方JAX权重/环境/三图绝对EEF20D适配、Piper9566train精简数据，norm manifestSHA一致；不改核心训练器。全局batch候选64/48/32（每卡16/12/8），2epoch43898/58532/87798更新；只正常启动，首步前OOM才降batch，已有更新/非OOM不从头重跑。10626更新前序阈值提前params页缓存，确认四rank10976/final完整与进程退出后GPU4–7容量门槛78000MiB放行，5秒轮询，模型与JIT仍需正式GPU初始化。无新GPU测试训练，无预占新卡；当前实际状态watching_predecessor。保存原Orbax完整state/EMA最新1份。首次四卡大模型启动/吞吐/状态恢复及共享资源竞争风险未解决。详见docs/PI05_PIPER_LOCAL_AFTER_BASELINE_20261111.md。


### 2026-11-11T13:08:11.573693+00:00：本机分卡显存争用失败，改提供另一台GPU7/2启动器

本机新Piper948538于2026-11-11T13:02:01Z因真实OOM退出(returncode1)：主体放置时可见GPU0仅余267.81MiB，本进程已6.87GiB；停止ManiSkill后空出的GPU1/3在约7分钟CPU准备期间被多个外部NVML进程3512447/3513172/3517949等占用，NVML PID不在本容器可见进程表，未确认归属、未终止。不是初始释放未生效；初始释放后GPU1/3曾有23167/19813MiB可用，失败后仅约7/5GiB。本机5901目前无服务；旧ManiSkill已停，不声称Piper已完成替换。原失败日志保留，HTTP等待测试已终止，0模型轨迹执行。

用户明确保留GPU0补测；未停止补测或新增占用。为避免CPU准备后再次空间不足，新增可选--wait-for-capacity：CPU权重准备完成后按目标dtype逐参数统计主体/T5各自大小，加每卡2GiB运行余量，复用现有wait_for_capacity等待，才开始放置；不会反复加载权重。该等待功能仅部署层、默认不启用，不改模型数学。随后用户转为要求另一台机器物理GPU7放主体、GPU2放T5，故本机等待版监督只准备文件、没有启动，不存在自动恢复5901的新任务。

新增start_piper21200_split_flask.sh，默认MODEL_GPU_ID7/TEXT_GPU_ID2，导出CUDA_VISIBLE_DEVICES7,2，调用原启动器--split-text-encoder --wait-for-capacity；前者在进程内逻辑cuda0，后者cuda1。单卡脚本保留；新脚本bash语法和--help检查，不加载模型或发送动作。2项HTTP无GPU回归此前已过，本次GPU7/2实际验收由用户启动后进行，不把旧ManiSkill分卡成功当新Piper新设备对照。SERVER_LOG及逐请求error.json已保存完整堆栈，需新进程生效。

### 2026-11-11T13:17:14.775087+00:00：π0.5独立梯度累积适配，用户要求有效batch256

按用户每卡16×4卡×acc4，新增独立NNX/JAX scan梯度累积函数与entry，不改官方train.py或既有远端入口；loss/grads平均后一次clip/AdamW/LR/EMA/step，保留TrainState/Orbax格式。OOM首步前fallback每卡8acc8仍256，去掉不能整除的48。2epoch10974 optimizer更新，尾部drop_last与WAM补齐10976差异保留。暂停的只有无GPU等待监督，原baseline不动。新增小模型CPU与四虚拟device数值测试，不运行大模型短测；检查完成后恢复等待。真实GPU显存、吞吐、完整state恢复待验。见docs/PI05_PIPER_LOCAL_AFTER_BASELINE_20261111.md。

2026-11-11：π0.5有效batch256累积适配最终CPU检查完成：单设备5项与四虚拟CPU设备6项通过（四设备包含scan微批分片/全批梯度数值一致），入口参数转发断言通过。新等待监督2746084已恢复，实际状态watching_predecessor，baseline2602130仍运行。首选每卡16×4×acc4；首步前OOM fallback每卡8×4×acc8，有效batch始终256，2epoch10974 optimizer更新，裁剪/EMA/LR/保存均按macro计数。实际模型四A100显存、JIT、吞吐与真实Orbax恢复仍待，不能用CPU小模型检查替代。证据accumulation_tests.log、accumulation_four_cpu_tests.log、preflight.json及状态。


### 2026-11-11T15:05:12.533394+00:00：Kai0式滚动融合适配完成（未运动验收）

用户先要求研究Kai0平滑，明确允许滚动融合覆盖旧chunk剩余动作，并要求先备份再改。已在任何新平滑代码修改前建立benchmarks/real_robot/piper/backups/before_rolling_20261111T144126Z及真机~/client_repo/backups/同名目录，含当前server/model源码、checkpoint config、实际真机client及URDF，双SHA清单验证；不复制权重和token，旧live client SHA与备份一致。

从真机当前日志确认根因之一：最近35.27秒146次二值暂停/继续，计划加速度99.52°/s²而下发命令差分峰值1000.61°/s²（不是电机实测加速度）；chunk停稳后到新轨迹ready另约2.8–3.5秒。不是仅仅control_hz太低；控制节拍中位33.35ms。原目录混入26次启动，原图/action被同名覆盖；最后3请求按record_id和state/rawaction精确配对，不能把旧轮次当前文件当一一对应。任务Place the mouse onto Cyan mat.，原始左EEF相邻步最大30.7–39.6mm，模型/场景/目标理解问题仍未排除。

新增独立agilex_inference_openwam_temporal.py与rolling_trajectory.py，不覆盖baseline、不改Kai0/model/server。推理与spawn IK持续并行；在关节14维上旧未来轨迹与新轨迹以五次权重融合，按已执行路径秒数对齐延迟；夹爪/双臂共同时间轴。跟随门控改两级低通路径速率，避免二值冻结。分配动态余量：规划V*.6/A*.35/J*.35，融合验V*.8/A*.5/J*.5及笛卡尔限速，窗口默认1.5s不可行则加长，仍不可行保留旧轨迹并记录；不强行瞬跳，不自动失能。默认30Hz/action5Hz/SDK15%，pose精度10mm/10°保持现场设置；可mode full_chunk保留32步但用新平滑时钟，原脚本仍完整保留。完整32原始输出不修改，滚动执行本来允许部分覆盖，用户已明确授权。固定checkpoint SHA仍不拦截，只验20维/32步协议并记录身份。

最终22项CPU回归通过（16.28秒）；三组实际state20位级一致、rawactions不改，32行IK规划通过；两个保存chunk边界融合通过，各约3.1ms。相同保存参考/记录lag扰动回放，命令加速度峰值1000.61→110.93、P99 859.09→89.61°/s²；这是固定信号离线对照，不是闭环任务或实际电机效果。真机禁止全部运动/使能/失能API的guarded shadow通过95观测/29.54Hz/max年龄.19234秒，完整32步规划，无电机控制调用。当前未执行新版运动、复位或失能；下一次运动仍需用户新确认。

用户关心server差异：查Kai0 serve_policy/WebSocket包装器只转发policy.infer，主要平滑在client；Kai0是14维joint/50步/224CHW，不能复制其输入预处理/固定夹爪偏移到OpenWAM的EEF20/32步/384x320三图；当前训练输入/归一化/实测q→simFK/图像颜色和相机布局保持。旧Broken pipe日志无堆栈，可能人工终端中断但未唯一归因，不吞掉中断继续运动。详细文档docs/PIPER_KAI0_ROLLING_SMOOTHING_AUDIT_20261111.md，证据outputs/real_robot/piper_smoothing_audit_20261111，启动与回退RUN_PIPER_TEMPORAL.md，已同步真机。延迟裁剪基于规划时钟仍属控制近似、动态跟随/接触/对象目标与实际成功率待现场验收。

### 2026-11-11T15:11:32.729239+00:00：π0.5提前加载进程＋OOM显存回收保护

用户要求前序快结束时即启动π加载，监控加载过程；OOM掉进程后先占回空闲GPU显存，再加载小微批。更新的只有待启动本地π监督与独立train_accum入口；原baseline2602130继续运行，无提前中断。新监督PID2753949。

前序达到10626更新时，立即启动真实π训练入口与保护辅助进程：入口先只用stdlib顺序预热官方params文件到页缓存，等待前序完成标记；保护进程预先import torch但不调用CUDA。基线最终10976四rank/保存标记/文件长度/launcher退出验收后，等四卡容量够，保护进程立即持有当前可用显存并留每卡4GiB用于框架上下文；才发前序完成门槛让π加载框架、用原restore_params(...restore_type=np.ndarray)把官方51张量解析到CPU。hook缓存这棵树供正式weight_loader同路径np读取复用，不二次磁盘恢复，不改数值；测试校验对象恒等/只调用一次原restore。

CPU权重ready后，监督要求保护释放并收到确认，再放行π正式GPU模型/优化器/JIT。模型GPU阶段每秒检查进程/训练loss日志，首次更新前OOM才自动每卡16acc4→每卡8acc8，effective256/10974预算不变；观察到OOM退出后先令预载好的保护进程回收当时可用显存，再启动小微批的pagecache/CPU准备。已有更新后OOM不从头重启，保存状态并保持回收的显存等待人工恢复；非OOM不以缩batch掩盖，释放自有保护并报错。

保护只分配实际空闲显存，保留4GiB余量，不结束他人作业、不声称资源独占。guard PID/status/command按sequence确认，CPU加载页缓存/cpu_weights_ready/gpu_release/launch/exit日志按候选目录独立。原state恢复与EMA/clip/gradient平均规则不改。初始完整权重CPU解析是前序结束后在保护下进行，结束前仅页缓存预加载，不能把它误称已经构造GPU模型；首次JIT必须留到正式启动。

3项无GPU检查通过：保护CUDA不提前触碰/hold-release-stop；真实hook对象一致且不重复restore；完整模拟控制器OOM路径中顺序为launch16/hold/release/OOM-hold/launch8/hold/release/stop。6项gradient/四虚拟CPU设备回归此前通过。没有额外大模型短测。实际保护与π在四A100共处、13.4GBCPU树真实预载及GPU峰值/JIT/恢复仍待生产验收。共享竞争可能发生在释放与模型分配的短窗口，无法通过普通进程保证绝不被占。


### 2026-11-12T03:10:23.069556+00:00：Piper21200对21952原始动作误差诊断启动

用户要求参考旧Piper分析判断额外10epoch效果。新增独立outputs/analysis/piper21200_vs21952_20261112，复用原10轨迹80窗，并补全8目标task各一条train和val×8窗，共208分组case/192独立window（16历史/target train重复，分组不混合）。原80输入像素SHA/state/prompt/GT完全匹配旧审计；validation family与全部原/新train无交集，目标train在实际targeted8 manifest；24episode reader归一化/图像/标签检查通过。当前47380health核验21200正确SHA、7/2分卡、10步/BF16/no compile/cache。已有两种模型stats SHA一致。

独立进程1004958/physicalGPU2,1顺序比较21952与21200同硬件/同当前源码/相同32步输入，不替换live服务、不发真机动作；CPU加载后容量不足等待，不终止其他任务或占GPU0/3/4–7。另live47380做16窗输入/输出匹配验收，不改server。先记录误差/高频/静止臂/旋转/夹爪与主臂，待结果不预判训练是否不足；不把train拟合当SR。Guide/GAS/数据任务与额外10epoch同时变化，非epoch单因素；每任务仅一条train/val、重叠窗统计需按task/episode解释。方案及风险详见docs/PIPER21200_VS21952_ACTION_ERROR_20261112.md。


### 2026-11-12T03:38:33.543602+00:00：Piper21200额外10epoch原始action误差诊断完成

复用11月5日Piper同协议，21952/21200同设备physicalGPU2主体/1 T5各208分组窗口，192不同window/24轨迹；原80输入/预测逐位重现，指标差0。八任务train/val各64，val family与已知本地原/新train分离，16重复窗口分组不混合。主臂XYZ train10.902→7.749mm（−28.9%），val14.085→13.389（−4.94%，6/8改善）；val高频误差1.938→1.830（−5.6%），但原预测二阶差分6.433→6.483未下降。验证XYZ task-cluster95%CI[−2.244,+1.186]mm含0，不能称稳健泛化增益。历史非目标8任务主臂XYZ12.100→45.568mm（+276.6%，8/8退化），支持抽样任务遗忘/专化。

47380正确21200 SHA/Full10，实际64val逐图/prompt/归一化state审计通过，主臂XYZ13.417、高频1.822；place_container_plate改善37.67%，shake_bottle恶化47.07%，与受控结论一致。local/live64输出非逐位相同，XYZ差RMS均值1.518/最大1.904mm，原因尚未唯一定位；聚合XYZ仅差.029mm。总72不同HTTP请求，无机器人运动/电源/使能操作，不改部署服务。临时GPU分析worker完成退出，没有停止其他任务。

结论：训练拟合明显提高，验证收益有限且不均，未解决抖动，不能简单继续加epoch作为已证实解法；Guide/GAS/任务数据/optimizer/epoch混杂，不能epoch单因素归因。每任务/split仅一episode及重叠窗；离线预测误差非闭环成功率。8段视频为专家画面+GT/两模型轨迹曲线，不是physics rollout。建议多验证episode和八任务闭环对照、按验证选中间ckpt，能力保持需原任务混合回放对照。详见docs/PIPER21200_VS21952_ACTION_ERROR_20261112.md；证据outputs/analysis/piper21200_vs21952_20261112。

### 2026-11-12T04:02:13.976136+00:00：π0.5保持有效256的有限微批吞吐比较（用户授权）

用户希望bs16可运行且余量大时，增微批/降acc并尽量连续占用GPU。采用同一π进程的局部host包装，新增examples/openwam/microbatch_tuning.py；仅通过official entry模块的jax代理截获对应train_step的JIT，初始化/其他jit调用及全局jax模块不改变，原upstream源码不改。当前主baseline继续，不额外加载第二套完整训练。

先16/acc4正常更新；首5次热身后同步计时10次完整optimizer更新，得到中位数。若显存足够安全容纳一份当前模型/optimizer/EMA状态副本并另留8GiB，尝试32/acc2，再64/acc1；若初始fallback8/acc8，则可先试16。容量看物理空闲和本JAX进程已知可复用pool（runtime未提供counter时贡献0），不足则跳过，不宣称已测出硬件极限。

候选用逐叶copy并逐设备buffer pointer核验与原状态完全不别名，再按原donate_argnums执行候选一步。成功且loss/grad_norm/param_norm有限才提交结果，这一步就是下一次正式更新，不额外重复样本或计数。原状态保留直到候选异步计算全部block_until_ready成功；候选OOM或其他检查失败，记录具体异常，丢弃副本，继续原训练函数与原模型/optimizer/EMA，不回滚已完成更新、不从Foundation重启。只在可恢复的JAX异常范围内保证该逻辑；进程级/驱动级致命故障仍交原父监督处理，不能承诺硬件故障下不丢未保存更新。

每候选5次热身/10次稳定计时，最终保留实测中位更新耗时最短的compiled函数；较慢配置只切回原函数，模型/优化器状态继续保持最新。全部global256/2epoch10974宏更新、LR/EMA/5K保存预算不变。调节累积改变FM随机键分组，因此不声称与固定微批逐位同随机轨迹，但没有增加或丢弃已提交宏更新。结束后取消逐步同步计时，只保留普通训练调用。编译和副本复制阶段仍持有原模型与状态，显存不会因候选准备主动清空；也不因此保证计算util一直100%。

实际状态写stage_pergpu*/microbatch_tuning.json，父监督读取active_accumulation回报真实perGPU微批，避免launch初始16被误当最终值。等候中的监督已暂时停下修改环境，当前无π模型启动；原baseline2602130仍正常，检查完成即恢复等待。CPU测试覆盖真实donation副本安全、连续参数/Adam/EMA/step、模拟副本已删除的OOM回退、余量不足跳过、局部JIT代理，结果另行记录。原共享资源竞争、JAX大模型首步/峰值及真实恢复未验事项保留。详见docs/PI05_PIPER_LOCAL_AFTER_BASELINE_20261111.md。

2026-11-12：微批调优检查完成：4项CPU真实donation/参数-Adam-EMA连续性/候选副本被删除后OOM恢复/低余量跳过/局部jit代理检查通过（4tests，103.5s）；3项显存保护/CPU预载/完整模拟OOM衔接回归仍通过。初次测试在EMA与参数共享buffer的非生产初始fixture上触发重复donation，修正fixture为独立EMA buffer后复验通过，未操作任何实际GPU或生产模型。新监督2779533恢复watching_predecessor，原baseline2602130仍运行。实际微批变更会写microbatch_tuning.json且父状态读取真实acc/每卡微批；GPU吞吐/峰值/候选OOM可恢复性尚待正式启动验证，不能声称已找到最快batch。

### 2026-11-12T07:12:29.407275+00:00：纠正π初始化OOM归因与过早放卡，恢复16/acc4等待

用户指出已有四A100、两视角π0.5 global64/acc1训练成功，要求核对。查原source：模型init_train_state只接受config/rng/mesh，内层init参数为rng/partial_params；未执行batch的forward或gradient。Piper与单臂都使用同Pi0Config(pi05=True,action_horizon32)、原32D动作padding，因此当前初始化错误不能据此归因三相机或每卡16激活。16/acc4在06:33:50Z失败，08/acc8又于07:05:17Z在同init函数申请1207959552 bytes失败，均零正式更新，盲目缩微批没有解决定位。

07:02实查物理4–7各约63200MiB/high util，但π2790513仅424/416/416/416MiB、保护2784736仅414MiB/卡，两者之外约62GB占用未识别。原保护06:23:31释放后，π仍需约10分钟取首batch/trace，造成无自身显存保障窗口；确有严重非本π/保护占用足以使18GB剩余容量无法容纳初始化，不认定是模型不支持4卡。首次16失败的精确外部PID/时序仍不完整，不能唯一归因该次全部峰值。

此前“保住四卡”说法不准确：当前只能保护每卡约14.97GB余量，另约62GB仍由未识别占用持有，不能称四卡独占。两个π失败进程/父监督已自行退出；未对他人发信号。原保护继续hold，无释放，旧输出和日志保留。

修正为独立输出/remote-home/jinminghao/OpenWAM/outputs/pi05_piper/jax_reservation_fix_20261112T070741Z，复用现有保护PID2784736/startticks，避免释放它占有的余量；新监督2799287/新预载2799288，状态waiting_for_four_gpu_capacity。每秒容量检查与增量hold，只有可用＋自有保护>=78000MiB/卡才进入交接。仍从官方pi05_base开始每卡16/acc4/global256，完整Piper9566train/2epoch10974更新，Guide/PatchWAM无，旧稳定梯度累积数学及有限16→32→64吞吐调优不改。

关键变化仅allocator/时序：新运行XLA_PYTHON_CLIENT_PREALLOCATE=true、XLA_CLIENT_MEM_FRACTION=.95（安装的jaxlib0.5.3实际parser支持该新变量，清除旧alias避免冲突）。预载进程在保护下完成framework imports，写backend_ready后等父进程释放保护；放行后立即jax.devices('gpu')＋逐卡scalar device_put，优先建立JAX自己的95% pool，写jax_allocator_ready含四device memory_stats，再恢复CPU NumPy权重树/首batch/初始化。慢CPU和数据阶段显存由真正JAX进程持有，不再先全释放、等待多分钟才分配模型；原CPU weight复用hook保留。该设置改变显存分配/上限，不改权重dtype、loss、optimizer或模型分片数学。参考官方JAX显存说明：https://docs.jax.dev/en/latest/gpu_memory_allocation.html 。

现在仅在日志已出现Initialized train state后、首次更新前OOM才减微批；初始化/allocator OOM保留现场和显存，不再用降batch掩盖。新状态回报allocator/CPU恢复阶段；新7项无GPU测试通过，覆盖先JAX池再restore、旧模式兼容、复用旧guard、不在init OOM时降batch、梯度阶段OOM先hold再小批。真实95%池建立/四A100初始化和首更新尚未验。当前仍有约62GB占用，不能立即开训；共享抢占短窗口与95% pool剩余CUDA库空间是否充分需实际验收，不宣称已修好全程GPU训练。


### 2026-11-12T13:13:57.388134+00:00：按实际 MoT 计算顺序修正 Overleaf 图与实现说明

原因：用户指出旧图的 Video→Sidecar→Action 表达容易掩盖原有 MoT 主路。只读逐层审计确认：30 层独立专家 QKV→共享 masked SDPA→各自 post-half；Sidecar 在零基 7/15/23 完整层后读 current-prefix 并额外残差写 Action。
变更：papers/relac_cvpr2027 内新增 implementation_audit_20261112（3430 英文词、三张矢量图、23 份原样 Python、9 份配置、SHA/AST 索引）、独立 Overleaf 技术说明入口，并同步论文主图/图注/方法解释。旧图和对应段落已保存；没有修改模型、训练、数据或部署逻辑，没有操作 GPU/作业。
验证：源副本哈希、真实 mask CPU 检查、调用顺序、配置维度与字数均通过；技术说明 11 页、论文正文 8 页加参考 1 页；LaTeX 无 overfull/缺失引用；CVPR 样式原文件哈希不变。实验表仍保留 11 月 5 日快照，不能解释为本次更新了性能结果。

## 2026-11-12 UTC — Preserve Slurm1331386; π0.5 Piper16/acc4/global256

用户最终要求保留1331386且仍跑π0.5，撤回中途Sidecar1epoch提议；未部署Sidecar切换。修改位于兄弟openpi的独立examples/openwam入口，只对待启动job1331386路由既有gradient-averaging adapter，4卡每卡16/acc4/global256、完整Piper2epoch10974updates；原默认入口/上游训练器/本OpenWAM模型与所有既有训练不改。源码先本地、备份、数值/分片/配方CPU检查，再SHA部署、目标真实entry dry-run。激活前后jobID/SubmitTime/Priority/resources与存储batch脚本相同，无取消/重排/重提。详见docs/PI05_PIPER_REMOTE_MHAN0035_20261111.md及openpi/MODIFICATION_LOG.md；GPU训练仍待分配。

## 2026-11-12 UTC — Launch existing Pi05 recipe inside allocated1335509

用户授权在GPU-8A100现有36h四卡调试分配内正式启动Piper2epoch，要求最新完整训练state；新增本地后上传的单一launch shell，复用OpenPI既有acc4实现/原生Orbax，不改OpenWAM模型/训练逻辑。JAX allocator.95局部配置，原始排队1331386等均保留。已真实GPU初始化/首更新/连续29更新及99–100%利用率确认；CPU原生state往返通过，正式大模型state首存尚待。完整设置/证据/恢复脚本/时限风险记录docs/PI05_PIPER_GPU8A100_JOB1335509_20261112.md与兄弟openpi/MODIFICATION_LOG.md。


## 2026-11-12T19:32:26.954973+00:00: Piper midtrain Sidecar 1epoch预载与GPU6/7释放
用户授权替换本地排队Pi05为midtrain56892初始化的Sidecar完整Piper训练1epoch，PatchWAM和Grounding Guide开启；9566轨迹35任务1404781窗口，perGPU32×4×acc2=256，5488optimizer updates/10976微步。权重初始化而非恢复旧优化器，不重复2K WAM延迟更新。沿用梯度平均修复，5000更新保存权重及完整state、保留最近1份，最终另存权重。配置configs/train_piper_midtrain_grounded_patchwam_1epoch.yaml；独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/midtrain_grounded_patchwam_1epoch_20261112T192324Z。
最新用户要求优先让其他训练完成，因此已释放旧guard在GPU6/7各15487860736字节，并停止旧guard2784736；替代guard只在GPU4/5预留、6/7预留0，实测空闲约15209/15213MiB，未停止其他作业。新controller 2935461仅先CPU构建/权重和数据索引加载，Accelerator可能产生少量CUDA通信上下文；CPU ready后仍等95秒通知及全部四卡容量足够才搬模型上GPU。尚无真实optimizer update，不承诺无等待或独占。
源权重header/长度、norm一致及base/clutter真实样本PatchWAM已核查；3项监督流程mock测试另有test_queue.py。不改模型/数据数学。既有跨实验初始化、增强、GAS及少量CUDA上下文/显存竞争风险保留，启动不等于性能收益。

## 2026-11-12 UTC — Queue1336778 standard Pi05 ManiSkill, retain editable allocation

按用户要求保留GPU-8A100原48h job1336778与排队身份，用登录侧等待器在分配后启动标准Pi05 ManiSkill2epoch，原batch独立sleep不改，便于之后只停训练step改bs/resume。复用兄弟openpi通用累积入口，增加embodiment选择/微批CLI/独立attempt日志和完整state恢复检查，默认Piper命令未变；模型/损失/梯度数学不改。目标CPU原生数据与两worker管道/参数及缺state拒绝通过，7项配方/模拟派发检查通过；未实际GPU训练ManiSkill。具体设置和重启命令见docs/PI05_MANISKILL_GPU8A100_JOB1336778_20261112.md及openpi/MODIFICATION_LOG.md。

## 2026-11-12 UTC — Repurpose pending mhan0035 job1331386 as full Piper Sidecar1epoch

用户最新明确将更早mhan0035 job1331386从π0.5改为midtrain56892→完整Piper35任务9566条、5488updates/1epoch、Guide+PatchWAM，主干delay/isolation/额外WAM ramp全部0，并保留分配后改程序/重启能力。只新增继承配置、启动脚本、独立slot和仅job1331386批阶段的OpenPI源环境分派；不改模型/训练数学，GAS平均修复沿用。隔离快照复用已审基础code再叠新配置，原job/资源/存储sbatch不动。slot处理单个训练step结束后保持sleep allocation，直到原72h到期或用户取消。相关π0.5任务不改；详见docs/PIPER_MIDTRAIN_GUIDE_1EPOCH_JOB1331386_20261112.md。GPU首更新待分配后验证。


## 2026-11-13T02:52:26.499677+00:00：本地Piper改为无GPU预留等待
用户要求释放剩余两卡占用并等四卡空闲再启动。已只停止本run CPU预载torchrun/各rank及自有guard，释放GPU4/5预留和四卡CUDA上下文，保留源码、配置、日志与CPU页缓存，不影响其他进程。监督3018433仅CPU轮询GPU4–7，每卡空闲≥78000MiB才发起下次独立attempt；不再预留/抢占显存，训练配方与数据不改。此前预载optimizer0，不丢训练进度。此策略可能在加载期间被其他作业先用卡，无法保证独占或零启动等待，正式训练待验。

## 2026-11-13T08:22Z：1331386 Piper完成后接标准π0.5 ManiSkill2epoch

用户授权在当前72h allocation内顺序接训，不重启Piper、不改模型/损失/数据。运行中的slot已经启动，因此新增独立登录节点watcher，复用已验Pi05 ManiSkill launch与累积入口；每60秒等job RUNNING及Piper default_exit_code=0、该实际run最终checkpoint_step_10976存在且大小合理，再发起不带overlap的4GPU/24CPU srun。Piper失败/最终权重缺失/分配结束则报错并不自动换实验；正常Pi05退出后原batch继续等待至原deadline。使用flock防止同监督并发启动。

官方pi05_base全参→ManiSkill train16K/2671589窗，标准Pi05不带Sidecar/Guide/PatchWAM；4×16×acc4/global256、FSDP4/BF16、20870更新、LR2.5e-5/1000warmup/cosine2.5e-6、EMA.999，沿用梯度平均。原生Orbax每5000更新及最终保存train_state/params/assets，keep1/keep_period=None。新实验maniskill_2epoch_job1331386_effective256。resume必须有finalized完整state；仅恢复优化器/Adam计数/EMA/模型/step，不承诺DataLoader/RNG逐样本连续；未保存的更新无法恢复。

本地及目标ready/失败/缺最终权重/只启动一次模拟通过，目标真实入口--check-only确认16K/20870/16acc4及路径，包SHA24ee53561bf8f9077700ad37cf48ef057d9cf47b9587216ce5c8bc6da6e62010一致。08:22:13UTC激活watcher2047923，存活且Waiting for Piper。原重复ManiSkill排队1336778挂起JobHeldUser，并仅停止已确认cmdline的watcher3612399；作业号保留，未取消。1334951继续hold，1335509不改。当前quota688GB/1024GB，未来state/权重保存峰值需观察，未删除任何旧产物。

新增文件先落本地openpi/setup_reports/job1331386_maniskill_after_piper_20261113/{launch.sh,watch.py,test_watch.py,install_remote.py}再SFTP至同相对路径；remote_activation.json留存。监督依赖登录节点存活，节点重启后需重新启动watch.py；正常SSH断开不影响detached进程。真实ManiSkill GPU模型初始化、吞吐、最终完整state及闭环效果仍待Piper结束后验证。72h时限从原分配开始继续计时，不会重置。详见docs/PI05_MANISKILL_AFTER_PIPER_JOB1331386_20261113.md。

## 2026-11-13：三任务ManiSkill初始化消融，复用1336778（部署中）

用户授权恢复此前GPU-8A100挂起1336778，原48h改60h，同一四卡分配顺序训练两组各2epoch：Foundation→Clean Sidecar1K权重 vs 多仿真midtrain56892。远端扫描包含outputs/maniskill_sidecar、checkpoints、transfers与ckpts；Foundation2K实验仅剩日志，无可加载权重；Clean1K备份存在，24,862,363,126bytes及自身config/tokenizer/norm/contract齐备，已在此前回传中SHA双端核验，不重复上传大文件。

增量配置train_maniskill_three_task_init_ablation_2epochs，复用既有四卡GAS mean修复/Sidecar架构/Guide.5、mix.5、ramp1000/PatchWAM与LR1e-4、Sidecar5e-5/cosine5%warmup；同bs32acc2/global256、seed42。两组fresh optimizer/scheduler/counters，不重复WAM冻结预热；同100步WAM过渡（沿用41744配方）。唯一计划差异为初始权重及输出路径。通过既有manifest过滤构造pick_cube/pull_cube/push_cube train6000，不复制RGB/numeric，不纳val/test，保留全部训练域及原train-only norm：913391原始窗口补齐913408，每组7136updates/14272micro。每5000更新完整state、保留最近1份及最终权重；输出隔离。原数据与默认配置不改。

修改范围：新增configs/train_maniskill_three_task_init_ablation_2epochs.yaml、scripts/prepare_maniskill_three_task_manifest.py、scripts/cluster/launch_maniskill_three_task_ablation.sh、scripts/cluster/maniskill_three_task_ablation_job1336778.py和tests/test_maniskill_three_task_ablation.py。准备文件先本地，再部署独立.experiments/maniskill_three_task_init_ablation_20261113；无模型核心改动。3项测试确认精确任务/train筛选/统计保持、两组先后顺序、第一组失败不跑第二组，shell语法通过。新watcher复用原sleep batch，每60秒等分配；通过远端数据/入口预检后才release，不另提job、不取消原job，其他训练不动。

解释与风险：此对照比较两个已有初始化流程，Foundation组额外经过Clean1K Sidecar预热，midtrain也有其自身训练历史，不是只改变单一数据变量的严格因果结论。按上一轮77.4h×子集窗口比例估计每组26.5h、总53h，60h约7h余量，不保证吞吐不变。当前远端quota563/1024GB，完整state写入峰值仍需观察，不清理用户产物。普通训练step退出后原batch保留分配至时限；登录节点重启会丢失后台watcher，真实GPU与完整状态恢复待验。实际激活与队列证据后续记录在专门实验文档。

## 已完成部署：2026-11-13T09:57:59UTC

远端READY与实际两种launch --cfg job --resolve均通过；6000条/913391原始/913408补齐/7136updates/14272micro、18个任务×域真实video/action80/EA130窗口、仅前10个action有效、两来源140Sidecar张量及norm一致、合并后架构字典相同、无额外WAM/隔离冻结、GAS mean源码存在均通过。源1K实际最后micro2000/opt1000。2K目录仅达到383optimizer，未保存权重；原1K目录权重已清理，但export备份仍完整，自身配套齐全。不存在把2K配置目录当作2K模型的情况。

已将原1336778 TimeLimit改2-12:00:00（60h）、JobName ms-init3task-pair并release，PENDING等待调度。JobId/SubmitTime/TRES/Partition/Command及原batch脚本字节前后相同，无取消或新sbatch；因解除hold，Priority/EligibleTime由Slurm重新计算，不承诺原优先级不变。后台watcher3433870已存活，状态Waiting for allocation。获卡同allocation先foundation_warmup1k，成功且14272权重存在才启动midtrain56892；两组结束或普通失败后原sleep batch继续保留资源至时限。当前尚无两组GPU更新，不称实验已训练。

激活证据本地outputs/transfers/maniskill_three_task_init_ablation_20261113/remote_activation.json；目标同目录activation.json、READY.json、两组实际入口yaml及warmup_scan.json。package SHA256=7f76334fd47b747385ca6e593ba6d25247f80ddf407ebbe96ca3337dd2cc2972。新代码未修改任何既有模型/训练器/reader逻辑，只新增配置/子集清单/launch及队列监督。

## 2026-11-13：三任务消融转到mhan0035原1334951（部署中）

用户明确要求挂起GPU-8A100的1336778，把完全相同两组串行消融转到原mhan0035挂起的1334951并恢复排队；沿用刚确认的60h、4GPU/24CPU/240G。训练来源/6000条三任务/7136updates每组/Guide/PatchWAM/梯度平均/LR/seed/state策略均不变，复用同一冻结代码与数据，不重新上传大权重。

最小修改共享队列监督：增加OPENWAM_ABLATION_JOB_ID环境选择，默认1336778保持原行为，目标指定1334951，输出自动独立three_task_init_ablation_job1334951；未复制第二套训练逻辑。4项测试通过，新增环境选择/输出隔离测试，其余筛选、先后和失败阻断不变。部署先确认两job均PENDING，再hold旧job并仅停止cmdline已核实的旧watcher3433870；新job两种真实入口配置检查通过才启动新监督并release。保留新job原ID/SubmitTime/TRES/Partition/Command/存储batch，时限由72h降为用户指定60h。解除hold会重新计算Priority/EligibleTime，不承诺保留旧排队顺位。

未改动正在训练的1331386、其后续π0.5计划或1335509；原sleep allocation结构保留，正常训练step退出后可换程序至原deadline。正式新job GPU启动/吞吐、60h是否足够、state峰值和恢复仍待实际运行；登录节点后台监督仍有重启丢失边界。源1K额外Clean预热与midtrain历史不同的解释限制不变。激活证明后续附在原专门实验文档。

## 已完成迁移：2026-11-13T10:08:33UTC

1336778在确认PENDING后已hold为JobHeldUser，已核实cmdline后仅终止旧队列watcher3433870，没有停止任何训练或取消job。目标1334951保留原mhan0035/4GPU24CPU240G/SubmitTime2026-11-12T12:08:02/Command/存储batch字节，TimeLimit设置60h（2-12），改名ms-init3task-pair，已release/PENDING。新监督3574766带OPENWAM_ABLATION_JOB_ID=1334951，已确认存活并等待分配。目标两来源真实--cfg入口验证输出目录含新job号、2epoch/acc2/主干预热0；4项测试通过。训练数学、源模型和数据均未改变，无新GPU验收。

激活证据：outputs/transfers/maniskill_three_task_move_job1334951_20261113/remote_activation.json；目标同名transfers目录activation.json及前后job/batch。package SHA2b6e8ac1b5bd7f0664b78d06f6651517c943df8b1d067d738c161c1814def038。旧1336778仍保留作业号但不会自动获卡开训，之后release前须明确是否恢复监督，避免重复实验。新job的排队优先级随解除hold重新计算，不以较早SubmitTime保证更早开训。

当前有效输出/日志：远端OpenWAM/outputs/maniskill_sidecar/three_task_init_ablation_job1334951/，内watcher.log/watcher.pid以及foundation_warmup1k.log、midtrain56892.log和各组runs/<timestamp>。旧1336778路径仅历史，后续训练与回传以1334951为准。若手动恢复，原文中的--jobid与路径应使用1334951；launcher和两种stage参数不变。

## 2026-11-13：1335509 π0.5后接Sidecar A100测速与pull_cube+push_cube1epoch（部署中）

用户明确要求充分利用当前36h四卡allocation：原π0.5完全结束后先测我们完整Grounding Guide Sidecar最快推理，再从midtrain56892在pull_cube+push_cube完整train4000上训1epoch（用户撤回pick_cube）。原1334951三任务双初始化2epoch消融保持，1331386当前Piper/之后Pi05 ManiSkill不动。新subset仅同目录manifest引用既有RGB/numeric和原train-only归一化，不新增大数据，661355窗口补齐661504=2584optimizer/5168micro；同Guide/PatchWAM、修复GASmean、bs32acc2/global256、fresh optimizer/scheduler，主干延迟0；沿用LR1e-4/sidecar5e-5/cosine5%warmup/100step WAM过渡。每1000更新保存完整state、keep1及最终权重（因本轮不足5K需有中间恢复点），最近state预计micro4000，最终5168非最终fullstate。不承诺跨修改bs/acc逐样本恢复。

测速使用远端Foundation→Clean1K Guide Sidecar自包含权重（用户允许任意同结构训练起点），完整三tap读/写、Guide强度.5实际probe，BF16/单A10080G/batch1/32action，实际pull/push RGB画布与当前proprio，不喂辅助真值，不使用Pi05结构。保留真实10steps无velocity cache主指标及cache.99max3近似指标；另列20/5/3/1去噪和prompt cache冷热，少步精度未知不能当同质量提升。测试Eager/既有FFN/Sidecar compile/整forward reduce-overhead，CPU建模并发最多2个以适配240G内存、四卡分配内各策略独立进程；总20分钟上限，包括初始化/编译，已完成trial随时落盘。超时会停止本次worker及子进程，随后接训；失败原因真实保存，最快值仅限本次实际测得，并非理论极限。计时CUDA同步，包含engine完整generate/文本/VAE/去噪/CPU动作，不含相机IO/网络/图像解码。32/秒是chunk摊销动作数，不是闭环反馈频率。

新增benchmark_sidecar_a100.py、job1335509_speed_then_pull_push.py、launch_maniskill_pull_push_job1335509.sh、train_maniskill_pull_push_midtrain_1epoch配置与2项接续mock测试，通过Pi05失败不启动与测速失败仍接训练。原模型/训练器不改，代码新增后部署独立.experiments/sidecar_speed_then_pull_push_20261113。目标deadline北京时间11-14 12:05:36不变；预计训练9.5h，Pi05约01:35结束，余量紧，初始化/编译/保存/吞吐波动可能导致未完成，不能为利用时间牺牲正常checkpoint。真实GPU测速、最快数值、该两任务首更新与完整恢复仍待执行。

π0.5 10000评估权重已远端hardlink固定并SHA清单完成，源71文件约12.46GB，按用户请求SFTP回传outputs/1113-pi05-piper/10000，CPUrestore后发布STEP10000_CHECKPOINT.json；不使用最终LATEST指针。为避免同一SFTP pane竞争，暂SIGSTOP原最终fetch轮询3109344，step10000控制器3112926在finally恢复该进程，最终导出410112仍远端正常等训练结束。未暂停训练，5000参数与当前评估保留。source代码快照差异采用独立名字。

## 2026-11-14：Foundation→完整ManiSkill baseline1epoch，mhan0035新作业（部署中）
用户明确要求新增baseline1epoch训练与耗时估算。复用已有archive_cj_bs64_2epochs配方，仅num_epochs2→1，直接Foundation154000，无Sidecar/EA/Guide、auxiliary=False，完整8任务16000train/2671589窗口补齐2671616、4×bs64×acc1/global256、10436次更新，LR1e-4/5%warmup/cosine到.01ratio、BF16/ZeRO2/checkpointing/fusedAdamW、seed42，普通ColorJitter .2/.2/.2/hue0，PatchWAM关闭。此处是已有baseline的1epoch版本，不擅自改成PatchWAM；与Sidecar版本存在初始化/增强等差异，不能把结果单独归因结构。

按用户此前限制存储，本run不保存训练optimizer/fullstate，5000/10000及最终10436三份评估权重最多约69.3GiB；keep3，不删除用户其他文件。若需中断恢复只能重新建立optimizer/scheduler或另加完整state，当前不承诺精确resume。原baseline2epoch配置与源文件保持不改，新配置train_maniskill_archive_baseline_1epoch继承旧配方；新增Slurm专用薄入口注册原ManiSkillArchiveDataset后复用train_maniskill_baseline的有限值/各rank日志与原trainer，免去本机CPU/GPU handover等待，不改模型/训练核心。新独立.experiments/maniskill_baseline_foundation_1epoch_20261114与独立输出。

新增scripts/cluster/maniskill_baseline_foundation_1epoch_mhan0035.sbatch，4A100/24CPU/240G/48h，不指定节点/依赖，不取消或修改其他作业。代码/配置先本地，再SFTP到目标，目标CPU真实模型配置merge/Foundation无Sidecar tensorheader、完整16K/train-only数据读取16 task×collection窗口、无EA字段、norm/action80/单臂mask与实际launch解析均通过才sbatch。

耗时来自已有同配方ManiSkill baseline2epoch20872完整metrics：最后100步均值12.754743s/update，中位12.70454s；1epoch10436×12.754743≈36.975h，加载/保存后估计37–39h，48h请求预留约9h以上，不含排队。旧完整2epoch累计计时74.55h，硬件/并发/实现差异会改变速度，新实际GPU启动后才确认。远端Foundation源ckpts/OpenWAM-Alpha-Pretrain-Foundation-Model/checkpoint_step_154000.safetensors已存在24,813,767,464bytes，无需上传大权重；数据复用现有约30G精简RGB16K，不额外复制。见docs/MANISKILL_BASELINE_FOUNDATION_1EPOCH_MHAN0035_20261114.md。

## 提交完成：2026-11-14T06:19:21UTC

新job1339462 / mhan0035 / ms-base-fnd-1ep，4GPU24CPU240G48h，无节点绑定/依赖，PENDING(Priority)。Foundation154000 header2089张量无Sidecar，实际config source merge架构joint_self_attn且无EA；16000train/8任务/2671616补齐/10436更新、16真实task×collection窗口action80/单臂mask/finite/noEA、ColorJitter开/PatchWAM关/bs64acc1/1epoch/LR1e-4/无optimizer保存及keep3等均通过；实际Slurm脚本CHECK_ONLY真实入口解析通过，bash与Python语法通过。没有进行本新run GPU启动/显存验收，不能以CPU通过称已开训。

本地代码configs/train_maniskill_archive_baseline_1epoch.yaml、scripts/train_maniskill_archive_baseline_slurm.py、scripts/cluster/maniskill_baseline_foundation_1epoch_mhan0035.sbatch已部署；远端隔离代码同名.experiments目录保留基线依赖快照，原共享baseline2epoch/10epoch配置未覆盖（只在新隔离目录固定旧父配置）。目标transfers/maniskill_baseline_foundation_1epoch_20261114/READY.json/resolved.yaml/actual_entry.yaml/submission.json为证据，本地remote_submission.json保存job来源。包SHA4040e81bc3420de9c58aad460510b964747e605d3714ba27a36650606f899aea一致。

远端输出：/home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/maniskill_baseline/foundation_colorjitter_1epoch_job1339462/runs/<timestamp>；日志项目根slurm-ms-base-fnd-1ep-1339462.out/.err，最终checkpoint_step_10436.safetensors（acc1微步=更新），保存5000/10000/10436三权重及tokenizer/normalization/config，不保存大state。运行正常结束即释放本job分配，本新job不是此前sleep调试slot。预计37–39h仅训练，不含排队，48h足够与否仍待实际启动速度确认；quota808/1024GB时提交，新增权重上限约69.3GiB，其他并行run state轮换峰值需继续观察，不擅自删除用户文件。

## 2026-11-14：排队1339462改为Clean两实验串行（部署中）
用户明确将原完整16K baseline1epoch替换为：Foundation初始化并已做Clean Sidecar1K预热的权重→Clean4000/8任务、PatchWAM+Guide2epoch；随后原Foundation154000重新初始化、ColorJitter/noSidecar baseline在同Clean集2epoch。两组都是fresh optimizer/scheduler，从0计步，不重复主干冻结预热；第一组从原1K权重加载已有Sidecar，第二组不继承第一组权重。原48h时限保留，预计第一组21–22h、第二组18–19h，总40–42h不含排队。

Clean源清单manifest.clean4000_train_20261109.json已在远端，核对为原完整train16K中全部Clean4000（每任务500条）、666699窗口补齐666880，2epoch每组5210更新，Sidecar32×4acc2=10420micro、baseline64×4acc1=5210micro。第一组LR1e-4/sidecar5e-5、Guide.5/mix.5/ramp1000与PatchWAM、100step WAM过渡；第二组原WAM joint_self_attn、ColorJitter .2/.2/.2/hue0、PatchWAM关闭、无EA读取。沿用GASmean修复，标准5%LRwarmup/cosine。两组最终checkpoint10420/5210编号单位不同，不能直接按文件名比较训练量；两组都训练2epoch。额外1K预热以及增强策略差异须在比较时注明，不声称仅改变单一模块。

原transfers中的warmup1k已被用户清理，进一步扫描找到outputs/a100_sidecar_speed_job1335509/checkpoint/checkpoint_step_1000仍存在，配套config/tokenizer/norm/contract齐全。先全SHA核对与已回传本地1K（c446aa6aef34ed4bbaa8cc6522ae5b9df8a03568e04e587391dde63347c51fef）一致，再hardlink固定到checkpoints/maniskill_foundation_clean_warmup1k，不重复上传24GB。新增两个独立config、串行launch与原4rank入口分派；新冻结代码.experiments/maniskill_clean_pair_20261114，原完整16K baseline配置保留。

保留1339462 ID/Submit/Eligible/Accrue/Priority/TRES/48h/原spool batch不变：已有batch里实际Python入口指向旧独立快照，原子替换该尚未运行入口为仅job1339462分派，原文件留备份；外层torchrun4rank只做监督，不建CUDA，rank0清理RANK/MASTER/TORCHELASTIC等旧环境后顺序启动两个新standalone4rank子trainer，其他三parent等待原子pair_exit，不额外申请srun/GPU，均位于同一原4GPU Slurm step；成功结束释放原job，不另sbatch/hold/requeue。第一组失败不进入第二组。3项CPU tests覆盖旧分布式环境清理、只有rank0发起串行任务、peer返回同退出码；shell/Python语法通过。真实嵌套GPU启动仍待资源分配，不能把mock当GPU验证。

存储已975/1024GB，仅49GiB余量；两组只存权重不存大state，周期5000更新/最终，keep1且每组结束调用原manage_checkpoints仅保留最终，最终两组约46.3GiB、保存瞬时可能约69.4GiB。其他训练也在写state，不能保证当前空间足够。已向用户请求仅清理已完成Piper Sidecar103GiB accel_state_step_10000，未获确认前不删除，遵守用户AGENTS第4条；最终10976及其eval配套已回传SHA，清理state不影响eval但放弃旧optimizer恢复。新job暂仍正常排队不hold，避免丢失顺位；实际启动前空间必须留意。详见docs/MANISKILL_CLEAN_GUIDE_AND_BASELINE_PAIR_JOB1339462_20261114.md。

## 2026-11-14T14:50:55UTC：原1339462已完成切换

目标新名ms-clean-guide-base，PENDING，mhan0035/4GPU/24CPU/240G/48h；前后JobId/SubmitTime/EligibleTime/AccrueTime/Priority4293670831/Partition/TimeLimit/TRES/Command和原存储batch字节一致，无hold/release/requeue/scancel/new submission。源1K已全SHA对照本地c446aa6aef34ed4bbaa8cc6522ae5b9df8a03568e04e587391dde63347c51fef一致，在专用checkpoints/maniskill_foundation_clean_warmup1k固定硬链接；旧测速目录即使以后清理也不会丢此源。没有重传大文件，没有删除任何文件。

远端实际preflight确认Clean4000与原train16K筛选结果逐条一致/每任务500/无非Clean或valtest，norm与原训练相同；Sidecar与Baseline真实配置分别加载warm1K和Foundation154000，Sidecar backbone1000→0/no额外冻结、Guide/PatchWAM开启；Baseline是joint_self_attn/noSidecar/noEA/ColorJitter，bs64acc1。两组2epoch/5210updates，Sidecar10420micro，baseline5210micro。8任务各真实窗口读取、有限action80/单臂mask、EA存在与否符合预期，归一化/各源码默认保留；对应resolved配置、READY、batch前后、activation已留目标transfers与本地remote_activation。3mock及真实CPU外层4rank→两次fresh内层4rank接续检查通过，无GPU操作。旧孤立入口留before_clean_pair.py备份且仅1339462真实训练入口分派，其余job/默认baseline入口不改。

当前输出：远端OpenWAM/outputs/maniskill_clean_pair/job1339462/{sidecar_guide,baseline_colorjitter}/runs/<timestamp>，stdout在同级sidecar_guide.log/baseline_colorjitter.log，current_stage.txt与pair_exit.json标识进度。Slurm当前StdOut/StdErr为slurm-ms-clean-guide-base-1339462.out/.err；Command仍指旧1epoch脚本路径，但已通过仅本job的实际Python入口分派为新Clean两实验，不能据旧Command路径误判训练内容。新串行launch先检查10420最终权重再baseline，阶段结束只保留各组最终，合计约46.3GiB，周期到最终保存会短暂多出一份约23GiB。现在只剩49GiB，安全清理仍待用户明确批准；尚未删除103GiB旧Piperstate，不能把排队可运行等同于存储已足够。


## 2026-11-14T15:39:51.686636+00:00 — 用户授权ManiSkill组合困难场景优势案例采集
新增独立AdvantageHardV1环境（同类干扰/相机/灯光/棋盘桌面）、单候选原专家采集/配对评估脚本、8任务各10条优势案例监督。旧环境、训练数据与正式评测不改。保留所有候选与结果，明确outcome-mined诊断集而非无偏测试；模型Baseline18000/旧Sidecar20872，32执行/10去噪。详见docs/MANISKILL_ADVANTAGE_MINING_20261114.md。代码语法通过，首真实采集与GPU加载待验。

2026-11-14首条真实采集反馈：专家及控制回放成功、94帧被旧训练长度100–300帧拒绝。仅新进程私有audit适配为1–600控制步，其他RGB/depth/seg/finite/terminal success/可见性检查复用原实现；不改旧训练采集gate。新增未知程序错误停止而非误计模型失败，预期专家失败与基础设施重试保留。

## 2026-11-14T17:45:38.554356+00:00：1339462训练结束后保留GPU分配

用户明确要求按申请时限保留资源，便于同作业内后续实验。已在本地修改并部署原实际调用的scripts/cluster/maniskill_clean_pair_rank_dispatch.py：所有外层rank在两组训练正常结束或返回非零状态后打印退出码并sleep，不退出torchrun/Slurm step；pair_exit.json保留真实训练退出码，训练失败不进入第二组。等待阶段不初始化CUDA、不占模型显存，仍保留4GPU分配直到72h截止或用户scancel。原训练配置、checkpoint、数据和其他作业不改，未取消/重提/重新排队。原dispatcher留before_keep_allocation_20261114.py备份，源与目标SHA一致00bcc9f6d88dfbd39bce7ebd424169440c792966ec1ce18b68a37ba77fff5500。

4项CPU单元测试（含成功/失败默认保留）和实际外层4rank→两次内层4rank的CPU接续检查通过。CPU接续测试显式OPENWAM_KEEP_ALLOCATION=0使测试可退出；生产默认1。远端确认1339462仍PENDING/Resources、72h，原实际入口指向此已更新dispatcher，srun支持--jobid/--overlap。等待时可在登录节点用`srun --jobid=1339462 --overlap --ntasks=1 --cpus-per-task=24 --gres=gpu:4 bash /绝对路径/新实验启动脚本.sh`启动新的step（须先确认旧训练已结束）。目前未分到卡，未实际验证同分配新GPU step；不宣称GPU训练已启动。


## 2026-11-14T20:41:13.780389+00:00 — 用户授权冻结70个已知优势案例的新诊断评估集
停止采集保留70，按任务用新组合困难场景替换原Baseline18000和Sidecar20872共同成功的M域案例，构建独立1600数据集及原始映射/双方证据。清单明确outcome_selected_diagnostic，不宣称无偏标准；重组统计Baseline1543→1473、Sidecar1572不变，差值+70。原数据/原清单/原rollout不改；新frozen loader/bootstrap/通用监督，统一shell默认指向configs/maniskill_eval_current.json且显式打印诊断属性，legacy模式保留历史入口。32/10/600/20Hz/no video和规范EEF保持。8新任务重置图像状态exact通过、两旧scene恢复通过；两入口check-only通过，旧归档测试在跑。详见docs/MANISKILL_SELECTED70_DIAGNOSTIC_SUITE_20261114.md。


### 2026-11-14T22:14:48.891487+00:00: 用户授权15优势任务视频/attention诊断
仅新增独立分析目录，复用11月8日已验流程；冻结SR选15任务/10轨迹每任务/三模型，增加Object+Goal联合区Pointing Game、概率质量与密度指标。无生产模型/训练/部署逻辑修改。方案、选择偏差和数据暴露记于docs/VIDEO_ATTENTION_ADVANTAGE15_20261114.md。


## 2026-11-14T22:33:05.859097+00:00 — 用户授权Grounding15000不训练推理消融
独立run grounding15000_10task30_inference_ablations_20261114复用既有19组hook/manifest/shared-engine框架，优先Full、各单tap Write-Off、Sidecar全旁路，后续4类token reset/Guide-Off；每组10任务双域各30，第一阶段3000、合计6000。只在私有互斥推理scope修改分支，模型参数/训练/原框架默认不改；Full原canonical、10模式两副本/恢复/模块调用计数与跨机动作均通过。新controller分10条shard并恢复有效prefix，固定同seed/语言，原RT/预算/判据/no video保持。详见docs/ROBOTWIN_GROUNDING15000_10TASK30_ABLATIONS_20261114.md。


## 2026-11-15T00:44:52.683767+00:00：本地Foundation→ManiSkill Clean2epoch排队预载
用户授权使用空闲GPU4/5并监督6/7，替换此前未更新的本地Piper等待任务（3018433已停止），其他作业不变。新增仅run私有resolved config/snapshot/supervise，未改共享模型或数据。原Foundation154000→新随机Sidecar，不使用midtrain或已预热权重；Clean4000/8任务666699原窗口补齐666880，4×32acc2/global256，2epoch5210updates/10420micro，无额外Sidecar预热，Guide .5/mix.5/ramp1000、PatchWAM开启，ColorJitter关闭，joint及标准LR warmup/cosine、GASmean修复保持。每5000更新完整state/权重、keep1、最终另存权重。
输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/foundation_clean_guide_patchwam_2epochs_20261115T004411Z，配置config/config.yaml；supervisor 3256979，复用原已测CPU handover流程，当前先页缓存再四rank CPU权重/数据/优化器构建。GPU4/5自有显存缓冲留8GiB给通信，6/7不预留；实际空闲四卡≥78000MiB（4/5含自有可释放缓冲）且CPU ready通知95秒后，释放自有缓冲、搬模型/DeepSpeed初始化。进程可辨认为training_memory，不冒充实际eval。
检查Clean全4000 train域、所有numeric/media存在、实际单样本action32×80/单臂mask10/有限、Foundation header长度完整且无Sidecar参数，通过；监督3mock通过。真实四卡反向/更新尚未验收，CPU ready与训练成功须分别报告；共享GPU竞争无法保证独占/零等待。保留增强颜色语义、历史GAS、无偏test边界，尤其不得以现有outcome-selected70作为无偏泛化评估。此次未改任何评估数据或远端Slurm实验。


## 2026-11-15T00:49:14.455348+00:00：用户纠正本地Clean2epoch为原版Baseline＋ColorJitter
上一条将用户意图理解为Sidecar是错误的，现已停止仅本run未训练的Sidecar controller3256979及torchrun3257047/对应子进程，optimizer0；日志和旧snapshot保留，自有GPU4/5等待缓冲连续保留，其他作业未动。最终实验是官方Foundation154000→原dual_system/joint_self_attn，无Sidecar/Guide/EA标签、无PatchWAM；ColorJitter brightness/contrast/saturation .2、hue0。Clean train4000/8任务666699窗口补齐666880、2epoch5210参数更新，4×64acc1/global256，无额外Sidecar预热；标准LRwarmup/cosine与现有GAS修复保留。每5000更新保存完整state和权重、keep1，final另存5210权重。
独立输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_baseline/foundation_clean_colorjitter_2epochs_20261115T004844Z，resolved config/config.yaml、spec/preflight、snapshot与supervisor3259205已落地；相同待四卡容量接续逻辑，先CPU加载，GPU4/5预留、6/7不预留，ready后容量足够才放行GPU搬运。验证framework dual_system/variant joint_self_attn、配置无relational_sidecar、真实Clean样本无ea_targets且动作有限、bs64acc1、增强开关通过，监督3mock通过。尚无GPU训练更新，不能声称正式训练成功；共享卡竞争和加载间隙风险不变。上一条文档Sidecar配方被本条明确取代，不可用于报告实际Baseline配置。


2026-11-15T00:54:24.217197+00:00：按用户要求等待辅助进程入口改为startup/train_openwam.py（PID3260859），用途仍是GPU4/5显存等待及交接，日志不冒充正式训练。旧helper已退出、其他作业未动。为保证监督PID一致，重启仅本run未更新的CPU预载（新supervisor3260942）；原attempt001日志保留，新attempt002，optimizer仍0、baseline/ColorJitter/Clean2epoch配方不变。重新CPU加载会有启动耗时，不宣称无代价改名；GPU正式更新仍未验证。


2026-11-15T07:54:09.736522+00:00：用户授权立即改GPU2/3/4/5启动。实查2/3各81154MiB空闲、4/5仅自有等待缓冲，无需停其他作业。已停止本run页缓存预读监督，移交自有缓冲到2345、新supervisor3280089直接启动真实四rank CPU模型加载，跳过重复整文件预读及无前任作业意义的90秒通知（仅本run snapshot，实际显存78000MiB门槛保留）。baseline/Clean/ColorJitter/2epoch/64×4acc1配方不变；新attempt002，旧日志留存。尚待权重加载、DeepSpeed及首更新，避免将已发起误报成已更新。


## 2026-11-15T07:54:48.036651+00:00 — 用户更正后：两Sidecar训练集600窗口同干预诊断
仅独立输出新增prepare/run/supervise和当前闭环hook只读副本，不改训练/模型/原数据。RoboTwin Grounding15000：10任务30轨迹×2窗口=600，按旧EEF目标时间；ManiSkill旧Sidecar20872：600episode窗口、Clean/Hard各300按原PreparedSim action对齐。相同10推理模式、Eager/cache/seed42、离线位置旋转gripper与漂移，非闭环SR。ManiSkill Guide本来OFF，其Guide-Off要求Full exact。GPU1顺序两模型、T5预编码复用旧办法；现有闭环5/6及GPU7不碰。启动监督2376722待输入ready；首次60独立轨迹假设已纠正，未修改训练数据。详见TRAIN_OFFLINE_SIDECAR_INTERVENTIONS_ROBOTWIN_MANISKILL_20261115.md。

## 2026-11-15T08:19:22.378245+00:00：两Slurm现有allocation顺序接续

用户明确授权1331386在Pi05后恢复旧pull/push完整4000状态，只补原1epoch剩584updates；1334951三任务后测Foundation/Sidecar-Off/Full Guide三模式最快推理。新增独立watcher/恢复launch，增量扩展仅测速脚本（默认完整Sidecar），训练/部署默认不变。4项CPU流程测试和语法通过；远端实际配置/数据/state预检和未来GPU执行分开，尚未启动接续训练/测速。依赖原成功marker+最终权重，不取消/重提/重排；旧4000 state须保留，13组合四卡搜索不冒充单请求四卡加速，缓存/少步质量未证与无缓存10步分开，编译数值失败不入最快候选。详见docs/FOLLOWUPS_RESUME1331386_SPEED1334951_20261115.md。

## 2026-11-15T08:29:36.647464+00:00：远端接续已启用

远端真实CPU预检通过：恢复4000micro/2000updates的1模型＋4优化器分片，pull/push4000条/661504窗口/原2584更新目标，数据样本32×80有限、norm与run一致；Foundation与Sidecar非Sidecar参数拓扑/shape一致。实际resolved resume配置保存在transfers/followups_1331386_1334951_20261115/resume_resolved.yaml，本地READY/activation已回传。5项CPU测试在本地和远端通过；额外覆盖测速预算按实际Slurm截止时间收缩并预留5分钟导出。

1331386监督PID1201296、1334951监督PID1201303均存活，实际日志WAITING_FOR_PREVIOUS_TRAINING，当前两个训练仍RUNNING，两个排队任务未改。coordinator SHA d308fd44615d007dadfd6ad14e45305d5764db3b6a2cbb17d92c78a4b46c3fe6；初始部署包SHA6a4c08228b36bcd9addb100e1e92b1d168bbb40a065ec3bc6b7910ed8b6761d3，后续仅coordinator增加自适应预算与对应test。测速少步分支也有同budget eager数值检查，cache/少步的闭环质量仍未测。

本地自动SFTP结果回传PID3286447，目录/remote-home/jinminghao/OpenWAM/outputs/a100_wam_speed_job1334951，当前README_WAITING明确无新测速数字。每5分钟仅在SFTP-34空闲时检查导出，结果逐SHA校验，summary/CSV/README/原始日志回传，不传weights/state；依赖该已认证会话保持在线。GPU恢复与GPU测速尚未开始/未验收，不能以CPU READY或已排接续称完成。旧pull/push原run和accel_state_step_4000必须留到恢复完成。


### 2026-11-15T11:52:45.460925+00:00：50任务Write-Off配对续测已排队
私有框架复用既有标准scheduler/模式hook；浅tap7→中tap15→深tap23顺序，新增Full配对对照用于普适性。原10任务2400条/manifest原样复用，其余40任务四模式9600新条，最终4×3000。旧release watcher1923515仅交接为完成新队列才释放同一批自有服务，不中断当前诊断/其他作业，GPU7不碰。接续2394726已等待原final_results.complete。RT/预算/seed指令/无视频/10denoise/32exec/cache/Guide保持。当前无50任务最终增益结论，部分条件不得混群比较；说明docs/ROBOTWIN_GROUNDING15000_50TASK_WRITE_OFF_20261115.md。


### 2026-11-15T11:54:50.362552+00:00：新Foundation三任务Sidecar14272本地600条评估已启动加载
用户明确要求最新重组suite，仅pick/pull/push cube，各Clean/Hard100共600，原case/seed不改。此为outcome-selected诊断集，三任务替换数{'pick_cube': 5, 'pull_cube': 10, 'push_cube': 9}，不得报无偏泛化。私有启动副本复用既有单臂投影、Guide/FFN真实验收、cache、32exec/10denoise/无视频；不改训练和原数据。GPU1模型、0/2/3/4最多16路本地sim，GPU7/Robotwin不动，PID2395221。仅已发起，真实GPU验收/结果待，不把加载称已出分。文档docs/MANISKILL_FOUNDATION_3TASKS_14272_SELECTED_EVAL_20261115.md。

## 2026-11-15T13:36:30.604734+00:00：GPU-8A100原1336778计划缩短24h并预设Clean Sidecar

用户要求不影响原排队身份，不hold/release/requeue/scancel/sbatch；仅TimeLimit48→24h，前后核对Priority/提交/Eligible/Accrue及存储batch。新增可编辑command＋仅等待获卡的watcher，复用1339462第一组同冻结代码/1K/Clean4000/Guide/PatchWAM/2epoch，原pair增加默认关闭的sidecar-only与CHECK_ONLY分支，1339462两组默认保持。3项CPU流程测试通过；部署前真实配置比较、priority核对和GPU首更新分开，当前尚未启动该训练。详见docs/GPU8A100_CLEAN_SIDECAR_JOB1336778_20261115.md。

## 2026-11-15T13:44:32.194336+00:00：24h默认训练接续已启用，优先级保持

原1336778仅通过scontrol update缩短48h→24h，前后Priority均4293669954，SubmitTime2026-11-13T00:03:58、EligibleTime/AccrueTime2026-11-15T02:04:19、Nice/QOS/TRES/Command均未改，存储batch字节一致。没有hold/release/requeue/scancel/sbatch。当前仍PENDING(Priority)，预测开始2026-11-17T05:30:47暂未提前；缩短可改善回填匹配，不能保证立刻获卡。

真实两job的解析配置已逐字段一致性核验，允许差异仅training.output_path和project.output_dir自动时间戳；首次预检将时间戳当差异而拒绝，已核对仅输出差异并修正比对，未改训练参数。3项CPU测试本地/远端通过；1K源、Clean4000路径、4×32acc2/global256、2epoch/5210updates/10420micro、Guide+PatchWAM、无额外冻结预热均确认。GPU实际首更新仍待分配。

自动监督PID786127，日志outputs/maniskill_clean_pair/job1336778/default_watcher.log已实际WAITING_FOR_ALLOCATION；默认脚本scripts/cluster/job1336778_command.sh在分配后才读取执行，可编辑或结束训练step后替换。只训第一组，成功/失败后原sleep allocation保留至24h截止；1339462仍默认两组串行、72h/PENDING Resources，没有改变其排队字段或训练参数。source/package/preflight/priority前后及activation证据位于本地与远端transfers/job1336778_clean24h_20261115，相关完整恢复/测速watcher不动。


## 2026-11-15T20:58:21.115293+00:00：本地Clean baseline后接指定Clean1K Sidecar完整版2epoch
用户明确要求连续使用GPU2/3/4/5，baseline最终保存并退出后，从outputs/1112-maniskill-2epoch-guide/unused_clean_warmup1k/checkpoint_step_1000.safetensors进行weights-only初始化，fresh optimizer/scheduler，从0联合更新2个完整Clean epoch，不重复1K预热。Clean4000/8任务666699→666880窗口与baseline相同；4×32acc2/global256，5210optimizer/10420micro。完整版Guide .5/mix.5/ramp1000、PatchWAM开启、ColorJitter独立关闭、EA共享梯度1、joint/no额外WAM冻结/no isolation/no LR screen；每5000更新保存完整state及权重，keep1，最终权重10420。
新增独立输出/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/clean_warmup1k_guide_patchwam_joint2epochs_20261115T205615Z，source_snapshot、resolved config、preflight和spec已固定；header140 Sidecar张量及完整长度、源数据norm SHA相同、真实PatchWAM样本含EA/动作32×80/单臂mask10且有限通过。3项CPU交接模拟覆盖剩余步数、正常完成后放行、不完整final不得误启动；不以mock宣称真实交接成功。
跟进PID3344998已提交：暂停仅旧Python monitor3280089（不暂停/停止torchrun3280100及训练rank），接管每10秒状态回报，剩300更新改1秒、最后5更新每0.1秒；已复用的CUDA helper3279932在所有训练rank退出后立即hold空闲显存，再验证四rank5210/final marker/最终safetensors长度，才启动下一四rank。训练中不额外分配等待张量，不在周期保存时抢显存。旧monitor暂停是为避免其在结束时stop现有helper而丢失接续；新coordinator若在前任仍活着时异常会恢复旧monitor，实际训练不改。
提前加载仅CPU配置/索引/实样本和权重页缓存，未宣称CUDA已建模；baseline高显存阶段不再加四个CUDA context，以免制造OOM。允许的fallback是前任退出→立即已有helper hold→CPU模型加载几分钟→CPU ready且容量满足后release→GPU/DeepSpeed，无法保证零毫秒空窗或共享卡独占。前任不完整时保留自有GPU缓冲并记录阻塞，不覆盖/跳过未完成baseline。原baseline final和5K完整state仍保留。
目前仍等待前任正常完成，后续实际交接/首更新与完整state保存恢复尚未验证。PatchWAM颜色语义、源warmup额外1000更新预算、baseline ColorJitter与Sidecar增强差异、历史GAS和无偏评估集边界仍保留，不把此对照称纯结构因果收益。


## 2026-11-15T23:48:40.096298+00:00：接续任务由ManiSkill Sidecar替换为Piper Clean baseline5epoch
用户明确取消先前ManiSkill Clean Guide/PatchWAM2epoch，仅停止等待coordinator3344998，不停止/重启当前ManiSkill baseline torchrun3280100和四rank，也不停止已加载CUDA的helper3279932。原monitor3280089继续暂停，新coordinator3361336接管原进度/最终保存/退出监督和显存交接。GPU仍2/3/4/5。
新实验原Foundation154000→原dual_system/joint_self_attn baseline，ColorJitter .2/.2/.2/hue0，无Sidecar/Guide/PatchWAM/辅助标签；不是接着ManiSkill权重训练。Piper原train9566中精确筛domain=Clean且selected_for_midtrain，1988条/35任务/291884窗口补齐292096，全部不含val/test/random。新只增manifest datasets/piper_train_rgb_only_20261110/manifest.clean1988_train_20261115.json，复用已有独立RGB/numeric/statistics，不复制/删除原始数据、不重算归一化。
5epoch，4×64acc1/global256，共5705optimizer更新=5705micro；fresh optimizer/scheduler、标准原WAM训练，5000更新权重/完整state、keep1，最终权重5705。独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_baseline/foundation_clean_colorjitter_5epochs_20261115T234742Z，resolved config、source_snapshot、spec/preflight固定。所有1988numeric/media存在、两个实际端点样本32×80/双臂mask20且有限/无EA、Foundation header完整且无Sidecar参数通过；6项监督/正常及不完整前任交接CPU测试通过。
新watcher先CPU权重页缓存，前任剩300更新改每秒、末5更新每0.1秒监督；四rank实际退出即复用已初始化helper hold显存，再核对前任四rank5210和final marker/header完整后立即发起Piper四rankCPU模型加载。CPU ready且实际容量足够时释放等待buffer→GPU/DeepSpeed；当前训练显存紧张时不增加新CUDA context/占位张量。共享GPU竞争仍不能保证独占/零空窗，实际交接/首更新待验收，不能把排队或CPU测试称已开训。原baseline保存和所有旧配置/日志保留。

## 2026-11-16T00:15:13.951223+00:00：新1341926固定30h Clean Piper预热500后joint5epoch；释放旧1334951并迁测速

用户明确授权新mhan0035固定四卡任务和后续可改程序，已提交1341926/30h sleep batch；本地/远端扫描未发现Clean Piper预热，因此Foundation154000→Sidecar-only更新500（Guide/PatchWAM）→weights-only新optimizer完整5epoch5705更新，总6205updates，Clean1988/35任务/291884→292096窗口，原train stats及数据文件不改，新增筛选manifest与两stage配置/独立代码。估25–27h，固定30h，weights-only每5000更新/最终、warmup独立保留，预算/增强差异不冒充单模块因果对照。

用户最新明确取消1334951剩余保留和测速，原GPU训练不动，仅停旧测速等待watcher1201303；新监督须在status.complete+最终header+四rank7136更新后落盘证明才scancel1334951。测速移1331386原两实验之后，用刚完成pull/push5168，原恢复watcher和训练srun不动；新结果/回传目录a100_wam_speed_job1331386，旧本地等待fetcher3286447已精准停止，新3367604等待新结果。原benchmark增加配置实际allocation和Sidecar文件名，默认旧行为保持。详见docs/PIPER_CLEAN_WARM500_JOINT5_MHAN0035_20261116.md。


## 2026-11-16T00:26:26.425265+00:00：部署完成与实时核对
远端确认1341926为PENDING/Resources、固定30h；默认入口监督PID346530活跃，CPU预检完成、未宣称GPU开训。1334951仍RUNNING，释放监督PID274751每10秒等待训练完成和最终14272文件结构/大小及四rank7136更新，尚未取消训练；1331386仍RUNNING，测速监督PID274753等待其原两项训练结束，之后使用pull/push最终5168权重执行测速。本地回传监督3367604等待outputs/a100_wam_speed_job1331386/export_inventory.json，该文件测速结束前不存在属于预期。原1334951测速等待进程已停止。释放旧资源后，新1341926仍服从Slurm调度，不能保证立即分卡。


### 2026-11-16T00:32:22.757783+00:00：π0.5 ManiSkill20869最新诊断suite1600启动
用户授权，run私有模型适配复用冻结套件环境/seed/控制/成功/无视频，L20 GPU1原JAX EMA模型，0/2/3/4最多24 sim，GPU7/4090不动。真实ManiSkill原quantile EEF10、2有效图+第三maskFalse，rawprompt、32exec/10denoise、独立session32动作队列+key0，共享infer锁；2项CPU适配测试和1600CHECK_ONLY通过，启动PID2498124，GPU真实fixture/成功率待。新套件结果筛选70偏置仍须标注，不按Pi05结果改case。清单SHA字段不冒充权重文件SHA。详见docs/MANISKILL_PI05_20869_SELECTED1600_EVAL_20261116.md。


## 2026-11-16T00:36:20.746920+00:00：1339462第二阶段改π0.5 Clean ManiSkill2epoch，仅存推理权重
用户明确替换尚未启动的Clean baseline，当前Sidecar trainer/参数/保存保持不动。1339462 job-only continuation在当前Sidecar最终10420保存核对之后exec π0.5 launcher；其他job及1336778 Sidecar-only行为保留。实时检查计算节点Bash2943739脚本fd255当前pos1930，修改只允许保持该前缀和inode后原位更新尚未读取的尾部，不能依赖替换路径改变已执行shell；部署须再次验证fd位置。
π0.5官方pi05_base→Clean4000/8任务/666699窗，4×16×acc4/global256，2×floor(666699/256)=5208更新，最终目录5207；标准模型、无Sidecar/Guide/PatchWAM，BF16/FSDP4、原LR2.5e-5 cosine/EMA.999，Clean专用quantile stats从原始Clean训练transition计算，禁止复用full16K统计的manifest证明。新opt-in train_weights_only_accum入口仅覆盖当前进程checkpoint manager/save，保存原生Orbax EMA params/assets，无train_state，不改变已有完整状态入口；不支持完整状态resume、不删除旧state。新Piper1341926原已关闭state。预计本次Pi05约11h，原72h allocation保留。
验证：新增真实CPU Orbax存/读EMA与norm资产、拒绝resume/overwrite与覆盖旧目录；远端Clean数据/native适配/统计与入口CPU检查、运行中shell前后证据待执行。不得宣称第二阶段已经GPU开训。


## 2026-11-16T00:39:06.540674+00:00：π0.5 Clean Piper5epoch新四卡固定16h与1331386取消
用户明确立即终止1331386已启动pull/push续训并释放；已scancel该job，测速等待PID274753、本地fetch3367604精准停止；不删中间权重/state。1334951三任务继续，最终保存校验后自动释放逻辑保持。新Pi05 Clean Piper：1988条35任务291884窗，4×16acc4/global256，5×floor(291884/256)=5700更新，原生最终index5699；官方pi05_base初始化、无Sidecar/Guide/PatchWAM，Clean专用quantile stats，使用新weights-only原生params/assets入口。固定16h四卡mhan0035，不固定节点，训练退出后allocation保留到时限、可替换训练入口；估约12h，当前申请是新作业不是变更1341926。


## 2026-11-16T00:41:10.818897+00:00：1341930合并π0.5两个Clean实验
用户要求同一新作业顺序Piper5epoch→ManiSkill2epoch，并明确保留1339462后接的另一份π0.5 ManiSkill，不取消该接续。复用刚提交1341930，PENDING时仅改名pi05-clean-pair/时限26h，不取消重提、不改SubmitTime/EligibleTime/Priority/Nice/资源。4A100有效batch256，两个实验分别从官方pi05_base初始化，独立optimizer/scheduler和独立job输出，绝不接Piper权重续训ManiSkill；各自仅存EMA params和norm assets，原生keep1不留state。预计两项合计23h，申请26h。1331386已CANCELLED（08:38:40 CST），原测速等待/本地fetch停止，旧文件保留；1334951完成释放计划不变。


## 2026-11-16T00:45:46.510782+00:00：最终部署与实验队列实证
1339462：当前Sidecar不重启，实际Bash脚本fd255位置1930、inode9371196620保持，未读尾部已切至Pi05 Clean ManiSkill2epoch；activation证明记录于transfers/pi05_clean1339462_20261116/activation.json。Clean4000/8任务、真实8窗口适配、Clean单独quantile统计、原生EMA params/assets写读测试通过，不保存train_state，GPU训练尚未开始。
1341930：仍同一新job，固定26h四卡sleep batch已通过scontrol write batch_script核实；默认监督601746实为waiting_for_allocation，入口scripts/cluster/pi05_clean_pair_job1341930.sh，可编辑/替换训练step且无需scancel allocation，正常/失败均保留到时限。Pi05 Piper Clean1988/35任务5700更新→Pi05 ManiSkill Clean4000/8任务5208更新；两者独立官方pi05_base初始化和Clean专属norm、不串接权重，仅params/assets。Piper35真实窗口适配和norm/数据SHA核验通过；ManiSkill520步LR预热、Piper570步，沿用现有make_config的min(1000,total//10)，峰值2.5e-5/cosine到2.5e-6、EMA.999。约23h，申请26h；尚无这两个新Pi05实验GPU吞吐/完成结果。
截至CST08:44：1331386已CANCELLED、续训/测速皆停；1334951 midtrain三任务6808/7136更新、结束验证后释放；1339462 Sidecar663/5210后接Pi05 ManiSkill；1341926已运行、Clean Piper warmup6/500后完整joint5epoch5705updates（不是Pi05）；1336778 GPU-8A100继续PENDING、24h，默认Clean ManiSkill Sidecar1K权重联合2epoch单实验；1341930 PENDING/Resources。原其他训练及旧state未改/未删。
本地7项接续/固定allocation测试、原生CPU weights-only checkpoint写入/读回与覆盖/resume拒绝测试通过，远端同一checkpoint测试通过。部署/READY/activation收据已SFTP回本地outputs/transfers对应目录。


## 2026-11-16T00:53:41.533229+00:00：pull/push两任务4000和5168回传
用户指定本地outputs/1116-maniskill-2task-sidecar。实查远端原run两权重各24862363126字节，四rank均micro5168/optimizer2584/epoch0，恢复进程status.complete及exit0，因此是Midtrain56892→pull_cube+push_cube完整train4000的1epoch，非2epoch。1331386取消前已完成训练保存；之前按执行中状态描述终止可能有时间差，此次以最终权重/四rank/exit为准。用户自行在SSH终端删除了原accel_state_step_4000，不再依赖其存在，也不复制训练state。
回传采用既有认证SFTP窗口、明确源文件清单、先5168再评估资产最后4000、.partial断点续传、源和目标SHA256及safetensors EOF结构校验后重命名正式文件。新后台3379261；源全文件摘要准备中，未宣称回传完成。目录内README说明1epoch、4000微步=2000更新、5168微步=2584更新；评估tokenizer/norm/contract/config/四rank metrics/原启动与恢复日志一起传回。


## 2026-11-16T01:09:38.938340+00:00：双任务最终5168回传完成，用户取消4K
outputs/1116-maniskill-2task-sidecar中最终checkpoint_step_5168.safetensors及tokenizer、归一化、config、contract、四rank loss/metrics与启动/恢复日志共19个源文件均已校验源端SHA256并发布正式文件；完整1epoch/2584optimizer更新。用户明确不传4000，已精准停止3379261/3379263/3380959并Ctrl-C中断正在传的4000，认证SFTP会话保留。未完成partial保留4629594112字节，未删除、不纳入SHA256SUMS和评估；不再自动续传。TRANSFER_COMPLETE.json和transfer/verification_summary.json记录final-only范围，源20文件inventory保留审计。没有GPU/闭环评估结论。


### 2026-11-16T07:34:18.971076+00:00：深层Write-Off增加L20本地1200条协同仿真
用户明确授权L20剩余空间，复用原两模型，0/2/3/4/5新增11路真实初始化，GPU7/其他作业不动。独立helper2573756分配原未启动20任务1200条；32会话分区20远程＋12本地。原活跃rollout不重启；私有runner加真实已验收结果handoff，固定hash/seed/语言/episode/成功数复核及源host/GPU/SHA留存，不按旧成功率补分。CPU实际10条导入parity通过；report只读唯一键叠加不重复计数，最终仍由原controller完整验收。原生命周期watcher改helper监督2573962，释放后再交回32端口。RT/动作/判据/cache/10/32/Guide不变，但L20/4090渲染不声称逐位相同，小收益解释需保留混合GPU范围。真实首rollout验证待，详见docs/ROBOTWIN_WRITE_OFF_L20_ASSIST_20261116.md。


## 2026-11-16T07:37:42.574051+00:00：Midtrain三任务两轮最终14272与10000回传
用户指定outputs/1116-from-midtrain-maniskill3tasks，补充包含10000。源job1334951/midtrain56892/runs/2026-11-15_05-29-30，四rank14272/7136且pair complete；实际launch中midtrain56892明确映射checkpoints/maniskill_midtrain56892/checkpoint_step_56892.safetensors，其header已有140个Sidecar张量。因此为加载已有Midtrain Sidecar继续三任务两轮，非随机Sidecar初始化、非Foundation1K那组。4×32acc2/global256，train6000含Clean/Randomized、Guide+PatchWAM、fresh optimizer/scheduler。10000微步对应5000更新约1.40epoch，最终14272对应完整2epoch。
复用既有SFTP显式inventory/SHA256/.partial续传，先最终权重与评估资产再10000，不传state、不删除远端。后台完成后出具TRANSFER_COMPLETE.json和SHA256SUMS；目前未宣称回传完成。


### 2026-11-16T07:49:33.462880+00:00：Clean Baseline5210接续1600评估已排队
用户明确授权L20近收尾/约3–4h显存释放后动态接续。指定foundation_clean_colorjitter2epoch最终5210，header/config/stat/tokenizer通过，无Sidecar/Guide/PatchWAM；明确固定最新替换70后suiteSHA不变，官方Baseline compile+cache/32exec/10denoise/无视频，8×2×100。CHECK_ONLY1600通过，PID2584634每30秒监督，到10:48UTC或辅助80%可提前放行且实际单卡>=28GiB，GPU7不碰；最多24路sim按空间增长。尚未GPU加载/无成功率，不能称已开测；记录source size/mtime防切错权重，异常保留不覆盖。详见docs/MANISKILL_CLEAN_BASELINE5210_SELECTED1600_QUEUED_20261116.md。


## 2026-11-16T09:41:58.673186+00:00：三任务Midtrain两份权重回传验收完成
本地outputs/1116-from-midtrain-maniskill3tasks：14272最终与10000中间权重及tokenizer/norm/config/contract/四rank metrics/launch/训练log共18源文件全部SHA256匹配，均发布正式文件，无未完成partial；TRANSFER_COMPLETE.json记录完成UTC2026-11-16T08:18:01.732309+00:00。未传optimizer/state，没有GPU评估结论。最新训练状态以实时队列/日志为准，此记录只确认回传完整。


### 2026-11-16T14:01:18.966500+00:00：三实验并行，新增all-Write-Off与Midtrain三任务评估
现Clean Baseline5210 L20仍24路运行，不中止。新增Midtrain三任务14272 Full Sidecar+Guide/FFNcache，原600 plan，L20主体6/T5 0 split，部署2758747/2759087；自动同plan比较旧Foundation14272。新增Ground15000全部三Write同时旁路，Read/Refine/Guide保留，50任务两域各30=3000，Full旧3000复用同seed语言。4090 GPU3 CPU构造→原GPU T5精确预编码固定语言→CPU embedding cache→GPU主体，canonical/重复/零Write作用/恢复/参数及wire必须过；supervisor3238867/model3238868。各新增仍加载无成功率，不混旧权重WriteOff分数。文档MANISKILL_MIDTRAIN_VS_FOUNDATION_3TASK14272_20261116.md与ROBOTWIN_GROUNDING15000_ALL_WRITE_OFF_50TASK30_20261116.md；原源权重/训练/共享引擎不改，仅run私有placement/调度。


## 2026-11-16T15:49:57.456799+00:00：π0.5 Clean Piper5699最终评估包回传
用户指定outputs/1116-pi05-clean-piper。源1341930标准Pi05：Clean1988/35任务/291884窗、5epoch5700更新、最后原生index5699；21:47:39CST保存并标记stage complete，当前ManiSkill接续不动。4×16acc4/global256、FSDP4/BF16、LR570预热2.5e-5 cosine至2.5e-6、EMA.999，无Sidecar/Guide/PatchWAM，仅params/assets，无train_state。
复用已验Pi05导出/硬链接冻结/显式inventory/SFTP .partial续传/源目标SHA/原生CPU恢复。包含完整原生params、Clean专用quantile norm及对应manifest元数据（无训练RGB）、offline tokenizer、训练log/入口/recipe/兼容源码及版本、20维双臂绝对EEF/32步/3真实视图评估合同与load_policy助手。仅新建目标目录，远端hardlink不重复占用12GB；不删原文件/中断当前训练。CPU验收明确20维norm/all mask True，不得复用ManiSkill10维或旧full-Piper统计。尚未宣称回传/GPU或闭环验收完成。


## 2026-11-16T15:52:29.971947+00:00：π0.5 Clean Piper最终5699回传
用户指定outputs/1116-pi05-clean-piper。源Slurm1341930标准Pi05官方pi05_base→Piper Clean1988/35任务/291884窗，4×16acc4/global256、FSDP4/BF16、5700更新/5epoch，最终index5699，EMA.999、峰值2.5e-5/570步warmup/cosine到2.5e-6。源stage.complete、最终metadata/params OCDBT完整、train_state不存在；源日志21:47:39 CST保存完成。
源端params/assets硬链接冻结，不重复占用12GB模型块；源清单39文件12,449,390,524bytes，包含原生EMA params/assets、Clean专属norm和来源证明、Clean manifest元数据、离线Paligemma tokenizer、训练log/launch/recipe/preflight、兼容源码快照和环境版本；无训练state/数据RGB/numeric。现SFTP后台3441111支持.partial续传和SHA，完成后CPU原生恢复51数组/3B以上参数、20D双臂state/actions、三相机mask全True/32horizon、Clean norm与tokenizer输入变换核验后发布LATEST_CHECKPOINT.json，尚未宣称回传/CPU验收完成。
同日23:47实查1339462 Sidecar4452/5210；1341926 Piper joint3602/5705；1341930已转Pi05 Clean Mani953/5208；GPU-8A100 1336778仍Priority，预测时间会变化。不改训练、不使用额外GPU、不删现有资产。


## 2026-11-16T16:00:52.987399+00:00：Clean Piper5699评估包完整回传验收
outputs/1116-pi05-clean-piper的39源文件共12,449,390,524bytes全部源/目标SHA256匹配，原生CPU完整恢复51数组/3,353,433,872参数；离线tokenizer、Clean训练manifest/hash专属quantile norm、双臂20D→模型32D、三相机mask全True及输入变换检查通过。LATEST_CHECKPOINT.json完成UTC2026-11-16T16:00:04.836970+00:00（CST11月17日00:00）。最终原生EMA权重5699/params及norm assets齐全，无optimizer/state。SHA256SUMS还覆盖本地README与eval/load_policy.py。GPU推理/闭环效果未测试，CPU恢复不等于闭环验收。
最近CST23:58三组仍更新：1339462 Clean Mani Sidecar4497/5210，后接独立Pi05 Clean Mani2epoch；1341926 Clean Piper joint3651/5705，warmup500已完成；1341930 Pi05 Clean Piper5700已完成、当前Clean Mani约1040/5208。没有更改任何运行训练。


### 2026-11-16T16:40:12.564861+00:00：两10k三任务完整100/条件重排，并解除Baseline派发暂停
用户最新明确两10k在新修改套件各完整600，headers/config Full Sidecar+Guide通过，冻结suiteSHA/eval600SHA与14k相同。Foundation首次GPU4/5加载OOM且0rollout，保留run.failed_oom_attempt1，不当实验失败率。dispatcher2818861当前候选0/1/2/3/4/6/7，GPU5留Robo；CPU加载后搬GPU前复查body15GiB/T512GiB，最多16sim/模型，资源足够双对才并行。参数/数据/权重不改，完整后自动四模型对照。另Baseline调度2733749已明确SIGCONT恢复且16:36进度1306真实增长；全WriteOff GPU6实际静态占用不足28GiB，原等待过程归档，现supervisor2818340等待GPU5在Baseline完成后释放，原单GPU canonical检查不放宽、无CPU预编码，正式rollout仍0。文档MANISKILL_THREE_TASK_10K_PAIR_20261116.md。


## 2026-11-16T17:27:43.730176+00:00：用户授权清理与独立评估接续
停止4份完成的Piper服务并保存release.json；Ground15000原GPU4单卡canonical通过，run私有L20 helper35任务2100条按封存manifest无重复handoff，原4090继续900条。未改共享模型/训练/动作/seed协议。准备Clean Pi05 Piper5699原生33任务6600无视频接续，私有脚本/CPU prepare-only通过，watcher等待。详见对应两份实验文档及思考与隐患。


## 2026-11-16T17:28:53.809926+00:00：用户将Clean Pi05 Piper改为30条速测

取消尚未启动的6600条计划，原100条prepare-only文件留存，未产生任何100条结果。现33任务×Clean/Randomized各30=1980；实际输出改eval30，experiment/remote_start/reporter/final验收全部一致为30，prepare-only通过66条件1980。只替换等待watcher2844727→2855467，不影响任何活动模型/仿真；仍等待三层Write-Off完整3000之后自动启动。目录历史名称含100不代表当前样本数，以experiment.json、eval30/plan.json为准。

三层Write-Off本身也是50任务×两域各30=3000新增，Full参考复用同manifest旧3000并非又跑一遍；当前18路（4090六路＋L20十二路）。历史同队列按有效shard统计每条平均87.2秒，L20 helper105.0秒；18路理论约4–5h，加冷启动/资源共享/尾部不均，当前按4–7h估计，非实测本次稳定吞吐。


## 2026-11-16T18:47:10.459716+00:00：1339462 Sidecar完成后取消重复Pi05，改极限推理测速
用户明确取消1339462后续Pi05 ManiSkill（1341930已在训练），将同allocation空卡用于官方Foundation/完整Guide Sidecar/同权重Sidecar-Off速度比较。当前Clean Sidecar5189/5210更新，训练/最终保存不重启；原调用链会在final验证后进入pi05_clean_maniskill2ep_job1339462.sh。该入口增job==1339462专属分支跳到可编辑测速命令，其他job默认不变；远端必须以临时文件rename替换，保留正在执行相同脚本的1341930旧inode/偏移，不能原位改写。备份旧入口。测速命令先等待DEPLOYMENT_READY，训练结束先留空卡等待部署，不再误入Pi05。
复用现有A100 benchmark，多编译策略/文本缓存/velocity cache/1,3,5,10,20去噪，固定batch1/32动作chunk/输入、CUDA同步热身与P50/P95/min；标准10步与近似cache/少步质量未验分列，32/latency为chunk摊销动作吞吐不冒充闭环Hz。四GPU独立候选，最快完整Sidecar不允许关闭模块冒充；Foundation与Sidecar-Off分开。只测推理不写训练state，不改模型训练逻辑；性能数值待实测。


## 2026-11-16T19:10:35.345239+00:00：1339462训练完成、测速已真实GPU起测
Clean Sidecar四rank10420micro/5210更新，最终24862363126bytes结构/计数通过，原job已走inference_benchmark。重复Pi05专属guard于CST02:47:34原子替换、旧脚本inode8767778140保留于正在跑的1341930，当前同job新入口inode7406054318；不终止其他训练。新CODE来自原训练冻结openwam/configs/benchmarks，worker新协议拷贝，准备marker及weights_manifest/训练final验证均存在。8项CPU接续/预算/报表检查通过（模拟打印不当作GPU成绩）。
本轮13模型×编译候选，每9设置、每100热测，worker40min/总3h；默认旧benchmark仍20samples/20min/80min不变。实际A100-SXM4-80GB、BF16/batch1/32chunk：eager Foundation10无cache中位.747980s；完整Sidecar .839660s；同权重Sidecar-Off .741246s；默认cache完整Sidecar .347465s；完整Sidecar1步.100555s中位/.099867s单次最小，仅为当前eager初测，绝非最终最快或同等质量。Foundation与Full两fixture prompt/RGB/proprio hash完全一致，Full实际30read/30write/20guided，Foundation0调用；100热时序和P95/误差等原始数据已保存本地outputs/a100_wam_speed_job1339462/transfer/initial_eager_snapshot.json及README_INITIAL_MEASUREMENTS.md。编译等余下候选仍在进行，1步/cache近似不推断成功率、不把32倍chunkHz写成反馈Hz；编译等价检查当前沿用既有fixture0配对口径，两fixture都用于计时。
远端结果在outputs/a100_wam_speed_job1339462，最终export_inventory自动SFTP回本地同名目录，fetcher3457571，只传JSON/CSV/MD/log/txt，不传权重/state。完成后allocation仍保留至原72h截止。其他Piper及Pi05训练不动；下一步等完整grid后比较10无cache/10默认cache/最小步数分组的P50/P95/min，再形成最终速度结论。


## 2026-11-16T19:25:22.552072+00:00：Clean ManiSkill Sidecar10420最终回传
用户指定outputs/1117-maniskill-clean-sidecar，随后明确没有中间则只回传最终。源1339462/sidecar_guide/runs/2026-11-16_06-04-53，Foundation衍生Clean1K预热初始化、Clean4000/8任务联合2epoch、Guide+PatchWAM/修复GAS，四rank10420micro/5210updates。最终CST02:50:55保存；02:50:56日志明确因keep_last_k_ckpts=1清理10000中间权重，指定run/检查点/transfers未发现同实验备份；不拿其他实验同名权重替代。用户已撤回中间需求，最终-only为当前完整回传范围。
复用既有SFTP .partial、源目标SHA256和safetensors EOF校验；同时传tokenizer/norm/config/contract/四rank metrics/训练log/launch，无optimizer/state，不删除任何文件，不动当前测速。尚未宣称回传完成。测速仍running，尚无最终最快结论。


## 2026-11-16T19:29:27.471969+00:00：最终10420已开始传输，避免SFTP双控制器竞争
源清单已完成，最终checkpoint_step_10420通过现有SFTP窗口约48MiB/s正常回传，.partial可续传；用户已撤回10000需求。当前回传controller3462945。测速报告fetcher3457571在尚未开始报告下载时精准重启为3462944，并为两个控制器加入同一outputs/transfers/.sftp34.lock互斥，防止报告与ckpt并发操作同一交互连接；锁退出自动释放，测速GPU进程不受影响，不删除未完成文件。


### 2026-11-16T19:46:14.238426+00:00：用户授权停止真机5901并立即启动Clean Sidecar10420
真机2858632/2858638已退出，receipt保存；Clean Sidecar10420源完整回传通过，沿用selected70同1600 case、Full Guide/FFNcache/32exec10denoise/无视频。GPU5完整单卡、24动态L20仿真slots（准入1.5GiB），启动2969163；私有launcher去三任务过滤，未修改共享模型/训练/数据。25GiB加载预留在原CUDA放置前释放防CPU载入时并发调度抢占。CHECK_ONLY通过1600；GPU验收/首真实rollout待，不预先宣称成功率。详见docs/MANISKILL_CLEAN_SIDECAR10420_SELECTED1600_EVAL_20261116.md。


## 2026-11-16T20:32:29.894473+00:00：完整测速与Clean Sidecar回传验收
1339462测速13worker全部exit0，117种设置各100热测、11700样本，无未启动候选；63源文件SHA核验已回本地outputs/a100_wam_speed_job1339462。最终派生比较见README_FINAL_COMPARISON.md与FINAL_COMPARISON_METRICS.json，原始summary/worker文件不改。绝对最快中位：Foundation52.496ms/native/1step、完整Sidecar56.157ms/full_autotune/1step、Sidecar-Off53.350ms/native/1step，均未通过同设置eager数值检查；检查通过的任意步数最快中位分别90.968ms/100.555ms/91.835ms，均1step/eager。少步/cache闭环质量未评，不将原始最快写成等价/同成功率速度。完整表/P95/min/检查定义已记录，下一步先看同预算编译误差与配对评估，不静默放宽检查。
Clean ManiSkill最终10420及tokenizer/norm/config/contract/四rank metrics/launch/log共15源文件已SHA一致回outputs/1117-maniskill-clean-sidecar，TRANSFER_COMPLETE.json存在；用户只要最终，不再找/传已清理10000，无state、无GPU评估结论。


### 2026-11-16T21:38:04.104536+00:00：用户要求提前Pi05及增加ManiSkill并发
用户明确不再等待allWriteOff结束，Pi05 Clean Piper5699原等待进程2855467已退出，新supervisor3046316/model3046319已在L20 GPU0加载；其1980条/33任务×2×30、原生expert协议/无视频/32exec10flow不变，279xx反向隧道通4090才开始仿真。当前未声称GPU/wire验收完成；与其余评估独立会话。

另用户明确增加L20仿真。ManiSkill Clean Sidecar10420单模型24端口且GPU5繁忙，仅增加共用服务排队不保证加速，因此复用既有split方案新增同权重副本3048641（GPU6主体/GPU2文本，28200–28223），加载前临时15GiB/12GiB预留在原CUDA搬运前释放。副本仍Full Guide.5、FFNcache.99/3、32/10，需两个原始fixture与单卡FFN_cached动作逐元素一致，未过则停该副本而原模型继续，不改变评估数学。

已启动私有parallel_coordinator3049870接管原dispatcher2969163：先SIGSTOP仅父进程取得当前完整case清单，记录parallel_migration.json，SIGTERM+CONT仅退休旧父；旧模型2969859和全部24路sim保持运行并按PID接管，没有中断rollout，没有删任何历史日志。所有case按固定id/task/condition/split/domain/seed核验，从成功验收完整批次恢复完成结果，活跃批次自然完成后保留有效条目，待测case去重调度。动态上限48，只有副本通过同输入对照后才开放其24会话；实际数/两模型状态见run/status.json，最终仍覆盖原1600唯一case，冻结plan SHA不变，1.5GiB admission/1GiB加载预算、无视频保持。私有源码编译通过，已实际接管24路，副本加载中。


### 2026-11-16T21:41:46.712562+00:00：副本显存竞争一次失败后原结果保留并自动重试
Pi05 Clean5699已完成GPU32x20预热、32个279xx服务及4090实际wire验证，21:37:49 stage=evaluating_piper1980，远端3357868已实际9路启动，非仍排队。

ManiSkill副本首3048641在CPU import阶段目标GPU6可用容量变化，15GiB临时预留OOM，0条额外正式结果；所有日志保留，原模型及24sim继续。新副本3053035等待GPU6>=15.5GiB并预留15，GPU2>=12.5并预留12，再原CUDA加载释放；新coordinator3053036按PID接管3049870的活跃worker，case列表/已完成结果保留，加载期间不再向2/6派发ManiSkill新批次，其他卡继续填24路。副本通过同输入两fixture动作逐元素一致后解开其余24slots，最大48，不提前声称已48。

为了避免等待完整10条批次，用户要求加速范围内用专用watcher3054071仅在2/6上的自有ManiSkill/RoboTwin worker写出新的完整单条结果后释放该worker；现有调度器按已验收完整前缀接续剩余case/episode，已完成rollout不会重跑，当前rollout先完成。核对PID/startticks/日志路径且只释放本项目目标GPU上的明确worker，不动其他作业；不变seed/成功/动作/模型。target_gpu_boundary_release.json记录逐worker完成条数和释放时间。21:41已完成边界释放2个，余7个；非错误重试不改变成绩。GPU同输入验收/实际扩容待，原已595条继续增长。


## 2026-11-16T21:52:48.492741+00:00：Aloha固定10任务五组匹配训练（用户授权）
用户要求空闲1339462上从Foundation直接启动full3stage、浅/中/深single stage，全部PatchWAM、无Guide、5epoch；后续明确目标是3stage优于单层及不同深度作用，并同意增加同训练量原版baseline，确认既有10任务名单。主训练对照五组，后续Full同权重分别旁路完整Read-Refine+Write作低成本诊断；不把单层排名直接等同语义分工、不预设一定正收益。
当前实现canonical taps=[7,15,23]强制三stage且EAHeads跨stage共享。增量active_stage_indices默认[0,1,2]，仅新配置启用single [0]/[1]/[2]；先按原顺序初始化三stage与共享heads后选择保留模块，以保持共有参数/所选stage的初始值和RNG流与Full一致，其余stage不注册/不执行。默认state_dict和前向不变。单层EA承担全部Ground/Relation/Plan；总系数预算保持Full原有G/R的1.1倍及Plan的1.0倍，而非给Full额外三倍监督。动态stage weights长度与单层deep日志索引同步，保留旧三stage行为/严格加载。
数据复用远端现有官方Clean50审计manifest，不复制RGB或修改HDF5；tasks显式筛所定10任务500条轨迹。依据现有train尾部padding语义为153633frames-500episodes=153133窗，新增epoch_alignment默认1，仅本轮设256→153344，5epoch2995optimizer updates/5990micro（4×32acc2）。同seed42/sampler与每步FM seed、同Foundation154000、same WAM/action LR1e-4、Sidecar LR5e-5、cosine5%warmup、fresh optimizer、无额外Sidecar/主干冻结预热、无XA/Guide、EA aux .5，PatchWAM继承原配方，原训练stats不重拟合。
新配置默认5000更新保存、最终另存，keep2，不存fullstate；本轮不足5000更新因此只产最终（不承诺中间权重）。不同stage参数量差异仍是结构比较的一部分，不能声称已排除参数容量影响；固定10任务历史选择限制50任务外推。5组预计55–60h，当前1339462剩约48h，已向用户异步询问是否可将排队1336778改为本轮接续；尚未获授权前不改该job。未触碰本地正在跑的评估和其他Slurm训练。


## 2026-11-16T22:17:25.320232+00:00: 已确认接续资源与完整训练预算
用户明确允许1336778接续，保持五组完整5epoch。计划1339462 Full→shallow→middle，1336778 baseline→deep；保留作业号/原申请时间，不取消重排。最新实时查询1336778已于CST2026-11-17 05:12:46获分配，须核查旧默认重复实验并仅替换该allocation内训练，不影响其他作业。CPU相关74项及控制回归20项通过；尚未GPU启动新实验。


## 2026-11-16T22:26:37.694331+00:00：远端数据验收与双allocation部署
500条源HDF5的size/mtime、标签SHA及10任务真实增强样本已CPU通过；153133真实窗→153344匹配global256，2995更新/5990micro。预检查脚本曾误用actions键，已按正式reader的action键修正；不改变数据/训练。冻结代码在 .experiments/aloha10_stage_depth_20261117，SOURCE_SHA256.json逐文件核验，完整可复现包为 outputs/transfers/aloha10_stage_depth_20261117/deployment_verified.tar.gz（初版deployment.tar.gz保留）。根目录仅新增专属控制脚本，不覆盖其他实验的模型源码。
1336778实际已获分配，旧重复Clean ManiSkill已跑约507micro；按用户允许改作本轮资源，仅取消其1336778.0 step，原allocation/24h及所有历史输出保留。1339462原holding step .0和其他作业未动。新Full/baseline首轮CPU加载阶段发现srun继承交互stdin，尚无metrics/参数更新，精确停止新step .3/.1，改 stdin=DEVNULL + --input=none 后在同allocation重启，保留首轮日志。正式计划不变1339462 Full→shallow→middle、1336778 baseline→deep。两job Submit/Eligible/Accrue/Start/End/TimeLimit/Partition前后相同，未取消/重提作业或改优先级。GPU更新验收仍待。


## 2026-11-16T22:34:58.146138+00:00：正式GPU训练已稳定更新
1339462 Full与1336778 baseline四rank均已达到40micro/20optimizer updates，loss有限；最后同步步grad_norm分别0.3246144/0.1932310，未将奇数accumulation micro日志中的grad_norm=0误解为无梯度。Full三个write gate已偏离零初始化，CPU contract确认Foundation加载2089原tensor、新EA140tensor，taps=[7,15,23]、Guide=false。远端DeepSpeed0.18.9，冻结源码包含现有0.18.3≤version<0.19.6的loss/GAS修复。默认旧三stage与dataset长度行为保持，74项相关CPU检查、20项控制回归通过。
近期micro中位Full6.559s/baseline6.543s；每组2995更新×acc2，预计约11h（含加载/保存约11–12h），两路五组约33–35h完成，非55–60h串行等待。1336778时限CST11月18日05:12:46，仅baseline+deep余量较小，后续须按实测速率持续检查，不在无state时承诺超时续接。1339462截止CST11月19日06:00:44。
证据已通过SFTP回本地 outputs/transfers/aloha10_stage_depth_20261117/gpu_evidence（包SHA da84b523ad6df912f363307e067b2be233ba3c6b4a09b51420dcaabd7a66764d），含八rank契约和GPU_TRAINING_READY.json。远端输出 /home/mingfeihangroup/xiaoming/projects/OpenWAM/outputs/aloha10_stage_depth/job1339462/{full,shallow,middle} 与 job1336778/{baseline,deep}；各variant.log记录全日志，各variant/runs/时间戳保存config/tokenizer/norm/metrics/最终 checkpoint_step_2995.safetensors。总更新不足5000，仅保存最终，不保存optimizer/resume state。专属root可编辑command及sequence完成后原allocation继续保留。
本次形成的是训练启动及梯度/有限性结论，不是成功率结论；尚未做新五组闭环、Full同权重整stage旁路或多seed重复。后续用相同seed/任务/去噪/cache协议评估baseline与四结构，并联合辅助误差和整stage旁路分析；不能仅凭浅中深排名断言语义分工，也未排除三层参数量更大的容量因素。


## 2026-11-16T22:55:24.911088+00:00：Piper Clean5705双单卡部署与FastWAM单A100测速
用户授权已完成本地训练后：两个副本部署Piper Clean baseline最终5705，另卡测4DWAM FastWAM速度。当前2345空闲、其他卡训练保留。Piper最终5705实际status complete，source/header完整，部署私有目录 outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z，权重硬链接固定，config/norm/tokenizer复制，adapter仅补Piper schema且sidecar_enabled=false。GPU3/4各完整模型，端口45900–45923/45924–45947，仅loopback待SSH转发，无评估任务派发。原Eager/cache.99max3/10denoise/CFG1/sync32/EEF20/三视图384x320保持，2native fixture各重复验证有限与逐位一致后才listen。CPU加载期间每模型进程内临时显存buffer留8GiB，placement前释放，不保留额外helper上下文。实际健康和两个副本动作一致性待验，不能以进程启动称ready。
Fast测速私有目录 /remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/single_a100_speed_20261116T225421Z，GPU2、现存Joint EA20k checkpoint。直接复用原原生policy/真实Aloha raw输入/原stats和FK，无sim物理/网络，B1 BF16/384x320/CFG1/seed0/H40 qpos14/video5。固定10步做原T5未缓存、同prompt缓存、局部FFN torch.compile（reduce-overhead/fullgraph）并重复/有限/数值误差检查；5/2/1步只列速度质量权衡，不当10步同等预算。Fast当前可用训练权重是Joint full-video，不能与OpenWAM32步EEF或first-frame FastWAM语义混为相同模型。编译不改共享模型源码，现有所有train/baseline保留。测量尚未完成，不预报最快数字或控制质量。
用户末尾“然后再把”未完成，先处理已明确两项；本轮不启动远端仿真评测、未发送外部消息/数据。模型加载、compile或候选失败须如实保留日志，不拿单次min当稳态p50。不以无偏性能名义使用现有按胜负筛选诊断集。


### 2026-11-16T23:17:56.797951+00:00：A100硬件迁移的数值边界与当前工作优先级
用户授权A10048867 GPU2/3/4/5仅部署模型，ManiSkill仿真优先L20、RoboTwin优先4090，RoboTwin排不过来允许L20；明确先完成当前三组，不启动新Baseline5705速测。原GPU3/4两Piper5705已ready保留，不停止、不派新eval。

A1007份Clean Sidecar10420全部自身标准same-device eager/FFN/cache两fixture验证passed且七副本cached动作逐元素一致；L20对A100则非逐元素一致，原额外cross-hardware allclose(.005/.01)也false，最大整体.0078125，位置xyz最大分别.002707/.002617/.005839米。原失败报告保留，不能称同动作或纯速度无损。此跨设备门槛是本轮额外加的，不是既有ManiSkill评估规范；按用户明确授权硬件迁移，接受通过原同设备标准验收且A100副本一致的模型，跨硬件误差作为诊断保留，不放宽任何原compile校验，不改权重/32exec/10去噪/cache/seed/成功/预算。现L20部分继续保留，后续A100batch须标明推理硬件，混合硬件结果不当严格纯结构因果对照。已向用户明确位置最大约5.8mm。

已定位慢速：旧Sidecar20872同1600、24路2026-11-14 08:33:56→10:45:12=2.188h，731条/h；Guide41744同1600、24路2026-11-13 17:16:47→19:37:12=2.340h，684条/h；Clean Baseline5210 12:55:14→17:31:57=4.612h；Pi05同1600、24路00:38:48→01:17:19=.642h。均按首仿真plan写出到终态UTC，避免沿用复制plan的旧mtime计加载等待。当前平均250步 vs旧Sidecar161步，较多失败/较长episode可解释部分差异；共享GPU及未实际扩容也存在，未有完整阶段计时不武断分配各开销比例。


## 2026-11-16T23:20:55.940478+00:00：用户授权FastWAM整DiT/MoT编译测试及官方口径核对
用户要求尝试完整编译并查官方时间。先读本项目与FastWAM AGENTS/隐患；不改核心源码，不替换本地模型/权重/训练环境，不影响GPU3/4已ready的Piper5705服务。GPU2当前被3份其他ManiSkill模型占用，仅余7.8GiB，改GPU5测试（同卡已有2份Pi05服务），保留所有现有进程；设置本测试PyTorch allocator上限55%=44GiB而非预分配，避免吃满共享80GiB。当前为共享GPU测试，结果不冒充独占条件或与前轮绝对数直接严格比较。
私有测速/remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/full_core_compile_a100_20261116T231816Z PID3506783：原FastWAMJoint+EA20k、B1 BF16/384x320/video5/H40qpos14/10steps/CFG1、两个同episode真实观测frame0/16。固定T5缓存，先eager/velocity cache参考，再尝试torch.compile(_predict_joint_noise,fullgraph=True,dynamic=False) reduce-overhead和default。该边界含pre_dit、全部MoT video/action层、EA、post_dit；不把PNG/分词/调度CPU循环硬塞整图，也不关闭EA以伪造成功。整图与同设置eager在两个fixture逐次allclose(.005,.01)、有限/shape、分维最大误差、热20样本P50/P95及首次编译耗时记录。compiled+cache单独比较同cache eager，缓存非严格无损。每次核心调用mark_step_begin且clone输出，避免CUDA Graph输出被后续重放覆盖；独立watchdog编译阶段900秒、其他阶段1200秒超时仅停止本run进程组。GPU真实结果待产出。
官方原论文arxiv2603.16666v1：10步/CFG1，全部延迟RTX5090D V2 32GB；作者Issue34明确190ms含T5、无文本预计算/CPU offload、无torch.compile或CUDA Graph，实物384x320。当前README（观测head7faa71108368fbb3b6885649f112af607427a2d4，2026-08-20）另报H20 470→210ms、RTX4090 190→110ms，含T5/VAE，LIBERO compile_action_infer=true默认开；硬件/版本口径不同，不能把最新4090表与论文5090D混为同次实验，也没有A100=110ms的证据。
当前上游实际实现：first-frame prefill_video_cache_tensor + _denoise_action_with_video_cache，两大完整图fullgraph=True/reduce-overhead，另有VAE cuda-graph编码；Joint路径另编译_joint_denoise_core（tensor-only新MoT/preparation接口）。不是仅局部FFN，也不是我们从OpenWAM移植的velocity cache。我们旧本地分支无compile_action_infer入口，不能只写一个开关就声称已移植官方加速。源码四文件只读留存FastWAM/evaluate_results/official_compile_source_20261117（SOURCE_MANIFEST记录获取hash/观察revision）。
官方链接：https://github.com/yuantianyuan01/FastWAM 、https://github.com/yuantianyuan01/FastWAM/issues/34 、https://arxiv.org/html/2603.16666v1 。本轮尚未产生整图编译成功/提速/控制质量结论。


### 2026-11-16T23:47:08.439744+00:00：用户接受硬件数值差异，现有两主实验真实扩容后收敛稳定运行
用户明确尽快完成ManiSkill10420完整1600及Pi05CleanPiper5699速测1980，不启动新Baseline5705速测；其两原A100模型ready待用。A100 GPU2/3/4上7份MS和GPU5两份Pi05真实ready，A100不跑仿真。数值差异：MS跨设备位置max5.839mm，Pi05跨设备max.002364；用户明确接受，完整记录不能称lossless。
曾64MS+18PiperL20+12Robo冷启动导致41MS处于D态、NVML30s超时；已撤下尚无完成case的多余启动、MS32路，Piper9路4090+8路L20按实际容量；M完成后Piper自动允许L2024/全局32。A100服务已真实接流，L20 MS模型已释放，Pi05旧模型在完整单条边界退役。NVML改L20单异步查询、MS复用快照，bridge接管既有child，report逐attempt跳过无日志，完整已验episode不重跑。原专家/seed/RNG/RT/成功/预算/32/10/无视频不变。对接管进程OS退出状态未知如实标记，原生完整result/episode/provenance仍查，不虚构all-exit0审计。
详细部署/失败/历史耗时及短窗吞吐见 docs/EVAL_A100_L20_4090_ACCELERATION_20261116.md；历史同1600 Sidecar2.188h、Guide2.340h、Pi05.642h，当前前阶段显著偏慢属实。收敛后MS23:33→23:43由816→909，约580条/h，非严格A/B但已恢复推进。


### 2026-11-17T00:17:42.113742+00:00：Piper统一前20口径与后续12小时预算
用户明确保留当前完整数据，仅新增任务先20条。已保存state_before_quick20.json/experiment.before_quick20.json及旧脚本；当前7完整条件30、17在途30保持，42排队条件改20，原生总计划1560（不是再跑1980），主结果33任务×Clean/Random各前20=1320。原始503条时统一前20计407条，全部原始文件保留；达到全部66条件20条后report自动发布quick20_results.json及逐条件seed/日志prefix SHA/provenance，可在原30收尾前先出完整速测。native20与旧native30的语言pool大小不同，不声称逐输入相同；同成功/RT/seed扫描/预算/32exec10flow/无视频。report分raw与quick20，不能拿不等数量raw总均值当标准宏平均。final validator按每条件20或30实际目标检查，已完成30成功数逐项核对未变。

全Write-Off已将12个从未尝试的10条分片（120条）委派回4090，rebalance_never_started_120.json记录清单，原12路L20 worker保持同PID接管。未动在途rollout/manifest/seed语言；helper remote_delegated仅在父controller真实validated结果后导入。父队列增加CPU-only结果导入，不再为读取已验L20结果等待5632MiB显存。旧lifecycle2853716退休；新helper3147516/远端3436936实际运行，已在4090开始stack_blocks_three Clean。不重复评估/不双计分，保留真实源host与日志。

用户另有三组待评：已ready Clean Piper Baseline5705（5epoch）速测1320；尚未回传Clean Piper Sidecar+Guide（5epoch）速测1320；尚未回传Pi05 Clean ManiSkill（2epoch），暂按1600估算。00:13 UTC当前MS1333/1600，Piper first20为437/1320，因此后续三组Piper合计还需3523条（含两新1320），12h窗口至少平均293.6条/h；当前固定17路约250条/h不足，需M结束后Piper共享更多L20容量。按权重在当前轮收尾前到位、A100推理/分批初始化/稳定32上下文仿真方案争取8–12h，非保证；传输未到位或吞吐未达标不能承诺完成。新两权重路径未提供，不擅自替代/启动，Baseline5705仍按用户优先完成当前eval的要求等待。


### 2026-11-17T01:51:45.251864+00:00：按用户慢尾切换授权，保存三层全Write-Off并启动下组Baseline
最新三层全Write-Off近6min仅20条左右（01:42的2931→01:48的2951），stamp_seal Random日志停约17.5min、三碗Random约10.5min，长任务1200控制步及多次初始化重试尾部慢。用户明确异常慢时切下一组，停止时保存2956/3000真实有效条（2239成功75.7442%，同case Full2246=75.9811%），剩44不补零，不称全3000完成。完整场景manifest/seed语言/原log/状态和逐条snapshot及paired_summary留存stopped_tail_20261117，先停私有调度与监督再停自有model/worker，PID命令核对。仅本组，其他Piper和ManiSkill不动。旧final_result不伪造complete，state标stopped_by_user_authorized_slow_tail；后续如需可按原已验前缀补44。
L20显存7–22GiBfree/4090GPU0约6.3GiB及GPU3约5.5GiB，Pi05Piper所有29未完条件已在跑、无queued，不能再盲目对同条件重复开worker。新Clean Piper baseline5705利用释放空间，原A100 GPU3/4两份服务ready+跨机ownership核验后启动3481043；L20 bridge3283354/report3283355，01:50实际4路4090且继续增长，目标33×双域20=1320，无视频/RT/seed/32/10/cache协议保持。详见docs/ROBOTWIN_CLEAN_PIPER_BASELINE5705_QUICK20_20261117.md。


### 2026-11-17T02:56:50.203345+00:00：用户再次催促释放容量及时接Sidecar，三类Piper模型保留
CleanPi05已完整1320=702成功53.1818%，Clean492/66074.5455%、Random210/66031.8182%；全部原30额外数据保留，不按raw1567平均替代uniform20。此前未挂Sidecar及时接续导致资源闲置，已明确承认并立即执行。L20当前大多空闲21–28GiB、4090GPU2约9.5GiB/GPU7约5.8GiB，其他按actualfree。
两A100 Sidecar5705原FFNcache/Guide服务和两端300xx/301xx转发验证ready后启动真实评估：remote3537599/本地bridge3372466/report3372467，33×2×20=1320，现4路4090并动态增长最多32（L20最多24），不重复任何已测模型的数据。用户明确三类PiperA100服务全部保留后续补测，所有controller只结束仿真与报表，不卸载模型。完整run/docs/ROBOTWIN_CLEAN_PIPER_SIDECAR5705_QUICK20_20261117.md。当前Baseline并行继续，已有六组Clean-only来源清晰，MS全部已完成。


### 2026-11-17T03:00:33.713322+00:00：按用户新指示依次补MS后50＋三Piper后10，六权重服务保留
ManiSkill Pi05Clean5207原run800完成，新run_supp50仅固定原清单indices50..99，800条，CHECK_ONLY及id不交/合并1600检查通过，watcher3374452待Sidecar并发满/无queued且实际空闲再启动。完成合并summary/audit。随后3375396等待MS1600与三Piper20都complete，再仅20→30（每条件新10），保留原30、原20结果不改，原acceptedseed后续且RNG恢复，最终核对前20 seeds/成功累计不变和每条件30唯一seed；合并三模型comparison后停止接续，权重继续保留。
修复容量源生命周期：Pi05结束使共享L20capacity停在02:49，导致后续Sidecar有空间却未及时派发；常驻bridge3375675继续单异步NVML采样，当前controller可自动补位，不更改动作/RT/seed判据。详见docs/CLEAN_ONLY_SIX_MODELS_SUPPLEMENT_QUEUE_20261117.md。


## 2026-11-17T03:39:29.460006+00:00：最新用户授权改为持续监测、三Piper逐阶段30→50→100
用户要求有空闲显存就补三checkpoint，先全部30，有时间再全部50、再100；三Piper原A100模型保留，不再严格等待ManiSkill补齐或另外两Piper20完成才启动已结束一组。旧全局等待30监督3375396已按私有PID/命令退出，无活动仿真被停止；新单实例flock监督3461632每10秒监测状态/容量，private piper_progressive_targets.json targets[30,50,100]。当前阶段只有30，全部三组完成30并发布comparison后才进入50，全部50后才100。未提供明确截止UTC，deadline_utc=null，按100推进；如deadline配置则不再启动新阶段，不把时间流逝当用户追加授权，当前授权包含100。

当前Pi05原已完成1560条（部分原30保留）可直接复用，其中42条件20需各续10，共新增420；实际03:38:47 progressive30_launch.json显示A100模型保留、reporter3461678/4090controller3565985已启动，首8路（4090一/L20七），其余按actualfree动态补位。不是重复测整1980。Baseline/Sidecar原20继续，无在途重启；各自完成后新监督直接接30。ManiSkill后50原watcher继续，结果不受影响。

各阶段只更新每条件target参数，沿用官方专家accepted seed扫描+恢复原Python RNG/原provenance，新case从最后acceptedseed之后接续，旧前缀不重跑、不挑胜负。report支持读取30/50/100完整前缀，quick20保留不覆盖；阶段前不可变progressiveN_initial_state.json保留。各completeN_results.json验66条件、每条件N唯一递增seed、原first20以及先前30/50的seed与累计成功数完全不变、递归前缀来源；三组对应piper_three_cleanN_comparison.json。每阶段语言pool从N前值变N新值，只影响新增部分，不声称一次原生100输入逐位相同。OS接管退出状态unknown边界照旧记录，不伪造原始exit0。

推理各原配置32exec/10denoise/各自cachecompile/SidecarGuide保留；仿真4090优先/L20溢出，不在A100仿真。代码仅各run私有controller将原hardcoded30读取mode.target_per_condition并按阶段尝试预算累计；新监督源码编译通过，当前真实首420新增已启动。


### 2026-11-17T06:52:04.868106+00:00：用户要求立即利用余量，移除三组阶段屏障
06:51UTC实查L20各卡空闲7–37GiB、4090GPU3约10.9GiB/GPU4约16.7GiB，已完成Pi05/Baseline30却仍等Sidecar30，确实让可用容量未利用。用户明确现在接续，已仅退休无rollout的旧监督3461632，保留所有当前Sidecar worker；新监督3657915按各模型独立next target30→50→100，有actualfree即接，不再等三组同阶段。阶段汇总和原前缀seed/成功数验证保留，A100三模型不释放。Pi05和Baseline立即接50各新增1320条，Sidecar继续原30自然收尾后接50，之后同理100；各组对应30/50/100报告只从完整已验数据发布。共享模型/RT/成功/seed/RNG/动作预算/32exec10denoise/无视频不改。private piper_progressive_targets.json明确stage_barrier removed，旧script备份保留。


## 2026-11-18T09:12:45.650953+00:00：组件/监督消融资源与首实验
用户授权新增mhan0035四卡72h、GPU-8A100两份四卡30h及1339462余量补充消融，要求与Aloha10五组匹配。已提交1345785/1345786/1345787，未指定节点，无dependency/hold，sleep独立保留allocation，可编辑command未部署前仅等待、不误跑旧实验。拟计划见 outputs/transfers/ablation_followups_20261118/EXPERIMENT_PLAN.json；上一轮Full已经Guide-Off，因此补Guide-On而非重复关Guide。当前1339462 no_aux保持完整三stage/15token/ReadRefineWrite，只设置aux_loss_scale=0，fresh Foundation5ep，不加载旧Full或延长其run。沿用冻结代码无需核心架构改动；token物理旁路及各监督配置尚待实现，不能宣称已启动。所有新训练不保存state。

## 2026-11-18T09:33:06.831913+00:00 Aloha10 组件与辅助监督消融已部署

参考组为上一轮 Aloha10 Full 三层 Guide-Off。每组从相同 Foundation154000 开始，使用相同 Clean500/10任务、PatchWAM、seed42、4卡×32×acc2、5 epoch、2995次更新和修正梯度累积。只保存最终权重，无训练 state。

1339462 三类辅助 loss 全关保留完整 Sidecar，aux_loss_scale=0。新作业 1345785 先关 Grounding token，再依次单独关 Grounding、Relation、Motion/Plan loss。1345786 跑唯一 Guide-On 对照，strength=.5、ramp1000、uniform_mix=.5。1345787 依次关 Relation、Motion/Plan token。新作业等 no_aux 最终权重和四 rank 步数验收。单独关 loss 进一步等待四组 Guide/token 的完成标记，固定时限内若排队相差过大，须按实际进度补剩余实验。

关 token 时保留 checkpoint 张量尺寸和初始化，通过有效位屏蔽对应 token 进入 Refine/Write 并关闭其辅助监督，保留 Summary token。逐项关 loss 保留全部 token，关闭对应深层监督和最终监督的权重，其余权重维持。两种实验分别检验信息通道和训练监督，不能互相替代。除 Guide-On 外全关 Guide。Write-Off 与 Refine 注意力旁路保留配置，暂缓加入队列。

远端从上一轮训练快照建立隔离副本 .experiments/aloha10_components_20261118，逐一核验九份配置的 Guide、token mask、loss 权重和训练预算，并原子安装三个可编辑入口。17项相关 CPU 测试通过，另以扰动屏蔽 token 验证三层 Refine/Write 隔离。三个新作业仍为 Priority 排队，未做这些新配置的实际 GPU 更新验收。当前 no_aux 已实测到 59 次更新，EA 加权 loss 为0。


## 2026-11-18T10:00:18.044387+00:00：发现100条补测调度中断，接管恢复并修复NVML阻塞
50条正式结果已齐：Pi05Clean52.4545%（Clean74.8485/Random30.0606）；Baseline69.0303%（87.6970/50.3636）；Sidecar70.7879%（85.4545/56.1212），对应complete50原前缀身份验收保留。09:58UTC实际episode日志累计100阶段：Pi055499/6600（2918成功）、Baseline5184（3723成功）、Sidecar6191（4317成功）。无complete100，不以不均覆盖raw百分比当全套最终排名。

检查发现三controller于2026-11-17T18:37:51因同一次4090 nvidia-smi查询30秒TimeoutExpired退出，state.updated_utc停18:37但orphan child继续完成、reporter仍更新，原progressive supervisor只监测complete未检查controller退出，导致15h未正常补位。这是调度故障，非正常慢速；已向用户明确报告，不称一直正常运行。
私有controller现改同一进程单异步NVML子查询，主循环不会因显存查询超时退出/阻塞有效结果收集；过期容量不启动新sim，已有worker继续，成功/RT/manifest/RNG/模型不改。三controller按旧状态接管活跃worker并保留所有真实已完成前缀，新增PID250182/250375/250502（4090命名空间），09:59:57 state已实际恢复新UTC，实测active分别21/20/19且继续变化。旧失败日志保留。
另新增CPU watcher618734每30秒远端核对三controller进程是否存活；非complete且进程消失才以状态接管重启，避免仅reporter新时间误称健康，三6600验收后退出。不动保留的A100权重服务，GPU/仿真仍原部署。当前不报未经恢复后稳定吞吐支持的剩余ETA，下一窗口按完成数更新。


### 2026-11-18T10:04:01.636577+00:00：按用户尽快完成要求，继续只补现有三组
确认三controller已更新UTC并有真实step推进；进一步查到部分接管worker日志已15h未变化，而原last_log_change在接管时重置会额外再等20min。私有controller改首次采样采用实际文件mtime回填停滞时间，立即回收原20min无日志的worker并按已有有效前缀接续，当前活跃有日志worker不受影响。每次接管保留case/RNG/seed原记录，旧complete50/30不变；新增watchdog防controller退出后再次失去补位。当前不启动新checkpoint，保留三Piper原A100服务，目标三6600完整。


### 2026-11-18T11:37:09.090175+00:00：用户授权五Aloha10训练stage消融完整100自动接续
源outputs/1118-ablation-for-part五组baseline/full/shallow/middle/deep已54文件SHA完整，config中10任务明确且相同：adjust_bottle,beat_block_hammer,handover_block,place_bread_skillet,place_burger_fries,put_bottles_dustbin,place_object_basket,place_cans_plasticbox,stack_blocks_three,open_microwave。5epoch2995updates，Guide全部关闭，单stage分别仅active[0]/[1]/[2]的完整ReadRefineWrite，非同名WriteOff；Full三层、Baseline无Sidecar。stage张量header Full117/三模块、单层39/一模块、Baseline0，源码现有active_stage_indices支持，无需改共享核心。
队列764125等待当前三Piper各complete100审计通过后，在A100将5个已完成旧MS服务一对一逐个替换，模型新实例加载验收成功再换下一旧槽，不集中释放、不关闭用户保留Piper。十任务双域各100=2000/模型、共10000；原RT/seed专家/成功预算/32exec10denoise/Eagercache.99max3/no video保留，仿真4090优先/L20余量，A100只模型。模型服务两真实fixture重复和实际stage Read/Refine/Write调用hook/Guidefalse检查必须过才正式跑，不能误按Full三层。当前只排队，不新增GPU占用或停止当前任务。
详细docs/ROBOTWIN_ALOHA10_FIVE_STAGE_ABLATIONS100_QUEUED_20261118.md，experiment/private脚本已编译，CPU现有stage测试复查中；原训练manifest绝对文件本L20未定位，仅推理解析env引用，无训练dataloader实例，不冒称训练数据已本地验收。模型GPU/仿真正确性待正式放行验证。官方native跨模型accepted seed非必一致，不能声称严格配对。


### 2026-11-19T01:51:02.214295+00:00：两Piper100完成，Sidecar最后14条累计重试门槛阻塞解除
Pi05完整6600/3451成功52.2879%，Clean2481/3300=75.1818%、Random970/3300=29.3939%，complete100于11月18日16:31通过。Baseline完整6600/4557成功69.0455%，Clean2901/3300=87.9091%、Random1656/3300=50.1818%，15:20通过。Sidecar日志有效6586（4620成功70.1488%），Clean3300/2847=86.2727%，Random3286/1773=53.9562%，不是最终全6600。
发现Sidecar controller因累计attempt_budget32（阶段间历史attempt叠加）触发assert退出，watchdog反复重启但同条件仍被原门槛阻塞，尚未收集一些已原生完成100的结果；不能称健康持续运行。已保留attempt_budget_blocked_snapshot_20261119.json/旧日志，mode.attempt_budget按最大历史32+20改52，仅恢复现有14缺失，不修改seed/RT/成功/预算或从头重测。01:50:43 state已实际恢复新UTC，已收集6个完整条件，实际只剩L20一个worker（shake_bottle_horizontally Random，恢复86→100），当前逐日志6586有效，按最终审计为准。五Aloha消融继续waiting_current_three_piper100，两个complete true/Sidecarfalse，未擅自提前关闭Piper或改新实验。


## 2026-11-19T02:07:25.352098+00:00 修复组件消融接续入口

1339462 三类辅助 loss 全关组四 rank 达 2995/2995，最终权重北京时间 04:15 保存，训练 step exit 0。1345785 06:01 分配 gnode06 四卡后，sequence 默认以 .experiments 下的代码快照目录作为项目根，导致等上游 marker 约四小时。默认项目根在隔离快照下改为真实项目目录。远端原子更新同一共享入口，覆盖其余两个排队作业。只停止 1345785.0 等待 step，在原 allocation 重启，未取消作业或改配置。


### 2026-11-19T02:11:04.071010+00:00：五组Aloha10部署验证类型错误修复
三Piper100结束后已自动替换第一份已完成ManiSkill服务，A100 baseline加载成功但fixture验证把engine.generate返回的numpy.ndarray调用detach，02:08退出；其余四组未部署，全部rollout仍0/10000，不能称已在评测。仅私有serve_stage_checked.py兼容Tensor/NumPy动作转换，保留32×20/有限值/重复一致/实际stage hook/Guide-off检查，未修改模型或推理参数。编译通过，02:11左右远端loader3655719已重新启动，原waiting进程继续等待manifest后启动仿真；保留旧失败日志和Piper全部服务。GPU验证及真实首rollout仍待通过。


### 2026-11-19T03:16:51.100481+00:00：Full缓存适配遗漏修复，Baseline低成功率待诊断
Baseline已通过GPU验证并20路仿真真实推进，03:15为180/2000，4成功2.2222%，Clean1/98、Random3/82，明显异常低，不能据此宣称模型最终性能。确认实际aloha-agilex、源2995权重、归一化20D/80D映射、32exec10denoise与无视频，后续仍需定位低分根因。Full在generate入口拒绝dit_cache，原因新私有serve遗漏此前Sidecar标准sidecar_fast_runtime.install；已仅补回现有适配，不关闭cache、不改共享模型，Stage hook/重复输入验收保留。Loader增加保留已ready/live模型的接续分支，避免重启baseline；远端loader3660853已启动重试Full，后三组尚待部署，未冒称五组均运行。


### 2026-11-19T04:13:50.491589+00:00：五组Aloha10共同低分根因已数值复现并修正
新Aloha配置漏source_quaternion_order:wxyz，默认xyzw同时破坏状态和动作姿态；10真实训练样本证明旧动作旋转约120度错误，修正状态与训练完全相等、旋转往返<5e-6度。旧结果全部排除并保留INVALIDATED标记，独立wxyz_corrected_20261119目录五组重新启动，模型权重/训练/共享默认配置不改。另一故障为跨组启动无共享显存预算导致Curobo warmup OOM→planner属性缺失，新增仅该五组共享启动容量记录。详细docs/ROBOTWIN_ALOHA10_STAGE2995_EVAL_DEBUG_20261119.md。尚待首批闭环结果确认，不能把编码修复等同最终性能恢复。


## 2026-11-19T04:14:00.203668+00:00 Backbone 加辅助预测头对照

用户要求新增 Backbone+Aux Heads。隔离快照 .experiments/aloha10_backbone_aux_20261119，从三个相同tap [7,15,23]读首帧空间特征，每层独立输入共享的预测头，按原EA张量协议输出。训练中无持久token/Read/Refine/Write或Guide。保留深层三项和浅Grounding/中Relation的深监督，原系数与主干训练预算，包括新头LR 5e-5。推理走原版backbone；关闭动作写回与Sidecar的全部路由。真实小模型测试同权重动作/视频输出与baseline逐元素一致，三个tap均有辅助梯度，含阶段回归共16项通过。远端已核对Guide-On与Aux-Only的配置、数据、损失权重、5epoch和优化参数；1345786原作业仍PENDING，入口已设为Guide-On完成后接续，GPU训练未验证。


## 2026-11-19T07:22:30.784883+00:00 Full＋Guide 的 100 步预热对照

用户要求全部现有消融完成后新增 Warmup100 对照。已提交 GPU-8A100 作业1347698，四卡60小时，afterany依赖1345785/1345786/1345787。启动先检查全部关闭loss的final及 Guide/三组token/Backbone+Aux 的完成凭证，再补齐1345785来不及完成的单项loss。预计最多3组补跑，任何晚到的有效完成凭证都会跳过对应重复训练。旧作业未修改。

从Foundation154000、Guide-on、Full三tap开始，沿用已验证optimizer hook做100次只更新Sidecar的预热，ZeRO完整反传保留且主干AdamW跳过更新。正常退出保存100号完整权重。校验三stage张量、完整EOF、四rank为200micro/100更新及配置、norm、tokenizer，再显式finetune载入同run的100号权重，开新AdamW/LR调度器，解除主干延迟更新、重启相同步号和Guide ramp，完整5epoch/2995更新。两阶段均开Guide，强度0.5/ramp1000保留，activation随各自步号。只存权重，无优化器状态。

对照1345786 Guide-On直接从Foundation联合5epoch。使用相同10任务Clean、PatchWAM、global batch256、seed及损失系数；历史配套排期及数据见 EXPERIMENT_PLAN.json。远端隔离快照 .experiments/aloha10_warmup100_20261119，验证两阶段解析配置差异；实际GPU训练仍待作业依赖及资源。

## 2026-11-23T02:31Z — Aloha10 每任务 10 条的小样本学习对照

为比较同一批小样本下的学习曲线，新增独立的 `outputs/transfers/aloha10_10demo_20261123`
准备和启动脚本，部署到远端 `outputs/aloha10_10demo/job1350256`。沿用旧消融 10 个任务，
每任务从 50 条已审计 Clean 轨迹按 seed 42 固定抽取 10 条。数据窗口 30197，补齐到 30208，
全局 batch256，每 epoch 118 更新，5 epoch 590 更新。两种归一化都仅拟合所选 100 条。
OpenWAM 两组从 Foundation154000 起训，Baseline 用 ColorJitter，完整三层 Sidecar 用
PatchWAM 与 Guide（强度 0.5、ramp 1000）；两组均无额外 Sidecar 预热。π0.5 复用
OpenPI JAX/FSDP4 全参训练和官方 pi05_base，隔离例程适配三相机及原生绝对 EEF20，
每卡 16、acc4；沿用首条 seen 指令的既有 archive 配方。OpenWAM 保留原有 seen 指令采样。
每组保留约第 2、4、5 epoch 的评估权重，关闭训练 state 保存。共用仓库训练和模型逻辑未改。

## 2026-11-23T02:52Z — 小样本后两组仅存最终权重

调整 `aloha10_10demo_20261123` 隔离启动和验收配置，将 π0.5 与 Sidecar 的周期保存
间隔设为总更新数加一，只核验并保留 5 epoch 的最终权重。正在运行的 ColorJitter
Baseline 按用户要求继续原进程与保存设置。

## 2026-11-23T08:43Z — Aloha50 每任务 10 条的扩展对照

将 Aloha10 小样本对照扩展到原 Clean50 全部 50 个任务。独立脚本与配置在
`outputs/transfers/aloha50_10demo_20261123`，保留已有 10 个任务的精确轨迹清单，
新增 40 个任务按相同 seed 每任务抽 10 条。只使用 500 条拟合归一化。109311 个原始窗口
补齐到 109312，4×32×acc2，427 更新/epoch，5 epoch 合计 2135 更新。两组分别从
Foundation154000 用 ColorJitter Baseline 与 PatchWAM+Grounding Guide 完整三层
Sidecar 训练，无额外 Sidecar 预热，仅保存最终评估权重。复用 gnode06 的 1350256；
远端日志在 `outputs/aloha50_10demo/job1350256`，共享模型及训练代码未改。

## 2026-12-05T08:41Z — 论文数据集中备份

按论文定稿和实际训练清单，在 `/remote-home/jinminghao/datasets/OpenWAM_paper_dataset_backup_20261205` 建立独立备份。官方标准数据、上游 ZIP 和官方派生 Clean EA-RSIG-v3 原样复制。自采四源保留 52,204 条及其原划分，只在精简媒体副本省去 ManiSkill/RLBench 的已识别稠密深度、分割字段。保留原 RGB、动作状态、场景、相机、回放元数据及训练标签，重定向副本清单并保留原清单供追溯。五个样本的训练读取对比通过，全量复制与核验已启动。过程及验收口径见 `docs/PAPER_DATASET_BACKUP_20261205.md`。

2026-12-05T16:36Z：归档训练数据全量复制与核验完成，共 985,741 文件、1,529,992,990,139 字节。生成 `BACKUP_READY.json`，官方 Aloha 和自采四源训练/验证/测试的加载抽查通过。仿真回放依赖完整性仍待验收。
