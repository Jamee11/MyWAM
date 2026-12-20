# Aloha10 stage深度与数量匹配消融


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


## 2026-11-18T08:51:13.537377+00:00：五组完整训练及最终权重已全部完成
实时远端CST2026-11-18 16:49核验：1339462 Full→shallow→middle与1336778 baseline→deep均sequence exit0。五组每组四rank最终2995optimizer/5990micro/epoch4，loss全部有限；每个checkpoint_step_2995.safetensors均header/data_offsets/EOF一致，norm与tokenizer存在。baseline文件24813767464B，Full24862363126B，三个单层各24833944766B。最后middle于CST11月18日15:29:17保存完成；shallow04:27:02、deep04:22:32完成。
1336778 Slurm在05:12:50因原24h时限TIMEOUT，但深层训练与最终保存早于截止约50分钟，sequence已成功；该allocation timeout不能解读为训练失败。1339462原72hallocation仍RUNNING，仅原holding step .0，当前已无本轮训练step，保留至CST11月19日06:00:44（查询时剩13h10m）。未取消/新增作业、未修改模型/训练代码、未发起大权重回传。
本次核验为完成计数、有限性及结构/EOF，不是完整文件SHA或闭环表现；后续导出时逐文件SHA核验，配对评估五组后再解读三stage与深度作用。


## 2026-11-18T09:12:45.650953+00:00：组件/监督消融资源与首实验
用户授权新增mhan0035四卡72h、GPU-8A100两份四卡30h及1339462余量补充消融，要求与Aloha10五组匹配。已提交1345785/1345786/1345787，未指定节点，无dependency/hold，sleep独立保留allocation，可编辑command未部署前仅等待、不误跑旧实验。拟计划见 outputs/transfers/ablation_followups_20261118/EXPERIMENT_PLAN.json；上一轮Full已经Guide-Off，因此补Guide-On而非重复关Guide。当前1339462 no_aux保持完整三stage/15token/ReadRefineWrite，只设置aux_loss_scale=0，fresh Foundation5ep，不加载旧Full或延长其run。沿用冻结代码无需核心架构改动；token物理旁路及各监督配置尚待实现，不能宣称已启动。所有新训练不保存state。

## 2026-11-18T09:33:06.831913+00:00 Aloha10 组件与辅助监督消融已部署

参考组为上一轮 Aloha10 Full 三层 Guide-Off。每组从相同 Foundation154000 开始，使用相同 Clean500/10任务、PatchWAM、seed42、4卡×32×acc2、5 epoch、2995次更新和修正梯度累积。只保存最终权重，无训练 state。

1339462 三类辅助 loss 全关保留完整 Sidecar，aux_loss_scale=0。新作业 1345785 先关 Grounding token，再依次单独关 Grounding、Relation、Motion/Plan loss。1345786 跑唯一 Guide-On 对照，strength=.5、ramp1000、uniform_mix=.5。1345787 依次关 Relation、Motion/Plan token。新作业等 no_aux 最终权重和四 rank 步数验收。单独关 loss 进一步等待四组 Guide/token 的完成标记，固定时限内若排队相差过大，须按实际进度补剩余实验。

关 token 时保留 checkpoint 张量尺寸和初始化，通过有效位屏蔽对应 token 进入 Refine/Write 并关闭其辅助监督，保留 Summary token。逐项关 loss 保留全部 token，关闭对应深层监督和最终监督的权重，其余权重维持。两种实验分别检验信息通道和训练监督，不能互相替代。除 Guide-On 外全关 Guide。Write-Off 与 Refine 注意力旁路保留配置，暂缓加入队列。

远端从上一轮训练快照建立隔离副本 .experiments/aloha10_components_20261118，逐一核验九份配置的 Guide、token mask、loss 权重和训练预算，并原子安装三个可编辑入口。17项相关 CPU 测试通过，另以扰动屏蔽 token 验证三层 Refine/Write 隔离。三个新作业仍为 Priority 排队，未做这些新配置的实际 GPU 更新验收。当前 no_aux 已实测到 59 次更新，EA 加权 loss 为0。


## 2026-11-18T11:14:47.964781+00:00 最终权重回传与远端清理

本地 outputs/1118-ablation-for-part 五组各自目录，54份源文件SHA256回传通过且删除前再次全部通过。按用户授权仅删除远端原始五份 checkpoint_step_2995.safetensors，共124177964888 bytes，日志与配置保留。远端 transfers 检查无本批权重打包副本。清理后GPFS配额524/1024 GiB。本地凭证见 transfer/remote_cleanup_receipt.json。


## 2026-11-19T02:07:25.352098+00:00 修复组件消融接续入口

1339462 三类辅助 loss 全关组四 rank 达 2995/2995，最终权重北京时间 04:15 保存，训练 step exit 0。1345785 06:01 分配 gnode06 四卡后，sequence 默认以 .experiments 下的代码快照目录作为项目根，导致等上游 marker 约四小时。默认项目根在隔离快照下改为真实项目目录。远端原子更新同一共享入口，覆盖其余两个排队作业。只停止 1345785.0 等待 step，在原 allocation 重启，未取消作业或改配置。


## 2026-11-19T04:14:00.203668+00:00 Backbone 加辅助预测头对照

用户要求新增 Backbone+Aux Heads。隔离快照 .experiments/aloha10_backbone_aux_20261119，从三个相同tap [7,15,23]读首帧空间特征，每层独立输入共享的预测头，按原EA张量协议输出。训练中无持久token/Read/Refine/Write或Guide。保留深层三项和浅Grounding/中Relation的深监督，原系数与主干训练预算，包括新头LR 5e-5。推理走原版backbone；关闭动作写回与Sidecar的全部路由。真实小模型测试同权重动作/视频输出与baseline逐元素一致，三个tap均有辅助梯度，含阶段回归共16项通过。远端已核对Guide-On与Aux-Only的配置、数据、损失权重、5epoch和优化参数；1345786原作业仍PENDING，入口已设为Guide-On完成后接续，GPU训练未验证。

异常低成功率审计：五组均加载Foundation154000，rank0各5990条有限指标、2995次更新、相同lr曲线和归一化SHA。首末300 micro-step均值 action loss 约0.01052–0.01057→0.000386–0.000403，video 约0.170→0.119，四Sidecar加权EA约0.108–0.112→0.0495–0.0503。官方数据训练reader按wxyz转Rot6D，旧评测客户端缺少source_quaternion_order默认xyzw。10真实初始帧复核修正后与训练状态逐元素一致；旧旋转下发偏约120°。旧结果已作废，修正评测另启并等待有效rollout。Loss为训练集指标，不能单凭下降排除小样本配方/闭环泛化问题。


## 2026-11-19T07:22:30.784883+00:00 Full＋Guide 的 100 步预热对照

用户要求全部现有消融完成后新增 Warmup100 对照。已提交 GPU-8A100 作业1347698，四卡60小时，afterany依赖1345785/1345786/1345787。启动先检查全部关闭loss的final及 Guide/三组token/Backbone+Aux 的完成凭证，再补齐1345785来不及完成的单项loss。预计最多3组补跑，任何晚到的有效完成凭证都会跳过对应重复训练。旧作业未修改。

从Foundation154000、Guide-on、Full三tap开始，沿用已验证optimizer hook做100次只更新Sidecar的预热，ZeRO完整反传保留且主干AdamW跳过更新。正常退出保存100号完整权重。校验三stage张量、完整EOF、四rank为200micro/100更新及配置、norm、tokenizer，再显式finetune载入同run的100号权重，开新AdamW/LR调度器，解除主干延迟更新、重启相同步号和Guide ramp，完整5epoch/2995更新。两阶段均开Guide，强度0.5/ramp1000保留，activation随各自步号。只存权重，无优化器状态。

对照1345786 Guide-On直接从Foundation联合5epoch。使用相同10任务Clean、PatchWAM、global batch256、seed及损失系数；历史配套排期及数据见 EXPERIMENT_PLAN.json。远端隔离快照 .experiments/aloha10_warmup100_20261119，验证两阶段解析配置差异；实际GPU训练仍待作业依赖及资源。

本轮12项CPU回归通过，覆盖主干延迟更新、原Foundation加载、联合训练切换及原五组预算，远端两阶段Hydra解析对照通过。


## 2026-11-19T07:31:28.270534+00:00 Warmup100 转 mhan0035 排队

按用户明确要求取消 GPU-8A100 的 1347698，sacct 已确认 CANCELLED。新作业 1347721 已在 mhan0035 排队，申请单节点4卡60小时，仍依赖1345785、1345786、1345787结束，启动后先补齐未完成的逐项loss，再执行100更新预热和Full＋Guide 5epoch。原三个作业保留。


## 2026-11-20T14:39:15.766039+00:00 两个组件消融回传

1345785 Grounding token 关闭、1339462 三类辅助 loss 全关均已2995/2995、四rank有限，远端最终权重完整。通过SFTP以 no_ground_tokens、no_aux 目录依次回传 outputs/1118-ablation-for-part；源清单28文件、最终权重加配置/tokenizer/norm/四rank指标/训练日志。启动时仅首份传输中；各目录 TRANSFER_COMPLETE.json 表示其全套通过目标侧SHA256。


### 2026-11-20T15:27:07.874300+00:00 新增组件消融的闭环评测

已在 L20 分别启动 no_aux（GPU 1，31500–31519）和 no_ground_tokens（GPU 2，31600–31619）的 2995 步权重服务，两组均来自 outputs/1118-ablation-for-part，已具备回传验收记录。no_aux 保留三层 Sidecar 和全部 token，辅助损失权重为 0。no_ground_tokens 保留三层 Sidecar，屏蔽 Grounding token 并关闭对应预测损失。两组均为 Guide-Off，任务列表与 Full 一致。

评测目录 outputs/robotwin_eval/aloha10_component2995_two100_20261120。沿用修正后的 10 任务、Clean 和 Randomized 各 100 条、wxyz、原生专家筛选、32 动作/10 去噪和相同 DiT 缓存。4090 经 SSH 访问 L20 模型，两个主机按共享显存预算调度仿真。启动脚本先核对实际 stage、token 和辅助损失配置，再派发。结果在该目录 comparison.json 与各组 final_results.json，按任务和条件与前一轮 Full 对照。


## 2026-11-20T15:35:13.606962+00:00 独立消融改为并行调度

按用户更正移除所有跨实验的Slurm依赖及训练启动门槛。1347721原号保留，mhan0035 4卡60h改资源排队，获卡即跑100步预热→Full+Guide 5epoch，随后补只关Motion/Plan loss。暂停的是1345785.1的空等step；守住原allocation与已完成Grounding token结果，启动只关Grounding loss→只关Relation loss。1345786、1345787保持独立抢占调度，所用隔离快照也已移除开训等待。相同allocation内后继实验按配置接续；仅Warmup自身两个阶段需要同run权重输入。

## 2026-11-20 15:53 UTC 本地 Write-Off 与 Refine 自注意力消融

本地四张 A100（物理 GPU 2–5）运行两组远端尚未安排的匹配消融。Write-Off 将 action_conditioning 设为 false，保留三层 Read、Refine 和辅助监督。Refine-Off 关闭三层 Refine 自注意力，保留 Read、逐 token FFN、Write 和辅助监督。各自从官方 Foundation154000 初始化，使用 Clean500/10 任务、PatchWAM、Guide-Off、全局 batch 256、修正后的梯度累积、seed42 和 5 epoch（2995 次更新），仅保存最终权重及评估资产。

CPU 预检逐个核对 500 份 HDF5 的大小与 mtime、标签哈希和 10 个实际训练样本。任务名单、训练窗口数、归一化哈希和更新预算与远端参考组一致。Write-Off 完整加载 Foundation 后，按用户授权释放 GPU 2–5 上的 16 个闲置 OpenWAM 评测服务。四张卡均释放至 81151 MiB，随即启动 Write-Off 的四 rank 进程。Refine-Off 使用独立的 CPU 加载及优化器，在同一四卡资源上接续。两组的配置、权重预加载凭证和日志保存在 `outputs/aloha10_component_ablation/joblocal_gpu2345_20261120`。远端 1345785 已持续更新，另外三个远端作业进入各自分区正常排队，Slurm 依赖均为空。

训练启动后核对四 rank 更新及有限损失。各组完成后，在与 Full 一致的 Aloha10 wxyz 闭环协议下测试。

GPU 2–5 在释放评测服务后随即被当前容器不可见的作业占用，各卡当时只剩 18793 MiB。Write-Off 启动进程在首次参数更新前退出。按用户要求关闭本地等待器和剩余 CPU 预加载，保留预检记录。

## 2026-11-20 16:00 UTC 本地两组转入远端 1347721

保持现有四个 Slurm 作业和原时限。在 1347721 的独立入口中新增 Write-Off 与 Refine-Off，仍使用原三层 Guide-Off 基线和相同训练预算。该作业获卡后执行 100 步预热接 Full＋Guide、单关 Motion/Plan loss、Write-Off、Refine-Off，约 44–48 小时，申请 60 小时。三个约 30 小时的其他作业各自已有两组，余量不足以稳妥再放一组。所有作业的 Slurm 依赖均为空。

使用 1347721 实际入口进行五阶段 CPU 配置预检，核对 10 任务、PatchWAM、四卡 batch32/acc2、5 epoch、各组单独的输出路径和只保存权重。新两组分别确认 action_conditioning=false 和 refine_attention=false，其余辅助损失权重与 Full 相同。远端凭证为 `outputs/aloha10_component_ablation/job1347721/COMPONENT_PLAN_20261120.json`。新增两组尚待 Slurm 分配 GPU。


### 2026-11-21 00:56 UTC 组件消融评测完成

两组均完成 10 任务 × 两域 × 100，所有条件各有 100 个唯一有效 seed。no_aux 综合 1608/2000（80.40%），Clean 908/1000，Randomized 700/1000。no_ground_tokens 综合 1563/2000（78.15%），Clean 898/1000，Randomized 665/1000。较上一轮 Full 的 76.95% 分别高 3.45 和 1.20 个百分点。新组推理在 L20，Full 在 A100，以上为同评测协议的描述性比较。正式汇总见 outputs/robotwin_eval/aloha10_component2995_two100_20261120/comparison.json。


### 2026-11-21T07:51:28.008200+00:00 Grounding loss 与 Warmup100＋Guide 闭环评测

新批目录 outputs/robotwin_eval/aloha10_guide_and_groundloss2995_two100_20261121。两份最终 checkpoint 来自 outputs/1118-ablation-for-part，各自权重及配套文件已通过回传验收。Full＋Guide 先预热100次再联合更新2995次，部署在 L20 GPU 5，推理保持 Guide 强度0.5、uniform mix 0.5。Grounding Loss-Off 部署在 L20 GPU 6，三层 Sidecar 和全部 token 保留，ground_weight=0，其余辅助监督按该权重配置。两组权重并行加载，评测队列先释放 Full＋Guide，45 秒后再放行另一组。两台机器分配仿真，4090 经 SSH 访问 L20 模型。

延续固定10任务、Clean/Randomized各100条、原生专家筛选、wxyz、32动作/10去噪和同一 DiT 缓存。每组2000条，共4000条，最终汇总写 comparison.json。此前七组各自训练2995次。本次 Full＋Guide 有额外100次预热，解读时需同时考虑预热及 Guide。

## 2026-11-21 08:08 UTC 新增两组无 PatchWAM 对照及释放 1345785

用户要求 1345785 当前 Relation loss 消融保存后释放四卡，并立即在 mhan0035 独立排队申请 72 小时。已提交 1350256，单节点四卡、24 CPU、240G、72 小时，Dependency=(null)。可编辑命令为远端 `scripts/cluster/aloha10_component_nopatch72_command.sh`，启动后依次训练 Baseline no PatchWAM、Full no PatchWAM。其他消融沿用原分工。两组复用原第 1 轮隔离快照配方，仅关闭 PatchWAM，ColorJitter 和 Guide 均关；同 Foundation、10 任务、5 epoch、全局 batch256、2995 更新，只保存最终权重。两组实际入口 CPU 配置均解析通过，结果路径为 `outputs/aloha10_component_ablation/job1350256`，GPU 训练等待分配。

远端 `transfers/aloha10_nopatch72_20261121/release1345785.py` 的后台 PID 1333439 每 30 秒检查一次。只有最终 2995 权重、落盘标记、序列完成凭证一致且无训练 step 时，才结束 1345785 分配。当前训练仍在推进。

## 2026-11-21 08:15 UTC 1345787 原号延到 36 小时并拆分无增强对照

mhan0035 的 1350256 当时预计北京时间 11 月 23 日 03:34 才获卡。按用户要求使用 scontrol 将原 GPU-8A100 作业 1345787 从 30 延到 36 小时，保持原 job ID 和提交时间，依赖为空。该作业继续先跑 Relation token off、Motion/Plan token off，随后独占执行 Baseline no PatchWAM；1350256 只执行 Full no PatchWAM。两份命令及训练入口修改前均在 transfers/aloha10_nopatch72_20261121 保存备份。用各自实际 Slurm ID 做 CPU 解析预检均通过。估算 1345787 三组用约 33–35 小时；实际吞吐与分配时间尚待确认。

## 2026-11-21 11:34 UTC 同 seed 闭环复核与当前归因

从已完成评测的 final_results.json 定位各条件原始 client.log，使用 native_episode_resume.read_prefix 逐回合核对 seed 与累计成功数，再按任务、域和 seed 求交。Full 对 Baseline 在 1805 个共同 seed 上赢 144、输 190，净差 -2.55 个百分点，Clean -2.84、Randomized -2.25。Deep 对 Baseline 在 1797 个共同 seed 上综合 +0.39，Clean -2.43、Randomized +3.25。No-Aux 对 Baseline 在 1777 个共同 seed 上综合 +0.84，Clean -2.58、Randomized +4.29；相对 Full 的 Randomized 在 891 个共同 seed 上 +6.51。此前全量综合为 Baseline 79.20%、Full 76.95%、Deep 79.30%、No-Aux 80.40%。共同 seed 仍需核对指令、渲染随机参数和推理噪声，同一配置仅一个训练 seed，No-Aux 与首批模型的推理硬件也不同。

Full 最近 300 个 microstep 的三个 Write gate 中位数约为 -0.000010/-0.000199/-0.000169；加权 EA loss 的中位数约为 0.0498。Write gate 量级提示动作写回可能较弱，需同输入测实际动作残差和关 cache 的 Write-On/Off 差异。EA 标量大小无法直接判断它与动作任务在共享参数上的梯度是否冲突。500 条轨迹（每任务 50 条）产生约 15.3 万个重叠窗口，适合固定预算筛查。本轮数据和单训练 seed 的结果不足以确认更广任务或更大数据量的效应。

后续先完成训练版 Write-Off、Backbone+Aux Heads 和 Sidecar×PatchWAM 的 2×2。固定评测输入复核主要比较，补报每任务的 Clean 与 Randomized 差异。若只追加一组训练，先依据上述对照和实际动作残差选择干预，再用追加训练 seed 复核关键结论。

### 2026-11-21 当前 10 任务与旧 Guide15000、官方成绩对照

以相同 10 任务的 Clean 和 Randomized 各 100 条复算。综合成功率依次为旧 50 任务训练 Guide15000 81.00%、no_aux 80.40%、Deep 79.30%、本地 Baseline 79.20%、no_ground_tokens 78.15%、Shallow 77.65%、Full Guide-Off 76.95%、Middle 76.80%、官方 OpenWAM-α 73.65%。no_aux 的 Randomized 70.00% 为已完成组最高，较本地 Baseline +4.90 pp，Clean −2.50 pp，综合 +1.20 pp（8 胜 2 负）。同训练量本地 Baseline 已较官方高 5.55 pp，外部差值包含训练与运行差异。新版 Warmup100 → Full＋Guide 和 Grounding Loss-Off 尚在运行，本次未纳入完整成绩。旧 Guide15000 训练任务和更新数不同，公共结果无逐条配对。

## 2026-11-21 12:48 UTC 清理已回传的四份远端最终权重

按用户要求，仅删除 no_aux、no_ground_tokens、no_ground_loss、guide_full_after_warmup100 的远端 2995 步权重。四份均在本地及远端重新计算 SHA256，与原始 SFTP 清单一致。远端实际删除 99,449,452,504 字节，并复查四个路径已无权重文件，100 步预热权重仍保留。清理凭证位于远端 `transfers/ablation_cleanup_20261121/REMOTE_CLEANUP_COMPLETE.json`。

## 2026-11-22 11:15 UTC Full 无 PatchWAM 的最终权重验收

1350256 的 full_no_patchwam 四个 rank 已完成 5990 microstep / 2995 更新，最终权重于北京时间 08:36:40 落盘。隔离入口调用旧版本 validate_run 时因 expected_stages 参数不兼容退出。已备份并将该隔离快照中的校验器换成在其他组件消融使用的版本，对已有权重核对 safetensors 结尾、三层张量、四 rank 有限指标及最终步数、配置、归一化、tokenizer、落盘标记，生成 full_no_patchwam_complete.json。训练未重跑，共享训练代码未修改。修复同时覆盖 1345787 接续的 baseline_no_patchwam。


### 2026-11-21 19:54 UTC Warmup100＋Guide 和 Grounding Loss-Off 评测完成

两组共完成 4000 条，每组 20 个任务条件各 100 个唯一 seed。Warmup100 → Full＋Guide 成功 1516/2000，Clean 895/1000，Randomized 621/1000，综合 75.80%。Grounding Loss-Off 成功 1575/2000，Clean 906/1000，Randomized 669/1000，综合 78.75%。相对此前 Full Guide-Off 的 76.95%，分别为 −1.15 和 +1.80 个百分点。前者额外做了 100 次预热，不能将与 Full 的差值单独归因于 Guide 或预热。完整结果见 outputs/robotwin_eval/aloha10_guide_and_groundloss2995_two100_20261121/comparison.json。

## 2026-11-22 11:18 UTC 将剩余 Baseline 无增强组移至 1350256

Baseline no PatchWAM 是唯一尚未进入训练的既定实验。CPU 配置核对通过后，在已有 1350256/gnode06 四卡分配中启动 step 1350256.1。独立入口按 Slurm Job ID 只在 1350256 启动该 Baseline，原 1345787 完成 Motion/Plan token 消融后跳过此组。其正在运行的 token 消融及 1347721 的 Refine 消融继续。按用户要求 1345786/gnode13 已在北京时间 19:17:23 释放，原 Guide-On 和 Backbone+Aux Heads 已完成。

### 2026-11-22 Guide-On 和 Relation Loss-Off 评测启动

两组回传验收已完成，使用各自 2995 步权重和配置。Guide-On 从 Foundation 直接联合训练 5 epoch，部署于 L20 GPU 3，推理保持 Guide 强度 0.5。Relation Loss-Off 保留三层 Sidecar 与全部 token，将 Relation 辅助损失权重置零，部署于 L20 GPU 4。沿用 Aloha10 的 wxyz、原生专家筛选、32 动作/10 去噪及同一缓存。L20 和 4090 执行仿真，每组 2000 条。启动和结果记录见 outputs/robotwin_eval/aloha10_relationloss_and_guide2995_two100_20261122。

### 2026-11-22 Relation Token-Off 和 Plan Loss-Off 评测接续

两个传输已验收的 2995 步权重在 L20 GPU 1/2 并行加载。复用已完结的 no_aux、no_ground_tokens 服务显存，保留原始结果和权重。Guide-On 与 Relation Loss-Off 继续收尾，两批共用启动显存预算。Relation Token-Off 屏蔽 Relation token，同时关闭对应监督。Plan Loss-Off 保留所有 token，只关闭 Motion/Plan 辅助损失。沿用修正后的 Aloha10 评测，两组共 4000 条，模型在 L20、仿真在 L20 和 4090。运行目录 outputs/robotwin_eval/aloha10_relationtokens_and_planloss2995_two100_20261122。

### 2026-11-22 剩余五个 checkpoint 自动接续

五份均通过回传验收。复用已完整测完的 Warmup100＋Guide 和 Grounding Loss-Off 模型槽，L20 GPU 6 优先加载 Plan Token-Off，GPU 5 加载 Full No-PatchWAM。Write-Off、Refine-Off、Backbone＋Aux Heads 按可用 L20 模型卡接续。释放范围仅限有完整终报的本系列服务。三批仿真共享启动显存预算，暂缓向正加载模型的卡加派仿真。下一批结果目录 outputs/robotwin_eval/aloha10_remaining_five2995_20261122，每组 10 个任务两域各 100 条。

17:49 UTC，GPU 5/6 上仍在运行的仿真扩张显存，导致两份新权重首次搬入 GPU 时 OOM。保留原仿真和失败日志，剩余五组重新入自动队列。新启动需要同一卡连续 20 秒有至少 28,500 MiB，加载期间暂停在该卡新派发仿真，OOM 自动冷却重试。仍只释放已完成并通过结果审计的旧模型服务。

## 2026-11-23 02:11 UTC 十九组训练全部完成

1350256.1 的 Baseline 无 PatchWAM 训练于北京时间 06:09 以 0:0 退出。四个 rank 均为 5990 microstep、2995 optimizer updates，最终权重 24,813,767,464 字节，已生成完成凭证。1350256 仍保留四卡但无训练 step。Motion/Plan token 关闭与 Refine 自注意力关闭的最终权重已完成 SFTP 和 SHA256 校验，本地共 18 组；最后一份 Baseline 无 PatchWAM 已启动回传校验流程。

2026-11-23 02:28 UTC，继续利用可用显存并行评测。当前 L20 和 4090 单卡余量低于现有仿真启动预算，A100 亦无完整模型加载空间。给剩余不超过 30 条且即将释放的 Guide-On / Relation Loss-Off 模型卡登记交接预留，既有 rollout 自然完成，随后由剩余五组监督器接续 Write-Off、Refine-Off、Backbone＋Aux Heads。

## 2026-11-23 02:31 UTC 10 任务每任务 10 条的小样本对照

沿用原 10 任务的 Clean 训练源。各任务按轨迹文件名排序，用 seed 42 固定抽取 10 条，
100 个轨迹 ID 固定在远端 `outputs/aloha10_10demo/job1350256/data/DATA_READY.json`。
原有 HDF5 文件通过硬链接复用，π0.5 的动作由同一个 OpenWAM Aloha reader 的 wxyz
转换生成，三路相机沿用 RoboTwin legacy RGB 解码。OpenWAM 由子集统计得到 min-max，
π0.5 由子集统计得到 quantile。30197 原始窗口补齐到 30208，三组全局 batch256，
118 optimizer updates/epoch，5 epoch 共 590 更新。交叉模型比较衡量完整训练配方，
配套协议差异包括各自的 Foundation、优化策略、归一化及语言处理。Guide ramp1000 沿用
此前对照，本轮 590 步内未到设定的满强度。用闭环成功率与耗时比较中间权重，
避免直接比较 OpenWAM 与 π0.5 的 loss 数值。

当前 1350256.2 在同一四卡分配上安排 ColorJitter Baseline → 标准 π0.5 → PatchWAM
+ Guide 完整 Sidecar，已确认正式训练 step 启动。序列路径 `outputs/aloha10_10demo/job1350256`。
旧 19 组消融最终包均已完成回传及本地校验。

北京时间 10:35，第一组 ColorJitter Baseline 四 rank 均已完成 4 次更新，当前约 6.36 秒/microstep，第一组估计还需约 2 小时 10 分钟。π0.5 已在 CPU 验收归一化、10 个任务的真实三视角样本、EEF20 动作及模型输入变换。其首次 GPU 更新与闭环待验。两次中间权重由各原生训练器保存于约 2、4 epoch，OpenPI 的保存索引为零基且按索引触发，两次中间保存实际为 237 和 473 次更新，最终为 590。

北京时间 10:52，按用户要求将尚未启动的 π0.5 和完整 Sidecar 改为仅保存第 5 个 epoch 的最终评估权重。周期保存间隔为 591，大于 590 步预算。π0.5 保留原生零基最终目录 589，Sidecar 最终权重编号为 590。已经在跑的 ColorJitter Baseline 继续沿用进程内保存配置，保留其原定中间权重。三组仍不保存训练 state。

2026-11-23，新回传的 Baseline No-PatchWAM 2995 权重已验收并追加队列。确认无 Sidecar 且关闭 PatchWAM。沿用同一 10 任务、Clean 与 Randomized 各 100，供 Baseline 与 Full 在有无 PatchWAM 下对照。优先保持已入队三组的模型卡交接，之后等待可用 L20 模型槽。队列目录 outputs/robotwin_eval/aloha10_baseline_no_patchwam2995_20261123。

北京时间 12:02，按用户请求清理了上一轮剩余 10 份已回传的最终权重。先在本地和远端重算 SHA256 并与传输清单比对，然后按精确路径删除共 248538545850 字节。远端凭证为 `transfers/ablation_cleanup_20261123/REMOTE_CLEANUP_COMPLETE.json`。新一轮 10 条每任务实验和旧组配套文件未纳入清理。

## 2026-11-23 08:43 UTC 50 任务每任务 10 条扩展对照

原 10 任务的子集逐轨迹相同。50 任务共 500 条 Clean，109311 个实际窗口，补齐后
109312，427 updates/epoch、5 epoch 共 2135，约为原 10 任务的 3.62 倍。CPU
检查了 500 条轨迹的路径/大小/mtime/标签哈希与 50 个真实读取样本。归一化仅来自
子集。1350256.3 在原四卡分配中启动，ColorJitter Baseline 后接完整
PatchWAM+Guide Sidecar，两组均只保存最终评估权重。预计总计约 16–17 小时。
原 Aloha10 三组 5 epoch 最终权重回传至 `outputs/1123-learning-efficiency`。

2026-11-23 09:18 UTC，Relation Token-Off 已验收并卸载模型，但 GPU 1 被仿真继续补位占满。给 GPU 1 添加交接预留，现有仿真自然退出后加载 Backbone＋Aux Heads。GPU 2 的 Plan Loss-Off 进入最后 35 条时同样停止派新仿真，便于后续装载 Baseline No-PatchWAM。

2026-11-23 10:17 UTC，三路较长仿真在下一条 rollout 持久化后交回原队列续跑，腾出 L20 GPU 1，Backbone＋Aux Heads 已通过推理验收并开始仿真。Baseline No-PatchWAM 已解除前序等待，继续等足够模型显存。新增全批监控 all19_status.json，核对 19 组对应 38,000 条、每组 20 条件及每条件 100 个唯一 seed。

10:22 UTC，Baseline No-PatchWAM 的排队监督器因单次 nvidia-smi 查询超时退出。已仅清理该队列的旧转发与报告进程，恢复监督器并使显存查询失败时清空当前稳定计时后继续重试。其他模型和仿真继续运行。

### 2026-11-23 每任务 10 条训练轨迹的样本效率评测

18:49 UTC 按用户要求关闭已验收的 Piper 21952 真机服务，L20 GPU 6 的空闲显存用于加载 10-demo Baseline 590。Full＋Guide 590 将接续 Write-Off 2995 的 GPU 3 模型槽，其余有效仿真继续推进。Write-Off 的 `put_bottles_dustbin / demo_randomized` 在 4090 遇到 cuRobo 预热 OOM，后续的 `left_planner` 异常来自同次初始化失败。只调整该组私有调度器，从已有 98 条继续，剩余仿真在有足够显存时派到 L20，专家筛种子和动作协议保持原样。

π₀.₅ EMA 589 已通过三视图 EEF20 推理验收，实际加载的归一化统计与训练配套文件逐字节相同。早期闭环分数极低，保留为阶段记录，正式结果以完整验收为准。两批进度分别见 `aloha10_remaining_five2995_20261122/all19_status.json` 和 `aloha10_learning_efficiency_10demo_three100_20261123/comparison.json`。

19:04 UTC，Write-Off 的最后两条已迁至 L20 GPU 6。在 GPU 6 上归还三条当时未写入新结果的候选 rollout 给原队列，历史有效数据仍由原生接续入口读取。相关调度器已恢复，GPU 3 的模型交接由后台负责。Baseline 590 已通过模型验收并取得首批闭环结果。固定输入请求也复核了 π₀.₅ 的 32×20 输出与实际服务状态，尚未定位其低成功率的根因。

2026-11-24 01:28 UTC，Baseline No-PatchWAM 的 `place_burger_fries / demo_randomized` 在 96 条后遇到 OIDN 显存错误，累计第 20 次尝试触发控制器退出。将该实验的重试额度从 20 提至 30，沿用原控制器重启和有效前缀接续流程。评测目标仍为每条件 100 条。

### 2026-11-24 01:33 UTC π₀.₅ 动作误差诊断

闭环 57/1,632 成功，57 条成功全部来自 `open_microwave`（Clean 30/47、Randomized 27/60），其余九个任务 0/1,525。对 `adjust_bottle`、`beat_block_hammer`、`open_microwave` 各取三条本轮训练轨迹，每条在开头和接近首次夹爪闭合的时点各取一个 32 步块。在线服务对同一训练图像、原始指令和对应的 20 维 EEF 状态输出动作，逐步与下一帧专家动作比较。18 个 chunk 的主运动臂平均位置欧氏误差 π₀.₅ 4.77 cm、OpenWAM Baseline 0.79 cm，平均姿态误差 15.07°、2.10°。9 个抓取窗口的夹爪开度 MAE 为 0.210、0.012。固定噪声初始化的离线小样本显示已在示范分布上存在差距，无法由随机化单独解释。

用 100 条原始训练轨迹、30,197 个状态–动作对复算 checkpoint 中的均值。按 wxyz 解码，状态和动作最大维均值差均低于 1.4e-6，按 xyzw 则分别为 0.940、0.942。π₀.₅ 正式仿真继续使用 wxyz。该验证未修改服务或闭环协议。训练日志中的去噪损失从 0.2027 降到第 500 步的 0.0044，不能当作物理空间动作误差。此次证据仍不能确定是训练数据量、初始化与优化配方、EMA，还是动作重规划频率造成差距。后续如需隔离 32 步执行的影响，可用固定 seed 做 8 步与 32 步重规划配对，正式评测仍沿用 32 步。逐样本记录在 `outputs/robotwin_eval/aloha10_learning_efficiency_10demo_three100_20261123/pi05_training_chunk_audit_20261124.json`。

### 2026-11-24 04:29 UTC Aloha50 十条训练轨迹速测排队

评测两份 `outputs/1123-learning-efficiency/aloha50` 的 step 2135 权重，分别为 ColorJitter OpenWAM Baseline 和 PatchWAM Full Sidecar + Guide。两组均为 50 个任务各 10 条 Clean 训练轨迹、5 epoch。用训练清单与历史标准速测清单核对，50 个任务一致。每个 checkpoint 测 Clean 和 Randomized 各 30 条/任务，共 3,000 条，两组共 6,000 条。

复用已验收的 Aloha 原生专家筛选、wxyz 转换、32 步执行、10 步去噪和 Eager/DiT cache 流程，关闭视频。独立目录 `outputs/robotwin_eval/aloha50_learning_efficiency_10demo_two30_20261124` 已启动监督器和 4090 端口转发。等待 19 组消融全部验收，届时随可用 L20 显存逐组加载，仿真在 4090 和 L20 上调度。三个现有 10 任务评测继续原定 100 条/条件。速测分数以各条件得到 30 个唯一 seed 且通过原生日志与模型验收为准。

### 2026-11-24 07:04 UTC 最后一个消融条件的耗时核查

Baseline No-PatchWAM 的 `put_bottles_dustbin / demo_randomized` 为 78/100，单实例沿按序专家筛选接续。第 61–78 条里 9 条失败跑满 1,700 个控制步，期间专家筛选也记录了被跳过的种子。当前 attempt15 未见 OOM。20 秒内采样到 54 个控制步（约 2.70 步/秒），按这个速率跑满约 10.5 分钟，另有专家筛选和场景初始化。相同阶段模型日志的去噪中位数约 0.36 秒/32 步块，约 53 个块的纯去噪量级约 19 秒。GPU 5 同时运行五个已核实仍存活的 eval worker，采样时 99–100% 利用率。GPU 共享可能加重长尾，尚未做同 seed 的独占卡测速。未修改当前评测协议或进程。

07:08 UTC 按用户要求将这一条件迁移到 RTX 4090 GPU 3。保留前 79 条带 seed 的结果（38 成功），当时尚未写入结果的第 80 条由原生接续入口重跑。模型仍在 L20。续跑仅调整该实验私有调度的仿真选卡。按 38/79 估计余下 21 条成功约 10 条，则任务约 48/100，Randomized 约 549/1,000，总体约 1,479/2,000。Clean 已为 930/1,000。

10:47 UTC 小样本 Baseline 590 与 π₀.₅ EMA 589 的控制器累计重试上限触发退出。近期失败集中于 4090 GPU 7 上的 cuRobo CUDA OOM，另有 OIDN 渲染 OOM，实际已完成的前缀由原生日志保留。两组私有调度调高重试额度并暂停向 4090 GPU 7 新派发；保留每条件 100 条目标和原生种子续跑规则。Full + Guide 已有三路收尾，配置无需变更。

新增 outputs/1123-learning-efficiency 的三组回传权重。Baseline 和 Full＋Guide 使用 checkpoint_step_590.safetensors，π0.5 使用原生 EMA 目录 589，训练完成记录显示各 590 次优化器更新、5 epoch、同 10 任务各 10 条 Clean 演示。三组各评估 10 任务 Clean / Randomized 各 100，合计 6000。沿用 wxyz 和相同仿真协议，模型在 L20、L20 与 4090 同时跑仿真。OpenWAM 保留上一轮的 10 去噪、32 执行动作及其缓存，π0.5 使用原生采样 10 步、32 动作及该权重配套归一化。独立队列 outputs/robotwin_eval/aloha10_learning_efficiency_10demo_three100_20261123，等待可用显存，优先复用已完成的 50 演示批模型槽。

## 2026-11-26 07:31 UTC 小样本对照远端权重清理

按用户要求，核对本地及远端 SHA256 后，删除本地已经完整回传的 5 组小样本最终权重的远端副本（41 个权重文件，111793138751 字节）。此前 19 组消融的远端最终权重已全部清理。保留未回传的 236/472 步中间权重和训练配套文件。本批远端凭证为 `transfers/learning_cleanup_20261126/REMOTE_CLEANUP_COMPLETE.json`。
