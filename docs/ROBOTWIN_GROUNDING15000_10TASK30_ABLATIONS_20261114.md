# Grounding15000：10任务、每条件30条、不训练的推理消融

2026-11-14T22:33:05.859097+00:00。用户指定最优候选权重`outputs/1106-grounding-guide-sidecar/checkpoint_step_15000.safetensors`，优先关闭浅/中/深Write与完全关闭Sidecar；后续各类token及Grounding Guide。**此实验是RoboTwin Aloha，与已停止的ManiSkill优势70采集无关。** ManiSkill70固定不变，没有恢复采集或添加训练数据。

## 固定权重与协议

权重SHA43ed631218dca24b3e311ed2412d3a5d03f7a44fbcb2df06d2357d0ef177b8f9，24,862,363,126bytes。复用原Grounding15000已验证RAM部署配套并重新校验完整SHA；模型参数不改，无训练、无optimizer。两份完整单卡L20 GPU6/GPU5，PID1913263/1913264；L20 GPU7不使用。32会话65000–65015及65020–65035，经既有SSH反向隧道供4090仿真使用。

保持原15000正式部署的**Eager＋DiT cache .99/max_skips3**、32动作chunk/10步去噪、Guide strength.5/uniform_mix.5、CFG1、原统计归一化/20D EEF与80D活跃槽、原图像尺寸和相机布局；不擅自改成compile或关闭cache。关闭视频；官方RoboTwin代码、RT、成功判据、控制/动作预算和专家可解性筛选均保留。推理hook均在独立run私有文件，训练/模型核心源码不修改。

Cache为近似加速，各组参数一致，但干预可能改变实际skip决策，测得效果包括与既有cache的交互；不声称无cache等价。模型处于eval，固定fixture逐元素重复稳定。

## 任务与配对清单

任务沿用先前10任务诊断集合，当前消融结果出现前就固定：

- `adjust_bottle`
- `beat_block_hammer`
- `handover_block`
- `place_bread_skillet`
- `place_burger_fries`
- `put_bottles_dustbin`
- `place_object_basket`
- `place_cans_plasticbox`
- `stack_blocks_three`
- `open_microwave`

每个task在demo_clean/demo_randomized各30条，即每组600条。先按既有manifest builder运行官方专家play_once/plan_success/check_success来筛可解seed，只保存seed和seen/unseen语言，不采集训练图像、没有Sidecar胜负筛选。20份清单各30条，哈希封存，Full和全部干预共享同一seed＋unseen指令。它们和ManiSkill的70条不是同一数据、同一仿真或同一用途。

固定清单使用已有GlobalRngDomain和每seed指令构造，是配对诊断协议，不能假称与历史native全50任务30条的实际seed/语言逐条完全相同。因此重新跑Full600作为直接对照，不用历史全50平均分代替。

scene_protocol=clutter_bounds_fixed_v1，保留put_bottles_dustbin等已有修复；未因某组失败换seed。真实专家可解性只做一次，后续组恢复同一清单，不重复筛出不同场景。

## 第一阶段：用户优先的四项＋Full

| 模式 | 精确操作 | 保留内容 |
|---|---|---|
| Full | 原模型不干预 | 三tap Read/Refine/Write及Guide |
| write_tap7_off | block7（零基，第8层）之后write_action恒等返回输入action hidden | 该层Read/Refine/Guide与另两层Write |
| write_tap15_off | 只跳过block15（第16层）之后Write | 其他路径完整 |
| write_tap23_off | 只跳过block23（第24层）之后Write | 其他路径完整 |
| sidecar_off | 推理作用域内architecture.sidecar_enabled=False，走原完整旁路 | WAM主干/动作专家；Sidecar init/read/refine/head/write均不执行 |

不是将整个action hidden置零，不改beta/gate参数。各组600条、第一阶段共3000条；每条件分3个互斥10条shard提高调度和恢复效率，最终仍完整30，不降为5或10条。

## 第二阶段：第一阶段全部完成后自动接续

| 模式 | 精确操作 |
|---|---|
| grounding_reset | 每个tap read_refine后、Write前，将clone后的tokens[:,0:4]置零 |
| relation_reset | 相同位置4:8置零 |
| summary_reset | 相同位置8:9置零 |
| plan_reset | 相同位置9:15置零 |
| grounding_guide_off | 推理作用域内guided_read_enabled=False，保留所有token/Read/Refine/Write和预测head |

4种新增token分别4/4/1/6，共15个、同一组经过3次tap更新。Reset不是仅关闭辅助预测head，也不是直接将K/V/attention mask置零；仍可能由LayerNorm/MHA bias产生固定残差。Reset不抹除所有其他通路中的同义信息；read_refine返回的head output保持原样，Guide仍可能使用其结果，除非明确Guide-Off。各单项均与Full配对，不在本轮声称替代重训消融或证明监督语义。

第二阶段额外3000条，共10组/6000条，Full只跑一次；优先阶段未全部完成不派发第二阶段。用户若进一步调整范围，可保留所有已完成结果后停止/改排队项。

## 隔离和作用有效性验收

复用原21480十八组干预的私有hook、共享串行engine、多独立WAMPolicy端口和manifest rollout，不搭重复训练/仿真框架。新增完全Off/Guide-Off作用域标志只在engine互斥锁内切换，finally恢复；同步模式无后台并发生成，每个端口独立动作队列，模式由每次RPC显式携带，episode reset清空本会话buffer。

启动验收已真实通过：

- Full在两个原生fixture上与原15000 canonical动作逐元素完全相同；两副本全部10模式动作完全相同。
- 每模式两fixture重复一致；每个模式后Full逐元素恢复，参数_version全不变。
- Write单tap Off时对应stage.write实际调用0、其他两Write和全部Read仍执行；Sidecar-Off的所有Sidecar模块调用0。
- 同输入动作32×20有限，10模式各自产生动作差异记录，但不把差异大小当作成功率结论。
- 32端口和4090→L20跨机5个优先模式的chunk往返动作与本地reference逐元素一致。

证据：replica*/validation/result.json/actions.json、deployment_acceptance.json、wire_validation.json。ready token等连接元数据不在文档中打印。

## 调度、恢复与报告

独立输出：outputs/robotwin_eval/grounding15000_10task30_inference_ablations_20261114。

4090控制器1697773，最多32个sim slot、每GPU最多4路、5632MiB启动预留，按实际显存动态派发；旧低效多次nvidia-smi扫描不复用，每轮只查询一次。GPU0当前空间不足时自然跳过；其余4090卡可参与，和L20 GPU7禁用是不同主机。

OOM/渲染异常不计策略失败，停止该自有进程并在同清单恢复；只保留首次错误前已经关闭场景并输出[RESULT]的连续有效prefix，保留日志SHA/来源，只补缺失episode。没有因末条失败重跑整个30条，也不按成功率选择prefix。失败attempt和未封存清单均保留。

comparison.json按每模式/Full相同task-domain完整30条配对统计，保留Full-only/intervention-only。未完成不同任务子集不直接排名。第一阶段完整后生成priority_final_results.json和priority_independent_audit.json，再继续第二阶段；最终final_results.json。全部授权阶段完成后核对PID/start_ticks，仅释放本次两个模型和SSH隧道，不停止其他任务。

## 当前状态

模型及全部模式作用域/跨机验收已过；4090已经真实执行Full及Write层消融并产生[RESULT]，专家清单逐份封存。目前还没有一套完整600条，因此不报模块优劣；也不使用极少数成功case替代30条终态。以state.json和comparison.json为实时进度。

本轮能回答此固定权重在当前部署下对这些分支的依赖及闭环影响。不能仅凭推理Off变好/变差断言该模块训练无用/有用，也不能直接等同于独立训练无Sidecar baseline。


### 2026-11-14T22:35:23.816288+00:00 启动后的真实进度与用途区分
18/20个RoboTwin专家可解性清单已封存；19路策略进程及2路尚未完成清单的仿真在运行。Full/Write7/Write15/Write23均已有真实完成rollout，Sidecar-Off也已启动正式仿真。两次Full渲染基础设施异常已按同一清单重排，其中stack_blocks_three Random保留完成2条prefix，不当策略失败也不整条件重跑。RoboTwin revision和主要源码SHA保存在source_versions.json。
用户询问是否继续ManiSkill采集：没有；ManiSkill优势采集仍stopped_by_request、固定70条、原监督/模型已退。这里是RoboTwin每任务/域固定30测试seed和指令的官方专家可解性筛选，不是继续采集/筛选ManiSkill优势数据，也不新增训练集。


### 2026-11-14T22:58:48.128744+00:00 初步配对分片指标
20份专家清单全部完成，当前21路策略仿真。以下仅双方都已完整完成的10条分片，同seed/指令严格配对，不改变最终每条件30/每组600目标。不同干预行覆盖不同任务/域，不按绝对SR跨行排名；尚无全部30条条件的结论。

| Mode | 配对N | 干预成功 | 同样本Full成功 | Δpp |
|---|---:|---:|---:|---:|
| full | 150 | 133 (88.67%) | 133 (88.67%) | +0.00 |
| write_tap7_off | 110 | 102 (92.73%) | 97 (88.18%) | +4.55 |
| write_tap15_off | 50 | 46 (92.00%) | 45 (90.00%) | +2.00 |
| write_tap23_off | 20 | 19 (95.00%) | 20 (100.00%) | -5.00 |
| sidecar_off | 10 | 10 (100.00%) | 10 (100.00%) | +0.00 |

浅层Write-Off初步略升，中层差异小；深层与完全关闭只覆盖很少Clean样本，不能据此得出整体负贡献或关闭更优。Raw快照early_paired_shards_20261114T225848Z.json保留逐task/domain/shard胜负。OIDN基础设施错误按固定清单保留有效prefix恢复，当前无failed终止任务，不计为策略失败。
