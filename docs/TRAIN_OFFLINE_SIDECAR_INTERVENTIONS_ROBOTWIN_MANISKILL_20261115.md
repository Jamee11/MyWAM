# 两份最佳Sidecar权重的训练集离线配对干预诊断

2026-11-15T07:54:48.036651+00:00，用户最终更正：仅Grounding15000 RoboTwin和旧Sidecar20872 ManiSkill，不部署Baseline、不新增训练，不与已停止的优势70采集混淆。

输出：`outputs/training_diagnostics/paired_train600_robotwin_maniskill_20261115`。

## 固定样本与指标

- RoboTwin：与当前闭环诊断相同10任务。真实train manifest每任务50轨迹，从中按固定均匀索引取30条，各在有效anchor范围25%/75%取2窗口，每任务60、总600窗口。600是模型输入窗口数，只有300独立轨迹；相同轨迹两个窗口相关，不能称600独立rollout。训练只有Clean，不擅自合成Random。三相机240×320沿用旧GT诊断decode路径、原EEF wxyz→Rot6D，当前state在anchor，动作GT用原LiteRoboTwinSource的anchor+1到anchor+32，与旧训练诊断对齐。
- ManiSkill：旧完整train16K中8任务各75窗口，总600独立episode。Clean每任务37/38交替，Hard为剩余38/37，合计各300；Hard来自实际训练hard D/M，按每任务约25%/75%，非新胜负筛选的70，也不是改过的1600诊断集。每轨迹一个anchor，按数据分布固定均匀索引，不按预测好坏选择。原manifest numeric SHA及HDF5 size/mtime验收。GT严格按PreparedSimDataset：state[anchor]、action[anchor:anchor+32]；只比较实际存在第一臂10D，不把inactive第二臂零值纳入均分。
- 图像/状态/语言都来自真实训练数据，不加随机训练增强；原训练文件只读。
- 每窗输出32动作，统计位置误差mm、旋转SO(3)角度deg、gripper MAE/accuracy/F1，以及相对同窗Full的动作漂移。按任务、Clean/HardRandom、全部等权窗口均值；ManiSkill最终all=两个300窗口域平均。P95报告是每窗口P95再取均值，不能误称全帧总体P95。
- 这是teacher-forced离线专家动作拟合，**不是闭环成功率**，没有按任意位置误差阈值伪造“成功”。也不能用训练拟合好直接证明未见场景因果有效。

## 模型与模式

RoboTwin源`outputs/1106-grounding-guide-sidecar/checkpoint_step_15000.safetensors`，保持Guide .5/mix.5；ManiSkill源`outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors`，使用其已验收单臂deployment投影，Full Sidecar且Guide原本关闭。

两模型各10模式，每模式600次推理，分别6000生成，总12000。模式与RoboTwin当前闭环相同：full、write_tap7_off、write_tap15_off、write_tap23_off、sidecar_off、grounding_reset、relation_reset、summary_reset、plan_reset、grounding_guide_off。复用当前闭环私有intervention.py的冻结副本和SHA，深/中/浅只旁路相应Write，Read/Refine保留；Sidecar-Off是真全旁路，token reset在read_refine后Write前，不等于抹除全部语义或零残差。

**旧ManiSkill20872 Guide本来OFF**，因此其Guide-Off只是零效应检查，应与Full逐元素相同；脚本断言，不擅自为它开启未训练的Guide。

## 推理与运行

仅使用L20 GPU1，两个任务顺序部署，CPU加载→T5在GPU1编码全部固定prompt后回CPU→策略主体搬GPU1，减少占用现有闭环模型/其他训练的显存。该文本路由复用旧离线诊断，不改embedding数学；所有prompt完整预编码，forward若遇未缓存prompt直接报错。现有RoboTwin闭环模型GPU5/6与4090队列继续，不动L20 GPU7，不干扰用户其他作业。

统一seed42、Eager+DiT cache.99/max3、10denoise、32输出、eval模式；Eager沿用RoboTwin Grounding15000历史配置，并对ManiSkill离线各干预统一使用以隔离compile差异。ManiSkill历史闭环有FFN加速，因此本离线不宣称与其compiled逐元素相同，比较指标是同一离线设置的模式差。cache为近似，所有组相同配置，干预可影响skip路径；不声称与无cache等价。

每份模型第一输入所有模式再生成一次要求逐元素重复，核对Full恢复及参数_version不变；所有模式单线程scope避免串扰。不进行optimizer/backward或写训练权重。原始各窗预测/GT/输入均保存，可以复核误差。

`prepare_inputs.py`生成两份inputs_ready.json；`run_offline.py --kind robotwin/maniskill`各运行；`supervise.py`等输入ready后顺序接续两模型，当前后台2376722。status.json看全局阶段，robotwin/maniskill各自status.json、results.json、summary.json、predictions.npz、first_input_validation.json及complete.json留证。

输入准备首次错误地要求每任务60独立轨迹，被实际每任务50挡住，无结果生成；已改30轨迹×2anchor，旧prepare.log保留、prepare_retry.log为当前准备。尚未完成输入/实际GPU首推理时不声称已得到离线指标。

后续：先确认输入时间对齐/shape、第一窗口重复/恢复及Guide-Off零效应，再看600窗每模式的配对误差及每任务方向。与闭环对照时报告任务和样本差异；离线差异不大但闭环差异大可能来自分布漂移/误差累积，不能仅凭离线一个指标断言token无用。

## 2026-11-15T08:22:08.448255+00:00 实际推理进展

两套输入均已准备完毕：RoboTwin600窗口/300轨迹、ManiSkill600独立轨迹（Clean/Hard各300）。当前有效supervisor为2377747，GPU1上RoboTwin worker2377748；RoboTwin处理260/600窗口，每窗10种模式，已真实生成2600/6000组动作。首输入全部10模式重复逐元素一致、Full恢复通过，Guide已开启，输出32×20。两套任务顺序运行，ManiSkill在RoboTwin完成后接续，尚不称其已开始模型推理。原GPU5/6和4090闭环消融继续。

以下仅任务顺序处理至当前的训练拟合中间值，非完整10任务均值、非成功率；完整验证快照见输出verified_progress.json。

|模式|已测窗口|XYZ误差mm|SO(3)误差deg|
|---|---:|---:|---:|
|full|260|5.3851|1.0119|
|write_tap7_off|260|5.4447|1.0165|
|write_tap15_off|260|5.4091|1.0099|
|write_tap23_off|260|5.4259|1.0113|
|sidecar_off|260|5.5938|1.0222|
|grounding_reset|260|5.4877|1.0211|
|relation_reset|260|5.3619|1.0115|
|summary_reset|260|5.3898|1.0122|
|plan_reset|260|5.3478|1.0129|
|grounding_guide_off|260|5.3698|1.0106|

## 2026-11-15T11:35:16.112577+00:00 两套离线诊断完整完成

RoboTwin于08:45 UTC完成600窗口×10模式；ManiSkill于09:35 UTC完成600窗口×10模式，总12000次生成。两个complete.json均passed、参数未更新，首输入各模式重复/Full恢复通过；ManiSkill Guide-Off全部窗口断言与Full完全相同（原Guide未开）。

以下为32步专家动作位置误差mm，越低越好，不是闭环成功率。

|模式|RoboTwin Clean600|ManiSkill Clean300|ManiSkill HardRandom300|ManiSkill综合600|
|---|---:|---:|---:|---:|
|full|6.1974|5.7969|6.2712|6.0340|
|write_tap7_off|6.2766|5.8588|6.3167|6.0878|
|write_tap15_off|6.2122|5.8659|6.3067|6.0863|
|write_tap23_off|6.2295|5.8548|6.3096|6.0822|
|sidecar_off|6.3733|5.9441|6.4151|6.1796|
|grounding_reset|6.3043|5.8862|6.3339|6.1101|
|relation_reset|6.1829|5.8786|6.3464|6.1125|
|summary_reset|6.1994|5.8495|6.2965|6.0730|
|plan_reset|6.1724|5.8960|6.3576|6.1268|
|grounding_guide_off|6.1930|5.7969|6.2712|6.0340|

分析：Full比Sidecar-Off的XYZ误差分别低0.1759mm（RoboTwin）和0.1456mm（ManiSkill）。三个tap分别关闭均使总体XYZ误差上升；ManiSkill的四类token reset也都使XYZ误差上升。RoboTwin relation/plan reset反而略降0.0145/0.0250mm，Guide-Off略降0.0044mm，不能概括所有token均改善所有指标。位置差异很小，旋转/夹爪应同时参考summary.json。RoboTwin训练样本仅Clean、300轨迹两窗口存在相关性；ManiSkill为300/300域等权，未作显著性检验。不把训练拟合收益直接外推到闭环泛化，更不把推理Off当作重新训练Baseline。后续待当前同seed闭环6000条诊断齐全再逐任务联表比较。


## 2026-11-15：Top-k与分半选择补充分析（无新推理）
完整复算见[训练任务筛选报告](TRAIN_OFFLINE_SIDECAR_TOPK_ANALYSIS_20261115.md)。该原实验没有官方独立baseline，不能将Sidecar-Off重新命名为baseline。RoboTwin按相对位置收益选前5任务，5.217396→4.942098mm（−5.277%）；ManiSkill前3，task/domain均衡5.355075→5.117782mm（−4.431%）。全量所有k及不利干预也保留。RoboTwin前5按episode分半筛选/另一半评价两方向约−5.29/−5.26%，相对稳定；ManiSkill前3仅−2.95/−3.79%，选优偏差不可忽略。仍为训练分布离线动作预测，不是闭环SR或官方baseline胜出；RoboTwinGuide-Off在推荐子集仍略优于Full。输出outputs/analysis/train_offline_topk_20261115及Overleaf同名目录。主分析为子集域平衡，ManiSkill与原全量window权重有微小差异，原始结果未改。
