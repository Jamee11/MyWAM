# Grounding Guide跨stage真实传递内容（2026-11-15 UTC）

核对范围：官方当前实现、Guide21480运行配置outputs/1106-grounding-guide-sidecar/config.yaml，以及该run的provenance/openwam代码快照。模块grounding_read_bias/read_refine/init_tokens/write_action/各forward及架构forward/grounding_guidance_strength经AST逐函数比较一致。本次只读分析，不改模型/训练/数据或运行GPU推理。

## 直接结论

跨stage同时保留两条路径：

1. **持续更新的15×512 latent tokens z**：包含grounding/relation/global/plan角色的隐表征，由当前stage更新，作为下一stage的tokens输入，也是每个stage Action Write的内容。
2. **前一stage预测的4张Object/Goal概率图及其置信度信息**：以整个output字典传入，但grounding_read_bias实际只读取grounding.attention、grounding.presence_logits、track_valid_logits、arm_present，转成下一stage Read cross-attention的加性logit bias。不是直接把彩色图输入网络，也不是把它作为Value特征或动作输出。

之前论文可视化的Action→current map是原生MoT self-attention的动作query到当前帧key的头/query均值；**它不是Grounding Guide传递的图**，也不是Sidecar Read自身的完整注意力权重。Grounding Guide的图来自专门的grounding head：四个grounding token投影与当前帧features投影点积，经空间softmax所得。

## 调用顺序与tensor

配置tap_blocks=[7,15,23]（0-based，普通1-based为第8/16/24层）。forward每次进入都会init_tokens并previous_grounding=None；该递进是同一forward中的深度递进，不是把Stage3状态缓存到下一去噪步或下一控制时刻。

- 初始化：z由15个可学习role token+文本摘要+当前80D proprio及mask构造；当前run latent_dim512、heads8。
- Stage1/block7：读该层当前帧特征F1，无previous grounding bias；更新z1，heads产生output1；用z1写Action。
- Stage2/block15：输入z1与该层新的当前帧特征F2，将output1转bias1引导Read；更新z2，产生output2；用z2写Action。
- Stage3/block23：输入z2和F3，将output2转bias2；更新z3，产生output3；用z3写Action。Stage3预测没有同一forward的Stage4去接收。

三stage都有相同类型的grounding/relation/plan预测头（shared heads），不是Stage1仅预测ground、Stage2才有relation、Stage3才有plan。relation/plan的显式预测标量不是下一stage bias函数的输入；其信息仍可通过z隐表征传递。

当前帧features来自vs.hidden_states[:, :H*W]，不是未来帧预测像素。Sidecar对当前帧特征做LN/Linear投影及位置/相机编码，作为Read的K/V；Q来自role tokens。MoT仍执行原有联合视频/动作attention和mask；该额外bias只加在Sidecar Read，不直接替换MoT原始attention。

## Guide bias如何构造

EAHeads返回grounding.attention形状[B,4,N]，N=H*W；四张图对应两臂各Object/Goal，reshape成[B,2,2,N]。

对每臂每角色，先构造置信度：

c = sigmoid(presence_logit) × sigmoid(track_valid_logit) × observed_arm_present

P' = c P + (1−c)/N

低置信度/缺臂退回均匀分布，未读取模拟器特权标签。随后构造每臂Object prior及Object/Goal pair prior（后者是两张概率图的算术平均，不是评测用的二值框union）：

P_object = P'[:,arm,Object]
P_pair = mean_role(P')

四个relation query分别使用各臂的Object prior或pair prior；六个plan query按3个预测时域重复两臂pair prior。对每个query的prior p：

bias = λ log((1−ρ) N p + ρ)

Guide21480配置λ=.5、ρ=.5；训练λ在前1000 optimizer updates线性ramp，eval直接使用完整.5。uniform prior得到0 bias，因此不是hard crop或强制屏蔽。

bias形状[B,15,N]，只写入token4:8和9:15，grounding tokens0:4与global token8为0；再broadcast到heads，传给MultiheadAttention的浮点attn_mask，形状[B*8,15,N]。注意这个参数名虽是mask，内容是可正可负的软bias。

Read实际执行：

Read = softmax(QK^T/sqrt(d_head) + bias) V

z由gated read residual、自注意力refine和FFN继续更新。最终Action Write用动作hidden作Q、z作K/V，通过可学习beta门控残差更新动作hidden，不直接写概率图或bbox。

## 代码定位

- openwam/model/architectures/dual_system/relational_sidecar.py:279：previous_grounding初始化及每stage更新/传递；300调用read_refine；312用z执行write_action。
- openwam/model/modules/relational_sidecar.py:40：grounding_read_bias的全部输入、置信度、query分配及log-prior公式。
- 同文件:89：Read的attn_mask=bias，K/V来自当前帧features。
- 同文件:114：grounding head用4个ground token与features生成概率图。
- 同文件:188：init_tokens；209：read_refine保留tokens计算图并把先前output转bias。
- 同文件:69：ActionWriteAdapter，tokens作为K/V写回动作hidden。
- outputs/1106-grounding-guide-sidecar/config.yaml:69：该run的15/512/8、tap和guide配置。
- outputs/analysis/video_attention_advantage15_20261114/worker.py:70：此前图来自sampled_attention的action_to_current记录，与grounding head不同。

## 图与论文表述

准确画法应同时画出z_s→下一stage latent输入，以及grounding prediction/confidence→next-stage Read bias的两条边。Guide map边应标Predicted Object/Goal spatial prior，而非MoT Action attention heatmap。Action Write箭头应从refined latent tokens指向动作hidden。

这解释了实现的数据流，不证明可视化改善由Guide因果造成。本次六张纯热图仍是原MoT Action→current可视化，输出outputs/analysis/attention_pure_maps_20261115；没有伪称为内部guide map。此前记录器还保存了真正的grounding head概率图：每个Guide样本attention.npz中有36个sXX_lYY_sidecar_ground_role0/1/2/3键（3步×3层×4角色），本次三个样本均核验存在、每张12×10。它们可用于后续内部Guide图展示；但presence/track confidence没有随这批map一并保存，不能仅凭四张图完整还原实际bias。本次六张纯图沿用用户指定的MoT对比，不把它们改名冒充内部Guide图。

记录顺序补充：MoT map在driver.step的_mixed_attention中采样，该层Sidecar Read/Write随后才执行；因此l07的MoT map发生在本次forward第一次Sidecar写入之前，不能把它解释成该层Grounding Guide即时作用的可视化。训练后权重差异、前面去噪步的输入等仍可能改变图；这里不作因果归因。
