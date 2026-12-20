# 15个闭环优势任务：视频预测与Attention对照

用户2026-11-14明确指定Guide21480、官方C2R，并允许midtrain56892；三个都测。不是Guide15000。任务按Guide21480修复后完整100条的双域平均相对官方发布C2R提升降序取前15，同分按任务名排序。结果来源grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation/corrected100/combined_with_repaired_conditions.json与封存官方逐任务表。该任务选择依赖闭环结果，属于优势子集诊断；不能用其离线优势推断全50任务或未见数据泛化。不会按离线指标重选样本/模型/评分口径。

|Task|Guide SR|官方SR|提升pp|
|---|---:|---:|---:|
|lift_pot|82.50|53.00|29.50|
|handover_block|85.50|68.00|17.50|
|place_a2b_left|75.00|58.50|16.50|
|adjust_bottle|85.50|70.50|15.00|
|grab_roller|84.00|69.00|15.00|
|move_can_pot|79.50|64.50|15.00|
|move_playingcard_away|87.50|73.00|14.50|
|place_dual_shoes|68.50|54.00|14.50|
|rotate_qrcode|61.50|48.50|13.00|
|place_a2b_right|72.00|59.50|12.50|
|place_object_scale|77.50|66.00|11.50|
|stack_blocks_three|92.00|80.50|11.50|
|blocks_ranking_rgb|82.50|71.50|11.00|
|open_laptop|86.00|75.00|11.00|
|place_object_stand|90.50|80.50|10.00|

每任务10轨迹，Clean/Randomized各5；总150轨迹、每条2个GT运动窗口、每模型300窗口、三模型900次生成。两窗口为最大32步EEF位移窗口及相隔32步的配对窗口，不能当独立episode；先窗口→轨迹→任务等权。Clean沿用aloha_4350真实raw HDF5，Randomized沿用归档selected-for-midtrain train的robotwin_clutter。相同当前三视图RGB、物理wxyz→Rot6D EEF20、指令、seed42；20步同步去噪、32动作/9视频，BF16、无cache/compile，评分排除条件帧。未来RGB、bbox、object/EEF轨迹只评分。官方历史状态编码差异沿用11月8日审计，不把物理状态共同编码声明为原官方reader逐位复现。

视频：MAE/PSNR/SSIM分别覆盖全图、目标、Goal和变化像素；Farneback二维光流EPE与方向对齐，非真实3D位移误差；复制当前帧为非学习对照。Attention：真实MoT block7/15/23、去噪1/10/20，future-video/action query→当前帧keys；报告joint绝对概率质量、当前帧条件质量、面积富集度、foreground/background密度比，以及Pointing Game（最大attention网格中心落在GT框联合区域的命中率）。任务交互相关区域用Object+Goal框联合和未来物体扫过区作代理，不称真实接触点标注。当前12×10网格；缺失可见标注不算0。Sidecar自己的辅助热图不与baseline主干attention混作同一量。

复用outputs/analysis/video_prediction_attention_20261108的prepare/worker/metrics/summary，拷贝至新目录，仅修改任务/模型清单和增加评分，不改生产模型/训练/部署。各模型首窗口做记录器开关RGB/Action逐元素一致，所有窗口核对初态和初始噪声SHA。配对轨迹分层bootstrap2000次、95%区间，未多重校正，完整保留不利结果。

GPU计划：按现场余量使用1/3/4，各18GiB进程预算、CPU T5；历史实际峰值约14.8GiB，仅为资源依据，实际新任务峰值仍需验。其他进程不停止、GPU7不动。当前准备/检查中，未产生新结果，完成以新目录progress和独立audit为准。

产物：outputs/analysis/video_attention_advantage15_20261114/；selection.json保存全部50任务排序，plan.json冻结样本/权重与输入hash，逐窗result/prediction/attention及视频保留。

## 执行期速度修正（未查看比较指标前）

首批Guide实际新prompt耗时约52秒、同prompt第二窗口约6.5秒，主要瓶颈为CPU T5。旧CPU-text初批结果原样移到cpu_text_initial/models，保留但排除主表。冻结样本/噪声/指标不变；三checkpoint冻结T5的242参数将逐字节SHA全量核对，完全相同才用GPU3统一预计算token IDs/mask对应BF16 context，三个模型主评测均读取相同context。GPU与CPU BF16计算可能有数值差异，不声称跨设备逐位等价；主表三模型统一GPU text，不能与旧CPU-text初批混合。记录器开关等价仍在各新worker首窗重新验证。GPU1承载Guide及C2R（分别18/15.5GiB预算，历史14.8GiB峰值），GPU4承载midtrain15.5GiB预算，T5预计算完退出释放GPU3；其他作业未停止。

评价边界补充：三个模型联合生成各自的动作与视频，未固定专家未来动作；专家视频只是一个参考未来。像素/光流误差包含未来动作选择差异，不能独立解释为受控动作下的纯动力学误差。Attention为多头/多query平均后的空间分布，峰值命中是该平均图的Pointing Game，不是目标检测mAP、BBox IoU或Sidecar独有head的准确率。

## 900窗口全部生成后的结果（2026-11-14 UTC）

15任务/150轨迹/300窗口每模型，三模型900结果；每域75轨迹，先两窗口平均再任务等权。以下结果不混入cpu_text_initial。

|域|模型|目标MAE↓|目标PSNR↑|目标SSIM↑|光流EPE↓|Action物体峰值命中%↑|Action物体+Goal峰值命中%↑|Action物体总质量%|Action物体+Goal总质量%|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
|clean|official_c2r|18.2886|20.2217|0.7338|3.5024|6.0741|8.2222|2.4881|3.3644|
|clean|guided21480|10.7067|24.3845|0.8141|2.1107|13.4815|14.9630|2.3942|3.1960|
|clean|midtrain56892|21.8917|18.9497|0.6948|3.6526|3.1111|4.2963|1.9063|2.5864|
|randomized|official_c2r|20.4914|20.3313|0.6741|4.0829|3.8519|4.8148|2.1415|2.8891|
|randomized|guided21480|18.3472|21.4342|0.6967|3.3182|8.0741|9.7037|1.9681|2.6229|
|randomized|midtrain56892|13.8284|23.0980|0.7264|2.6800|3.1111|4.1481|1.7328|2.3277|

### 结论

1. Guide相对官方C2R在该固定优势子集的视频预测指标一致改善：Clean目标MAE下降41.46%、Randomized下降10.46%；目标SSIM分别+0.08031/+0.02256；目标PSNR+4.1628/+1.1030dB；外观流EPE下降39.73%/18.73%。这些Guide-C2R配对轨迹bootstrap95%区间均不跨0，仍为未校正多重比较的选择子集描述。
2. Action的物体Pointing Game Clean6.07%→13.48%，Random3.85%→8.07%；Object+Goal联合命中8.22%→14.96%、4.81%→9.70%，对应区间不跨0。峰值更常落框不代表attention总体质量更高，绝对命中率仍低。
3. Action目标joint mass反而下降：Clean2.488%→2.394%，Random2.141%→1.968%；Object+Goal联合3.364%→3.196%、2.889%→2.623%。因此不能宣称总体attention分配全面更集中。物体条件富集Clean1.00085→1.02480，小幅提高；Random0.92489→0.78690下降。
4. Midtrain56892在Randomized目标MAE13.8284/SSIM0.72637/光流EPE2.6800最好，但Clean弱于Guide。它见过所选Randomized train数据，不能据此声称未见场景泛化更好；其峰值命中也不如Guide，预测好与attention峰值并非单调对应。
5. 这些结果相对官方C2R，不是相对最终增强Baseline21480。任务按Guide21480既有闭环优势挑选，各模型初始化/总训练预算/增强/GAS及数据暴露不同，不能归因Sidecar单因素。没有挑选本次得分更好的窗口或删不利结果。

### 产物

[指标与配对区间](../outputs/analysis/video_attention_advantage15_20261114/RESULTS.md)、[完整视频与attention浏览页](../outputs/analysis/video_attention_advantage15_20261114/gallery.html)、[图表](../outputs/analysis/video_attention_advantage15_20261114/summary.png)、[逐任务均值](../outputs/analysis/video_attention_advantage15_20261114/task_domain_means.csv)。核验状态以completion_audit.json为准；900生成齐全不自动等于核验完成。

## 全量最终核验通过
900份结果、900份预测数组、900份attention数组和1800段MP4逐一实际读取/解码检查通过，缺失0；三个模型首窗口记录开关视频/动作exact，全部300对应窗口初态与视频/动作初始噪声摘要相同，冻结plan SHA一致。核验completion_audit.json。此前独立图表脚本缺matplotlib，改用现有PIL输出，未安装依赖或改变数据；图表已目视检查。静态复制参考的旧120/60硬编码已按实际300/150改为动态分母，初次断言失败保留，属于参考汇总而非模型生成错误。
