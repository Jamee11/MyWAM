# Randomized中Baseline错峰、Guide命中的额外Attention案例

2026-11-15 UTC。只读复用官方C2R10740与Guide21480此前已完成的15任务Randomized预测，不改模型/训练/数据/原始结果，不新增GPU推理。范围75条独立源轨迹×2窗口=150窗口，每窗口9个Action→current map（3层7/15/23×3去噪步1/10/20），共1350对。不是扩展到全部RoboTwin任务或全部Random训练数据。

## 筛选与覆盖

1350对中81对baseline原生PG=0而Guide=1，反向15对。70对同时AP、Box-NSS、原始joint union mass和面积加权enrichment均提高。进一步要求baseline Hit@3=0、Guide Precision@3≥2/3，得到5对，来自lift_pot/place_object_stand两个任务。以上是map数量，不是成功episode数，3层3步高度相关。

固定排序：strict优先，然后eligible（错峰纠正且四项区域分数均正增量），再按AP增量、NSS增量排序，clip/map打破同分；每任务最多一例，选前6个不同任务。所有候选保存在all_random_map_pairs.csv，不为新图重新训练或改指标。父15按历史SR优势选出，本次又在Randomized/layer/step上事后选例，只能作为定性展示。

## 选例数值（同一map，不是整个任务准确率）

|任务|固定层/去噪步|GT正网格数|AP官方→Guide|Box-NSS官方→Guide|Precision@3官方→Guide|joint质量%官方→Guide|严格条件|
|---|---|---:|---|---|---|---|---|
|lift_pot|s01_l07_action_to_current|8|0.1749→0.5536|0.8428→1.6950|0.000→0.667|3.957→4.999|是|
|place_object_stand|s10_l07_action_to_current|15|0.2411→0.4124|0.5890→0.9848|0.000→0.667|5.411→6.579|是|
|move_playingcard_away|s10_l07_action_to_current|1|0.2000→1.0000|2.2758→4.4075|0.000→0.333|0.912→1.306|否|
|place_a2b_left|s10_l07_action_to_current|3|0.2346→0.6325|1.6491→3.2793|0.333→0.667|2.049→3.141|否|
|adjust_bottle|s01_l07_action_to_current|4|0.4347→0.8167|2.2496→2.7173|0.333→1.000|3.212→3.770|否|
|place_a2b_right|s10_l07_action_to_current|3|0.0986→0.4621|1.0413→1.7943|0.000→0.333|1.932→2.491|否|

所有6例baseline PG=0、Guide PG=1。lift_pot和place_object_stand的baseline前三个网格全部不落框、Guide有两个落框，比只看单个峰值更有说服力。move_playingcard_away仅1个正网格，AP=1只表示该单元排第一，不能当作精细分割完美或要求Precision@3≥2/3；不把它归入strict。

目视检查：lift_pot前视中baseline高响应在左侧粉色支架附近，Guide突出目标锅；place_object_stand前视baseline偏向左上银色干扰物，Guide突出右侧目标遥控器；place_a2b_left的Guide强化右侧Goal、baseline全局峰值在腕部视角框外；move_playingcard_away的Guide前视强化扑克牌。这些描述局限于画面和标注，不因attention峰值归因闭环成功或结构机制。原始全局峰值有时位于腕部视角，必须保留完整三视角，不能裁掉baseline错误峰值后声称比较的是同一种峰值。

## 跨9个采样map的窗口均值检查

|任务|PG官方→Guide|平均AP增量|
|---|---|---|
|lift_pot|0.0000→0.2222|+0.033544|
|place_object_stand|0.0000→0.2222|+0.047337|
|move_playingcard_away|0.0000→0.2222|+0.166052|
|place_a2b_left|0.1111→0.2222|+0.135005|
|adjust_bottle|0.0000→0.2222|+0.056819|
|place_a2b_right|0.0000→0.2222|+0.064889|

6例所在窗口平均AP增量均为正，但Guide通常只有2/9个采样map峰值命中，不能说全部层/去噪步一致定位准确。本次没有独立新样本确认或显著性结论。

## 绘图与复现

沿用用户已确认的Viridis平滑透明叠加：全120cell各自z-score，逐相机bicubic+Gaussian sigma6像素，u=(clip(smooth_z,0,3)/3)^1.2，alpha=.68*u^.8，两模型完全相同。平滑与饱和仅用于显示，AP/PG/NSS/mass来自原生map。clean与annotated均保存PNG/PDF及单模型无字图；annotated标原始argmax（非插值后峰值）。源SHA、所有候选、固定筛选、统计、输入数组与显示数组均保存。

路径outputs/analysis/attention_random_cases_20261115；论文副本papers/relac_cvpr2027/attention_random_cases_20261115。先运行search.py，再prepare_figures.py，再render.py，再report.py可复现；既有数据/依赖保持即可，不下载或运行模型。下一步如需要确认一般性，应冻结任务和指标并使用新轨迹，而不是根据可视化继续挑阈值。本轮仅提供额外定性案例。


## 2026-11-15：前三例论文单栏极简导出
按用户要求仅取前三例lift_pot/place_object_stand/move_playingcard_away，保留主视角canvas[0:256,0:320]与原GT方框，去掉任务标题、腕部、白色峰值十字、色条/数值/说明。每例仅Input / (a) OpenWAM-α / (b) SuperWAM (ours)，按用户命名对应官方C2R10740/Guide21480。直接复用既有overlay像素，不重新调色或归一化。三列4px间距，968×292PNG，PDF/SVG宽84mm高25.34mm且标签为矢量文字；另有三行合图只保留底部一排标签。输出与Overleaf同名attention_paper_singlecol_20261115，源SHA/裁剪/标签manifest、代码和PNG/PDF/SVG打包保存。
这些图只展示主相机，原先全三视角PG/AP不能从裁剪图直接读取或当作主相机独立指标。原始数据和完整三视角图均不变，无新实验或模型结论。PDF单页/尺寸/希腊α文本提取和全部PNG目视检查通过。


2026-11-15补充：按用户要求将前三例baseline/ours各保存独立纯Viridis热图，主视角6PNG完全不混RGB/无alpha/框/文字，参数与原叠加一致；可选完整三视角及原始/标准化数组保留。输出与Overleaf同名attention_pure_maps_20261115。另核对Guide跨stage实现，详见GROUNDING_GUIDE_STAGE_HANDOFF_20261115.md：传递持续latent和预测grounding分布+confidence形成next-stage Read bias，原MoT热图与内部Guide概率图不同。无模型代码修改/新推理。


## 2026-11-16：case5/6同版主视角导出
原最终三例仍在attention_paper_singlecol_20261115目录，任务为lift_pot、place_object_stand、move_playingcard_away。新增case5 adjust_bottle、case6 place_a2b_right的主视角320×256与相同GT框，复用原叠加像素、原归一化和透明度，不重新渲染attention。每例968×292/84mm宽，仅Input、(a)OpenWAM-α、(b)SuperWAM(ours)标签。输出outputs/analysis/attention_paper_headview_20261116，Overleaf同名目录；PDF大小与希腊α、PNG尺寸检查通过。裁剪不改变原三视角指标定义。


## 2026-11-16：根据用户澄清显示全图淡叠加
用户纠正并非只提高峰值不透明度，而是要全图可见淡attention、同时保留物体热点。当前采用原u及Viridis不变、alpha=0.22+0.46*u^0.8，背景22%峰值68%，baseline/ours完全一致。前一82%峰值尝试保留但不作为本次交付推荐。六个已有Random case全部主视角重导出，仍仅Input/(a)OpenWAM-α/(b)SuperWAM(ours)与GT框。原始map、指标、归一化、平滑与所有旧图不变；背景紫色只表示统一显示低端，不代表新增attention证据。输出/Overleaf同名attention_paper_headview_full_overlay_20261116，含case1–6与组合PNG/PDF/SVG、完整代码及源SHA。case3/5已目视检查，所有PDFα文字检查通过。
