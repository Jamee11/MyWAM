# 三组Attention去均值标准化与高对比度重绘

2026-11-15 UTC。用户要求让已有三例attention更易观察。沿用三例及原map，不重选任务/窗口/层步、不重跑模型，不改原始attention/原始图片/指标或核心逻辑。渲染脚本及所有数据在outputs/analysis/attention_contrast_20261115/；论文副本在papers/relac_cvpr2027/attention_contrast_20261115/。

## 处理协议

每张原始12×10图先计算a−mean(a)，然后除以总体标准差std(a)，得到z。mean/std使用全部120cells，不是根据GT框估计背景。两模型相同公式，各自统计量；所有6张map共享固定标准差色标。

展示主版positive_z：显示z正值部分，z≤0透明保留输入；u=sqrt(clip(z,0,5)/5)，以Turbo色图映射u，alpha=.85u。平方根用于提升可见动态范围，对两模型完全相同，不由GT/模型名调参。色条标的是z，采用同一非线性色图映射。z均未超过5，因此无正峰饱和；负值不显示是该版明确的展示规则，并非数据删除。

完整signed_z伴随版：z在−5到5的线性色标，蓝白红，固定alpha=.70，保留低于均值的区域，亦无饱和。两版保持相同输入/完整三视角canvas/GT框，原生网格最近邻放大，无插值伪造精细attention。白十字标原始argmax，原峰值与z峰值完全相同。

## 同一张map的数值（不是任务总体均值）

|案例|固定map|Box-NSS：官方→Guide|原始joint union mass：官方→Guide|Peak hit|
|---|---|---|---|---|
|place_object_stand Clean|s01_l07_action_to_current|.884501→1.088143|10.2258%→12.6956%|0→1|
|open_laptop Clean|s01_l07_action_to_current|1.793459→2.263361|5.2765%→7.3113%|0→1|
|move_can_pot Randomized|s10_l07_action_to_current|.977250→1.368821|4.9326%→6.2167%|0→1|

Guide三例相对背景的相关区域响应均更高，baseline的原峰值在框外、Guide在框内，更容易从高对比度表示观察。标准化移除了绝对均值/尺度：不能根据更鲜艳的图推断概率总量增加，图下注明原始joint质量。实际上三例baseline的全图最高z值均高于Guide，优势在高响应位置是否任务相关，而非所有最大值更高。

仍为既有事后有利案例，不证明所有任务/层步改善，不是因果机制实验。全10/15任务joint质量和分布匹配不利结果仍保留在ATTENTION_CVPR_TABLE_METRICS_20261115.md。新图不改变原始指标。

## 文件与复现

- render.py：完整CPU绘图代码；运行 .venv/bin/python outputs/analysis/attention_contrast_20261115/render.py。
- case_metrics.csv：六张map的原始mean/std、peak z、Box-NSS、peak hit、原始joint质量/富集度。
- case1/2/3_attention_arrays.npz：raw、centered、z、positive_z、display变换及输入图像/框/有效性/中心mask。
- manifest.json：源路径、SHA256、固定map及变换参数。
- original_image_sha256.json和verification.json：原图前后哈希一致、argmax不变、统一色标、无饱和等校验。
- case*_positive_z.png/pdf：三组主版；case*_signed_z.png/pdf：对应完整有符号版本；three_cases_positive_z_overview.png：三组合图。

论文插图说明见Overleaf目录caption.tex。下一步如需要总体对比，应固定该变换应用到预先确定的更多样本；不根据视觉结果为不同模型修改gamma/色限/裁剪。此次未启动新GPU实验。


## 2026-11-15：按用户反馈新增深蓝—亮黄色版

用户认为之前Turbo叠加图仍不清楚，新增独立outputs/analysis/attention_blueyellow_20261115，原图与前版全部保留。数据仍是完全相同三例和固定层/步，不重新选取。改用标准OpenCV Cividis深蓝到亮黄色；所有6张map相同z-score、0..3SD显示窗口及gamma1.6，即u=(clip(z,0,3)/3)^1.6。小响应压暗以增强峰值对比，z≥3统一饱和亮黄色，图注/色条/统计文件明确记录，不应从黄色程度比较3SD以上的强弱。负值绘成深蓝，前版signed_z仍完整保留负响应。

每例新增Input+Baseline纯热图+Guide纯热图主版；另有相同色图的25%RGB+75%heat固定叠加版。GT框颜色：绿=Object、洋红=Goal，与黄色高attention区分；白十字仍为原始argmax。没有GT引导的区域放大/背景抹除，没有针对模型设置不同gamma/色限/透明度。所有原数据/前版文件SHA前后核验一致；原始指标不变，图中Box-NSS和joint mass不从clipped数组重算。

纯热图便于直接查看峰值位置，叠加版便于理解与物体的关系；Guide优势体现在这些精选例子的峰值命中与区域相对响应，不能以视觉增强声称新增实验增益或全体区域概率提高。新文件包含PNG/PDF、显示数组、参数manifest、饱和计数和复现脚本，Overleaf副本papers/relac_cvpr2027/attention_blueyellow_20261115。


## 2026-11-15：依据用户参考图改为平滑Viridis透明叠加
用户明确提供Task_Relevant_Interaction_Heatmap.png，要求软渐变热图而非原生方块，以及更透明的叠加。新增outputs/analysis/attention_smooth_overlay_20261115，不覆盖之前任何图。原三例与原始z-score保持，按每个camera独立bicubic上采样，再在320×384画布尺度Gaussian sigma6，避免跨相机混合。u=(clip(smooth_z,0,3)/3)^1.2，Viridis紫蓝→绿→亮黄，alpha=.68*u^.8；低响应透明，高响应保留至少32%原图。所有6张图相同参数，不根据GT/模型名称调色。

主版为无框clean叠加三列Input/Baseline/Guide，伴随annotated版保留Object/Goal框与raw argmax，另存单模型无字图片。平滑仅为展示，不能将插值出的细节或平滑峰值当作新attention精度；原始指标及网格图仍为量化依据。原数组SHA保持，参数/显示矩阵/透明度矩阵与脚本全部保存。Overleaf同名目录副本包含图注/PNG/PDF及压缩包。
