# 七 checkpoint 视频预测与目标关注度诊断

## 最终结论与验收（2026-11-08 11:59 UTC）

已完成7个指定checkpoint各120窗口，共840次主评测；6任务、Clean/Randomized各5条轨迹、每条2窗口，共60个不同源episode。另完成两份官方模型各12窗口的状态编码敏感性检查。全量核验864份生成结果和1728段MP4通过，缺失0；每份视频均实际解码核对9帧及尺寸，并核对原始预测/动作/attention数组与元数据，主评测的物理状态与初始视频/动作噪声一致。

**核心结论：Guide相对增强baseline21480，平均视频预测/二维运动精度基本持平；当前帧内部条件空间富集度上升，但joint目标总attention没有全面增加，不能笼统宣称视觉预测与整体目标专注能力更强。Midtrain在这批Randomized训练样本上最好，但数据暴露不同，不能据此宣称OOD或Sidecar单项收益。**

### 七模型结果概览

| 模型 | Clean目标SSIM↑ | Random目标SSIM↑ | Clean目标MAE↓ | Random目标MAE↓ | Random光流EPE↓ |
|---|---:|---:|---:|---:|---:|
| guided21480 | 0.8127 | 0.6653 | 11.0505 | 19.8870 | 2.5160 |
| baseline10740 | 0.8026 | 0.6588 | 12.0856 | 19.6808 | 2.5583 |
| baseline_aug21480 | 0.8133 | 0.6672 | 11.0662 | 19.7815 | 2.5056 |
| baseline_aug10000 | 0.7612 | 0.6631 | 16.2277 | 20.0737 | 2.5105 |
| official_foundation | 0.4676 | 0.4810 | 57.2117 | 32.5436 | 10.4249 |
| official_c2r | 0.7588 | 0.6480 | 16.7959 | 21.5009 | 2.5873 |
| midtrain56892 | 0.6907 | 0.7087 | 21.5961 | 14.3583 | 1.6437 |

数值是先帧/窗口、再轨迹、最后任务等权的均值；MAE为8-bit RGB单位，EPE为320×256主相机二维像素，不是毫米/EEF误差。主表完整PSNR、各相机、目标/目标位置/变化像素、各层/去噪阶段与配对区间见下方文件。

### 这些结果分别说明什么

1. **Guide与增强baseline的增量视觉收益尚未成立。** Clean目标SSIM0.8127 vs 0.8133，Randomized0.6653 vs 0.6672；目标MAE、全图SSIM/PSNR、主表光流EPE的配对区间均跨0。两者都优于较早增强checkpoint和官方C2R的部分视觉指标，因此不能把相对官方的优势全归给Sidecar。

2. **Attention必须分开解释。** 相对Aug21480，当前帧内面积归一化富集度，Video约提高Clean4.6%/Random3.2%，Action约8.7%/3.9%。但joint目标概率质量变化（Guide减Aug，单位百分比点）是Video Clean −0.0739、Random −0.0937；Action Clean +0.0430、Random −0.0121。只有Clean Action有稳定正向总质量变化，Random Action区间跨0。前述富集度反映条件分布，不等于绝对分配给目标的attention增加，也不是因果控制贡献。

3. **Midtrain的Randomized拟合明显更好。** 目标MAE14.3583、目标SSIM0.7087、光流EPE1.6437；Guide分别19.8870/0.6653/2.5160。反过来Midtrain的Clean弱于RoboTwin专门微调模型。所选Randomized是midtrain归档中selected_for_midtrain的train记录，不同模型的训练暴露不同；不能将该优势包装成未见场景泛化，也不能据此断言某一次续训发生灾难性遗忘，尚无同源受控续训比较。

4. **静态背景能掩盖动态预测。** Randomized复制当前帧的整图SSIM0.8425，高于Guide0.8256；因此整图SSIM不能独立代表动态理解。在GT中位平移光流较强的子集，Clean/Randomized仅15/12条轨迹可评估，Guide EPE约2.18/7.62，Aug2.19/7.41，复制15.77/9.85。两个训练模型确能预测部分运动，但Guide相对Aug仍无明确精度提升。低中位光流不代表物体物理静止，旋转/局部流可能抵消。

5. **局部视觉收益不应泛化。** Randomized左腕SSIM提高约0.0363，主要由adjust_bottle贡献，其他任务/视角并不一致。固定示例和全部窗口均保留，不按好坏挑图。

### 公平性和限制

- 仅输入当前合成RGB、当前物理EEF20和同一指令；GT未来RGB、bbox、世界轨迹仅评分。固定seed42/BF16/20步同步去噪/无DiT cache及compile，32动作/9视频帧，评分排除条件帧。MP4以4fps播放只为展示，不代表数据原始控制频率。
- 模型训练数据、初始化、预算、增强、历史GAS等不同。Aug21480是当前较接近的参考，但仍不能当所有条件都匹配的单项因果实验。六任务便利采样、单噪声seed、每任务域5轨迹、训练split及未校正多重检验，限制泛化结论。
- Foundation缺RoboTwin归一化，明确采用C2R状态adapter，属于Foundation+adapter探针，不是原封不动的Foundation零样本成绩。官方reader按xyzw读取这份wxyz源数据的12窗口敏感性另表；没有证明官方原始训练导出也使用了错误约定，不能把该子集差值加减到120窗口均值。
- 只读记录器开/关，在每模型首窗口的视频与动作逐元素一致。公共attention是Block代码索引7/15/23、去噪步1/10/20的query→当前帧key，真实网格12×10；插值热图不代表像素级定位。Sidecar独有grounding图单独报告，不能与vanilla不存在的辅助头当同一指标比较。
- 预测是联合生成自己的动作与视频，专家未来只是一个可能未来；像素误差不等于纯物理转移误差。二维光流、attention与辅助头分数均不等于闭环成功率，更不能替代真机测试。当前离线20步/无cache，也不能冒充部署10步/cache+局部compile的成绩。

### 下一步建议（本次未启动新训练或额外闭环）

1. 优先使用已有Guide与Aug21480，核对同一场景协议、部署参数和配对seed的闭环SR；补Guide On/Off或Write Off诊断，判断关系支路是否影响动作与成功。关闭分支只是checkpoint干预，不等于重训的无Sidecar基线。
2. 若继续研究视觉预测，先在未参与各模型训练的Randomized轨迹上，按GT而非模型输出冻结运动/接触窗口，保留静态参考及多噪声seed；需要隔离纯world dynamics时，再考虑固定专家未来动作的条件预测，避免自由动作差异混入。
3. 若计划新训练，优先验证数据多样性/保留Randomized覆盖和严格匹配的vanilla对照，不凭这次attention图直接放大Gate。现有证据支持“信息读取/条件选择分布改变”，尚未证明额外关系表征使动作或视频预测更准。

### 产物入口与复核

- [完整数值表与协议边界](../outputs/analysis/video_prediction_attention_20261108/RESULTS.md)
- [全部120窗口、七模型视频及attention浏览页](../outputs/analysis/video_prediction_attention_20261108/gallery.html)
- [七模型均值图](../outputs/analysis/video_prediction_attention_20261108/figures/domain_means.png)
- [七模型配对区间图](../outputs/analysis/video_prediction_attention_20261108/figures/paired_differences.png)
- [总目标attention质量校准图](../outputs/analysis/video_prediction_attention_20261108/figures/raw_target_attention_calibration.png)
- 固定12张“GT+七模型”对照图：outputs/analysis/video_prediction_attention_20261108/figures/*_fixed_active.png。
- 每窗原始RGB/动作/attention数组与指标：models/<模型>/<窗口>/；Sidecar辅助图24张与8640条分图记录分开保存。
- completion_audit.json：864结果、1728视频、缺失0；aggregation_coverage_check.json：840窗口指标、420轨迹均值、98组均值、浏览页840视频与24辅助链接。
- 4项CPU检查通过；bootstrap v2按对照key固定2000次抽样，66个已完成对照区间在其他模型进度变化时逐字稳定。

---

## 以下为历史过程记录（保留当时进度与v1区间，最终以置顶结论和v2 CSV为准）

更新时间：2026-11-08 UTC。当前为固定协议与执行记录，尚未产生完整七模型比较结论。

## 目的和证据边界

检验 Grounding Guide Sidecar 是否在相同观测下，比参考模型更准确地预测目标区域和运动，并更集中关注任务目标。所有预选样本和不利结果均保留；不按预测效果选择展示样本。

这是训练数据上的拟合/机制诊断，不是 held-out 泛化或闭环成功率测试。各 checkpoint 的数据、训练预算和增强不完全一致，因此即使 Guide 获胜，也不能单独归因于 Guide 或 Sidecar。历史模型也不是修正 GAS 后重新训练的模型。

## 固定样本

- 任务：adjust_bottle、click_bell、pick_dual_bottles、pick_diverse_bottles、open_microwave、place_container_plate。
- 每任务 Clean 5 条、Randomized 5 条，每条 2 个窗口：最大 32 步 EEF 位移窗口，以及偏移 32 步的配对窗口。最大运动从第 0 步开始时，配对窗口在其后，因此不能统称“较早窗口”。
- 合计 60 条独立轨迹、120 个窗口，每模型同一批 120 个输入；不依据模型输出筛样本。
- Clean 使用现有 aloha_4350 manifest 对应的官方 Clean 原始 HDF5；Randomized 仅使用 multisim_sidecar_archive_v2_20261025 中 robotwin_clutter、robotwin_aloha 的训练记录。精确文件、起点、指令、图像 SHA 均在 plan.json。

## 模型和公共推理条件

精确路径和配置/归一化摘要见 plan.json 的 models，共七个：guided21480、baseline10740、baseline_aug21480、baseline_aug10000、official_foundation、official_c2r、midtrain56892。

输入只有当前三视图合成 RGB、当前物理 EEF20 状态和同一指令；未来图像、GT bbox、世界坐标轨迹仅用于评分。所有模型使用 BF16、seed=42、20 步同步去噪、CFG=1、关闭 DiT cache 和编译，384×320 合成图，预测 32 步动作与 9 帧视频（原始偏移 0,4,…,32）。首帧是条件帧，排除在预测准确度均值之外。

主表统一使用真实 wxyz 四元数转换后的物理状态，各模型保留自己的训练归一化。官方发布 reader 的四元数解释存在历史差别，须单独记录敏感性检查，不能混入主表。Foundation 不带 RoboTwin 归一化，显式使用官方 Clean2Random 的 RoboTwin adapter；应称“Foundation + RoboTwin 状态适配器”，不能称原封不动的 Foundation 零样本结果。

模型/视频 VAE 放 GPU，冻结 T5 放 CPU，避免挤占其他作业。仅本分析 worker 的实例添加只读 hook，不修改训练、模型或生产服务文件。

## 指标与统计

1. RGB：未来八帧的 MAE、PSNR、SSIM，分别覆盖全图、目标 bbox、目标区域、变化像素、主相机与两个腕相机。目标 bbox 不可见时记缺失，不记零分。
2. 运动：在偏移 8/16/32 步计算主相机 Farneback 外观流，与专家视频外观流比较目标区域 EPE、方向余弦。双目标分别计算再汇总，避免相反运动相互抵消；GT 有运动但预测静止时方向分数为 0，不能剔除此类失败。该指标不是三维物体位移，也不是控制精度。
3. 公共 attention：Block 7/15/23，去噪第 1/10/20 步，记录 future-video query 和 action query 对当前视频 key 的注意力。未来视频 query 固定均匀采样最多 128 个，动作 query 全取。报告当前帧 key 总质量，以及目标/目标位置/未来目标扫过区域的面积归一化 enrichment；均匀关注的期望为 1。
4. Sidecar grounding map 和 plan 输出另存；不能拿仅 Sidecar 存在的辅助头与 baseline 的主干注意力混作同一个指标。
5. 先帧内汇总，再窗口、再轨迹汇总。每条轨迹只有一个统计单位，任务/域等权；保存每条明细、任务均值、Guide 减参考模型的配对差值和按任务分层的轨迹 bootstrap 95% 区间。每任务域只有 5 条轨迹，区间仍可能很宽，属于探索性多指标比较，没有多重检验校正。

更高目标 attention 不自动说明更高预测精度；attention 图也不是因果解释。只与一条专家未来对比会惩罚其他合理的未来，像素指标不能独立证明物理理解或更好的闭环控制。

## 产物和执行

根目录：`outputs/analysis/video_prediction_attention_20261108/`。

- `plan.json`：冻结的样本及模型清单。
- `input_contract_audit.json`：输入协议检查。
- `models/<模型>/<窗口>/prediction.mp4`：实际生成视频。
- `comparison.mp4` / `prediction_comparison.png`：专家、预测、RGB 误差。
- `attention.png` / `attention.npz`：公共 attention 可视化及原始数据，Sidecar grounding map 另存于 NPZ。
- `prediction.npz`：RGB 与动作数组；`result.json`：窗口指标、噪声摘要、标注覆盖度和运行时间。
- `clip_metrics.csv` / `episode_metrics.csv` / `task_domain_means.csv` / `paired_differences.csv`：明细与统计。
- `gallery.html`：按固定样本顺序展示所有模型；`progress.json`：明确完成分母。

CPU 指标自检已通过三项：相同 RGB 零误差、缺失标注处理、均匀 attention enrichment=1、带 mask 的采样 attention 与显式矩阵计算一致，以及双目标相反运动不抵消、GT运动而预测静止不剔除。GPU 首窗口还会关闭记录 hook 重跑，检查视频和动作逐元素一致；此检查通过前不把 attention 记录器视为已验证。

## 决策规则

优先看 Randomized 的目标区域误差和运动误差是否一致改善，再看 Clean 是否退化，最后检查公共 attention 是否与改善同向。只改善 attention、没有预测误差收益时，结论限于关注分布改变。局部任务获益而总体不一致时，按任务保留差异，不用个别视频代替总体结果。完整结果产生后再更新本节结论，随后才考虑配对闭环验证。


## 2026-11-08 10:49 UTC 过程性结果（非最终结论）

三路 primary worker 和自动报告进程仍存活并持续增加有效窗口；Guide/官方 C2R 各约36–38/120，增强 baseline 约30/120，其余四个模型按队列随后运行。不能把这批局部均值当七模型完整排名。

adjust_bottle 已有 Guide、增强 baseline 和官方 C2R 的两域各5条完整轨迹。Guide 相对 baseline_aug21480：Clean 目标RGB MAE 11.2948 vs 11.4637（约降1.47%），Randomized 16.1014 vs 16.5688（约降2.82%）；目标SSIM分别0.82345 vs 0.82414、0.71625 vs 0.72077，均略低。外观流EPE Clean 0.35262 vs 0.36747、Randomized 0.77444 vs 0.67961；公共future-video目标attention enrichment Clean 1.15948 vs 1.08139、Randomized 0.96505 vs 0.98027。因此单任务目前是混合结果，不能宣称运动预测和关注度全面增强。

已安排在GPU5 primary队列完成后，两个官方模型分别用发布reader历史状态编码补测固定12窗口：每任务每域第一条轨迹的第一个配对窗口。仅改变状态编码，其他输入/噪声/步数相同；独立输出模型名后缀_legacy_state，与其主表同12窗口配对，不能并入主表或当同一个模型的额外独立样本。敏感性监督状态见sensitivity_status.json。

完整primary完成后自动生成RESULTS.md、均值及配对区间PNG/PDF，并按预定“每任务域第一条轨迹的active窗口”导出12张GT+七模型对照图。全量样本仍在gallery.html。metric_coverage.csv记录可见标注、GT运动和预测静止的实际分母；最终分析需检查该文件，不能只看均值。


### 2026-11-08 10:56 UTC：实际产物检查与attention分辨率

partial_artifact_audit.json 对当时195个已有结果（Guide 66、增强baseline 59、官方C2R 70）逐一核对数组、状态/噪声、指标帧序列和图片完整性，并实际解码计数390个MP4：均为9帧，预测320×384，对照960×416；不是只按完成标记推断文件正确。执行中模型仍继续增加窗口，因此此快照不是全部结果的最终验收。

主干和Sidecar grounding的真实token网格均为12×10，每个token对应合成画布约32×32像素。导出的热力图是插值展示，不表示像素级定位精度；面积归一化评分直接使用实际网格，未把插值图当额外样本。首版产物检查脚本误写24×20，已按真实runtime网格修正检查；模型记录器和评分始终由真实grid驱动，不需要重跑生成。

另核对12个任务/域组，每组恰好5个不同源episode文件、每个文件2个不同起点，共60个源文件。Sidecar特有的辅助grounding预测已另存sidecar_auxiliary_focus.csv及固定样本sidecar_grounding.png，不能用它替代所有模型共有的主干attention比较。当前已实际打开核对Randomized固定示例的GT/预测/误差与辅助图，未依据画面优劣重新筛选。


## 2026-11-08 11:08 UTC：Guide与官方C2R完整120窗口比较

两个模型各完成全部6任务×2域×5轨迹×2窗口，进程正常退出并顺序接上Foundation/增强baseline10000。下表是物理状态统一编码的主表分项；官方reader敏感性补测还未完成，增强baseline21480也尚未全量结束。

| 域 | 模型 | 目标MAE↓ | 目标SSIM↑ | 全图SSIM↑ | 2D外观流EPE↓ | Video目标关注 | Action目标关注 |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Guide | 11.05045 | 0.81271 | 0.92540 | 1.16665 | 0.96371 | 0.98956 |
| Clean | 官方C2R | 16.79585 | 0.75884 | 0.89678 | 2.39722 | 0.94995 | 0.98199 |
| Randomized | Guide | 19.88702 | 0.66531 | 0.82556 | 2.51600 | 0.84883 | 0.81015 |
| Randomized | 官方C2R | 21.50094 | 0.64800 | 0.76430 | 2.58726 | 0.84429 | 0.99563 |

每域n=30配对轨迹、任务等权。Guide减官方C2R：Clean目标MAE −5.74540，描述性95%区间[−6.78798,−4.66817]；Randomized −1.61392，[−2.95219,−0.25709]。目标SSIM差值Clean +0.05387，[+0.04742,+0.06044]；Randomized +0.01731，[+0.00347,+0.03020]。Randomized外观流差值−0.07126，[−0.70219,+0.57456]，没有明确稳定收益；Video目标attention差值两域区间均跨0。

这组完整比较支持：在当前主表输入协议、这批训练轨迹上，Guide包的视觉预测比官方C2R更贴近专家视频；它不支持目标关注度全面增强，Randomized的Action→当前帧目标enrichment反而更低。较低平均attention也不能直接当作控制退化，正如较高attention不能自动当作控制改进。

必须继续等待更接近训练条件的增强baseline21480等其余五组，以及官方状态编码敏感性；目前不能把视觉差距归因于Grounding Guide或Sidecar单项。最终图表会同时保留公共Video/Action两种关注度及全图/目标指标，避免只呈现有利的一种。


## 2026-11-08 11:11 UTC：与增强baseline21480的完整配对比较

Guide和baseline_aug21480均完成同一120窗口。每域30条配对轨迹、6任务等权；此对照比仅与官方C2R比较更接近现有训练条件，但仍不是初始化、预热等全部匹配的严格单项因果消融。

| 域 | 模型 | 目标MAE↓ | 目标SSIM↑ | 全图SSIM↑ | 外观流EPE↓ | Video目标关注 | Action目标关注 |
|---|---|---:|---:|---:|---:|---:|---:|
| Clean | Guide | 11.050454 | 0.812710 | 0.925397 | 1.166648 | 0.963711 | 0.989560 |
| Clean | Aug baseline | 11.066220 | 0.813274 | 0.925006 | 1.148550 | 0.921402 | 0.910748 |
| Randomized | Guide | 19.887016 | 0.665306 | 0.825562 | 2.515996 | 0.848833 | 0.810151 |
| Randomized | Aug baseline | 19.781494 | 0.667151 | 0.820391 | 2.505632 | 0.822721 | 0.779932 |

Guide−增强baseline配对差异（描述性95%区间，未做多重检验校正）：

- Clean目标SSIM −0.000564 [−0.003684,+0.002220]；Randomized −0.001845 [−0.010171,+0.004529]。目标MAE、全图SSIM、外观流EPE的区间也均跨0，当前没有明确的平均预测精度提升证据。
- Clean Video目标enrichment +0.042309 [+0.031284,+0.054861]，约相对提高4.6%；Randomized +0.026112 [+0.013708,+0.040534]，约提高3.2%。
- Clean Action目标enrichment +0.078812 [+0.060390,+0.099704]，约提高8.7%；Randomized +0.030219 [+0.016826,+0.042303]，约提高3.9%。
- 流方向余弦Clean差值+0.004205 [−0.002250,+0.010750]、Randomized +0.018025 [−0.026681,+0.068349]；对应仅15/12条轨迹存在可评估GT运动，不能写成每域30条运动轨迹，更不能当3D EEF准确率。

当前最稳妥的表述：相较现有增强baseline，Guide在这批匹配输入上确实把公共Video/Action注意力分布相对移向目标区域，但平均视频预测和2D运动预测精度基本持平、没有明确增益。大多enrichment绝对值仍小于1，不能据此称模型只关注目标或有精确定位能力。相较官方C2R的较大视觉优势也不能全归因于Guide。

完整子对照图已保存：outputs/analysis/video_prediction_attention_20261108/interim_complete_guide_vs_aug21480.png（另有PDF），同时展示接近0的SSIM差异和正向attention差异，未只选有利指标。四个其余checkpoint继续按原队列评测，七模型总目标仍未完成。


## 2026-11-08 11:33 UTC：扩充并行、统计稳定性与静态参考

显存释放后，将Midtrain提前在GPU7运行，保留全部原输入/CPU T5/BF16/20步/seed42；新增本机进程身份检查使原GPU6队列届时等待同一份Midtrain结果，不重复加载。尚在等待、没有GPU子进程的敏感性监督已替换为并行执行：GPU5同时承载Foundation主评测和一个官方敏感性模型，每进程18GiB上限，实际每份峰值约14.5GiB；未停止任何正在评测的模型或用户其他作业。C2R的12个敏感性窗口已完成，Foundation的12个继续。

说明：发布reader将这份原始HDF5的wxyz数组直接当xyzw读取，与物理转换不同；这不等于已经证明官方原始训练数据也采用了相同错误，官方原始导出可能另有格式转换。敏感性只是解释这份数据上另一种读取约定的影响，不将其称为已核实的官方训练契约。C2R在12窗口子集中的变化不可直接加减到120窗口的总均值。

统计修正：原bootstrap只有一个全局随机流，其他模型完成进度变化会消耗不同随机数，使已完成对照的区间略有漂移。现改为v2，每个control/domain/metric用SHA256(42|key)固定独立随机流、2000次分层抽样；点估计和模型预测完全不变。4项CPU测试通过，并在其他模型继续增加结果时，实际验证完整Guide–Aug对照的全部66个域/指标点估计与区间逐字一致（completed_pair_ci_stability_check.json）。本节之前保存的区间属于当时v1随机实现；最终以带v2标记的paired_differences.csv与最终图表为准，定性结论不变。CSV已改原子替换，避免并行报告进程暴露半写文件。

分相机检查发现，Randomized左腕SSIM提高约0.0363，但主要来自adjust_bottle（该任务约+0.2154），click_bell反而略差。因此不能将此局部收益泛化为各任务视觉预测全面增强。核对adjust_bottle Randomized五条active窗口的真实左腕RGB：均值约85–152、首帧标准差20–49、近黑像素比例为0，未发现这些样本是空黑腕图；这不代表已检查整个源数据集。

重复当前帧参考已完成同120窗口，独立保存于references/current_frame_copy及current_frame_copy_*.csv：Clean全图SSIM0.85965、目标SSIM0.67162、外观流EPE6.24491；Randomized0.84251、0.65451、2.30127。Randomized整图静态复制的SSIM高于Guide0.82556，说明背景/静态区域会主导这个指标；不能只用整图SSIM宣称更好动态理解。

补充GT光流平移强/弱分层，原主表指标不变：有明显GT中位平移光流的轨迹Clean15条、Randomized12条，均覆盖5任务。该子集EPE：Clean Guide2.17995、Aug2.18931、复制15.76756；Randomized Guide7.62177、Aug7.41132、复制9.84767。可见两个训练模型都能在该子集预测部分运动，Sidecar相对Aug仍没有明确的精度提升。分层中CSV沿用gt_moving/static短名，只表示中位二维光流是否超过0.5px；低于阈值不代表物体物理静止，旋转/局部光流可能相互抵消。定义及每项真实样本数另存flow_motion_strata_definition.json/flow_motion_strata_means.csv。

所有样本来自归档train split，不表示每个checkpoint都见过相同轨迹；尤其Midtrain可能接触这些Randomized记录，而Clean微调模型的暴露不同。比较是同观测条件下的模型诊断，不是训练暴露严格匹配的OOD或因果对照。当前图表仍需等七组全部完成后汇总。


## 2026-11-08T12:36:23.497968+00:00：按用户要求追加逐任务/精选案例展示

已从原结果筛选6个相对明确历史对照改善的窗口，包含任务5轨迹平均、60候选、48任务/域/对照组合、GT/Guide/指定对照并排9帧视频/固定时刻图/三视角ROI；未重跑模型、未改变总表结论。详见[逐任务与案例报告](VIDEO_PREDICTION_GUIDE_TASK_CASES_20261108.md)，展示页outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/gallery.html。
