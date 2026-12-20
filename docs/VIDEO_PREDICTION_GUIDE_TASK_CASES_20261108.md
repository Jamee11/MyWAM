# Guide逐任务优势与精选视频案例

更新时间：2026-11-08T12:36:23.497968+00:00

## 结论与推荐

可以找出Guide相对某一个指定历史checkpoint明显更好的任务，而且不只靠单个幸运窗口。最推荐：open_microwave Clean 对Aug10000、adjust_bottle Clean 对官方C2R、place_container_plate Clean 对复现10740；Randomized可补pick_diverse_bottles对Aug10000。已导出6组GT/Guide/指定对照的并排视频、固定时间截图与三视角ROI图。

这里的“更好”指未来视频目标区域RGB误差/SSIM，不是任务成功率。下列案例为看到结果后选择的定性展示，不代替原7模型全任务汇总，也不隔离Sidecar单项作用。

## 每个候选任务的5轨迹平均

每条轨迹先平均2个窗口，再按5条轨迹求任务均值。误差下降为(reference MAE − Guide MAE)/reference MAE。

| 任务/域 | 明确对照 | Guide MAE | 对照MAE | 平均误差下降 | SSIM（对照→Guide） | MAE改善轨迹 |
|---|---|---:|---:|---:|---:|---:|
| open_microwave / clean | baseline_aug10000 | 5.20 | 12.51 | 58.4% | 0.819→0.878 | 5/5 |
| adjust_bottle / clean | official_c2r | 11.29 | 20.71 | 45.5% | 0.768→0.823 | 5/5 |
| place_container_plate / clean | baseline10740 | 10.51 | 12.74 | 17.5% | 0.797→0.823 | 4/5 |
| pick_diverse_bottles / clean | official_c2r | 14.33 | 21.30 | 32.7% | 0.701→0.759 | 5/5 |
| pick_diverse_bottles / randomized | baseline_aug10000 | 17.60 | 19.00 | 7.4% | 0.641→0.656 | 5/5 |
| pick_dual_bottles / randomized | official_c2r | 23.94 | 26.07 | 8.2% | 0.565→0.585 | 5/5 |

例如微波炉的58.4%是5条轨迹的平均，不是只截取最佳一帧。Randomized diverse的任务平均只有7.4%，虽然下面的具体窗口达到34.1%，两者必须分开表述。

## 六个精选窗口

| 案例 | 任务/域 | 指定对照 | 该窗口误差下降 | SSIM（对照→Guide） | 未来帧MAE改善 |
|---|---|---|---:|---:|---:|
| 1 | open_microwave / clean | baseline_aug10000 | 66.2% | 0.783→0.881 | 8/8 |
| 2 | adjust_bottle / clean | official_c2r | 71.7% | 0.718→0.849 | 7/8 |
| 3 | place_container_plate / clean | baseline10740 | 48.4% | 0.746→0.821 | 8/8 |
| 4 | pick_diverse_bottles / clean | official_c2r | 48.3% | 0.651→0.784 | 8/8 |
| 5 | pick_diverse_bottles / randomized | baseline_aug10000 | 34.1% | 0.671→0.758 | 8/8 |
| 6 | pick_dual_bottles / randomized | official_c2r | 14.1% | 0.562→0.601 | 7/8 |

帧之间相关，8/8不是8次独立实验。每个窗口只覆盖32个原始数据步，不代表完整任务已经成功执行。

## 展示入口

- [六案例视频/截图浏览页](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/gallery.html)
- [所有任务对照热图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/task_mean_gain_heatmap.png)
- [全部48个任务/域/对照组合CSV（含最终Aug21480）](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/all_task_comparisons.csv)
- [全部60个窗口候选分数](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/all_case_candidates.csv)
- [选中案例来源与指标JSON](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/selected_cases.json)

每个案例目录包含comparison.mp4（9帧、4fps仅展示）、comparison.png（固定+4/+16/+32）、target_rois_all_views.png（主相机/左右腕+16/+32同ROI）、case.json及ROI定义。主图三列固定为GT、Guide、明确命名的对照；所有预测取自原始保存数组，没有重跑模型或重新采样。黄色框/ROI来自GT，只用于展示，未作为模型输入。

### 案例1：open_microwave / clean

微波炉：Guide在机器人接近/操作初段的轮廓、遮挡关系与GT更接近；这段不应写成已经正确预测完整开门或任务成功。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case01_open_microwave_clean_vs_baseline_aug10000/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case01_open_microwave_clean_vs_baseline_aug10000/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case01_open_microwave_clean_vs_baseline_aug10000/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw/aloha/open_microwave/demo_clean/data/episode0.hdf5`；窗口起点：8；clip ID：`open_microwave_clean_0_w1`。

### 案例2：adjust_bottle / clean

调整瓶子：官方C2R中段腕视角的瓶身/相机位置关系偏差较明显，Guide更接近GT。该窗口的2D光流EPE并未改善，因此适合展示外观/时序一致性，不宣称运动精度全面提高。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case02_adjust_bottle_clean_vs_official_c2r/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case02_adjust_bottle_clean_vs_official_c2r/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case02_adjust_bottle_clean_vs_official_c2r/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw/aloha/adjust_bottle/demo_clean/data/episode12.hdf5`；窗口起点：4；clip ID：`adjust_bottle_clean_4_w1`。

### 案例3：place_container_plate / clean

容器放盘：中后段容器、盘子与夹爪的位置关系及腕视角还原更贴近GT，适合展示相对复现10740的局部视频预测优势。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case03_place_container_plate_clean_vs_baseline10740/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case03_place_container_plate_clean_vs_baseline10740/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case03_place_container_plate_clean_vs_baseline10740/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw/aloha/place_container_plate/demo_clean/data/episode1.hdf5`；窗口起点：72；clip ID：`place_container_plate_clean_1_w1`。

### 案例4：pick_diverse_bottles / clean

多样瓶子Clean：瓶身轮廓、纹理和腕视角内容比官方C2R更接近GT；不将画面差异直接解释为EA或Guide单项的因果作用。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case04_pick_diverse_bottles_clean_vs_official_c2r/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case04_pick_diverse_bottles_clean_vs_official_c2r/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case04_pick_diverse_bottles_clean_vs_official_c2r/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/datasets/robotwin2_official_clean_ea_rsig_v3_4350_wrist020_schema5_20261015/raw/aloha/pick_diverse_bottles/demo_clean/data/episode10.hdf5`；窗口起点：4；clip ID：`pick_diverse_bottles_clean_2_w1`。

### 案例5：pick_diverse_bottles / randomized

多样瓶子Randomized：复杂纹理/光照下目标外观与局部视角误差更低，但该窗口物体变化较小，不能仅凭此例证明更强的动态预测。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case05_pick_diverse_bottles_randomized_vs_baseline_aug10000/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case05_pick_diverse_bottles_randomized_vs_baseline_aug10000/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case05_pick_diverse_bottles_randomized_vs_baseline_aug10000/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/OpenWAM/datasets/multisim_sidecar_archive_v2_20261025/native/robotwin_clutter/episodes/aloha-agilex__pick_diverse_bottles__Randomized__new_000024/seed_21802400/raw/data/episode0.hdf5`；窗口起点：52；clip ID：`pick_diverse_bottles_randomized_20e536f7d6c686448a7bd84b_w0`。

### 案例6：pick_dual_bottles / randomized

双瓶Randomized：提供复杂背景下的补充例子，目标SSIM与轮廓更贴近GT，但改善幅度小于前几组。

[并排图](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case06_pick_dual_bottles_randomized_vs_official_c2r/comparison.png) · [视频](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case06_pick_dual_bottles_randomized_vs_official_c2r/comparison.mp4) · [三视角ROI](../outputs/analysis/video_prediction_attention_20261108/showcase_guide_vs_refs_20261108/case06_pick_dual_bottles_randomized_vs_official_c2r/target_rois_all_views.png)

源文件：`/remote-home/jinminghao/OpenWAM/datasets/multisim_sidecar_archive_v2_20261025/native/robotwin_clutter/episodes/aloha-agilex__pick_dual_bottles__Randomized__new_000027/seed_21902700/raw/data/episode0.hdf5`；窗口起点：4；clip ID：`pick_dual_bottles_randomized_0d7bacef108177bef80b8a48_w1`。

## 全部任务均值（目标MAE，越低越好）

保留全部任务，包括Guide较差的组合，避免用所选展示例冒充总体优势。

### clean

| 任务 | Guide | 官方C2R | 复现10740 | Aug10000 | 最终Aug21480 |
|---|---:|---:|---:|---:|---:|
| adjust_bottle | 11.29 | 20.71 | 14.08 | 17.57 | 11.46 |
| click_bell | 7.55 | 11.16 | 8.48 | 10.66 | 7.54 |
| pick_dual_bottles | 17.41 | 24.44 | 16.52 | 23.37 | 17.09 |
| pick_diverse_bottles | 14.33 | 21.30 | 15.27 | 19.90 | 14.88 |
| open_microwave | 5.20 | 11.44 | 5.42 | 12.51 | 4.93 |
| place_container_plate | 10.51 | 11.72 | 12.74 | 13.35 | 10.50 |

### randomized

| 任务 | Guide | 官方C2R | 复现10740 | Aug10000 | 最终Aug21480 |
|---|---:|---:|---:|---:|---:|
| adjust_bottle | 16.10 | 19.10 | 16.50 | 17.35 | 16.57 |
| click_bell | 21.47 | 22.74 | 18.88 | 20.90 | 21.40 |
| pick_dual_bottles | 23.94 | 26.07 | 23.60 | 24.65 | 24.12 |
| pick_diverse_bottles | 17.60 | 18.57 | 17.95 | 19.00 | 17.79 |
| open_microwave | 22.77 | 24.43 | 24.67 | 22.32 | 21.67 |
| place_container_plate | 17.45 | 18.09 | 16.49 | 16.23 | 17.14 |

## 对最终增强baseline的上下文

下表只用于避免混淆对照。正值表示Guide误差更低，负值表示Guide更差；即便比指定历史对照大幅改善，对最终Aug21480仍可能持平或稍差。

| 精选案例 | 相对最终Aug21480，该窗口目标MAE下降 |
|---|---:|
| 1 | -3.33% |
| 2 | +3.17% |
| 3 | +2.89% |
| 4 | +3.93% |
| 5 | -6.98% |
| 6 | +2.89% |

完整7模型逐任务均值也保留在[原始task_domain_means.csv](../outputs/analysis/video_prediction_attention_20261108/task_domain_means.csv)。本页step按checkpoint文件名列出，不表示各模型optimizer更新数/训练预算相同。

## 筛选与核验口径

1. 从既有全任务统计找到Guide任务均值MAE更低且SSIM更高的任务/域/指定对照。
2. 在每组既有10个窗口中，保留8个未来帧都可评分、至少6/8帧目标MAE更低、至少6/8帧SSIM更高、主相机SSIM也更高的窗口，取目标SSIM增益最大的一个。此为事后展示筛选，不作新的显著性检验。
3. 固定展示+4/+16/+32，而非逐模型各挑最好帧；完整9帧均保留。GT、输入、物理状态和初始video/action噪声与原评测一致。
4. 六视频均实际解码核对9帧与960×644，全部比较图960×1932、三视角ROI960×1264通过；48组任务均值/60候选/6个case清单及输入噪声断言通过。
5. 未按attention筛选；这些例子不证明整体attention质量、动作精度、闭环成功率或未见数据泛化。官方C2R使用此前统一物理状态主表协议，状态编码敏感性和训练预算/数据差异沿用总报告限制。

对外表述建议：“在所列任务/专家窗口中，Guide相对指定历史checkpoint生成的目标区域视频更接近GT。”不要写成“所有任务都更好”或“已经全面超过最终增强baseline”。
