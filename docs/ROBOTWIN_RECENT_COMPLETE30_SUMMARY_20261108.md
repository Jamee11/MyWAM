# 近期Aloha完整30条速测最终汇总（2026-11-08）

口径：50任务×Clean/Randomized=100条件，各30条，共3000条。均已完成，不混入补70/完整100结果。由各run/state.json重算，XA使用渲染异常补测修正。42960与21480不能直接视为相同计步单位：旧PatchWAM42960为microsteps，近期21480为optimizer updates。

| 实验 | checkpoint step | Clean | Randomized | 综合 | 成功数 |
|---|---:|---:|---:|---:|---:|
| Original Sidecar | 21480 | 88.67% | 61.00% | 74.83% | 2245/3000 |
| C2R初始化 | 10740 | 89.13% | 61.13% | 75.13% | 2254/3000 |
| XA | 21480 | 89.00% | 56.07% | 72.53% | 2176/3000 |
| PatchWAM C2R ramp100 | 42960 | 87.87% | 64.53% | 76.20% | 2286/3000 |
| Grounding-guided | 15000 | 89.93% | 64.00% | 76.97% | 2309/3000 |
| Baseline + aug | 21480 | 88.67% | 62.67% | 75.67% | 2270/3000 |
| Grounding-guided | 21480 | 89.27% | 63.27% | 76.27% | 2288/3000 |
| Baseline + aug | 10000 | 88.20% | 55.53% | 71.87% | 2156/3000 |
| Grounding-guided | 10000 | 84.53% | 56.40% | 70.47% | 2114/3000 |
| PatchWAM Refine-Off | 42960 | 88.67% | 62.27% | 75.47% | 2264/3000 |
| PatchWAM Sidecar-Off | 42960 | 87.73% | 62.27% | 75.00% | 2250/3000 |
| PatchWAM Write-Off | 42960 | 88.67% | 61.60% | 75.13% | 2254/3000 |
| PatchWAM Full20 | 42960 | 88.13% | 64.07% | 76.10% | 2283/3000 |
| PatchWAM All-Token-Reset | 42960 | 88.67% | 62.00% | 75.33% | 2260/3000 |
| PatchWAM Plan-Reset | 42960 | 88.33% | 62.33% | 75.33% | 2260/3000 |

最高完整30条速测为Grounding15000，2309/3000=76.9667%。最终Grounding21480为2288/3000=76.2667%，Baseline21480为2270/3000=75.6667%，差18条即+0.60pp；不据此单独归因结构，因为训练起点/预热/旧GAS等混杂保持。

这些是范围累积修复前已完成的历史口径。put_bottles_dustbin和dump_bin_bigbin的Randomized条件存在场景状态隐患，当前修复后两条件的100条重测尚未完成，未把新旧版本混入此速测表。30条/条件的小差异不作为稳定统计优势。

XA渲染补测将原move_stapler_pad Randomized13/30替换11/30，总2176/3000；不是原始state未修正的2178/3000。

原始结果目录：
- `warmup2k_full10epoch_21480_4090_all100_30ep_20261030`
- `warmup2k_fromc2r_5epoch_10740_4090_all100_30ep_20261031`
- `xa21480_4090_all100_30ep_20261101`
- `patchwam_ramp100_final42960_all50_30ep_20261103`
- `grounding_guided15000_full10_all50_30ep_20261106`
- `baseline_aug21480_full10_all50_30ep_after_grounded15000_20261106`
- `grounding_guided21480_full10_all50_30ep_20261107`
- `baseline_aug10000_full10_all50_30ep_20261107`
- `grounding_guided10000_full10_all50_30ep_20261107`
- `patchwam42960_refineoff_all50_30ep_20261104`
- `patchwam42960_sidecaroff_all50_30ep_20261105`
- `patchwam42960_writeoff_all50_30ep_20261105`
- `patchwam42960_full_denoise20_all50_30ep_20261105`
- `patchwam42960_alltokensreset_all50_30ep_20261106`
- `patchwam42960_planreset_all50_30ep_20261106`


## 2026-11-08T18:32:08.964963+00:00 新增完成：Baseline15000

| 实验 | Step | Clean | Randomized | 综合 | 成功数 |
|---|---:|---:|---:|---:|---:|
| Baseline + aug | 15000 | 89.00% | 62.33% | 75.67% | 2270/3000 |

源baseline_aug15000_full10_all50_30ep_20261108，final_independent_audit passed，clutter_bounds_fixed_v1。原Guide15000旧速测76.97%为参考差+1.30pp，不能把场景版本差异忽略。
