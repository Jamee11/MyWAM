# 已完成全任务每条件100条的实验汇总

核对时间：2026-11-11T08:15:28.916505+00:00。RobotWin仅计50任务×Clean/Randomized×100=10000已全部完成，排除速测及部分条件。

| 实验 | Clean | Randomized | 综合 | 成功/总数 |
|---|---:|---:|---:|---:|
| 旧Grounding Guide15000（1106） | 88.94% | 63.80% | 76.37% | 7637/10000 |
| PatchWAM ramp100最终42960（microstep） | 88.02% | 64.02% | 76.02% | 7602/10000 |
| Original Full21480 | 88.78% | 61.86% | 75.32% | 7532/10000 |
| 旧Grounding Guide21480（1106，修复后） | 87.84% | 62.74% | 75.29% | 7529/10000 |
| 增强Baseline10000 | 87.64% | 55.04% | 71.34% | 7134/10000 |
| Full-backward warmup2k32k | 88.02% | 52.36% | 70.19% | 7019/10000 |
| 初始Sidecar32k | 87.66% | 45.30% | 66.48% | 6648/10000 |

多数采用保留30+新增70，分段语言池/RNG并非连续native100逐输入等价；旧Guide含两受影响Randomized条件独立修复100，其他条件保留30+70。历史版本/环境/加速/训练预算不同，不能把排序当模块单因素因果。

当前1110新版Gradient Recovery21480补70仍未全完成，不用其30条速测76.2333%冒充完整100。Baseline增强21480补测已中止，未完整100条件，不列此表。

ManiSkill另外两组已完整8任务×双域×100=1600：旧Sidecar1epoch Clean73.625%、Hard72.625%、综合73.125%（1170/1600）；baseline2epoch Clean68.125%、Hard64.375%、综合66.25%（1060/1600）。续训Sidecar中止928/1600不是全套。

## 来源

- 旧Grounding Guide15000（1106）：`outputs/robotwin_eval/grounding_guided15000_supp70_after_baseline15000_20261108/comparison.json`
- PatchWAM ramp100最终42960（microstep）：`outputs/robotwin_eval/patchwam_ramp100_final42960_supp70_20261103/comparison.json`
- Original Full21480：`outputs/robotwin_eval/full21480_remaining32_supp70_20261104/comparison.json`
- 旧Grounding Guide21480（1106，修复后）：`outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation/corrected100/combined_with_repaired_conditions.json`
- 增强Baseline10000：`outputs/robotwin_eval/baseline_aug10000_supp70_after_grounding15000_20261109/comparison.json`
- Full-backward warmup2k32k：`outputs/robotwin_eval/fullbackward32000_supplement70_4090_20261028T035728Z/comparison.json`
- 初始Sidecar32k：`docs/ROBOTWIN_SIDECAR32K_FINAL_RESULTS_20261021.md`


## 2026-11-13T14:48:05.265404+00:00：后续完成记录补充

上表为11月11日早期快照。新版Gradient Recovery21480现已完整100条件/10000条：Clean4437/5000=88.74%，Random3182/5000=63.64%，综合7619/10000=76.19%。原comparison停在99条件，权威后续依据grounding_gradient_recovery21480_supp70_20261111/completed_results_independent_20261112.json；前缀resume元数据SHA缺失/run级身份限制仍保留。全部最新分组表、ManiSkill与Piper对照见[EVALUATION_TABLES_AUDITED_20261113.md](EVALUATION_TABLES_AUDITED_20261113.md)。本次只读复算，旧快照与原始结果不覆盖。
