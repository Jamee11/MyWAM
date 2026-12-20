# ManiSkill Selected70：固定的胜负筛选诊断评估集

构建时间：2026-11-14T20:41:13.780389+00:00。用户明确要求停止当前采集，用已经找到的70个Sidecar单独成功案例替换原双模型都成功的HardRandom场景，并作为后续当前评估清单。

**数据角色：outcome-selected diagnostic，非无偏标准测试集。** 差值增长70是按已知结果进行构造的结果，不是模型能力突然提升，也不能当作原标准ManiSkill或未知模型上的泛化增益。保存所有原成绩、原1600清单、移出的70场景及全部候选，不把失败案例或旧结果隐去。

## 数据与替换规则

当前数据集：`datasets/maniskill_diagnostic_selected70_full1600_20261114`。
当前默认指针：`configs/maniskill_eval_current.json`。
原归档数据：`datasets/multisim_sidecar_archive_v2_20261025`，保留。
已停止采集监督1749504及模型1749516/1749517，进程已全部释放，保留885个完整配对候选与70个优势案例；最后仍在运行的少量候选不补入本版本。`stop_confirmation.json`留证。数据筛选后没有再继续采到80并改变此版本。

两个筛选模型：Baseline18000与旧Full Sidecar20872（Guide关闭）。原完整评估均为1600条、32动作执行后重规划、10步去噪、600步20Hz、无视频。配置、norm、控制器桥接和各自compile/cache方案保持已有版本；不由新数据修改模型。

每个任务只从原HardRandom **M域**中挑双方都成功的场景，按原seed升序选取，按新增案例seed升序一一替换。被替换数量：push_cube9、pick_cube5、pick_cuboid6，其余五任务各10，共70。这样仍保留每任务Hard的D25/M75构成，但70个M域来自新增组合困难环境，分布与原M不同。

总规模仍1600：800 Clean完整不变、730旧Hard保留、70新Hard替换。每任务Clean100/Hard100，8任务；新split为diagnostic_outcome_selected，不冒充原test。原1300test＋300val变为1230原test＋300原val＋70诊断案例，不能称1600条纯test。

**不只是换seed数字。** 新案例连同`FrankaAdvantageHardV1-v1`环境、hard_index、相机/光照/棋盘背景/相近干扰物、初始物理状态和语言一起冻结；如果只在旧Hard10K环境运行新seed，将不能还原所选场景。

## 逐任务重组统计

以下来自原1600实测结果与新70条真实配对结果的重组，**不是重新执行了一遍新1600的成绩**。原记录完整覆盖已与两份最终summary逐条核对；将来同权重重跑可能存在运行数值或环境非确定性，不保证重跑必定精确等于此表。

| Task | 替换数／差值新增条数 | Baseline HardRandom | Sidecar HardRandom | Baseline Clean+Hard | Sidecar Clean+Hard |
|---|---:|---:|---:|---:|---:|
| lift_peg_upright | 10 | 67/100（67%） | 96/100（96%） | 149/200（74.50%） | 194/200（97.00%） |
| pick_cube | 5 | 93/100（93%） | 97/100（97%） | 193/200（96.50%） | 195/200（97.50%） |
| pick_cuboid | 6 | 94/100（94%） | 98/100（98%） | 194/200（97.00%） | 195/200（97.50%） |
| pick_sphere | 10 | 89/100（89%） | 99/100（99%） | 189/200（94.50%） | 197/200（98.50%） |
| place_sphere | 10 | 89/100（89%） | 99/100（99%） | 189/200（94.50%） | 199/200（99.50%） |
| pull_cube | 10 | 84/100（84%） | 98/100（98%） | 180/200（90.00%） | 194/200（97.00%） |
| push_cube | 9 | 91/100（91%） | 100/100（100%） | 191/200（95.50%） | 200/200（100.00%） |
| stack_cube | 10 | 88/100（88%） | 99/100（99%） | 188/200（94.00%） | 198/200（99.00%） |


| 条件 | Baseline18000 | Sidecar20872 | Sidecar − Baseline |
|---|---:|---:|---:|
| Clean800（不变） | 778/800，97.25% | 786/800，98.25% | +8条／+1.00pp |
| HardRandom800（替换后） | 695/800，86.875% | 786/800，98.25% | +91条／+11.375pp |
| 全部1600（替换后） | 1473/1600，92.0625% | 1572/1600，98.25% | +99条／+6.1875pp |
| 原全部1600 | 1543/1600，96.4375% | 1572/1600，98.25% | +29条／+1.8125pp |

移出70条双方成功、加入70条Sidecar成功/Baseline失败：**Sidecar成功数变化0；Baseline成功数−70；两模型成功数之差增加70**。完整1600差值扩大4.375pp；只看800 Hard，差值扩大8.75pp。不存在Sidecar新增70条成功这一统计解释。

## 保存的完整内容

- `plan.json`：1600条冻结场景，真实seed/env_kwargs/reset_kwargs/语言/预算；SHA固定。
- `manifest.ready.json`：eval-only诊断数据清单，明确选择偏差，不作为训练manifest使用。
- `episodes/<task>/seed<seed>_<id>/replay.h5`及邻接JSON：全部1600条本地硬链接，专家RGB/depth/seg/state与重置所需数据，不依赖采集目录继续存在。旧1530条也保留numeric.npz。
- 新70条同目录保留`paired.json`、双方结果、初始图/状态NPZ和执行trace。
- `environment/advantage_hard_envs.py`：冻结新环境源码及SHA；旧环境/资产依赖`replay`链接到原已验收archive。
- `original_plan.json`、`replacements.json`：原清单和70组移出/加入完整映射及双方真实证据。
- `baseline_recomposed_trials.json`、`sidecar_recomposed_trials.json`、`recomposed_results.json`：明确标记为重组统计，不伪造新执行日志。
- `build_audit.json`：覆盖、唯一性、Clean不变、M域替换、D/M配比及差值70核对。
- `native_reconstruction_validation.json`：8任务新案例各抽1条及2条旧案例在当前L20真实重置。8条新案例front/wrist逐像素相同、实际EEF状态最大差0；两个旧案例正常还原。

数据文件以硬链接固定以避免额外复制约百GB数据；不要原地修改这些HDF5/NPZ。迁机需要复制全部episodes、冻结环境源码，以及原replay/ManiSkill资产和replay/DiT4DiT依赖；`replay`仍为现有已验收依赖链接，不能只复制一个seed列表。

## 后续默认入口

原`archive_protocol.py`、`archive_eval.py`、原标准清单及评判逻辑均未修改。增量增加frozen suite loader、独立bootstrap和通用Baseline/Sidecar监督，复用原始rollout；每端口独立policy/session，模型一次部署、多仿真，失败只补缺失episode。新summary固定携带suite_id、plan SHA、checkpoint SHA、dataset_role及not_unbiased_benchmark，避免与原标准成绩混淆。

统一入口`scripts/eval_maniskill_archive.sh`现在默认转入新指针；原参数CHECKPOINT/MODEL_GPU/SIM_GPU/WORKERS/SIM_PY/MODEL_PY/PORT/EVAL_ROOT继续可用，新支持SIM_GPUS列表。默认新套件固定100/condition，不默默改成30。输出目录直接含summary.json/status.json/workers，区别于旧入口的run子目录。

```bash
cd /remote-home/jinminghao/OpenWAM
CHECKPOINT=/path/to/checkpoint.safetensors \
MODEL_GPU=5 SIM_GPUS=1,3,4 WORKERS=16 PORT=23300 \
  bash scripts/eval_maniskill_archive.sh
```

或者直接：

```bash
.venv/bin/python scripts/eval_maniskill_frozen_suite.py \
  --checkpoint /path/to/checkpoint.safetensors \
  --model-gpu 5 --sim-gpus 1,3,4 --workers 16 --port 23300
```

只检查不占GPU：统一入口设CHECK_ONLY=1，或Python入口加--check-only。指定--suite可显式选择其他同类型冻结目录。

需要原归档入口时显式`MANISKILL_EVAL_SUITE=archive_reference`，保留它原来的数据选择与**历史8步默认**；不能把它误认为本次32步协议。过去32步原1600的plan/summary/逐条记录全部保留在对应outputs run内。

默认不再逐次重做旧24场景全验收：固定数据构造和原桥接已验收，新模型仍做各自实际加载/原生fixture推理/compile-cache检查。Baseline复用官方joint MoT验证模板；Sidecar复用现有FFN检查，不静默改成Eager或关闭cache。8任务重置验证和默认入口CHECK_ONLY、legacy CHECK_ONLY均已通过；新通用监督尚未运行一轮新1600，不声称已经完成新目录的闭环重跑。


### 最终验收 2026-11-14T20:42:34.329749+00:00
18项既有ManiSkill archive评估测试全部通过（63.44s）；默认新入口和显式archive_reference入口CHECK_ONLY通过，shell/Python语法通过。plan SHA e9ef34e45513d9b3678d2b4a4bb9270f61fdbb8b264af49333fdbc00115eef7b已固定；实际split1230test/300val/70diagnostic，1600unique。8个新环境任务还原front/wrist像素和EEF最大差均0，2个旧case正常；没有声称新1600闭环重跑已完成。


## 最终结果与独立验收 2026-11-14T21:15:12.449299+00:00

**真实新评估完成：31/70=44.2857%。** 70 unique ID与冻结数据集所有outcome_selected条目完全相同，逐条task/condition/split/domain/seed与plan核对、无重复，7批client日志无renderer error，原生结果总数与summary一致；official joint MoT compile/cache、10denoise/32执行检查通过。模型与监督已退出：True/True，没有重采或再改这70条。final_independent_audit.json和summary.json留存。

| Task | 成功/总数 | Baseline20872成功率 |
|---|---:|---:|
| lift_peg_upright | 6/10 | 60.00% |
| pick_cube | 1/5 | 20.00% |
| pick_cuboid | 2/6 | 33.33% |
| pick_sphere | 4/10 | 40.00% |
| place_sphere | 5/10 | 50.00% |
| pull_cube | 8/10 | 80.00% |
| push_cube | 2/9 | 22.22% |
| stack_cube | 3/10 | 30.00% |

同一固定70条已知筛选结果：Baseline18000 0/70，旧Sidecar20872 70/70；独立测试最终Baseline20872恢复31条，还有39条仍失败。此集合按前两者胜负挑选，不能将100%对44.29%直接解释为无偏整体方法增益。

附重组核算（不是新1600完整重测）：最终Baseline20872原1600为1587成功，移出的70在最终Baseline上为69成功（不是70）；保留1530贡献1518成功，加这次新31后新集重组为1549/1600=96.8125%。旧Sidecar新集重组仍1572/1600=98.25%，差23条/+1.4375pp；不得混用筛选Baseline18000的1473/1600=92.0625%来标记最终20872。
