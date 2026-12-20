# Baseline最终20872：固定优势诊断70条独立实测

2026-11-14T20:57:27.733492+00:00。用户要求使用完整Baseline20872测试新诊断集中的70条，不是原来的Baseline18000。

权重：`outputs/maniskill_baseline/archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors`。
输出：`outputs/maniskill_eval/baseline20872_selected70_exec32_l20_20261114`。

## 数据与协议

只选择固定`datasets/maniskill_diagnostic_selected70_full1600_20261114/plan.json`中outcome_selected=true的70个实际场景，逐ID/seed/env_kwargs/reset_kwargs/语言相同，不重采、不按最终Baseline表现继续挑选，也不动原1600清单。各任务{'lift_peg_upright': 10, 'pick_cube': 5, 'pick_cuboid': 6, 'pick_sphere': 10, 'place_sphere': 10, 'pull_cube': 10, 'push_cube': 9, 'stack_cube': 10}。

这70条是用Baseline18000失败/Sidecar20872成功筛出的诊断集；最终Baseline20872未参与此前的筛选。本轮为真实新闭环，不用它旧1600成绩估算。旧筛选模型在此集合的已知成绩是Baseline18000 0/70、Sidecar20872 70/70，不能把这个条件性集合的分数外推整体性能。

32执行后重规划、10denoise、600步20Hz、原absolute EEF10/state及原norm/unify0:10，Baseline原官方joint MoT compile＋cache.99/max3；不保存视频。冻结新环境注册/初始状态恢复照原rollout，模型只接收RGB/语言/实际TCP，不喂标签。

L20 GPU6完整单卡模型，sim1/4/5最多16slot，23400–23415独立policy会话。70条分批只需最多7路实际worker；失败保留有效episode并补余项。GPU7和其他作业不动。

为了复用已验证模型输入fixture，validation_plan.json保留原完整1600中Clean的两帧；正式plan.json只有70个Hard场景。准备函数先输出历史默认8，随后私有deploy/投影立即改为32；真正服务器的assert要求32/10通过才起仿真，不存在8步正式rollout。

## 启动

使用现有新入口仅增加`--subset inserted70`，默认all仍是1600。status/summary动态使用实际70分母，保留完整suite SHA和这70子集plan SHA，结果标fresh_rollouts与outcome_selected_diagnostic。

监督1898173、模型1898417正在加载，模型32/10及官方compile checks、首rollout/最终成功率尚待。查看status.json、server.log、validation.json、workers/*/run/episodes.jsonl、summary.json。结束后做70 ID元信息覆盖和逐任务成功数核验，和此前两筛选模型的同ID结果比较，避免拿原1600分数混入本70分母。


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
