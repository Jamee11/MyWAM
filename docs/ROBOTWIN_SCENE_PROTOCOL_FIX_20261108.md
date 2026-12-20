# RoboTwin 场景状态修复与后续评测规范

日期：2026-11-08。用户已明确授权修复并保证后续 checkpoint 使用统一评测流程。

## 已确认的问题

官方 `Base_Task.get_cluttered_table` 对可变默认参数 `xlim/ylim` 原地累加桌面偏移。默认列表跨场景调用共享，所以同一 seed 的场景还依赖此前初始化次数。采样拒绝过程又会改变随机数消耗，干扰物组合也可能变化。

真实4090对照：`put_bottles_dustbin / Randomized`、seed `100049`，原版专家场景稳定且专家成功，模型场景重建时出现两个 wineglass 并触发 `UnStableError`；仅修复范围累积后，两次场景均稳定，全部17个具名actor实例（包含重名实例）初始姿态在绝对误差1e-5内一致，两次均为同一个 wineglass。

证据目录：`outputs/robotwin_eval/grounding_guided21480_supp70_after_grounding10000_20261107/bounds_fix_validation`。真实对照为 `original_probe_attempt2/scene_probe.json`、`fixed_probe_attempt2/scene_probe.json`、`validated_physics_evidence.json`。

## 修复与版本

共享实现：`benchmarks/robotwin/scene_protocol.py`。每次调用官方原函数前复制 xlim、ylim、zlim，保留官方首次调用的偏移语义。安装幂等，不修改官方 checkout，不改 seed 筛选、专家验证、稳定性阈值、RT、成功判据、动作预算、模型或推理参数。

`eval_policy_wrapper.bootstrap_robotwin_module` 默认安装，在任务第一次 setup 前生效，覆盖使用此入口的传统单任务、多任务、远程仿真、Piper及manifest构建入口。当前已运行进程不热切换；之后启动的进程使用新版本。直接绕过 wrapper 调用官方脚本，不包含此修复。

每个 runtime 的 `scene_protocol.json` 和日志 `ROBOTWIN_SCENE_PROTOCOL` 记录 `clutter_bounds_fixed_v1`；`standard_eval.validate_result` 将该版本写入结果。没有版本文件的历史结果标记 `legacy_or_unrecorded`，不能被自动重新标记成修复版。

默认参数为 `ROBOTWIN_CLUTTER_BOUNDS_MODE=fixed_v1`。仅需复现历史原版时，在全新进程设置 `legacy`；两版本应分目录、分表比较，不能静默混合。已验证的私有 bounds_fix 入口复用共享实现，不再维护第二套修复。

## 影响范围与历史结果处理

对266个环境Python源码文件进行可变默认参数直接赋值、原地运算及常见容器修改操作的静态检查，本次只发现上述一处。对任务初始化调用的核查显示，仅以下任务传入非零桌面偏移 `[0.3,0]`：

| Task | 直接受本缺陷影响的条件 | 处理 |
|---|---|---|
| put_bottles_dustbin | Randomized | 修复版独立完整100条重测 |
| dump_bin_bigbin | Randomized | 修复版独立完整100条重测 |

Clean不启用cluttered_table；其余任务桌面偏移为零，不发生该范围累积。仅针对本缺陷，其他98条件无需重跑。静态检查不等于证明不存在其他环境、间接别名或物理求解随机性问题。

当前两个条件在 `bounds_fix_validation/corrected100` 独立重测，不将新70条与旧30条混合。其余98条件结果保留，修复后的全表由 `combined_with_repaired_conditions.json` 单独生成，旧成绩不覆盖。其他checkpoint若需与新结果严格比较，也应局部重测这两个Randomized条件。全套平均的理论最大变化为2pp、Randomized平均最大4pp，实际变化以新结果为准。

## 后续checkpoint的统一口径

1. 复用既有 L20 模型服务 / 4090 仿真启动器，经过统一 wrapper；不同仿真使用独立 policy session，显卡/端口改变不改变模型状态隔离要求。
2. 保持对照实验相同的 Full10、cache/compile、动作表示、图像处理、机械臂及仿真版本；Sidecar干预或20步去噪另标实验，不能当Full10对照混合。
3. 正式评测使用 native 单次100条、官方 seed-group 0、专家筛选、原成功判据和动作预算；保存真实 accepted seeds、指令、退出码、有效条数和场景版本。并行调度仅分配任务条件，不凭策略成功与否挑seed。
4. 30条用于速测，单独标注；历史30+70保留其真实分段口径。它不重复旧seed，但语言候选池及进程/RNG边界不等同单次native100，不能称为逐场景严格配对。
5. 保持视频关闭。策略失败计入分母；基础设施异常保留已完成记录并续跑，不能把进程退出当0成功，也不能丢弃有效失败rollout。
6. 汇总只将完成指定条数且结果核验通过的条件计入完整汇总，阶段结果标明分母。不同checkpoint的accepted seeds可能受专家规划可行性影响，需核对实际清单；要求严格逐场景配对时应使用现有固定manifest流程并单独注明协议，不把native与manifest分数混为同口径。

## 验证

`tests/benchmarks/test_robotwin_scene_protocol.py` 使用真实官方函数的AST做CPU回归，覆盖上游累积复现、150次初始化与首次调用等价、零/非零XY偏移、异常重试、显式位置/关键字列表、安装幂等和继承、默认入口及legacy版本记录；结合现有计数、续跑、Piper回归。真实物理对照证据见上文；共享默认入口另有 `common_entry_probe` 验证，不占用正式评测会话。

补充：共享默认入口真实GPU验证完成，两场景稳定且全部actor实例一致。受影响的Randomized manifest缓存key加入场景版本，自动建立新缓存、保留旧缓存，避免复用旧专家场景清单。当前本机缺可选labtasker服务依赖，完整Labtasker集成测试跳过；其缓存key使用真实函数AST单独测试。
