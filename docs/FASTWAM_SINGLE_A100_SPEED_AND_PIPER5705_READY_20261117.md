# 单张A100推理实测与Piper双服务就绪

完成时间：2026-11-16T23:09:34.666345+00:00。所有原始结果与分布均保留，首次编译失败记录不删除。

| 模型/模式 | 去噪步数 | 动作输出 | p50 ms/块 | p90 ms/块 |
|---|---:|---|---:|---:|
| FastWAM-Joint / eager_t5_cached | 10 | 40×14 | 592.66 | 595.62 |
| FastWAM-Joint / eager_t5_velocity_cache | 10 | 40×14 | 248.76 | 249.88 |
| FastWAM-Joint / eager_t5_velocity_cache_reduced_steps | 5 | 40×14 | 250.08 | 250.83 |
| FastWAM-Joint / eager_t5_velocity_cache_reduced_steps | 2 | 40×14 | 134.37 | 134.76 |
| FastWAM-Joint / eager_t5_velocity_cache_reduced_steps | 1 | 40×14 | 77.66 | 79.42 |
| first-frame FastWAM diagnostic / firstframe_prefill_latency_diagnostic | 10 | 40×14 | 332.32 | 336.13 |
| first-frame FastWAM diagnostic / firstframe_prefill_latency_diagnostic | 1 | 40×14 | 77.96 | 84.55 |
| OpenWAM Piper Clean5705 baseline / native_t5_cached_no_velocity_cache | 10 | 32×20 | 587.47 | 594.44 |
| OpenWAM Piper Clean5705 baseline / native_t5_cached_velocity_cache | 10 | 32×20 | 302.17 | 308.74 |

当前Joint权重的10步最快已测组合：**Eager＋T5缓存＋velocity cache(.99/max3)，p50 248.76 ms、p90 249.88 ms，20次**；10步实际跳过6次，只运行4次模型预测。对照不加velocity cache约592.66 ms。5步加同cache仍运行4次预测，约250.08ms，因此并不更快。1步77.66ms属于低预算速度质量权衡，不当10步等价结果。

Piper新baseline本机core无velocity cache p50 587.47ms、加cache302.17ms（20次/两个固定原生fixture，最后fixture skip5/10）；相同输入与已部署服务动作完全一致。loopback RPC另测GPU3/4 p50 289.37/312.76ms，测量时段与core测量不同，不用二者相减估算网络耗时。

FFN compile control：T5 cached10步583.37ms→853.51ms，首次编译23.96s已排除在p50外；compile＋velocity cache355.17ms，仍慢于Eager＋cache248.76ms。首次默认8图限制失败；补测进程内limit256后完成。后续不建议为本版FastWAM直接启用此FFN编译配方。

First-frame原生prefill分支另测10步332.32ms、1步77.96ms；当前没有独立训练的first-frame权重，此处复用Joint20k并改变调用/mask，输出差异约0.937，不能替代当前训练模型、不能拿其数值宣传控制质量或与Joint作同函数优化。

## 比较边界

- Different native training checkpoints/embodiments/action units/horizons/video frames and fixed input scenes; native deployment comparison, not strict architecture-only ablation.
- FastWAM40x14 qpos/video5 versus OpenWAM32x20 EEF/video9; Fast one Aloha fixture, OpenWAM two Piper fixtures.
- Includes input processing and complete CPU action return; no camera IO, simulator physics, cross-machine network. OpenWAM includes PNG decode; Fast input RGB is already decoded.
- Velocity caching changes actions (Fast maxabs .0237769 vs uncached on this fixture); reduced steps have no closed-loop quality validation.
- FFN compile slower here; loose 2e-2 atol/rtol check is not strict numerical equivalence. Compiled output maxabs .0079256, not selected.
- First-frame path reuses Joint-trained weights and changes native attention/generation semantics. Maxabs about .93723 vs Joint; latency-only diagnostic, excluded from Joint quality-preserving candidates.
- Best among this bounded candidate set, not an exhaustive global optimum.
- Single fixed-query measurements, no multi-seed OOD/closed-loop conclusions.

## 已部署服务

源最终权重：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z/checkpoint/checkpoint_step_5705.safetensors`。GPU3端口45900–45923，GPU4端口45924–45947。两个完整单卡模型，不是两个不同checkpoint。
两native fixture重复/有限与跨副本逐元素一致、48端口ping及真实32步chunk RPC全部通过；READY.json/wire_validation.json保留。仅loopback监听，尚未SSH连接或派发评估，模型保持运行等待。
运行与隧道说明：`/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z/README_EVAL.md`。

## 原始结果

/remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/single_a100_speed_cache_compile_20261116T225902Z/results.json
/remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/single_a100_speed_eager_cache_20261116T230425Z/results.json
/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z/core_speed_gpu5/results.json
/remote-home/jinminghao/OpenWAM/outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z/wire_validation.json
