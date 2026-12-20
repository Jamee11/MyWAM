# ManiSkill baseline 2epoch20872 held-out evaluation


## 2026-11-10T19:40:14.916679+00:00：切换ManiSkill baseline2epoch20872
用户明确中止续训Sidecar并换指定baseline。旧run interruption_archive_for_baseline20872_20261110.json归档928唯一有效case/625成功=67.3491%，Clean344/500=68.8%，Hard281/428=65.6542%；相同928旧1epoch为75.9698%，不把中止当完整1600。所有旧原始日志/结果保留。
新输出outputs/maniskill_eval/baseline_cj2epoch20872_8task_1600_20261110，指定archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors；真正joint_self_attn/无Sidecar。原生prepare复用80D模型/first10映射，部署norm与旧ckpt字节相等；plan解析全字段相等（1600固定case、seed/reset/prompt/域/split）。10denoise/CFG1/cache.99max3/生成32执行8/600步20Hz/原生成功/无视频保持。
GPU2完整单卡，22940–22963共24隔离policy会话；仿真GPU0/1/3各8路（原每路613MiB，当前空闲8.9/13.2/24GiB），GPU7不动。新增独立baseline server薄包装，不改共享评估/model源码：官方compile配置启用，2fixture比较eager_cached与compile_cached数值/重复一致后启动；不能复用Sidecar专用loader，不能称baseline FFN。仅复用24scene绝对EEF专家控制验证，无需重放视频。新controller复用已修正native output=attempt/run及按ID补未完成的框架，原1600精确aggregate。初始模型加载中，不宣称24路已经rollout。
限制：baseline Foundation直训2epoch+ColorJitter与Sidecar midtrain+PatchWAM存在初始化/增强/训练历史GAS等混杂，不能单独归因为结构。GPU2容量波动，24GiB最低放置等待不停止其他程序；正式compile峰值与闭环吞吐仍待实际验证，不能仅凭进程数承诺加速。

2026-11-10T19:50:12.029456+00:00：官方baseline全compile路径首次约128秒编译后，fixture0在数值allclose(.005/.01)/重复逐元素一致联合门槛未通过，尚未保存具体max_abs_error，不能宣称误差具体值或根因；没有正式episode产生。原日志保留parallel24，未放宽阈值或使用该输出。Eager cached重复已逐元素一致，预热约0.4秒/次；改为parallel24_eager独立重载，保留同cache.99max3/10步/32→8和全部协议，24会话/0,1,3仿真不变。Eager与Sidecar FFN编译方式不同需披露，但其验证reference是各自Eager，不直接按compile标签推断效果差异。后续若需要编译数值根因，应独立诊断而不阻塞此baseline结果。

2026-11-10T19:56:00.274712+00:00：用户明确要求原版cache+compile；已对照官方assets/openwam_usage_docs/train-and-deploy.md及本地benchmarks/robotwin/README.md协议。此前把allclose与逐位repeat联合断言失败直接转Eager不充分，无法说明compile不可用；旧128秒编译真实执行而非编译不支持。Eager尝试未开始正式rollout即停止，保留目录。新parallel24_official / serve_baseline_official.py保留原官方compile默认mode=default/dynamic=false、cache.99max3，2输入先Eager后官方compile，保存完整两种动作、重复差与具体allclose结果；只要求真实compiled joint loop仍激活、有限32×10，逐位等于Eager不是官方门槛，不据此自动降Eager或关闭cache。不改共享model代码/torch算子/精度/训练数据/判据，24case分片及原1600seed不变。原部署配置与官方一致，仅本地原生ManiSkill replan8取代RoboTwin sync32，不能把RoboTwin任务seed0/RT直接搬成ManiSkill协议。此刻重新加载，未有baseline正式episode；必须待具体数值报告与仿真实际推进再结论。

2026-11-10T20:05:02.253677+00:00：官方cache+compile已实际执行并启动24个仿真进程（尚初始化，不能当已完成episode）。validation.json显示compiled_joint_loop_active=true，两个fixture重复逐位一致/maxrepeat0。先前联合门槛失败确认为compile与Eager allclose(.005/.01)未通过，不是repeat不稳定：两fixture maxactionabs=.0078125，XYZ最大5.8385mm，rot6d最大.0078125，gripper最大.00390625；完整Eager/compiled动作分别保存在compile_fixture_0/1.json。当前遵照用户明确指定的官方compile/cache算法，未关闭cache、未改精度或算子、未把数值差异描述成等价；该差异可能影响闭环，跨Sidecar FFN/Eager比较需说明。预热后compile两fixture约.380/.375秒，Eager约.453/.431秒；固定2输入小样本，不外推整个suite吞吐。GPU2单卡模型818476、supervisor818464；24policy会话/0,1,3各8sim均存活，正式无视频，原1600计划/seed/状态动作/成功及600步保持。

2026-11-10T20:06:23.587443+00:00：24路native output目录均已创建，GPU0/1/3显存各新增约4.9GiB与8×613MiB一致；模型日志在warmup结束与24会话ping后持续出现新去噪推理，确认正式仿真在调用模型。LiftPeg初始化无actor warning且仅episode完成时打印，client.log空并不表示卡在import；不能仅按无逐步日志判断无进展。正式0条完成的首批在途阶段，root状态active_workers24。


## 2026-11-11T06:49:11.535526+00:00：baseline2epoch最终完成
2026-11-11 06:25:41UTC原1600case经aggregate精确覆盖完成，无缺失/重复：1060/1600=66.25%；Clean545/800=68.125%，Hard515/800=64.375%。旧1epoch完整同case1170/1600=73.125%，总体-6.875pp，Clean-5.5pp、Hard-8.25pp。各任务条件见summary.json；不是阶段便利子集。模型及仿真已按完成流程释放，并非服务故障。baseline原版cache+完整compile、旧Sidecar FFN compile及训练初始化/增强/预算混杂仍需报告，不把整体差异单独归因Sidecar。下一步按任务/域分析push_cube、stack_cube等差异，现未擅自再开新ckpt。
