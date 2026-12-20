# ManiSkill continued 1 epoch checkpoint simulation evaluation — 2026-11-10

Status: preparation complete, full model loading and validation started; no success-rate claim yet. Live state is `outputs/maniskill_eval/continue1epoch_noguide20872_8task_1600_20261110T094129Z/status.json`.

Checkpoint: `outputs/1109-maniskill+1epoch-noguide/checkpoint_step_20872.safetensors`, SHA256 `2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7`. Deployment uses a read-only shared inode, unchanged trained 80D model, active raw state/action slots 0:10, single-arm first-10 normalization. No training or shared inference core files changed.

User authorized stopping the previous GPU2 real-robot service to prioritize simulation. The root agent owns that change and the separate real-robot split deployment. This experiment uses a complete single GPU2 model, simulation GPU0, four independent websocket endpoints 22640–22643 (one for preview; four frozen shards for formal evaluation). It never connects to real hardware or uses port5901. The original expert bridge check started on GPU3 before this resource reassignment and is preserved until completion.

The frozen manifest/plan is the documented 1600 suite: eight tasks × (100 Clean held-out val+test, test first + 100 HardRandom test D25/M75). Native max 600 control steps, 20Hz simulator, front/wrist observations plus measured base TCP10, generated horizon32, executed prefix8/replan8, 10 denoise steps, CFG1, cache cosine.99/max3, compiled FFN. No oracle object/goal state is passed to policy. Two Sidecar source hashes differ from the 2026-11-02 reference, so exact signature reuse is rejected; this run executes the full 24-scene expert absolute-controller bridge and native eager/FFN/cache validation on the new weights. A true fixture additionally checks unwrapped engine result, recording wrapper result, and captured complete 32×10 values are elementwise identical.

The first phase records exactly ten independent policy episodes: one Clean episode per task plus a HardRandom D and M episode, fixed from the formal plan. It saves front+wrist H264 videos in simulated time, full32×10 chunks including unexecuted tails, per-step executed targets and native commands, measured TCP10/gripper and joint positions, replan input RGB/state/text. The ten previews are separate diagnostics; formal1600 starts afterward and repeats those cases under identical protocol without recording further video/RGB/chunks. Preview success must not be combined into the formal denominator.

All code and results are isolated in the run directory: `capture_server.py` only observes results after the original generate call, `preview.py` follows the existing native rollout logic, `supervise.py` owns its model/simulation children and records status/exit codes. Original shared benchmark/model code remains unchanged. Four endpoint slots are preconfigured before loading, with independent policy buffers and serialized model generation. Formal simulation workers start ten seconds apart on GPU0. The initial import-only process was replaced once before any CUDA weight allocation to configure these slots after the user requested more concurrency; resource_reconfiguration.json preserves this event. `preview10/index.json` will link exactly10 videos/action traces and per-case measured TCP and target-motion metrics; each video is fully decoded before formal evaluation starts. Formal episodes are in `formal_worker0/episodes.jsonl`; only original `aggregate()` exact1600 case/seed/domain checks may produce `summary.json`.

For jitter interpretation, actual TCP first/second differences are separate from target action first differences and tracking error. Predicted target roughness alone does not establish physical oscillation amplitude; simulated Cartesian control also does not establish true-robot driver behavior. Formal replan8 differs from real deployments that execute all32 actions. No performance conclusion is available until actual rollouts complete.


## 2026-11-10T15:27:36.430426+00:00：与11月2日旧20872的评估可比性核查

旧run为outputs/maniskill_eval/final20872_l20_gpu3_novideo_20261102T130608Z/run。两份plan.json解析后全字段相等（1600cases，含seed/env_kwargs/reset_kwargs/prompt/split/domain/max_steps）；本次当前720条实际episode按ID对齐旧结果，task/condition/split/domain/seed零不匹配。deployment/deploy.yaml、训练norm、部署norm、Sidecar contract逐字节相等。runtime_signature中除sources外全部字段相等，包括环境Python/版本/GPU型号、模型结构；7份评估/桥接/加速入口源码哈希相同，2份Sidecar源码不同。模块diff为可选grounding-read bias，本ckpt结构签名无guided_read启用配置，现默认false；尚未对旧architecture源码完整复原或用旧权重跨源码重放，因此不能宣称严格只有权重不同。

两次10denoise、CFG1、FFN compile、cache.99/max3、生成32/执行8、20Hz/600steps、原生成功、absolute base TCP10/80槽位及双相机布局一致，4独立会话；GPU编号/端口与负载不同。新增capture wrapper在正式阶段关闭，fixture已验证包装前后32×10逐元素相等；10诊断视频不混入1600。两次FFN vs eager以及cached FFN vs cached eager在2fixture上误差0；cache vs无cache非严格相等，两次均存在超比较阈值fixture，故不能把cache声称无数值影响，但未发现本次单独更改cache设置。

结论：配对seed及评测协议一致，当前下降不能归因于换了任务seed；仍存在Sidecar源码版本混杂，需旧权重在当前源码/配置下对固定fixture乃至小闭环重放才能严格排除，不将目前降幅全归因续训。评估继续，未重启或改参数。


## 2026-11-10T17:36:08.803442+00:00：ManiSkill仿真4扩16
实测四个原仿真NVML各613MiB，CPU RSS约1.45GiB；L20各卡约4–5GiB余量。用户授权增加并发，暂停本run父进程/4worker/模型后保留928条唯一ID原结果，仅剩672条固定case。新增expanded16独立controller/剩余plan/attempt目录，模型仍GPU2完整单卡，端口22660–22675一会话一policy，仿真GPU0–3各4路，不碰GPU7。复用本run已通过同权重同源码的FFN/cache验证并做1fixture warmup；不重新专家验收、不重复10诊断视频。所有已完成episode保留，未完成在途从原seed重跑，最终aggregate仍使用原1600清单精确验身份，失败worker只补未完成ID。没有改推理数学/图像/动作/控制/成功/600步预算。并发加速幅度待实际吞吐；GPU共享高负载和单模型序列化推理可能限制收益。

2026-11-10T17:44:34.920452+00:00：16独立endpoint身份检查通过，复用FFN/cache并完成单fixture32×10真实warmup，16路进程全部启动（GPU0–3各4路），当前alive=16，正在初始化；原928条保留，尚未形成新吞吐统计。进度请读取root status.json及expanded16/progress.py，不能仅统计原formal_worker目录。

2026-11-10T17:45:15.032421+00:00：首次16路spawn不代表仿真成功，原archive_eval拒绝预先存在的output目录，16路均在建场前FileExistsError退出，0条新增。已修复仅调度层路径：log/plan留attempt目录，native output改为尚未存在的attempt/run；原失败目录保留，新expanded16_v2重载并重新启动。928条有效结果不变。先前16路alive只为瞬时进程存在，不能作为正在rollout证据；后续以实际仿真日志/episodes确认。

2026-11-10T17:54:26.247006+00:00：扩容暂未实际恢复。第二轮模型CPU权重已完整加载，但GPU2空余由停旧模型后的约28766MiB降至21149MiB，其他程序占用增长；低于旧模型NVML稳定24706MiB，当前26GiB放置门槛等待属真实容量不足，不是仿真每路613MiB问题。root status明确waiting_for_model_gpu_capacity_after_expansion、0active、928preserved。supervisor803220/model803232仍在后台，现serve_sidecar等待CUDA容量恢复后将自动完成16endpoint+GPU0–3各4sim启动；不声称当前16路正在评估。未停止其他训练/真机或RobotWin，GPU7保留。实际有效进度依旧928/1600，672待做。后续检查expanded16_v2/progress.py和status，不能统计失败expanded16目录当进度。


## 2026-11-10T19:40:14.916679+00:00：切换ManiSkill baseline2epoch20872
用户明确中止续训Sidecar并换指定baseline。旧run interruption_archive_for_baseline20872_20261110.json归档928唯一有效case/625成功=67.3491%，Clean344/500=68.8%，Hard281/428=65.6542%；相同928旧1epoch为75.9698%，不把中止当完整1600。所有旧原始日志/结果保留。
新输出outputs/maniskill_eval/baseline_cj2epoch20872_8task_1600_20261110，指定archive_cj_bs64_2epochs_20261103T095701Z/runs/2026-11-04_03-34-04/checkpoint_step_20872.safetensors；真正joint_self_attn/无Sidecar。原生prepare复用80D模型/first10映射，部署norm与旧ckpt字节相等；plan解析全字段相等（1600固定case、seed/reset/prompt/域/split）。10denoise/CFG1/cache.99max3/生成32执行8/600步20Hz/原生成功/无视频保持。
GPU2完整单卡，22940–22963共24隔离policy会话；仿真GPU0/1/3各8路（原每路613MiB，当前空闲8.9/13.2/24GiB），GPU7不动。新增独立baseline server薄包装，不改共享评估/model源码：官方compile配置启用，2fixture比较eager_cached与compile_cached数值/重复一致后启动；不能复用Sidecar专用loader，不能称baseline FFN。仅复用24scene绝对EEF专家控制验证，无需重放视频。新controller复用已修正native output=attempt/run及按ID补未完成的框架，原1600精确aggregate。初始模型加载中，不宣称24路已经rollout。
限制：baseline Foundation直训2epoch+ColorJitter与Sidecar midtrain+PatchWAM存在初始化/增强/训练历史GAS等混杂，不能单独归因为结构。GPU2容量波动，24GiB最低放置等待不停止其他程序；正式compile峰值与闭环吞吐仍待实际验证，不能仅凭进程数承诺加速。
