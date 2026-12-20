# ManiSkill Sidecar：从首轮最终权重继续1epoch（GAS修复版）

记录时间：2026-11-07T03:42:26.518602+00:00。用户授权当前ManiSkill baseline完成后接GPU0–3，加载已完成ManiSkill1epoch的Sidecar权重继续1epoch；随后要求复核梯度累积并确保接续。

## 初始化与训练配方

- 精确源权重：`/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/midtrain_patchwam_1epoch_20261031T184131Z/runs/2026-10-31_18-46-16/checkpoint_step_20872.safetensors`。这是首轮ManiSkill最终20872micro/10436optimizer updates，不是midtrain56892，也不是当前原版baseline权重。
- 只加载权重，fresh optimizer/scheduler/counters；不是完整state resume。累计数据训练为首轮1epoch加新增1epoch；本轮counter从0开始。
- 原Sidecar/三tap7/15/23、joint Action+Video+EA、aux_scale0.5、shared_gradient_scale1；不启用head-only、EA退火、额外Write增益或Grounding-guided Read。
- WAM/Action1e-4、Sidecar5e-5，标准5%LR warmup+cosine；WAM延迟更新0，isolation warmup0，sidecar_lr_screen=null，因此不重复2K WAM预热或WAM LR ramp。
- 同一完整ManiSkill archive train：16000条/2671589窗口，补27至2671616；val/test不参与。batch32×4GPU×acc2/global256，新增10436updates/20872micro。
- 完整PatchWAM开启，普通ColorJitter关闭，保留绝对controller-target EEF、80D单臂mask、front+hand+黑槽；与源checkpoint normalization SHA相同。
- 每4000micro=2000updates保存，最近2份完整state和最终权重；全部写到独立根目录，不与源ckpt或baseline混用。
- 新增1epoch预计约40小时，仅按上一轮实测估算，梯度均值修复不改变样本数量。

## 梯度修复与前置数值检查

当前实际runtime：DeepSpeed0.18.9、Accelerate1.15.0、Torch2.7.1cu128。shared trainer使用scale_loss_for_backward；仅受影响DeepSpeed及GAS>1除GAS，日志loss/相对权重不变。实际安装环境CPU检查acc2的loss和对源loss梯度均为0.5，避免仍为sum或重复除以2。

27项CPU测试通过（6.95秒）：GAS版本边界/不二次缩放/full-batch均值、原版配置与接续、ManiSkill普通/配置输出/可选handover分支、GAS probe成功或失败时的放行顺序。两条真实train窗口（base/Clean与hard/D）实际读取并增强，9帧、32×80动作、仅左臂10维mask、EA标签、finite action/proprio通过。源2229tensor含140Sidecar，safetensors长度与header一致。配置通过真实入口CHECK_ONLY解析。

新增可选启动验收EA_GAS_CHECK_DIR，只在本次新队列设置。CPU模型先加载；等baseline四rank20872、final保存标记/文件结构及原PID退出，四卡各>=70000MiB空闲，才由rank0运行已有scripts/cluster/check_grad_accumulation.py。其他新rank在放行marker之前等待。

探针使用真实四卡/ZeRO2/BF16、固定global256权重和样本，比较acc1、旧acc2、修复acc2与修复acc4，绕过engine.forward，与生产路径一致。比较实际clip前完整梯度及一步AdamW更新；相对L2<3%，修复后一步参数差<1e-4。只有全部通过并写gradient_check/verification.json后才写handover/gpu_release.json，随后准备正式模型GPU训练。失败时不创建放行marker，子进程非零退出、监督器记录failed，保留日志，不影响已完成baseline。

**四卡探针尚未执行，不能把CPU通过称作分布式等价已验证；正式训练后的全模型有限梯度/计数/保存/闭环仍待验。** 首轮旧GAS sum，本轮修复mean且重启优化器/调度，效果变化不能单独归因为“多1epoch”。

## 启动与当前状态

- 新输出：`/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/continue_from20872_patchwam_1epoch_gasfix_20261107T033909Z`
- 冻结完整配置：`config/config.yaml`；精确前序身份/命令/预算：`spec.json`；检查：`preflight.json`。
- 监督器PID：1198184，身份ticks：3411404255。
- 当前状态：waiting_to_preload，baseline仍训练。其达到20792/20872更新（约最后80更新）才启动CPU预加载。
- 实际复用：scripts/supervise_piper_after_maniskill.py（已有可配置通用接续），scripts/train_maniskill_archive_patchwam_4gpu.sh。
- 入口仅增加显式EA_HANDOVER_DIR时选择已有formal main；默认训练与CHECK_ONLY继续旧路径。formal仅添加可选GAS probe，未引入提速kernel/cache/offload。
- pointer：outputs/maniskill_sidecar/current_continue_from20872_1epoch.json。后续查询以根status.json为准，不用pointer初始status代替实时状态。
- 未结束任何当前作业、未恢复暂停评估、未操作其他GPU服务；未复制/安装新的环境。

## 后续验收

1. gradient_check/verification.json必须passed；handover/cpu_contract.json确认源权重、PatchWAM=true、GAS2/global256和warmup0。
2. 确认四rank metrics连续至少数次optimizer更新，loss/grad有限，2micro对应1update；源日志无缺失/不匹配的已训练Sidecar参数。
3. 检查首个4000micro及最终20872独立checkpoint；总更新必须10436。
4. 固定同评估输入/seed/部署配置比较首轮与本轮，训练loss不代替SR或真机效果。


### 2026-11-07T09:34:53.375957+00:00：接续首次启动失败，已重试但显存资源不足

原supervisor1198184于06:04:22Z报告CPU preload失败；rank2在Accelerator初始化附近退出、尚无模型构建或GAS probe，原日志未保存具体异常完整栈，根因未证实，不能称GAS修复导致。baseline随后06:21:30Z正常完成20872更新/returncode0。

未删旧失败证据，复用原checkpoint/recipe/GAS gate，在新独立/remote-home/jinminghao/OpenWAM/outputs/maniskill_sidecar/continue_from20872_patchwam_1epoch_gasfix_retry_20261107T093342Z重试，HYDRA_FULL_ERROR=1；supervisor1231549，child1231562。09:34:01Z实际日志已进入same checkpoint架构构建（model override0）。当前GPU0–3整卡约75GiB外部占用、仅4–5GiB余量，容器看不到占用PID；没有停止外部作业。新任务仍受GPU>=70000MiB及四卡GAS检查门槛限制，尚无正式更新，不把CPU加载当开训。已向用户确认显卡占用/释放安排，恢复新资源后仍须probe和模型更新验收。证据新根retry_diagnosis.json、train.log、status.json。


2026-11-07T09:38:52.953384+00:00：用户要求转另一台服务器自行启动。已核对命令/父子身份，仅TERM本机等待supervisor1231549及其CPU preload进程组1231562，原baseline已完成、无新GPU放行/更新。新根status=stopped_for_user_remote_launch，防止资源释放后重复训练。保留两次失败/等待目录；输出pointer重试沿用旧supervisor ticks已根据实际/proc身份修正，停止前再检查完整spec命令和child ticks。远端建议直接用独立四卡GAS probe后启动已有ManiSkill launcher，unset EA_HANDOVER_DIR/EA_GAS_CHECK_DIR等本地交接变量，使用原20872 config生成显式fresh优化器的一epoch配置、独立输出。仍需目标四卡/环境/路径实际验证。
