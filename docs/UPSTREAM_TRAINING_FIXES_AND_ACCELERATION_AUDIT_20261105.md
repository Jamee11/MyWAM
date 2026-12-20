# 官方训练修复与加速：本地适用性审计

日期：2026-11-05 UTC。范围：官方 OpenWAM main `0c9ed80d80af1d0c5f4148afe65cc7f462ec3995`，以及本地现有训练、Sidecar 和 archive 数据路径。用户明确要求先备份，暂不修改项目训练/模型代码；本次仅分析和记录，没有切换、停止或重启训练。

## 1. 已完成 GitHub 备份

- 仓库：<https://github.com/Jamee11/MyWAM>
- 分支：`backup/pre-upstream-training-speedups-20261105T094835Z`
- 提交：`f66209cdf9ab7bc416263467083abf9b7b8e0aa5`
- 父提交：`5038443a7978f83d58d304efcad2bcb96e7660d4`
- 远端 `ls-remote` SHA 与本地提交完全一致。
- 使用独立 Git index 建立快照，保留当前工作分支、原 index 和运行中的训练；明确选择168个已有修改/新增文件，涵盖模型、数据读取、训练与部署脚本、配置、测试和文档。保持已有格式，没有为了备份修改源码。
- 不包含数据、checkpoint、下载缓存、未跟踪论文草稿及工具状态文件。它是源码备份，不是包含环境/权重/数据的整机镜像。
- 本地备份证据：`outputs/backups/pre_upstream_20261105/backup.json` 和 `selected_paths.json`。

## 2. 结论

1. 官方的梯度累积修复直接涉及我们使用的 DeepSpeed 0.18.9 和绕过 engine.forward 的 compute_loss 路径，应优先处理正确性，再讨论提速。
2. 当前 ManiSkill baseline 的 acc=1 不受该累积平均问题影响；已经完成的 ManiSkill/Piper Sidecar acc=2、midtrain acc=4 命中实现条件，需要记录历史优化语义。
3. 加速实现值得迁移，尤其是 ManiSkill 的冻结T5缓存；不能据官方 H200 数字承诺本地 A100 获得相同倍数。
4. 暂不整体 merge 官方 main、不更换 archive loader、不改变训练中的 baseline。后续需用户同意后，在独立分支和输出目录做定点迁移与验证。

## 3. 最重要的正确性修复：DeepSpeed 梯度累积

官方提交：[39df514](https://github.com/OpenWAM-Official/OpenWAM/commit/39df514c074731d89d57c823bc354e5805dead59)，现已随[PR58](https://github.com/OpenWAM-Official/OpenWAM/pull/58)合入。

### 3.1 根因和本地证据

- 受影响版本为 DeepSpeed 0.18.3 至0.19.5；官方说明0.19.6已将相应缩放移回 backward。
- 当前实际安装：DeepSpeed **0.18.9**、Accelerate **1.15.0**、PyTorch **2.7.1+cu128**；项目锁文件也固定0.18.9。
- 本地 `openwam/train/openwam_trainer.py` 先通过 `architecture.prepare_inputs/compute_loss` 得到loss，然后直接 `accelerator.backward(loss)`，未主动除以acc。
- 安装的 Accelerate 对 DeepSpeed 分支明确不除以acc，将责任交给DeepSpeed。
- 安装的 DeepSpeed 将实际 `grad / GAS` 放在 engine.forward 注册的输出反向hook中。本地调用架构自有方法，未经过这个 engine.forward，因而没有注册该缩放hook。
- DeepSpeed.backward 虽计算 `gas_scaled_loss`，但源码明确它只用于返回值，实际 `loss.backward()` 使用未缩放loss；不能看到该变量就误认为已经平均。

因此当前实现满足官方描述的缺陷条件。这里是对真实安装源码与调用链的核查，**没有额外进行四卡GAS=1/GAS=2同batch梯度复现实验**。

### 3.2 涉及的实验

2026-11-05 10:12 UTC补充核实：表中“远端 reproduced Aloha baseline config”的acc1描述**不能用于判断当前SSH Slurm作业**。实际正在mhan0035运行的1310504（Grounding-guided Sidecar）和1310914（原版PatchWAM消融）均为acc2，真实保存配置和快照trainer已核实；下面新增两行以明确区分。本地当前ManiSkill baseline才是acc1。

| 实验 | 配置中的acc | 对该问题的判断 |
|---|---:|---|
| 当前 ManiSkill 原版 baseline 2epoch | 1 | 不受影响 |
| SSH mhan0035 Grounding-guided Sidecar，1310504 | 2 | 真实环境0.18.9/Accelerate1.15.0、无缩放helper，预热和joint均命中 |
| SSH mhan0035 原版PatchWAM消融，1310914 | 2 | 同一真实环境/同trainer，命中；不能按acc1豁免 |
| 远端 reproduced Aloha baseline config | 1 | 不受这一累积问题影响；未核验远端安装版本 |
| ManiSkill Sidecar 1epoch | 2 | 当前保留环境/源码及配置命中条件；需标注历史语义 |
| Piper Sidecar 2epoch | 2 | 同上 |
| multisim midtrain 1epoch | 4 | 同上 |
| Aloha full-backward warmup2k 10epoch | 2 | 配置确认acc2；历史实际环境仍应逐项追溯 |

未平均时，累积的原始梯度是micro梯度之和，分别为期望均值的2倍/4倍。**不等价于AdamW参数更新或有效LR严格乘2/4**：Adam状态、epsilon、clipping、weight decay和历史路径共同影响实际更新。

这项缺陷对Action、Video和EA梯度共同生效，不会凭空产生Action/EA几万倍的相对梯度比，也不改变日志里直接记录的loss定义；会影响全局梯度范数和clipping触发。此前关于解冻冲击、A/C稳定性和acc1 baseline与acc2 Sidecar对照的归因，应补充这一优化差异。已有训练和成功率仍是真实结果，不能直接据此宣布无效，也不能断言修复必然提升SR。

### 3.3 后续最小修复建议（尚未实施）

复用官方 `scale_loss_for_backward` helper，在训练循环的backward入口根据DeepSpeed版本、distributed_type和GAS做一次缩放；日志loss保持原定义。不能无条件除acc，否则其他版本/非DeepSpeed路径可能重复缩放。

先用官方CPU回归检查版本边界、acc1不变和acc4均值梯度，再在独立短测中对齐相同样本/噪声，检查GAS1与GAS2/4的裁剪前梯度及一步更新。不要在旧实验续训时悄悄切换语义，应保留旧对照并显式记录切换点。

### 3.4 SSH真实环境、裁剪日志与当前实验处理建议（10:12 UTC实查）

目标`/home/mingfeihangroup/xiaoming/projects/OpenWAM/.venv`实际为DeepSpeed0.18.9、Accelerate1.15.0、Torch2.7.1+cu128；本地正在训练的`/dev/shm/openwam-sidecar-runtime-20261016.3vRKd9/venv`版本相同，engine.py SHA均为`696c675ec943f28c2de3dfa3968d18bac910395b94a3a11a9f5138b481a5c2b8`。两份远端冻结trainer SHA相同，包含`accelerator.backward(loss)`而没有`scale_loss_for_backward`；真实run配置均bs32/acc2/world4/global256、max_grad_norm1.0。版本核查在登录节点只导入/读取包和日志，不加载模型或占用GPU；该节点NVML不可用提示不代表gnode06训练失败。

实际安装源码证据：Accelerate的DeepSpeed wrapper直接调用engine.backward，Accelerator.backward在DeepSpeed分支不除GAS；engine.backward的gas_scaled_loss仅作返回值，真正backward使用原loss。GAS除法位于engine.forward为返回tensor注册的hook，当前trainer调用prepare_inputs/compute_loss绕过了该forward。ZeRO scale_if_loss执行混合精度loss scaling，不补GAS平均。因此这不是仅凭版本号推测，调用路径也命中。未额外执行真实四卡同batch前后修复对照，精确训练效果仍未知。

**证据等级澄清（用户追问后补充）**：上述为真实安装源码、生产配置和trainer调用链的审计；“缺少平均、acc2梯度为期望均值2倍”是基于该调用链的强推断，尚未在生产worker捕获forward调用计数/实际梯度，也没有在相同DeepSpeed/ZeRO2环境下做同一全局batch的acc1/acc2数值复现。因此不能写成“已实测当前生产梯度恰好2倍”。下面的裁剪频次是实测日志统计，单凭它不能证明缩放缺陷，也不能估计修复带来的成功率变化。运行时确认仍需固定权重、样本和噪声的裁剪前梯度对照；效果确认另需受控训练/评测。

按rank0逐个micro读取、只取micro_step可被acc整除的实际参数更新，Accelerate返回的是DeepSpeed记录的global grad norm（裁剪前）：

| 当前阶段 | 已记录参数更新 | norm>1（当前阈值） | 其中1<norm<=2 | 最近1000更新norm>1 |
|---|---:|---:|---:|---:|
| Sidecar预热 | 2000 | 1683（84.15%） | 1682 | 692 |
| Sidecar正式joint | 12695 | 1 | 1 | 0 |
| 原版PatchWAM | 13487 | 10 | 10 | 0 |

对于固定权重/同样本/同随机数，如果当前梯度为理想均值的2倍，clip阈值1等效于对均值梯度设阈值0.5；当前norm在(1,2]的步骤，在局部反事实下均值梯度不会越过1。这不是修复后整段训练实际裁剪次数：修复后权重和梯度会继续变化。特别是预热全反传后虽仅Sidecar更新，global clip仍包含WAM梯度，不能忽略该段。

目标的Video/Action/EA组成及相对loss系数、每次更新使用256样本均保持；缺陷是统一的梯度平均尺度。恒定统一缩放在无裁剪时往往被AdamW一二阶矩大部分抵消，epsilon、裁剪造成的随step比例变化、数值精度和初始化历史使其不能保证逐位/性能等价；不能说LR精确翻倍，也不能凭这份统计声称成功率下降。当前正式joint和原版绝大多数更新未触发clip，缺乏“应立刻废弃重跑”的证据；预热起点影响更应优先做受控检验。

建议保留当前两组完整旧语义运行到结束，不中途换库/重启改缩放。两组都acc2，仍可作为当前实现下的结构对照；Sidecar另有EA/预热/不同范数分布，共同缺陷不保证影响完全抵消。历史8卡acc1与4卡acc2也不能再仅凭global256声称完全等价。新实验单独采用版本条件修复，先同样本/噪声核对裁剪前梯度、裁剪后梯度和一步AdamW更新，再安排长期/闭环评测；不将梯度正确性修复和全部加速一起合入。本轮没有改训练/模型代码、包版本或任何训练进程。

证据：`outputs/analysis/upstream_training_audit_20261105/remote_accumulation_audit.json`（实际远端包方法源码、版本、两快照和阶段配置、完整更新范数统计），`local_remote_accumulation_environment.json`（本地运行环境/源码相同校验）。

## 4. 其他近期fix是否与我们有关

| 官方改动 | 本地判断 |
|---|---|
| VACE context truncation保留未mask的完整上下文 | 当前Alpha为Wan2.2 TI2V；不是该VACE路径，当前也没有启用新truncation |
| 单帧输入回退native VAE | 保护新whole-clip优化的边界；当前未引入该优化，没有证据已遭遇此新增路径问题 |
| cuDNN SDPA全mask行输出/反向布局修复 | 当前joint driver调用原生SDPA，未集成官方cuDNN优先wrapper；未发现本轮对应NaN故障。迁移时必须连同安全处理一起使用 |
| 编译融合保留wrapped/frozen forward和module hooks语义 | 官方新fusion路径的必要保护；当前未用该训练fusion。对我们冻结模块和诊断hook尤其相关，不能只拷贝functional计算而省略支持性检查 |
| T5 offload生命周期修复 | 当前训练未使用此manager。迁移后要检查cache关闭、train/eval切换、保存/恢复和恢复推理 |
| Docker build context包含presets | 当前原生环境启动，不涉及此故障 |
| PyTorch最低版本2.7.1 | 当前2.7.1满足 |
| 10月25日四源预训练loader重构 | 我们使用自建prepared archive及train/val/test约束，不应以官方LeRobot混合loader直接替换 |

上述保护来自11月4日 `5f1032d` 和PR58后续提交；“未命中新路径”不代表已对整个项目做完所有潜在错误审计。

## 5. 官方加速到底包含什么

以合入版本的[README Training acceleration](https://github.com/OpenWAM-Official/OpenWAM/tree/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995#training-acceleration)及[fast.env](https://github.com/OpenWAM-Official/OpenWAM/blob/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995/presets/fast.env)为准。

- 冻结umT5输出缓存、按缺失指令编码、mask后文本尾部截断。
- DataLoader worker把PIL帧打包为uint8 clip，批量GPU转换/非阻塞搬运；缓存常量RoPE等。
- cuDNN优先的masked SDPA、Triton RoPE、joint拼接/拆分kernel、Wan/Action block局部编译融合。
- Wan VAE whole-clip编码、VAE编译、channels-last路径。
- DeepSpeed计时器减少同步、ZeRO2通信重叠、GC与NUMA调度。
- 可选冻结T5权重offload，以及按前N层选择activation checkpointing。

最新官方说明：四张H200、七个SFT benchmark的预热后训练吞吐为原main的 **2.54–2.77倍**；原始对照全层重计算，加速测量关闭重计算，**未限制80GiB容量**。当前正式配置默认仍是全层重计算，不能把此数值视为“保持当前内存配置只开preset”的实测。

PR正文早期还保留 `fast_80gb.env`、120.4/69.1GiB和2.41/3.13倍表格；合入版已将文本offload、checkpoint层数改为YAML配置，文件清单只有 `presets/fast.env`。不能照早期PR示例引用不存在的80GB preset或obsolete env开关。合入配置为：

```yaml
training:
  speed_preset: presets/fast.env
  use_gradient_checkpointing: true
  gradient_checkpointing_layers: null
  text_encoder_offload: false
```

这只是官方选项说明，**我们的当前代码尚不支持这些新字段/实现，不能只export变量就宣称加速已开启**。

## 6. 本地优先级和Sidecar兼容性

### 第一优先级：ManiSkill文本缓存

直接统计实际manifest中选入train的原始prompt字符串：

| 数据源 | 训练episode | 不同prompt | 默认256条缓存的意义 |
|---|---:|---:|---|
| ManiSkill Franka | 16000 | 43 | 容量可覆盖全部指令，最值得先验证 |
| RoboTwin Piper | 9566 | 8449 | 无法覆盖全部，收益取决于窗口局部性与采样顺序 |
| RoboTwin Aloha | 9584 | 8779 | 同上 |

这是原始字符串数量，不是实际token-key命中率。Piper/Aloha最常见256条只覆盖约11.33%/9.35%的episode，不是随机窗口加权命中率，更不是FIFO缓存命中率预测。

缓存只针对冻结、eval的T5，不能缓存Sidecar正在学习的映射输出。官方默认上限256条，每条512×4096 BF16约4MiB，最多约1GiB/进程，43条约172MiB。内存仍需实测。

T5 offload有机会释放每卡约10.6GiB常驻权重，但每次cache miss又要传回权重；ManiSkill更合适，Piper可能频繁传输。四rank也增加主机/pinned内存压力。启动瞬时峰值、权重保存与恢复需验证。

### 第二优先级：输入与调度

保留PatchWAM/ColorJitter、同视角时间一致性、黑色缺失槽、80D mask、absolute EEF与现有split，只在增强完成后打包uint8。同步检查 Sidecar.prepare_inputs 和首次图像处理等下游调用是否支持新表示。

计时器/GC/NUMA可先独立验证；通信重叠可能增加bucket峰值，在当前A100接近满显存时不能一概称作无代价开关。

### 第三优先级：kernel、VAE和部分重计算

RoPE/拼接有官方逐位前后向检查；cuDNN、compiled blocks、whole-clip VAE涉及浮点舍入/布局/融合变化，不承诺逐位相同，更不承诺SR不变。先检查固定输入/噪声下latents、各loss及关键参数梯度，再测实机吞吐/峰值。

Sidecar forward不是直接调用 `run_joint_loop`，而是自己的逐层 `driver.step` 后接Read/Refine/Write。因此：

- driver/backbone内部kernel优化有潜在复用空间，但必须保留tap位置、梯度路由、当前帧保护和诊断hook。
- 仅把官方 `gradient_checkpointing_layers` 接进标准joint loop，不会自动改变Sidecar的逐层checkpoint策略；Sidecar调用点也须显式传递layer<N条件。
- 当前仅局部FFN的部署编译与新增训练block fusion不是同一功能，不应混为“已经有了”。
- Sidecar masked text pooling和所有context消费者须确认保留有效token，才考虑文本尾部截断。
- 自定义入口先导入了训练/模型依赖；官方preset要求在捕获环境开关的模块导入前加载。需要统一适配实际启动入口，不能只改官方 `scripts/train.sh`。
- WAM前2K不step但完整反向的语义必须保持，不能为了省显存换成no_grad或切断Sidecar的Action梯度。

## 7. 建议执行顺序

1. **已完成**：源码备份并核验GitHub远端SHA；官方固定commit的diff和元数据保存至 `outputs/analysis/upstream_training_audit_20261105/upstream_evidence.json`。
2. 等用户同意后，独立分支只迁移梯度累积正确性修复，先验证acc1完全不变和acc2/4平均梯度。
3. 独立短测ManiSkill的T5 cache，然后cache+offload，再加输入/调度。每次保持样本、seed、有效batch、LR、loss和更新计数一致。
4. 单独增加SDPA/fusion/VAE变化，不把所有开关与优化语义修复同时叠加。保留eager对照。
5. 根据显存余量测部分checkpoint，而不是直接关闭所有重计算；首编译与cache未热的步骤单独记录。
6. 对照预热后的多步吞吐、四rank最慢耗时、allocated/reserved峰值、loss/梯度误差，以及后续闭环SR，才决定正式训练采用哪些项。

本次没有占用额外GPU做benchmark，也没有做完整收敛或闭环验证；所有本地加速收益仍待实测。当前baseline训练配方与进程均保留。


## 8. 2026-11-05T13:18:39.637213+00:00：用户授权后的本地GAS最小修复

上述“暂不修改/尚未实施”描述为审计当时状态；本轮用户随后明确授权先修复本地梯度问题。现复用官方helper及其12项测试，只在shared trainer backward入口增加条件缩放（另有import）。GAS测试与现有training_utils共18 passed，3.36秒，CPU。该验证覆盖版本边界、acc1不变、其他后端不重复缩放及acc4梯度等于full batch均值。

日志中的Video/Action/EA/total仍是原训练loss；只改用于backward的loss，不改变相对权重。当前运行baseline acc1、进程不重启；远端冻结训练不改。新进程生效，旧acc>1 resume须显式记录切换，实际GPU等价性/效果仍未验证。未引入任何加速功能。证据：`outputs/analysis/upstream_training_audit_20261105/local_gas_fix_validation.json`。


## 9. 2026-11-05T13:22:10.472404+00:00：当前本地可采用项的优先级复核（仅分析）

再次实查GPU0–3整卡占用约79025–81005MiB/81920MiB，正在训练；标准入口尚无新cache/fast-input/runtime等实现，export官方变量不会直接生效。梯度平均helper已单独修复，与加速迁移区分。

首批建议：冻结eval T5输出缓存、增强后的uint8 clip打包/批量非阻塞搬运、DeepSpeed计时器去同步。它们在baseline和Sidecar均有适用空间，保持输入、loss、更新频率不变；T5缓存增加显存，不能无视当前余量直接开启。若单独cache容量不足，在独立短测中结合T5 offload；ManiSkill只有43种指令，预期更合适，但仍要验证首次miss峰值与主机锁页内存。

第二批：T5 offload释放余量后才评估部分层重计算；Sidecar需适配自己的driver.step循环。通信重叠可测但可能增加bucket显存。NUMA/GC为后续调度候选，不保证明显收益。第三批：Triton RoPE/fast cat、cuDNN SDPA、block fusion与whole-clip VAE逐项验证；尤其后三者允许浮点舍入变化，不当作逐位等价。

当前不建议关闭全部重计算、增大每卡batch或直接启用整套fast preset；不预先缓存强增强后的VAE视频latent，避免取消PatchWAM的在线多样性。此轮只更新筛选结论，没有增加速度代码、配置开关或重启作业；本地收益仍待独立GPU短测。


## 10. 2026-11-05T14:00:53.677439+00:00：面向RoboTwin、不依赖文本缓存的迁移建议

用户希望判断指令数多时的实际加速价值。更新优先级：RoboTwin第一批不把T5 cache/offload计入预期收益；不同于ManiSkill的43种指令。实际命中率仍未测，不能仅以唯一指令数断定收益为零。

建议首批迁移四组：uint8 batch输入/非阻塞搬运及常量表缓存；Triton RoPE；joint token concat/split；减少DeepSpeed计时同步。这些不依赖指令重复，位于公共数据准备或driver/backbone接口，有复用空间，保留现有网络/增强/重计算。需要引入官方实现和调用点，当前不是只设环境变量即可开启。

第二批为cuDNN masked attention与block融合，验证数值/梯度后测吞吐；VAE whole-clip/compile需观察瞬时显存，优先级较后。保持全层重计算作为起点，不将减少重计算的收益混进首批；GC/NUMA属于按profile决定的补充项，通信重叠注意bucket额外内存。

目前没有本地训练分段profile或迁移后吞吐测量，不能可靠归因每项百分比。可设每步耗时降低10%–20%为首轮工程验收目标，不能当已测结果或保证：以13秒为例为11.7–10.4秒，80小时为72–64小时（排除编译/保存等额外耗时）。是否达到、超过或低于此目标应由同四卡/同batch/同GAS/同样本/同更新配置的预热后对照决定。官方2.54–2.77倍含H200内存条件与关闭重计算，仍不能套用。此轮只补充分析，未迁移速度代码或启动GPU测试。


## 11. 2026-11-05T14:06:53.956547+00:00：公开选项数量与消融证据核查

检查合入README、PR58正文、issue评论（0条）、review评论（1条，关于已使用缓存后dtype/device迁移的失效处理，非性能表），以及历史b31f22的presets/README.md。没有找到每项单独开/关对应端到端训练步耗时的完整消融表。历史说明已保存outputs/analysis/upstream_training_audit_20261105/historical_presets_readme_b31f22.md。

原19项OPENWAM优化选项按文本/输入5、attention/MoT4、VAE3、显存策略3、运行调度4分类；另有allocator expandable_segments，不包含在19项内。合入版两项改为YAML，故fast.env实际18条赋值=17项OPENWAM环境开关+1项allocator，另加2项YAML内存选项仍对应原19项功能。

严格排除5项文本相关/耦合选项（TEXT_CACHE、TEXT_MISS_FAST、CONTEXT_TRUNC、text_encoder_offload、VAE_FIRST）剩14项；再保持外层和mixed-attn两项重计算策略不变，剩12项候选：FAST_INPUT；SDPA_CUDNN/FUSED_ROPE/FAST_CAT/COMPILE_BLOCKS；VAE_FULLCLIP/COMPILE_VAE/VAE_CL；DS_TIMER_NOSYNC/DS_OVERLAP_COMM/GC_FREEZE/NUMA_BIND。这不是12份独立、可相加收益，多个选项互相依赖或争用同一瓶颈。

公开kernel注释提到masked attention前后向约2.5倍以及原cat拷贝约为普通拷贝的4倍耗时，但这都是受测形状下局部操作描述，不是整步训练倍率，不能相乘得到端到端收益。整体2.54–2.77倍和早期3.13/2.41倍仍是组合配置，不能用减法扣掉T5效果。示例Amdahl估算：若某段占整步20%、该段提速2倍，总体仅约1.11倍；本地各段占比尚未profile，因此不能据公开数值推算去T5后的实际提升。此前10%–20%仅为首轮工程验收目标，非官方消融/本地实测预测。
