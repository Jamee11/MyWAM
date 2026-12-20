# 瀚海 SSH 与 mhan0035 训练交接

适用场景：从本地工作服务器迁移另一个项目到瀚海，在 `mhan0035` 申请单节点 GPU、运行训练，并回传最终权重。把**这份文档的路径、另一个项目的本地绝对路径、训练入口、数据和初始权重**一并交给新 session。下面的 `new-project` 和 `<...>` 都是示例，需要替换。

## 1. 登录和目录

| 项目 | 已验证的值 |
|---|---|
| SSH / SFTP | `xiaoming@211.86.151.113`，登录主机 `hanhai22-01` |
| 远端项目父目录 | `/home/mingfeihangroup/xiaoming/projects` |
| 现有参考项目 | `~/projects/OpenWAM`、`~/projects/openpi`，各有自己的环境 |
| 优先 GPU 分区 | `mhan0035`，历史使用过 `gnode06`、`gnode15` 的 A100 80 GiB |
| 本地 tmux | `jiqun-75:0.0` 已连接登录节点，`SFTP-34:0.0` 是已有文件传输会话。窗口状态会变化，先查 |
| 配额 | 用户 home 文件集 1 TiB。2026-11-26 15:39 北京时间查得约剩 476.8 GiB，账户无排队或运行中的 Slurm 作业 |

在本地工作服务器上执行：

```bash
tmux list-panes -a -F '#{session_name}:#{window_index}.#{pane_index} #{pane_current_command}'
ssh xiaoming@211.86.151.113
# 另一个终端开传输连接，或复用已登录的 SFTP pane
sftp -R 128 -B 262144 xiaoming@211.86.151.113
```

确认主机身份，按站点要求在交互终端完成登录。密码、二次认证和 token 留在交互终端或已有凭据配置里。远端项目路径用真实 home 目录，`mhan0035` 是分区名。登录节点用于准备文件、提交和监控，实际 GPU 程序通过 Slurm 在计算节点执行。

## 2. 上传代码、数据和 checkpoint

1. **先在本地固定版本。** 记录 commit、未提交但必须携带的修改、启动脚本和配置。已提交的源码可用 `git archive`；它只包含对应提交的内容。须携带工作区改动时，先把经确认的源码和配置放进独立快照再打包。代码、数据和权重分开传，跳过本地虚拟环境、缓存、历史输出、无关数据和优化器状态。子模块、Git LFS 权重及外部资产按实际清单另行处理。
2. **远端先建目标目录。** 新项目放 `~/projects/new-project`，传输暂存放其 `transfers/<STAMP>`。每次部署用独立快照和独立输出目录。登录节点和计算节点都需要能读到对应路径。
3. **大文件先传为 `.part`。** 连接中断后用 `reput` 续传原上传文件，下载用 `reget`。续传的前提是同一源文件在整个过程中没有变化。同一 SFTP pane 一次只运行一条传输，自动化复用时也要共享锁并等 `sftp>` 提示符。
4. **远端校验通过再解包或换正式文件名。** 对每个归档或大权重记录字节数和 SHA256。远端已有同一份权重或数据时，比对来源与哈希后可以复用。归档如需保留训练 manifest 绑定的纳秒级 mtime，可用 GNU tar 的 PAX 格式，并在解包后验真实路径、大小、mtime 和标签哈希。
5. **初始权重按框架配齐。** OpenWAM 通常需要 `.safetensors`、对应配置、tokenizer 和归一化。OpenPI/JAX 的 Orbax 权重需要完整 `params/` 目录及对应评估资产，单个分片不可用。跨机器时核对配置内绝对路径、数据 manifest、相机顺序、动作坐标系、四元数约定和归一化来源。

以已提交源码为例，本地原项目目录中：

```bash
git rev-parse HEAD
git status --short
git archive --format=tar.gz --prefix=new-project/ -o code.tar.gz HEAD
sha256sum code.tar.gz > code.tar.gz.sha256
```

远端 SSH 中先建目录：

```bash
mkdir -p "$HOME/projects/new-project/transfers/example"
```

SFTP 提示符中执行，先 `lcd` 到本地包含归档的目录：

```text
pwd
lpwd
cd projects/new-project/transfers/example
put code.tar.gz code.tar.gz.part
put code.tar.gz.sha256
```

如果传输中断且远端 `.part` 已存在，在同一目录使用 `reput code.tar.gz code.tar.gz.part`。远端校验时用下列命令，先检查目标正式文件名是否已经存在：

```bash
cd "$HOME/projects/new-project/transfers/example"
test ! -e code.tar.gz &&
  sed 's/  code\.tar\.gz$/  code.tar.gz.part/' code.tar.gz.sha256 | sha256sum -c -
# 确认上一条显示 OK 后执行
mv -n code.tar.gz.part code.tar.gz
tar -tzf code.tar.gz | head
```

按归档的顶层目录选择解包位置，避免把新包覆盖到活跃训练用的源码上。数据包和 checkpoint 用相同方式查大小和校验值。远端 Python 3.10 没有 `hashlib.file_digest`，校验脚本可直接调用 `sha256sum`。

## 3. 启动前检查

- 在新项目目录准备自己的环境，优先复用该项目已验证的安装／启动入口。记录 Python、框架、CUDA 和关键扩展版本。旧 OpenWAM 曾用 [setup_hanhai.sh](../scripts/cluster/setup_hanhai.sh) 加载 `cuda/12.8`，新项目按自己的 torch/JAX 和编译扩展选择。若站点 profile 或 module 初始化触发 `set -u` 报错，参考该脚本在初始化期间暂时关闭 nounset。
- 用项目支持的方式在 CPU 上解析真实配置、检查可读路径和 tokenizer，抽取实际数据样本验输入输出。先算训练窗口数、世界大小、梯度累积、每 epoch 参数更新数及需要的存储峰值。根据框架是否补齐或丢弃尾批确定步数。
- 明确初始化语义。加载权重并新建优化器是微调或重新起训。需要精确恢复时，备份并校验优化器、调度器、计步、随机状态及框架要求的完整训练状态。
- HF 下载遵循项目配置的镜像。OpenWAM 默认 `HF_ENDPOINT=https://hf-mirror.com`，已有本地资产并确认齐全时可按实际项目启用离线模式。
- 查配额；共享文件系统的 `df -h` 只能反映文件系统容量。训练计划要考虑临时 checkpoint、打包文件和传输副本同时存在的峰值。

```bash
mmlsquota -u "$USER" gpfs
sinfo -N -p mhan0035 -O 'NodeList:18,StateCompact:12,Gres:25,GresUsed:40,CPUsState:20'
```

## 4. Slurm 提交和在已分配卡上启动

### 配方已确定时直接提交

下面示例从远端项目根目录执行。4 卡、24 CPU、240G 是 OpenWAM 的实测申请规格，新项目按实际用量设置。先用 `bash -n` 检查 batch 和训练入口，确认 `train_entry.sh` 自带环境初始化和正确的分布式启动。这里使用**每节点一个 Slurm launcher**；例如训练入口内部若用 `torchrun --nproc_per_node=4`，外层保持 `-n1`。

```bash
cd "$HOME/projects/new-project"
cat > train_mhan0035.sbatch <<'BATCH'
#!/usr/bin/env bash
#SBATCH --job-name=new-project-train
#SBATCH --partition=mhan0035
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail
exec srun --input=none -N1 -n1 -c24 --gres=gpu:4 --unbuffered bash ./train_entry.sh
BATCH
bash -n train_mhan0035.sbatch
sbatch --chdir="$PWD" train_mhan0035.sbatch
```

这种写法在训练退出后会结束整个作业并释放分配。历史 OpenWAM 示例见 [aloha10_warmup100_mhan0035.sbatch](../scripts/cluster/aloha10_warmup100_mhan0035.sbatch)。

### 确实需要保留分配时，用独立 batch 加训练 step

使用已获授权的固定时限分配，在 batch 中 `exec sleep infinity`，后续从登录节点启动独立的 `srun --jobid=...`。历史模板见 [debug_4a100_72h_mhan0035.sbatch](../scripts/cluster/debug_4a100_72h_mhan0035.sbatch)。需要拿卡就自动开训时，参考 [aloha10_component_mhan72.sbatch](../scripts/cluster/aloha10_component_mhan72.sbatch) 和 [wait_aloha10_component_command.sh](../scripts/cluster/wait_aloha10_component_command.sh)，排队期间就原子部署好那个可编辑的启动入口。

```bash
job='<JOBID>'
cd "$HOME/projects/new-project"
squeue -j "$job"
squeue -s -j "$job"
# 确认 RUNNING 且对应四卡没有其它训练 step 后启动
run="$PWD/outputs/job$job"
mkdir -p "$run"
nohup srun --jobid="$job" --job-name=new-project-run --input=none --overlap \
  -N1 -n1 -c24 --gres=gpu:4 --unbuffered bash "$PWD/train_entry.sh" \
  > "$run/launch.log" 2>&1 </dev/null &
```

- 用 `srun --jobid="$job" -N1 -n1 -c24 --gres=gpu:4 --pty bash -l` 进计算节点调试。查看 step 可见卡和 `CUDA_VISIBLE_DEVICES`，GPU 序号可能由 Slurm 重映射。四卡 PyTorch 或 JAX 进程应核对实际可见卡数，避免复用旧机器写死的 GPU 编号。
- `--overlap` 可用于这类保留分配上的 step，**不会隔离多个训练对显存的竞争**。同一份四卡分配依次跑四卡实验，多份独立分配可以并行。
- 只结束训练 step 后，独立的 sleep batch 仍保留 GPU。要释放整个授权作业，用 `scancel "$job"`，并等 `squeue` 不再显示该作业、`sacct` 记录退出。替换训练时先确认要停止的精确 `作业号.step号`，避免误取消整个 allocation。空闲分配仍占用 GPU，暂时没有可启动工作时按用户授权及时释放。
- `sbatch` 保存提交时的脚本内容。改本地文件不会更新已提交的 batch；可编辑入口只有在 batch 后续从磁盘读它时才会生效。修改正在执行的 trainer 或已读脚本也不会更新内存中的配置。用 `scontrol write batch_script "$job" /dev/stdout` 查实际生效的 batch。

## 5. 排队、进度和容易踩的坑

```bash
squeue -u "$USER" -o '%i %P %j %T %L %S %e %R'
squeue --start -j "$job"
scontrol show job "$job"
squeue -s -j "$job"
sacct -j "$job" -o JobID,JobName,State,Start,End,Elapsed,ExitCode
```

- `Priority` 表示还在按优先级调度；`Resources` 表示当前未找到满足组合需求的资源。同节点的 GPU、CPU、内存和可用时间窗口要一起满足。队列预测会变，`Unknown` 或 `N/A` 就是暂无可用预测。
- 批量独立实验通常不加 `dependency` 或跨实验完成标记，拿到卡就跑。有明确输入链的阶段才互等，例如后一阶段必须加载本次预热的权重。我们曾给独立消融加等待门槛，导致已分配四卡空等约 26 小时。排查 `RUNNING` 无进度时先看 `squeue -s`、实际启动入口、日志最后更新时间和是否还在等待标记。
- 保留原作业号调整时限，可在有权限且 Slurm 接受时用 `scontrol update JobId="$job" TimeLimit=1-12:00:00`，随后回读时限、状态和预计开跑时间。不要把保留作业号理解为保留固定顺位。可用分区、资源和 QOS 以站点实际允许为准。
- 启动后以真实优化器更新、各 rank 同步、有限 loss 和 GPU 上的显存／利用率确认训练。Slurm 的 `RUNNING` 只证明分配存在。ETA 按近期更新吞吐计算，若日志是 microstep 时间，乘梯度累积步数换成每次更新时间，再加保存和下阶段加载时间。
- 结束要核对最终权重、保存标记、训练步数、评估文件与 step 退出码。曾有权重已完整保存，但收尾校验器调用旧接口使 step 标为 `FAILED`；可先验现有权重与四 rank 最终日志，再决定是否重跑。相反，sleep job 外层正常也可能掩盖子训练失败。达到时限时不要指望一定自动落最终权重。
- 迁移机器人训练时尤其要验姿态和预处理。OpenWAM 曾因评测把训练的 `wxyz` 当成 `xyzw`，造成约 120° 的旋转偏差。训练 loss 正常、模型可启动和闭环成功率是三个不同的验收项。

## 6. 回传和远端清理

SFTP 先把最终权重以 `.part` 下载到本地独立输出目录。中断用 `reget`；传完按源清单核对 SHA256，再改正式文件名。一起带回评估所需的 config、tokenizer、归一化、日志和必要的训练／评估协议。用清单核对整个包，目录存在或权重文件达到预期大小都不能单独作为完成依据。

默认按实验要求保存最终评估权重，计划继续精确恢复的实验再单独安排训练状态。清理时仅处理明确授权、与回传清单一致的远端文件，先确认本地权重可查、SHA256 一致。大归档或硬链接副本可能继续占配额，按实际清单处理。清理后再查 `mmlsquota`，统计可能延迟更新。保留日志、数据、Foundation 权重及其它项目文件。

可查历史案例：[72 小时调试分配和 step 复用](REMOTE_DEBUG_ALLOCATION_20261112.md)、[OpenPI 远端环境与 Piper 启动](PI05_PIPER_REMOTE_MHAN0035_20261111.md)、[Aloha 消融启动、校验与回传](ALOHA10_STAGE_DEPTH_ABLATION_5EPOCH_20261117.md)。
