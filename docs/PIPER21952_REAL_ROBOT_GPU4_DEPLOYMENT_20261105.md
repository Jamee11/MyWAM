# Piper21952 真机服务部署（2026-11-05）

用户要求将双臂 Piper21952 部署到当前服务器5901，并保存推理输入输出；先实际尝试单卡，显存不足才考虑分卡。本文件持续记录部署验收结果。

## 模型与接口

- 权重：`outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_21952.safetensors`。
- SHA256：`1199cc8926d3e39509f4bc43f7024b8c4d279c510dc7e8aec24a72324ed8b4a7`。
- 输入：multipart `json/front/left/right`；JSON使用配套客户端的schema、非空prompt和20维双臂状态。
- 输出：32×20绝对EEF；左/右各10维，分别为xyz3、旋转6D（两列）、gripper1。沿用本地Piper训练配套旋转编码，不能套用官方发布Alpha的legacy数组解释。
- BF16、10步去噪、CFG1；compile/cache/video decode关闭。未修改模型架构、权重、采样数学或训练实现。
- API token继续使用`outputs/real_robot/deploy_20261104/api_token`，未重新生成或打印。

## 每次推理记录

根目录：`outputs/real_robot/piper21952_flask/inference_records/<record_id>/`。

| 文件 | 内容 |
|---|---|
| `request.json` | 客户端原始JSON，含状态、prompt和额外实验信息 |
| `front/left/right.png`或`.jpg` | 原始上传图片字节，按实际编码保存扩展名 |
| `model_input.png` | 实际进入模型的三相机拼图 |
| `model_prompt.txt` | 实际格式化任务文本 |
| `normalized_state.npy` | 模型配套归一化、80维槽位映射后状态（BF16转换前） |
| `state.npy` | 原始20维状态 |
| `actions.npy`、`response.json` | 全部32×20预测动作及返回结果 |
| `record_meta.json` | 请求时间戳、record_id、权重/归一化SHA和推理配置 |
| `error.json` | 已进入记录流程的失败请求及HTTP状态 |

响应新增record_id及完成时间，原有schema/actions接口保留。401未授权和409忙拒绝不产生模型推理记录。服务记录的是每次观测和预测chunk；实际执行的动作前缀、时间平滑后命令和实测TCP/关节反馈仍需真机客户端记录，不能用预测动作替代执行证据。

## 单卡尝试与验收状态

第一次GPU4单卡加载遇到OOM：报错时另一个进程临时占用16.25GiB，原有进程11.71GiB，本次加载约15.96GiB时申请80MiB失败。该临时进程随后退出，GPU4恢复约33GiB空闲，按用户优先单卡的要求重新实际尝试。未因此终止任何其他作业。

部署适配器新增可选`--min-free-gib`，旧默认35保持；本次显式设为0，直接按实际分配结果判断，不将35GiB经验阈值当模型必要容量。接口已有6项回归测试通过（173.25s）。

旧ManiSkill5901在新模型通过真实归档观测生成之前保留。新模型先在同一进程完成预检，再释放旧5901并直接绑定，无需二次加载。预检/验收脚本及日志均在`outputs/real_robot/piper21952_flask/`；最终状态以`acceptance.json`和`process.json`为准。未下发真机动作。

## 单卡重启命令

确认当前本服务已停止、5901可用后，在项目根目录运行（原staged脚本仅用于本次从ManiSkill切换，不用于日常重启）：

```bash
export CUDA_VISIBLE_DEVICES=4
export PYTHONPATH="$PWD/outputs/real_robot/http_deps:$PWD"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv/bin/python -u benchmarks/real_robot/piper/serve_piper_flask.py \
  --checkpoint outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_21952.safetensors \
  --host 0.0.0.0 --port 5901 \
  --token-file outputs/real_robot/deploy_20261104/api_token \
  --record-dir outputs/real_robot/piper21952_flask/inference_records \
  --min-free-gib 0
```

双臂客户端使用`client_repo/inference/agilex_inference_openwam.py`，端口改为5901，保持配套坐标/工具点配置与原token；不能用单臂infer或旧14维关节client。公网映射需要仍指向本机5901，本次本机HTTP验收不代表公网连通性已验收。


## 最终正式部署验收：2026-11-05T14:26:43.743978+00:00

**已完成：GPU4单卡、0.0.0.0:5901，PID213374。** 本地健康检查与4次真实HTTP请求全部通过；checkpoint及normalization SHA与指定配套一致。原token不变，原5901单臂服务已由此次双臂部署替换。

上面的staged进程仅为历史尝试：其验收包装器误读压缩H5图片后退出，未成为最终服务。最终直接使用正式Flask适配器，独立verify_http.py复用训练decode_rgb(record.rgb_codec)进行验收；不会因测试脚本异常终止服务。实际启动参数见process.json，日志server.log。最终无需分卡。

- 已有接口回归6项通过；HTTP验证lift_pot的PNG两次、beat_block_hammer的PNG一次、lift_pot的JPEG一次。
- 所有输出有限且为32×20；相同PNG输入的两次输出逐元素一致。
- 每个record的原始三图字节与请求一致，保存JSON与返回完全一致，NPY动作与返回完全一致，实际拼图/格式化prompt/80维归一化状态等11个文件全部存在。
- 首请求8.124s（含首次GPU内核初始化），后续1.092/1.241/1.005s；不是训练或真机执行频率。
- 四次生成后nvidia-smi观察到本进程24536MiB，约23.96GiB，GPU4仍空闲9044MiB；这是验收后的进程占用，不是PyTorch allocator峰值。无需35GiB固定门槛；memory_after_acceptance.json保留观测证据。
- acceptance.json记录通过结果与4个record_id；没有进行真机运动或新闭环成功率实验。现有预测抖动/接触/时间轴/坐标与工具标定问题未因部署通过而解决。下一步由真实双臂客户端连接5901，结合服务record_id记录实际执行与反馈，再做故障归因。

注意：server.log最初model_loader打印的multiview=False来自通用配置默认值；正式Piper适配器随后显式使用三视图ObsPreprocessor(multiview=True)，实际输入可在每条model_input.png直接检查。

## 2026-11-23 在 L20 接续部署

按原 33 任务双域评估和真机部署使用的 Midtrain → 2 epochs Sidecar `21952` 排队。服务使用 L20 GPU 6 单卡、5901 端口、原认证和双臂三图 EEF20 接口。16:42 UTC 启动 CPU 预加载，等待 Full No-PatchWAM 最后一条仿真结果落盘和旧模型释放 GPU 6 后接续。部署状态在 `outputs/real_robot/piper21952_gpu6_20261123/status.json`，同目录的 `acceptance.json` 在本机 HTTP 回放验收通过后写入。

16:57 UTC 本机验收通过。进程 `3527645` 监听 `0.0.0.0:5901`，权重 SHA256 与历史部署一致。`lift_pot` 和 `beat_block_hammer` 共四次 HTTP 回放返回有限的 32×20 动作，相同 PNG 输入的重复结果一致。首请求约 7.90 秒，预热后约 1.48–1.69 秒。真机侧网络连通性仍待现场验证。
