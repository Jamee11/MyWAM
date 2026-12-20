# Piper21200真机服务接替（2026-11-11）

状态：本机GPU1/3尝试因新增外部显存占用而OOM退出，5901目前未部署成功；旧ManiSkill已停，RobotWin GPU0补测保留。用户改在另一台服务器GPU7主体/GPU2 T5部署，脚本已准备、待用户启动。

- 权重：targeted8_grounding_guide_patchwam_gasfix_10epochs_20261108T090129Z/attempts/001/runs/2026-11-08_18-39-06/checkpoint_step_21200.safetensors。
- SHA256：d2700d749273d2ac9ee4a0950543a24eae6b94dc9e40d71ebbe6f4c5c00ec116。
- 本机5901，真机公网地址210.45.70.21:37217；原token沿用。
- 输入三图/EEF20/prompt，输出完整32×20；Guide配置随checkpoint加载，BF16/10步/CFG1/no compile/no cache。
- 唯一放置变更：复用已有split helper，将T5放GPU3、主体GPU1；不改训练或模型数学。

## 重启

只在现有同服务停止、5901可用后执行：

```bash
cd /remote-home/jinminghao/OpenWAM
GPU_ID=1,3 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_flask.sh --split-text-encoder
```

## 记录

- 本次server.log/进程/HTTP验收：outputs/real_robot/piper21200_grounding_guide_flask/split_gpu1_3_20261111/。
- 原始输入、action与异常堆栈：outputs/real_robot/piper21200_grounding_guide_flask/inference_records/<record_id>/。
- 通用重启脚本日志：outputs/real_robot/piper21200_grounding_guide_flask/server.log，可SERVER_LOG覆盖。
- 新日志仅新进程生效，旧OOM记录不包含完整堆栈；用户提供堆栈已确认在T5 attention缺64MiB时失败，非action或IK。

尚未发送真机运动，不把部署通过当任务成功。

## 另一台机器：GPU7主体/GPU2 T5（当前方案）

先停止该机器上此前的Piper单卡服务，再执行：

```bash
cd /remote-home/jinminghao/OpenWAM
MODEL_GPU_ID=7 TEXT_GPU_ID=2 PORT=5901 bash benchmarks/real_robot/piper/start_piper21200_split_flask.sh
```

T5约11GiB常驻；脚本按参数显存+每卡2GiB余量等待空间，不会自动切卡或停止其他任务。进程内cuda0=物理GPU7，cuda1=物理GPU2。仍用原token，三图/EEF20输入和32×20输出不变；服务器端5901，真机访问沿用另一台服务器实际公网映射47380。日志为outputs/real_robot/piper21200_grounding_guide_flask/server.log。本机GPU1/3失败记录留在split_gpu1_3_20261111/，不要据此认定另一台已就绪。
