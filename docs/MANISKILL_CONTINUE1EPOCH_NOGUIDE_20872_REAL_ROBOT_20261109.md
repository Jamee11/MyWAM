# ManiSkill续训1epoch无Guide：5901部署记录

2026-11-09T13:26:27.515858+00:00 已实际部署并通过HTTP推理验收，服务保持运行。

- 源权重：`outputs/1109-maniskill+1epoch-noguide/checkpoint_step_20872.safetensors`
- SHA256：`2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7`；这是续训权重，与旧同名20872不同。
- 地址：`0.0.0.0:5901`，PID `603601`，GPU7主体 / GPU4文本编码器。
- 原token：`outputs/real_robot/deploy_20261104/api_token`，继续沿用，未输出凭证。
- 复用archive_eval.prepare，仅部署副本取左臂统计/槽位；原训练配置和80维模型保持。
- front/wrist + 绝对EEF10输入，完整32×10输出；BF16、10 denoise、CFG1、eager、无DiT cache。
- 三次归档观测HTTP200，所有动作有限、夹爪越界0；重复push_cube逐元素一致。首次约21.97秒，热身后2.38/2.20秒。
- 请求JSON、原始front/wrist图像、完整动作响应逐字节/逐字段验证通过。
- 未认证health=401，原token认证health=200，服务SHA匹配源SHA256SUMS。

## 使用与记录

机器人沿用现有单臂客户端、原token、现场已验证坐标/工具参数，指向本服务器5901。
公网映射或SSH隧道本轮未复验；使用隧道时远端目标端口为5901。

所有记录在 `outputs/real_robot/maniskill_continue1epoch_noguide_20872_20261109/`：
`inference_records/`、`server.log`、`server_manifest.json`、`process.json`、`http_smoke.json`、`deployment_acceptance.json`。

服务正在运行，不要重复启动。今后在确认本服务退出且5901空闲后重启：

```bash
cd /remote-home/jinminghao/OpenWAM
bash outputs/real_robot/maniskill_continue1epoch_noguide_20872_20261109/start.sh
```

部署权重与源为硬链接，禁止原地写入safetensors。未改核心模型/训练代码，未停止其他服务或训练，未连接或移动机械臂。
本次验收仅覆盖实际模型HTTP推理及记录；真机坐标/工具点/反馈、IK碰撞、时序/视觉域和任务成功率仍需现场测试，显存竞争及记录增长边界保留。


## 2026-11-10T03:26:55.867022+00:00：恢复为GPU7完整单卡，5901

用户明确指定GPU7单卡。原5901无监听，旧服务未运行；仅TERM本轮刚启动的分卡尝试674656后，GPU7单卡新PID675539已监听0.0.0.0:5901。指定续训1epoch无Guide SHA2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7核对通过，原token/10BF16/CFG1/eager/cache关闭/EEF10/全32/原记录目录保持。3次真实HTTP回放均有限32×10、与旧分卡相同输入逐元素一致、重复一致，401/认证200/图像请求响应落盘核对通过；首次12.46秒，暖2.52秒。start.sh已备份后更新单卡重启方式。证据outputs/real_robot/maniskill_continue1epoch_noguide_20872_20261109/single_gpu7_20261110T031419Z/deployment_acceptance.json和http_acceptance.json，日志同目录server.log。未复验公网映射，未修改现场客户端或驱动，未连接或移动真机。


## 2026-11-10T08:49:26.397722+00:00：用户确认改GPU2单卡恢复5901

旧GPU7服务675539不在、5901无监听，GPU7另有进程占约40GiB，未干预。用户确认GPU2，当前模型PID714649、父退出记录器714648，0.0.0.0:5901 ready，完整单卡GPU2。原指定续训20872 SHA2ea5fdb5b9678cd8cbf3db1376b7cc9a1abf055b7dfbb74f26b3c274b01a85e7、原token/单臂stats/10BF16/CFG1/eager/无cache保持。显式min-free30GiB/max-memory30GiB/headroom2GiB，启动前后容量等待沿用原接口。3次真实HTTP32×10有限动作/两任务回放与旧GPU7原结果逐元素一致、重复一致、认证401/200及原图/请求/响应精确落盘通过，本次约1.25–1.39秒。当前start.sh已备份后更新GPU2。记录outputs/real_robot/maniskill_continue1epoch_noguide_20872_20261109/single_gpu2_20261110T084151Z/deployment_acceptance.json，日志同目录server.log。常驻父进程仅记录未来退出码/信号至exit.json，不自动重启；父本身被杀仍不能捕获。未查明旧退出原因，未复验公网/真机网络，未修改客户端或操作硬件。
