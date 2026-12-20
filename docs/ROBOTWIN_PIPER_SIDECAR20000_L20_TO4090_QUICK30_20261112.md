# Piper Sidecar20000：L20模型＋4090双域30条速测

2026-11-12T19:05:27.351893+00:00：用户要求检查显存并追加同Piper训练目录Sidecar20000，在L20部署、4090仿真。source文件存在；不替换运行中的Sidecar16000本机速测。

源权重：outputs/piper_sidecar/midtrain_patchwam_2epochs_20261102T101245Z/runs/2026-11-02_10-18-00/checkpoint_step_20000.safetensors。20000 microsteps=10000 optimizer，约1.82 Piper epoch，最终21952=2epoch。原完整Sidecar+PatchWAM，中间checkpoint，Grounding Guide默认关闭；本次不新增开关/干预。

33任务双域各30，共1980。与16000速测同task set/Full10/Eager/cache.99max3/sync32/CFG1/384×320三视图/EEF20→80、权重自己的归一化及tokenizer，官方expert过滤/RT/成功/预算、不存视频。fixed_v1同当前标准；Piper旧35排除两个初始化/专家阻塞任务，不能称完整35。L20与4090可执行同协议，但不保证渲染/专家accepted seed/指令/RNG逐bit同输入，16k/20k比较需记录硬件差异。

L20 GPU3完整单卡部署：当前闲置Baseline10976服务先保留显存；确认其全66条件6600条及独立audit passed。新20k先CPU完整恢复参数并写marker，之后只TERM已归属的旧Baseline模型，再把20k放GPU3，避免CPU预加载期间先释放显存被其他作业占走。原Baseline日志/完整成绩不改，16000 GPU4/T5GPU2/本机sim及用户GPU7不动。

24独立64100–64123端口；Piper native2fixtures重复/有限动作、完整Sidecar及Guide关闭检查通过后建反向SSH隧道，4090逐端口ping通过再启动动态24worker。候选GPU0–7，实际空闲>=6144MiB、启动预留180秒、每卡最多3sim；不因后台其他作业占卡而停止未知进程，不承诺24路全能放下。只恢复错误前有效episode、原生30指令池/seed协议保持。

目录：outputs/robotwin_eval/piper_sidecar20000_l20_to4090_33tasks30_20261112。状态status.json，CPU marker cpu_checkpoint_loaded.json，GPU交接gpu_handover_ready.json，模型replica0/server.log，验收eager_validation/result.json及sidecar_validation.json，最终eval/state.json/summary.json。

当前启动后台CPU预载，未有模型就绪/仿真成绩；后续必须以真实验证和推进为准。权重硬链接、config/stats/contract/tokenizer原样复用，SHA后台记录；不下载大文件、不改共享训练/模型/Aloha/Piper默认入口。


## 实际启动

2026-11-12T19:11:24.080149+00:00：sourceSHA 52e6d1d03a62ddacb62694387abd91bb1c232f77ee3c2efc706e0582c4623de0。新CPU权重先完整恢复，之后仅释放已结束Baseline10976自有GPU3模型，交接证据gpu_handover_ready.json及旧run/model_released_for_piper20000.json。GPU3完整单卡模型实际加载成功，两native fixture重复/有限动作、完整Sidecar/Guide关闭检查通过；641xx24端口及跨机ping通过。19:10:45UTC远端评测实际启动，首8路（4090 GPU2/3/4/6各2），继续动态按空闲显存补位。当前刚初始化，无正式成功率；不把模型fixture当episode成功。原16000本机速测仍running未停止。


2026-11-13全33任务双域30完成并独立复核通过：1756/1980=88.6869%，Clean886/990=89.4949%、Random870/990=87.8788%。用户新Baseline10000将于CPU预载成功后接替该已结束GPU3服务；原成绩不改。
