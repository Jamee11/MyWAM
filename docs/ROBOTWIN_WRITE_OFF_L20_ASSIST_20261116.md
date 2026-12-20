# 深层Write-Off：L20＋4090联合仿真补速

2026-11-16T07:34:18.971076+00:00 用户授权用L20剩余空间增加仿真。L20 GPU0/2/3/4/5可用约17/10/6/22/20GiB，GPU7不碰。无需新模型，复用原GPU5/6已验收Grounding15000服务；32个独立策略会话分成4090前20、L20后12，运行中4090端口与L20完全不交叉，避免跨worker reset/action queue污染。现有4090 scheduler/rollout保持不中断，仅替换父run生命周期watcher避免它把32端口每20秒重新全部交还4090。

L20私有scheduler PID2573756；GPU0/2/3/4/5按容量派发，最多12路会话、每卡4路、5632MiB预算，GPU1/6/7不新增仿真。实查已发起11路（4卡4、5卡3、0卡2、2卡1、3卡1），正在真实官方环境初始化；不是仅显存占位。lifecycle supervisor2573962，正常结束后移交全部32端口回原队列、原完整报告完成才按原PID/startticks释放自有服务和隧道。

## 分片与协议

选择原队列末端20任务、Clean/Random各30，共1200条；每条件三10分片原样搬运，只取从未启动、无carried结果的queued分片。列表：place_container_plate, place_dual_shoes, place_empty_cup, place_fan, place_mouse_pad, place_object_scale, place_object_stand, place_phone_stand, place_shoe, press_stapler, put_object_cabinet, rotate_qrcode, scan_object, shake_bottle_horizontally, shake_bottle, stack_blocks_two, stack_bowls_three, stack_bowls_two, stamp_seal, turn_switch。所有manifest/专家可行seed/固定unseen语言来自原100份，当前episode编号不重排，原真实已完成结果不修改。

原official RoboTwin checkout/资产、RT、scene_fixed_v1、相机、动作/成功预算、EEF、32动作执行/10去噪、Eager cache.99/3、Guide.5/mix.5、无视频、chunk通信/skip无用渲染路径均保持。仅仿真硬件增加L20，不声称不同GPU渲染逐像素或物理轨迹逐位一致；source_attempts和render_affinity必须保留实际L20硬件来源，解释小差异需考虑该范围，不能把该深层混合硬件结果当单一GPU bitwise控制。

## 结果交接与去重

独立l20_assist/schedule.py复用原原生scheduler与原run_manifest快照，每完成10条先做原manifest hash/连续episode/seed/语言/日志/成功数验收，随后发布handoff/{domain}/{task}/shardN/result.json并附execution_host=L20、源attempts。原父run私有run_manifest.py增加早期导入：遇已分配给L20的同hash/模式/范围，等待已验收真实结果，逐条再次核对seed/指令/成功数后导入，保留源SHA和实际GPU证据，输出原标准RESULT行；不在4090再重复推理该分片。不是按历史成功率填补新实验。

交接CPU验收复用真实既有10条deep-off日志：逐条动作评测结果、seed、指令和成功标记完全相同，结果行数10、source provenance一致。没有重训、改权重、改原任务成功/专家协议。最初等待GPU初始化时不得称新L20已完成rollout。

父report.py仅增只读叠加真实L20分片：同task/domain/kind/start唯一键，原main已complete优先，不重复加总；原父controller最终仍需导入所有外部分片并通过原完整检查才宣布final.complete。父旧report/runner快照保存在l20_assist；仅重启reporter2573753，未重启4090 scheduler或运行中worker。失败耗尽时L20发布fallback，原生4090可接回；正常结果/失败日志都保留。

输出仍为父comparison.json/final_results.json和原报告；辅助实际状态为l20_assist/state.json，额外handoff保存每10条真实结果，render_affinity记录CUDA/render PCI正确。原模型/训练/共享默认评测入口均不修改。后续跟踪总吞吐与OOM/renderer异常，实际GPU验收与已启动数量分开报告。

实际启动验收更新：11路均已生成render_affinity.json，CUDA与SAPIEN实际PCI对应正确，均已连接各自WebSocket模型端口并显示Server healthy；无启动错误。startup_affinity_acceptance.json留证。此为真实渲染/连接验收，不等于已有11条完整rollout。
