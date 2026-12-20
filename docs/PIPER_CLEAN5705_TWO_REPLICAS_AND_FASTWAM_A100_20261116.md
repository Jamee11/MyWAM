

## 2026-11-16T22:55:24.911088+00:00：Piper Clean5705双单卡部署与FastWAM单A100测速
用户授权已完成本地训练后：两个副本部署Piper Clean baseline最终5705，另卡测4DWAM FastWAM速度。当前2345空闲、其他卡训练保留。Piper最终5705实际status complete，source/header完整，部署私有目录 outputs/robotwin_eval/piper_clean_baseline5705_tworeplicas_20261116T225237Z，权重硬链接固定，config/norm/tokenizer复制，adapter仅补Piper schema且sidecar_enabled=false。GPU3/4各完整模型，端口45900–45923/45924–45947，仅loopback待SSH转发，无评估任务派发。原Eager/cache.99max3/10denoise/CFG1/sync32/EEF20/三视图384x320保持，2native fixture各重复验证有限与逐位一致后才listen。CPU加载期间每模型进程内临时显存buffer留8GiB，placement前释放，不保留额外helper上下文。实际健康和两个副本动作一致性待验，不能以进程启动称ready。
Fast测速私有目录 /remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/single_a100_speed_20261116T225421Z，GPU2、现存Joint EA20k checkpoint。直接复用原原生policy/真实Aloha raw输入/原stats和FK，无sim物理/网络，B1 BF16/384x320/CFG1/seed0/H40 qpos14/video5。固定10步做原T5未缓存、同prompt缓存、局部FFN torch.compile（reduce-overhead/fullgraph）并重复/有限/数值误差检查；5/2/1步只列速度质量权衡，不当10步同等预算。Fast当前可用训练权重是Joint full-video，不能与OpenWAM32步EEF或first-frame FastWAM语义混为相同模型。编译不改共享模型源码，现有所有train/baseline保留。测量尚未完成，不预报最快数字或控制质量。
用户末尾“然后再把”未完成，先处理已明确两项；本轮不启动远端仿真评测、未发送外部消息/数据。模型加载、compile或候选失败须如实保留日志，不拿单次min当稳态p50。不以无偏性能名义使用现有按胜负筛选诊断集。


### 2026-11-16T23:02:21.503304+00:00：Piper双模型真实就绪，Fast第一次结果与补测
Piper GPU3/4 PID3494303/3494304，原checkpoint5705两个真实native fixture各重复2次的32×20有限动作通过；两个副本逐元素完全相同，48个45900–45947 loopback端口readiness与真实chunk RPC通过。每卡临时buffer均在placement前释放，当前每模型NVML24553MiB，无额外guard占用。20次本机chunk RPC稳态p50 GPU3 .28937s、GPU4 .31276s；p90 .33125/.35715s，min .25233/.25996s，含PNG/JSON/网络loopback而无物理/camera，非跨机吞吐。服务保持等待，open_eval_tunnels.sh仅准备未执行，README_EVAL.md给48端口SSH反向转发命令；未擅自启动仿真。
Fast第一次Joint20k单A10010步：T5 uncached p50 .59694s、T5 cached .57103s，未开velocity cache；5/2/1步只测速度p50 .30705/.13391/.07714s。FFN编译首次命中默认8图重编译限制，因此没有可用compiled数字、不假称compiled。已启动补测GPU2/PID3496803，私有输出 /remote-home/jinminghao/4DWAM-EA-RSIGv3/FastWAM/evaluate_results/single_a100_speed_cache_compile_20261116T225902Z；仅该进程Dynamo缓存limit256，补同一OpenWAM DiTVelocityCache(.99/max3/同时video+action判稳/每chunk重置)、FFN编译误差与速度。另内置first-frame FastWAM prefill路径仅作速度诊断，复用Joint20k权重，不冒充独立训练的FastWAM模型或质量等价；原Joint full-video路径保留并单列。补测实际结果待完成，未改共享训练/模型默认源码。


### 2026-11-16T23:09:34.666345+00:00：测速与双模型服务实际完成
单A100/B1/BF16/CFG1/384x320，FastJoint20k原生40x14 qpos、10步T5+velocity cache(.99/max3) p50 248.76ms/p90 249.88ms（20次，实际4NFE），不加cache592.66ms；原局部FFN编译853.51ms慢于583.37ms，compiled+cache355.17ms慢于eagercache，故不选。低预算1步77.66ms无闭环验证。Firstframe分支10步332.32ms仅是Joint权重复用的不同注意力路径诊断，action最大差.937，不能当同checkpoint等价加速。Fastcache相对uncached差.02378也非严格等价；原FFN宽松数值检查不作为严格等价依据。
Piper5705服务GPU3/4、48端口全部验收ready，真实输入重复及跨副本动作exact，保持等待SSH/仿真。额外GPU5本机完整推理：uncached587.47ms/cache302.17ms，和服务动作exact；原RPC289.37/312.76ms测量时段不同，不相减推网络耗时。torch Fast2.7.0/WAM2.7.1 CUDA12.8；原生H40qpos/video5与H32EEF/video9、输入任务数量不同，不能称严格架构消融。仅本轮有限候选，不称全局最优或控制收益。测速进程完成后自动退出，GPU2/5不继续占用，服务3/4继续。最终证据docs/FASTWAM_SINGLE_A100_SPEED_AND_PIPER5705_READY_20261117.md、部署目录fastwam_comparison.json及FastWAM两个complete.json。
