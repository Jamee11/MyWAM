# π0.5 Piper5000评估快照回传

## 2026-11-13：π0.5 Piper5000评估快照回传（进行中）
用户要求从1335509回传5000及eval配套到outputs/1113-pi05-piper；源为标准OpenPI/JAX、官方pi05_base→Piper完整35任务9566train，4×16acc4/global256，两轮10974目标，EMA.999。检查原生save_state/_split_params及create_trained_policy，确认params是EMA推理权重，评估需要params/assets而非train_state。已先在远端setup_reports/exports/pi05_piper_job1335509_step5000/payload/5000硬链接固定params/assets，保护5000不被正在训练的keep1轮换清理；未暂停训练，不改保存策略。

来源66文件12,463,767,864bytes，逐文件SHA清单已生成；只复制参数、资产、PaliGemma tokenizer、训练规范、原manifest元数据、统计证明、源代码快照与依赖版本，不复制RGB数据或优化器。远端无.git，githead记unavailable，以源代码/清单hash为准。复用现成SFTP逐文件.partial续传与SHA后发布，controller3097069/downloader3097092；完成以目标transfer/status.json为准，不能把下载启动称完成。专用eval/load_policy.py复用原ArchiveDataFactory/官方policy loader，不改变模型或归一化；state/action20、三RGB、32horizon/model32padding、quantile、robotwin_endpose_reference/next_achieved_absolute_eef合同保持。

计划验证：全部SHA与OCDBT CPU真实restore，51参数数组/约3.35B、tokenizer离线与统计维度。JAX_PLATFORMS=cpu，不抢本地训练/评估GPU；GPU推理及闭环未验，完整训练state恢复不在此eval导出范围。远端原latest完整state仍由训练保留。硬链接导出在源轮换后会独占约12.4GB，用户quota峰值需保留该增量，不删除旧内容。详见outputs/1113-pi05-piper/README_EVAL.md。

## 回传与CPU检查完成

2026-11-13：源66文件12,463,767,864bytes已全部SFTP回传并逐文件SHA256一致，无.partial；保存到outputs/1113-pi05-piper，原生目录5000/params及assets、tokenizer离线缓存、normalization/来源证明、recipe与日志、数据manifest元信息、source snapshot/版本说明齐全，未传optimizer/train_state。根SHA256SUMS另加入本地README_EVAL.md与eval/load_policy.py，源文件清单仍保持原66条。

CPU实际使用本地OpenPI .venv原生restore_params完整恢复51数组、3,353,433,872参数；JAX backend=cpu，tokenizer加载与离散state token化、Piper统计20D、原数据factory训练manifest hash绑定与20D→32D/三RGB输入预处理均通过。没有启动GPU推理/闭环，没有改当前训练。transfer/verification_summary.json和cpu_validation.log为证据。此包EMA推理参数可供后续评估，不是完整训练恢复包；远端原latest状态仍由训练保存。额外CPU检查冷依赖读取较慢，结束后进程已退出，未占GPU。

同次确认1335509仍RUNNING，EndTime为北京时间2026-11-14 12:05:36，独立sleep batch在训练结束后仍保留分配直到该截止时间；节点/管理员/用户取消例外，保留期间资源仍占用。

## 2026-11-13T16:52Z：π0.5 Piper最终权重自动回传已安排

用户要求查询最终权重并回传，远端实际北京时间11-14 00:52尚未结束，约10630/10974更新，loss.0019/grad.0288有限，剩约42分钟；当时只存在10000目录、无wrapper exit.json，不能把10000叫最终。按官方0起点保存逻辑，最终目录10973对应10974次参数更新。

复用5000已验导出/续传/CPU验证流程：远端export_pi05_piper_final10973.py先等1335509原wrapper正常退出returncode0（原训练末尾wait_until_finished），才验证最终10973/_CHECKPOINT_METADATA及params目录并硬链接固定EMA参数/assets，最大等3h，不修改训练。新导出路径openpi/setup_reports/exports/pi05_piper_job1335509_step10973；最终日志/exit、contract、源码快照使用单独名字，避免覆盖5000。shared norm/tokenizer/manifest与recipe仍逐文件校验，已有本地文件hash一致则复用。原训练optimizer/state不回传。

本地controller3109342独立运行transfer/final10973/run_after_training.py，等待源清单出现后复用SFTP-34逐文件续传、SHA；参数放outputs/1113-pi05-piper/10973，5000不改。随后自动调用CPU51数组恢复/tokenizer/归一化/输入预处理验证，通过才合并根SHA256SUMS、追加README并原子发布LATEST_CHECKPOINT.json。最新状态与校验记录在transfer/final10973，不可用原5000 transfer/status complete冒充最终。

加载入口新增可选checkpoint参数/CLI --checkpoint，默认5000保持原评测兼容；mock加载自检确认默认5000与显式10973只改checkpoint路径、清单和stats相同。CPU验证脚本可选LABEL/transfer目录，默认5000不变。文件先本地再SFTP；语法检查通过，当前源及本地监督已启动等待。真实最终写出/传输/CPU校验尚待训练完成，GPU推理及闭环不在此任务验收范围。登录节点或当前机器重启可能中断后台监督，SFTP会话被关闭也需恢复；已传.partial保留，不自动删除。

### 10000权重回传完成与接续监督实证

π0.5 step10000源71文件12,463,966,838bytes已全部SHA256一致，CPU原生Orbax恢复51数组3,353,433,872参数、tokenizer、Piper20维quantile与三图输入预处理通过，路径outputs/1113-pi05-piper/10000；证据transfer/step10000/{status.json,verification_summary.json,cpu_validation.log}，默认5000不变。step控制器结束后finally会SIGCONT原final fetch轮询，继续最终10973自动导出/回传，不暂停Pi05训练。

1335509后续远端watcher582534实际持续输出WAITING_FOR_PI05_SUCCESS；北京时间01:13时Pi05约10.8K/10974、剩约21分钟，当前quota574/1024GB。部署导入检查DEPLOY_IMPORTS_OK torch2.7.1+cu128通过；两任务真实reader/解析与actuallaunch已过。接续仍GPU未验，不虚报最快速度。后续完整state与其他并行训练的写入峰值需持续观察，总quota限制未改变。
