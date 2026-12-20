

## 2026-11-12T19:32:26.954973+00:00: Piper midtrain Sidecar 1epoch预载与GPU6/7释放
用户授权替换本地排队Pi05为midtrain56892初始化的Sidecar完整Piper训练1epoch，PatchWAM和Grounding Guide开启；9566轨迹35任务1404781窗口，perGPU32×4×acc2=256，5488optimizer updates/10976微步。权重初始化而非恢复旧优化器，不重复2K WAM延迟更新。沿用梯度平均修复，5000更新保存权重及完整state、保留最近1份，最终另存权重。配置configs/train_piper_midtrain_grounded_patchwam_1epoch.yaml；独立输出/remote-home/jinminghao/OpenWAM/outputs/piper_sidecar/midtrain_grounded_patchwam_1epoch_20261112T192324Z。
最新用户要求优先让其他训练完成，因此已释放旧guard在GPU6/7各15487860736字节，并停止旧guard2784736；替代guard只在GPU4/5预留、6/7预留0，实测空闲约15209/15213MiB，未停止其他作业。新controller 2935461仅先CPU构建/权重和数据索引加载，Accelerator可能产生少量CUDA通信上下文；CPU ready后仍等95秒通知及全部四卡容量足够才搬模型上GPU。尚无真实optimizer update，不承诺无等待或独占。
源权重header/长度、norm一致及base/clutter真实样本PatchWAM已核查；3项监督流程mock测试另有test_queue.py。不改模型/数据数学。既有跨实验初始化、增强、GAS及少量CUDA上下文/显存竞争风险保留，启动不等于性能收益。


## 2026-11-13T02:52:26.499677+00:00：本地Piper改为无GPU预留等待
用户要求释放剩余两卡占用并等四卡空闲再启动。已只停止本run CPU预载torchrun/各rank及自有guard，释放GPU4/5预留和四卡CUDA上下文，保留源码、配置、日志与CPU页缓存，不影响其他进程。监督3018433仅CPU轮询GPU4–7，每卡空闲≥78000MiB才发起下次独立attempt；不再预留/抢占显存，训练配方与数据不改。此前预载optimizer0，不丢训练进度。此策略可能在加载期间被其他作业先用卡，无法保证独占或零启动等待，正式训练待验。
