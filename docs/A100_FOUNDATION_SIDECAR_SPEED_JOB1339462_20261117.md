# A100 Foundation与Sidecar速度


## 2026-11-16T18:47:10.459716+00:00：1339462 Sidecar完成后取消重复Pi05，改极限推理测速
用户明确取消1339462后续Pi05 ManiSkill（1341930已在训练），将同allocation空卡用于官方Foundation/完整Guide Sidecar/同权重Sidecar-Off速度比较。当前Clean Sidecar5189/5210更新，训练/最终保存不重启；原调用链会在final验证后进入pi05_clean_maniskill2ep_job1339462.sh。该入口增job==1339462专属分支跳到可编辑测速命令，其他job默认不变；远端必须以临时文件rename替换，保留正在执行相同脚本的1341930旧inode/偏移，不能原位改写。备份旧入口。测速命令先等待DEPLOYMENT_READY，训练结束先留空卡等待部署，不再误入Pi05。
复用现有A100 benchmark，多编译策略/文本缓存/velocity cache/1,3,5,10,20去噪，固定batch1/32动作chunk/输入、CUDA同步热身与P50/P95/min；标准10步与近似cache/少步质量未验分列，32/latency为chunk摊销动作吞吐不冒充闭环Hz。四GPU独立候选，最快完整Sidecar不允许关闭模块冒充；Foundation与Sidecar-Off分开。只测推理不写训练state，不改模型训练逻辑；性能数值待实测。


## 2026-11-16T19:10:35.345239+00:00：1339462训练完成、测速已真实GPU起测
Clean Sidecar四rank10420micro/5210更新，最终24862363126bytes结构/计数通过，原job已走inference_benchmark。重复Pi05专属guard于CST02:47:34原子替换、旧脚本inode8767778140保留于正在跑的1341930，当前同job新入口inode7406054318；不终止其他训练。新CODE来自原训练冻结openwam/configs/benchmarks，worker新协议拷贝，准备marker及weights_manifest/训练final验证均存在。8项CPU接续/预算/报表检查通过（模拟打印不当作GPU成绩）。
本轮13模型×编译候选，每9设置、每100热测，worker40min/总3h；默认旧benchmark仍20samples/20min/80min不变。实际A100-SXM4-80GB、BF16/batch1/32chunk：eager Foundation10无cache中位.747980s；完整Sidecar .839660s；同权重Sidecar-Off .741246s；默认cache完整Sidecar .347465s；完整Sidecar1步.100555s中位/.099867s单次最小，仅为当前eager初测，绝非最终最快或同等质量。Foundation与Full两fixture prompt/RGB/proprio hash完全一致，Full实际30read/30write/20guided，Foundation0调用；100热时序和P95/误差等原始数据已保存本地outputs/a100_wam_speed_job1339462/transfer/initial_eager_snapshot.json及README_INITIAL_MEASUREMENTS.md。编译等余下候选仍在进行，1步/cache近似不推断成功率、不把32倍chunkHz写成反馈Hz；编译等价检查当前沿用既有fixture0配对口径，两fixture都用于计时。
远端结果在outputs/a100_wam_speed_job1339462，最终export_inventory自动SFTP回本地同名目录，fetcher3457571，只传JSON/CSV/MD/log/txt，不传权重/state。完成后allocation仍保留至原72h截止。其他Piper及Pi05训练不动；下一步等完整grid后比较10无cache/10默认cache/最小步数分组的P50/P95/min，再形成最终速度结论。


## 2026-11-16T19:29:27.509173+00:00：编译候选初测的数值一致性边界
CST03:27测速仍running、尚未形成最终最快。Foundation native已9设置测完，10步无cache中位.372766s（eager.747980s），但同设置数值检查未通过、对eager10输出maxabs.013672；1步中位.052496s同设置检查也未过。Foundation full_default/autotune当前均未通过同设置检查；Full Sidecar eager/ffn均9/9通过。未放宽allclose阈值、不将未通过候选混入等价10步最快；原始trial仍保留，最终报告应分别呈现数值匹配最快与存在数值偏差的绝对观测速度，不据BF16偏差直接推断闭环优劣。完整Sidecar其他编译仍在进行，最终速度待全grid。


## 2026-11-16T20:32:29.894473+00:00：完整测速与Clean Sidecar回传验收
1339462测速13worker全部exit0，117种设置各100热测、11700样本，无未启动候选；63源文件SHA核验已回本地outputs/a100_wam_speed_job1339462。最终派生比较见README_FINAL_COMPARISON.md与FINAL_COMPARISON_METRICS.json，原始summary/worker文件不改。绝对最快中位：Foundation52.496ms/native/1step、完整Sidecar56.157ms/full_autotune/1step、Sidecar-Off53.350ms/native/1step，均未通过同设置eager数值检查；检查通过的任意步数最快中位分别90.968ms/100.555ms/91.835ms，均1step/eager。少步/cache闭环质量未评，不将原始最快写成等价/同成功率速度。完整表/P95/min/检查定义已记录，下一步先看同预算编译误差与配对评估，不静默放宽检查。
Clean ManiSkill最终10420及tokenizer/norm/config/contract/四rank metrics/launch/log共15源文件已SHA一致回outputs/1117-maniskill-clean-sidecar，TRANSFER_COMPLETE.json存在；用户只要最终，不再找/传已清理10000，无state、无GPU评估结论。
