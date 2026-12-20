# Attention优势前10任务：重新汇总及三组对照图


2026-11-15 UTC。只读复用11月14日已核验的15任务/150轨迹/900生成，不重跑模型，不改原结果。


## 筛选标准

以Action→当前帧的Object+Goal联合区Pointing Game命中率提升（Guide−官方C2R）排序，Clean/Randomized各占一半；每轨迹2窗口、每窗口9张map（去噪1/10/20×block7/15/23）先平均，任务均值基于10轨迹。数值同分先比较joint质量提升再按task名字排序，消除浮点尾差。第10名grab_roller和lift_pot命中提升相同，grab_roller的joint质量下降较小，按规则入选。

这是按已有attention结果事后筛选的优势子集，且父集合已按闭环优势选过；改善不能作为未见数据确认、全50任务结论或新训练收益。没有要求入选任务joint质量也领先，不能称10任务所有attention指标都胜。

|排序|任务|官方命中%|Guide命中%|提升pp|
|---|---|---|---|---|
|1|place_object_stand|7.778|21.111|+13.333|
|2|place_a2b_right|3.333|15.000|+11.667|
|3|adjust_bottle|3.889|13.889|+10.000|
|4|place_a2b_left|7.222|16.667|+9.444|
|5|rotate_qrcode|7.222|16.111|+8.889|
|6|move_playingcard_away|1.111|9.444|+8.333|
|7|place_object_scale|10.556|17.778|+7.222|
|8|move_can_pot|7.778|14.444|+6.667|
|9|open_laptop|0.556|6.111|+5.556|
|10|grab_roller|0.000|3.333|+3.333|



## 前10任务全部重算：100轨迹/200窗口每模型

每域50轨迹；全部两个域等权。summary.csv保留原15与选10的全部指标，selected_task_domain_means.csv保留逐任务/域/三个模型。

|域|模型|目标MAE↓|目标SSIM↑|目标PSNR↑|光流EPE↓|Object+Goal峰值命中%|Object+Goal joint质量%|条件富集倍数|
|---|---|---|---|---|---|---|---|---|
|all|official_c2r|19.45474|0.69270|20.38929|4.04126|4.94444|2.45594|0.93041|
|all|guided21480|14.93732|0.74468|22.75163|2.77372|13.38889|2.36123|0.84533|
|all|midtrain56892|18.24776|0.69826|21.04748|3.31142|2.44444|1.91078|0.77791|
|clean|official_c2r|19.01034|0.71987|20.23094|4.04529|6.66667|2.69723|0.94730|
|clean|guided21480|11.34249|0.80379|24.01074|2.44567|16.66667|2.67014|0.95849|
|clean|midtrain56892|22.72836|0.67943|18.95557|4.08578|2.88889|2.05417|0.80359|
|randomized|official_c2r|19.89915|0.66553|20.54764|4.03724|3.22222|2.21466|0.91352|
|randomized|guided21480|18.53214|0.68558|21.49253|3.10176|10.11111|2.05231|0.73218|
|randomized|midtrain56892|13.76716|0.71709|23.13940|2.53705|2.00000|1.76740|0.75223|



## 与原15任务比较

|范围|峰值命中率：官方→Guide%|峰值差pp|joint质量：官方→Guide%|条件富集：官方→Guide|
|---|---|---|---|---|
|original15|6.519 → 12.333|+5.815|3.1268 → 2.9094|0.92128 → 0.83365|
|selected10|4.944 → 13.389|+8.444|2.4559 → 2.3612|0.93041 → 0.84533|


峰值优势从+5.815pp扩大到+8.444pp；joint差从−0.2173pp缩小为−0.0947pp，但仍未领先。条件富集也仍低于官方。不能把筛选后更大的峰值优势解释成模型变好了。视频指标中Guide仍优于官方，但Guide自己的MAE14.5269→14.9373、SSIM.75540→.74468，换任务集合并未让这些绝对分数更好。


## 三组事后最佳案例

从选10任务的200窗口×9张Action map中保留全部候选；只选Guide峰值命中、官方未命中，且Guide同时拥有更高joint质量和条件富集的候选。以joint增量降序、富集增量次序挑三个不同任务。每一对严格同输入、同层/步、同色标、同透明度，使用原始12×10网格最近邻放大；GT框仅用于评分/展示，绿色Object、黄色Goal、白十字峰值。

最初尝试固定末步20/末tap23，未找到满足三项条件的案例，失败脚本/日志保留；最终案例显式允许9个采样层步中挑选，属于展示筛选，不代表固定末层或所有层都提高。原生MoT attention不同于Sidecar自己的grounding head，不能从某张图归因Guide机制。

### 案例1：place_object_stand / clean

源窗口 `place_object_stand_clean_3_w0`，map `s01_l07_action_to_current`。联合区峰值命中0→1；joint质量 10.226%→12.696%；条件富集 1.405×→1.579×。

![case1](../outputs/analysis/attention_top10_20261115/case1_place_object_stand_clean.png)

### 案例2：open_laptop / clean

源窗口 `open_laptop_clean_3_w1`，map `s01_l07_action_to_current`。联合区峰值命中0→1；joint质量 5.277%→7.311%；条件富集 1.664×→2.074×。

![case2](../outputs/analysis/attention_top10_20261115/case2_open_laptop_clean.png)

### 案例3：move_can_pot / randomized

源窗口 `move_can_pot_randomized_147e11280297b484c40111f6_w1`，map `s10_l07_action_to_current`。联合区峰值命中0→1；joint质量 4.933%→6.217%；条件富集 1.400×→1.599×。

![case3](../outputs/analysis/attention_top10_20261115/case3_move_can_pot_randomized.png)


## 排序敏感性

若改为直接按joint总质量增量选最优10任务，两者平均为[{'model': 'official_c2r', 'joint_mass_pct': 2.107076293394633, 'hit_pct': 5.0555555555555545}, {'model': 'guided21480', 'joint_mass_pct': 2.070121248703185, 'hit_pct': 12.611111111111112}]；仍不能得到10任务joint质量总体领先。原15任务只有move_playingcard_away和place_object_scale的双域平均joint增量为正，其他13任务为负。


## 文件与验证

三张PNG已目视检查，共享色标数值可见；所有原样本/模型保持不变。task_ranking.csv/summary.csv/selected_task_domain_means.csv/all_visual_candidates.csv/selected_cases.json和脚本保留。未计算把事后筛选当独立检验的显著性。
