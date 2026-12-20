# ManiSkill Hard attention qualitative cases (2026-11-16)

User requested four main-camera examples showing more task-relevant attention than baseline. Existing final RoboTwin three-case figures and case5/6 extension are tracked in ATTENTION_RANDOM_CASES_20261115.md; they are separate experiments.

The new ManiSkill pool is frozen in outputs/analysis/maniskill_attention_hard_cases_20261116/plan.json: first four outcome-selected Hard examples per task, eight tasks, 32 identical archived initial observations. The source suite was already constructed using Sidecar success and baseline18000 failure. This selection is biased and is used only for qualitative examples; current comparisons use baseline20872 and Sidecar20872, not the original mining baseline18000.

No training/model source or running services are changed. Each model uses its own native checkpoint/config/normalization, identical RGB/proprio/prompt and RNG seed42. Capture uses original native10-step schedule but records only the first denoising forward, at layers7/15/23, and stops after that complete forward. It does not generate final actions or measure rollout success. Maps are MoT action-to-current attention averaged over action queries and attention heads. The requested "head view" means the main camera, not a single attention head. Full camera inputs are retained for inference; figures crop only the main camera. Ground-truth segmentation is used only for analysis/annotations and never passed to the model.

Shared GPUs are busy. Isolated inference uses GPU0, 4.8GiB allocator budget, with one video transformer block transferred at a time; original BF16 text encoding is on CPU, with the exact same cached contexts used for both models. This is a diagnostic runtime, not a claim of numerical identity to the production GPU-text/cache/compile runtime. Recorder-on/off forward equivalence is checked on the first input. Pixel/noise/state hashes will be paired before comparison.

Status: preparation complete; real paired attention capture is running. Four favorable cases are not yet confirmed. All candidate maps and both models' scores will be retained, including unfavorable comparisons. Display uses the same normalization, smoothing, color scale and opacity for both models. No GT-dependent attention edits, map shifts or per-model display tuning.

Next: finish both captures, score native head-camera maps against object/goal regions, inspect baseline distractor cases, select up to four supported examples, export matching paper PNG/PDF/SVG with complete provenance. If four cases are not supported, report the shortfall rather than inventing examples.

## User refinements and historical search

User clarified two desired categories: (1) both models locate the task region, ours concentrates more; (2) ours locates the task region while baseline misses, prioritizing actual distractor peaks. Select two supported distinct episodes per category if available; retain full pool and report shortages. This is selection for illustrative cases, not an estimate of frequency or task success.

Display correction: user wanted a faint full-image heatmap, not stronger peak-only opacity. Shared transfer is now alpha=0.22+0.46*u^0.8 with the unchanged per-map full-grid zscore / independent-camera smoothing / u=(clip(z_smooth,0,3)/3)^1.2 / Viridis. Background remains visible at22% opacity; peak remains68%. Both models use identical transforms; new display colors do not create new metric evidence.

Historical inventory under outputs/analysis: maniskill_push_place_video_20261111 contains a real HardRandom push_cube M seed1200500100 paired rollout, baseline failure vs Sidecar success (600 vs131 steps); paired/01_push_cube_M_1200500100.mp4, baseline/01_push_cube_M_1200500100 and sidecar1epoch/01_push_cube_M_1200500100 hold corresponding main/wrist frames. It also contains HardRandom place_sphere M seed1205500000 where both fail. maniskill_rgb16k_image_audit_20261108/maniskill_hard_contact_sheet.png and maniskill_hard_timeline.png are data-view audits, not baseline/ours attention comparisons. Other denoising precision NPZs contain before/pred/after/sigma, not attention. No reusable paired ManiSkill attention arrays were found in the inspected historical ManiSkill analysis folders. The new capture must therefore provide the actual localization evidence, and rollout success cannot substitute for attention correctness.

Initial GPU0 capacity disappeared while the first model waited (no attention output yet). Stopped only this new waiting diagnostic process and its continuation, retained original logs, and restarted with adaptive selection among GPUs0–6 after CPU load; GPU7 is excluded. Existing training/services untouched. Per-process cap remains4.8GiB. Both checkpoints' full242 text-encoder tensors were verified byte-identical before sharing the CPU text context cache; see text_encoder_equality.json.

Historical frame check: the two files named0000_front_camera.png in the existing Hard push_cube rollout folders are not pixel-identical. They can illustrate separate behavior, but must not be used as matched attention inputs. The new assay explicitly uses one archived observation for both models and verifies canvas/state/noise hashes.

Both initial CPU-loading capture processes later exited with SIGTERM143 before any attention output; cause is not established, and no maps/results are claimed. Their logs/statuses are retained. Retrying with the existing loader's supported meta-shell/assign=True restoration path: isolated wrapper scopes accelerate.init_empty_weights only around architecture construction, restores the builder, then lets the native loader load every checkpoint tensor normally; reject any remaining meta parameter. This avoids allocating/initializing an extra full random model copy, without changing weights or architecture mathematics. Both checkpoints run sequentially in one process with GC between models. No core source changes. CPU-first text cache parity and recorder equivalence remain mandatory.

Category definitions are object-specific: stronger-focus examples must have both raw peaks inside the object bbox plus increased exact object-segmentation attention mass and object BoxNSS. Correction examples require baseline peak outside task object+goal boxes, ours peak inside the actual object bbox, positive AP gain and exact object-segmentation mass gain; distractor peaks prioritized. Goal-only improvement is not mislabeled as stronger object focus.

## Final capture runtime revision

CPU BF16 text encoding on this CPU was too slow. Stopped only our new text-precompute process, retaining its partial text_cache and logs. Final paired_gpu_text.log uses a new separate text_gpu_offloaded_cache: original BF16 GPU encode_text with only the active T5 block transferred at a time (token embedding/norm remain on the selected GPU), then all text weights return to CPU before policy capture. Same native text forward, same checkpoint tensors; CPU and GPU context files are never mixed. Native GPU math with exact weight transfers is used for both text and policy. Existing GPU7 and other workloads are untouched. Meta construction still uses native checkpoint assign restoration, and all parameters must be restored before capture. Earlier CPU-text descriptions above are historical attempts, not the final figure protocol.


## Completed paired results
Native GPU BF16 text encoder and policy are evaluated with block-wise CPU/GPU weight transfers to fit shared capacity. Full text-encoder checkpoint hashes agree; prompt contexts are shared. Recorder-on/off first-forward outputs are exact. No architecture/training source or running services were changed.

|Case|Category|Task|Object attention mass baseline → ours|Object BoxNSS baseline → ours|Baseline peak on distractor|Figure|
|---|---|---|---|---|---|---|
|1|stronger_object_focus|pull_cube|1.343% → 3.432%|0.442 → 4.397|False|[case1_pull_cube_hard_headview](case1_pull_cube_hard_headview.png)|
|2|stronger_object_focus|push_cube|1.228% → 2.984%|1.396 → 5.631|False|[case2_push_cube_hard_headview](case2_push_cube_hard_headview.png)|
|3|correct_target_baseline_misses|pick_cube|1.566% → 2.359%|1.785 → 5.025|False|[case3_pick_cube_hard_headview](case3_pick_cube_hard_headview.png)|
|4|correct_target_baseline_misses|pick_sphere|0.867% → 1.200%|1.877 → 3.195|False|[case4_pick_sphere_hard_headview](case4_pick_sphere_hard_headview.png)|

Actual task prompts and source IDs are saved in figure_manifest.json. Background overlay22%, peak68%. Old RoboTwin originals: papers/relac_cvpr2027/attention_paper_singlecol_20261115; full-field opacity revision including case5/6: attention_paper_headview_full_overlay_20261116.

Selected 4 cases; category counts: {'stronger_object_focus': 2, 'correct_target_baseline_misses': 2}. If a quota is unmet, this is reported rather than filled with unsupported examples.

Output and Overleaf directory: /remote-home/jinminghao/OpenWAM/outputs/analysis/maniskill_attention_hard_cases_20261116; /remote-home/jinminghao/OpenWAM/papers/relac_cvpr2027/maniskill_attention_hard_cases_20261116. No rollout or generalization improvement claimed.


## 最终交付口径（覆盖上文排查期间的暂定口径）
最终32对输入全部完成，统一使用s01_l07_action_to_current；没有将future-video与action图混作最终四例。每模型首输入record开/关输出及噪声逐元素一致，所有配对RGB/proprio/noise哈希匹配，18个上下文全部来自最终GPU BF16缓存、T5全权重相等。最终GPU1，显存峰值baseline3.862GiB/ours3.915GiB，进程正常退出。未改核心模型/训练/其他服务。
第一类不要求两模型峰值都命中物体，而是要求物体精确seg质量（全joint绝对值和主视角条件占比）及Object BoxNSS/全canvas标准化响应都提高；优先两者命中。第二类要求baseline峰值不在目标+goal框、ours峰值在物体框，且物体质量和AP提高。筛得前类18张map、后类10张map（不是episode准确率，类别也可能重叠），每类选择2个互不重复episode，共4个任务。所有原始map/未入选/无正网格无法计算AP的记录均保留。
最终选例pull_cube物体主视角占比1.343→3.432%，push_cube1.228→2.984%；pick_cube1.566→2.359%、pick_sphere0.867→1.200%，后两例bbox峰值未命中→命中。第一类分别约2.56×和2.43×，是精选单map、非任务均值。四例baseline原始峰值未落在已标注干扰物seg上；不能说这些是已证明baseline“追错另一物体”的例子。图中偏向机械臂/背景，仅证明所定义目标定位/区域响应有差异，不能由此归因闭环失败，EEF本身也可能任务相关。
全部图采用背景22%峰值68%的全图淡叠加，两模型完全一致。主相机320×256，三列仅Input/(a)OpenWAM-α/(b)SuperWAM(ours)与Object/Goal框；四张图已目视检查，PNG/PDF/SVG、源数组、指标、候选全集、脚本与路径索引均落盘；Overleaf同名目录。README明确是已outcome-selected Hard诊断集上的事后定性选例，不作总体或因果结论。
