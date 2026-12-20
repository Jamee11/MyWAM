# A100 WAM speed interpretation audit (2026-11-16)

Final result sources are outputs/a100_wam_speed_job1339462/README_FINAL_COMPARISON.md, summary.json, worker/result.json, weights_manifest.json and code_provenance.json. Current scripts/benchmark_sidecar_a100.py SHA matches the recorded worker SHA. Independently recomputed all117 medians and P95s from100 hot samples each:11700 timings, all match. No new GPU experiment or core code/config change.

## Scope and model identities

One A100-SXM4-80GB per inference, BF16, batch1,32-action chunk. Four GPUs search candidates independently; latency is not four-GPU distributed inference. Two fixed ManiSkill archive TRAIN observations (pull orange cube / push blue cube), fixedseed42, alternating50 hot calls each. These are archived simulation training observations, not the uploaded real-robot image cases from the earlier discussion. Only two checkpoints: original Foundation154000 and new Clean Guide Sidecar10420; Sidecar-Off disables the latter's module, not an independently trained baseline. Foundation uses the same ManiSkill normalization adapter; weights unchanged.

Full Sidecar really retains taps7/15/23 and Guide strength0.5: first10-step no-cache probe read30/write30/guided20. Sidecar-Off probe all0. New10420 is not the earlier20872 real-robot model or RoboTwin21480.

Timing includes engine.generate: RGB input VAE encoding, text when uncached, latent denoising and CPU actions. decode_video=False: future-video decoding is not measured. Camera IO, JPEG/PNG decoding, network, control and model loading are excluded. All table entries below have TEXT embedding cache ON. "No cache" in the headline means velocity/DiT cache OFF only. Two extra calls are discarded, then100 calls timed with CUDA synchronization before/after. The separate cold call is after prior reference generations and is not model startup latency.

## Results (milliseconds)

|Setting, text cache ON|Foundation median|Full median|Full P95|Same-setting numerical check|
|---|---:|---:|---:|---|
|10-step eager, DiT cache OFF|747.980|839.660|851.450|True|
|10-step eager, default DiT cache|311.670|347.465|357.802|True|
|5-step eager, default DiT cache|166.075|184.715|186.627|True|
|3-step eager, default DiT cache|161.891|184.315|186.031|True|
|1-step eager|90.968|100.555|101.164|True|
|10-step full_autotune, default DiT cache|169.011|173.970|174.683|False|
|1-step full_autotune|54.400|56.157|56.253|False|

## Interpretation

Same-eager structural control: Sidecar-Off741.246ms → Full839.660ms, +98.415ms/+13.277%. With default velocity cache:310.635→347.465ms, +36.830ms/+11.857%. Against Foundation: +12.257% without velocity cache, +11.485% with it. Thus the incremental module cost is modest in this tested path; most inference time remains common to the backbone/runtime. Eager peak allocated memory is about23.42GiB without the module vs23.47GiB Full; this is not a CUDA reserved-memory/graph-pool bound.

Default cache .99/max_skips3 reduces Full median839.660→347.465ms (2.417×,58.619% reduction). The reported final request skips6/10 denoising evaluations, leaving4 full forwards; this is an approximate integration strategy, not a cost-free exact cache.5-step skips3 and3-step skips1, both leaving2 forwards, explaining184.715 vs184.315ms;3 steps offer little speed advantage here.1-step100.555ms is9.945 chunks/s, not proven quality-equivalent to10 steps. More aggressive10-step cache .95/.90 gives265.165/186.317ms but larger mixed-component deviations from eager10 (0.050781/0.089844 versus0.007812 default). Mixed EEF position/rotation/gripper components cannot be interpreted directly as millimeters.

Partial compilation gave no median improvement: Full10/no-cache eager839.660, ffn845.685, sidecar847.088ms; default-cache347.465,348.994,351.639ms. Whole-forward compilation has substantial headroom: full_autotune401.189ms without velocity cache /173.970ms with it, roughly2× faster, but same-setting numerical checks FAIL. Full_autotune1-step56.157ms (P9556.253) is a real measured fast candidate, not an accepted equivalent acceleration or verified task-quality result. Global fastest Foundation is native1-step52.496ms, also failing numerical checks. Nonpassing does not prove worse task success; it needs evaluation.

The native Sidecar-Off10/no-cache373.349ms passes the current tolerance check, but comparing that compiled path to Full eager839.660ms confounds compiler support with module cost. Use same-eager numbers for structural overhead. Partial/whole compilation needs separate matched-strategy reporting.

## Numerical-check limits and deployment implications

compile_equivalence_passed compares each candidate to EAGER WITH THE SAME step/cache configuration, atol0.005/rtol0.01, only fixture0 (51 repeats including one discarded timing call); fixture1 is timed and checked for finite shape, not compared to its own reference. True does not imply bitwise identity, equivalence to uncached10, success-rate preservation or broad-input coverage. A1-step eager pass largely establishes repeatability of its own budget. With full_forward .007812 mixed max difference, a failure may come from a small near-zero component even when the maximum equals another passing row; the stored maximum alone does not identify violating joints/components.

For practical planning: default-cache Full is2.878 new chunks/s;32/latency≈92.10 action positions/s is amortized chunk throughput, not92Hz visual feedback. If controlling at20Hz and executing32 actions, the predicted horizon is1.6s, so overlapping inference can in principle fit347ms within that horizon, subject to actual communication/control latency. If replanning every8 executed actions (0.4s), P95358ms leaves only42ms for excluded overhead. No20Hz fresh-observation policy result is established.

Hot P95 is stable for the tested fixed inputs (Full10 default cache357.802 versus median347.465ms). Whole-forward first compiled call can be expensive: full_default100.316s, full_autotune411.112s for the first10/no-cache setting, after model loading; neither is a deployment startup guarantee and both are excluded from hot results. Disabling prompt cache with default10-step velocity cache adds about58.4ms (347.465→405.864ms).

Next: retain10/no-velocity-cache as the quality reference; pair it with default-cache10 on fresh fixed episodes. Separately measure same-budget compiled-vs-eager errors by XYZ/SO(3)/gripper and both fixtures, followed by paired closed-loop outcomes. Then evaluate5/1-step tradeoffs;3-step is low priority given no current latency benefit over5. Do not relax tolerances silently, change deployment or claim retained success without these results.
