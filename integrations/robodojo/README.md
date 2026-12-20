# Independent RoboDojo integration

Bulk dataset downloads are paused by user request. Preserve existing files and
resumable caches; do not run acquisition commands below until the format and
annotation route are confirmed. HDF5 was the initial candidate, not the final
selection. Pinned EE LeRobot v3 metadata reports the same3500 episodes/35 tasks
at65.499GB, but declares no object-state ground truth or camera calibration.
Its video alignment is not accepted: metadata contains26 view/episode windows
short by one frame; a tested head-video shard has12597 frames versus12599 state
rows. Do not silently pad or assume uniform timestamp endpoints. Camera matrices
can be numerically reproduced from native world EE and a shared fixed model in
389 checked episodes spanning35 tasks; this does not supply object ground truth
or validate all3500 compact episodes. See
`docs/ROBODOJO_DATA_AND_REPLAY_READINESS.md` for current evidence.
An offline run of the existing generic v3 cumulative-offset helper also places
470 unique episodes at a different start from the released video timestamps
(up to2 frames). This is a compatibility finding, not a claim that470 videos
were decoded. This integration's current HDF5 reader does not use that path;
do not reuse generic cumulative state-length offsets for these compact videos.

Mirror address and proxy routing are separate. Task download/metadata entry
points now remove all six HTTP/HTTPS/ALL proxy variables before client creation;
runtime wrappers do the same for their subprocesses. This changes only these
task processes, not the user's global proxy settings. No bulk acquisition has resumed.

Scope: **all 35 released simulation training tasks, 3500 episodes in one complete format** at
dataset revision `1127bda94f172d757386945af3eb3a6754d1a4e6`.
The task catalog is distinct from the simulator's evaluation task inventory.
Current pinned HDF5 size is 1,836,760,238,434 bytes; previews add 14,437,117,183 bytes.
The website's approximate 523 GB is not the size of this revision.

No shared OpenWAM implementation is modified by this integration. The ignored
`env/` prefix and `RoboDojo/` checkout hold runtime dependencies and official code.
See `docs/ROBODOJO_SETUP_AND_ANALYSIS.md` for evidence and unresolved work.

## Downloads and environment

From the OpenWAM root, using the existing `.venv` only for download dependencies:

```bash
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy ROBODOJO_DOWNLOAD_WORKERS=4 .venv/bin/python integrations/robodojo/download.py data
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy ROBODOJO_DOWNLOAD_WORKERS=8 .venv/bin/python integrations/robodojo/download.py assets
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy .venv/bin/python integrations/robodojo/download.py model
bash integrations/robodojo/setup_runtime.sh
```

Do not start duplicate workers if existing download/install processes are alive.
Downloads use hf-mirror, pinned revisions, resumable caches, size and LFS SHA256
verification. Completed downloads are reflected in each destination manifest.
Runtime setup reuses official installer functions within the local environment;
individual stages can be passed as `base_deps`, `isaacsim`, `isaaclab`, `curobo`.
All released assets and checkpoint files have been verified; robot asset paths
were generated with the official utility. Do not repeat completed acquisition.

This host is Ubuntu20.04/glibc2.31. IsaacSim5.1 needs glibc>=2.35, so use
the verified local Ubuntu22 userspace for simulator installation/execution:

```bash
bash integrations/robodojo/run_rootfs.sh /bin/bash integrations/robodojo/setup_runtime.sh isaacsim
bash integrations/robodojo/run_rootfs.sh /bin/bash integrations/robodojo/setup_runtime.sh isaaclab curobo
```

Do not run concurrent pip installers against `env/`. The `rootfs/` and locally
extracted `runtime_tools/` preserve host system libraries. CUDA initialization
inside this userspace passed. Actual X5 CuRobo CUDA forward kinematics,
three local IK goals, known-cube RGB-D rendering and a 200-step official X5
actuator response have passed. One official stack_blocks/layout0 rollout with
the real checkpoint completed 550 control steps and exited normally: task
success 0/1, score 15/100. Three final videos each fully decode to 551 frames
at 640x480/25Hz. Broader task coverage/SR and four private-environment package
constraint conflicts remain unresolved.
For Kit execution use `run_direct_loader.sh`, which combines the private newer
glibc with the host's existing canonical NVIDIA driver aliases. The copied
driver aliases in the proot runtime are not accepted for rendering.
The direct loader selects the current host NVIDIA Vulkan ICD for its child;
the stale distro ICD otherwise duplicates GPU enumeration. The official eval
wrapper also disables multi-GPU rendering. Host driver/config files are untouched.

## Read and audit

`source.CurrentReleaseDataset` is an opt-in subclass of the existing reader,
using the pinned official marker-aware RGB decoder. Sampling, coordinate
conversion, normalization, achieved-state targets and masks remain inherited.
`source.annotation_frame` exposes original native `state` and `action` plus RGB,
intrinsics and camera-to-world matrices without shifting or adding TCP offsets.

```bash
.venv/bin/python integrations/robodojo/task_catalog.py --output outputs/robodojo_setup/task_catalog.json
.venv/bin/python integrations/robodojo/audit_corpus.py --output outputs/robodojo_setup/full_corpus_coverage.json
```

Coverage counts are not proof of semantic label correctness. The report includes
every expected HDF5 and never treats the synthetic smoke fixture as real data.

## Annotation conversion

Official HDF5 has no object pose, identity, contact or segmentation labels.
Actual recovered/reviewed annotations are required before this conversion:

```bash
.venv/bin/python integrations/robodojo/prepare_labels.py \
  --episode datasets/robodojo/data/RoboDojo/TASK/arx_x5/data/episode_0000000.hdf5 \
  --oracle /path/to/recovered_oracle.npz --review /path/to/review.json \
  --output datasets/robodojo_annotations/TASK/arx_x5/episode_0000000.npz
```

The oracle uses the fields and shapes of existing `targets_from_oracle` in
`openwam/dataloader/ea_rsig_lite.py`. EE poses must match original observed world
link6 poses in wxyz order. Do not apply RoboTwin's 0.12 m TCP offset. Review JSON
requires `source_sha256`, `oracle_sha256`, `accepted: true`, and
`endpoint: "link6_world_wxyz"`. Acceptance must follow actual annotation review.
The distinct output contract is `robodojo_ea_rsig130_link6_v1`, with 8/16/32-frame
plan horizons; it is not an existing RoboTwin training manifest.

`geometry.py` supplies projection and triangulation for reviewed correspondences.
Two manually selected real-image landmarks support the camera axis convention;
this does not establish full object poses or contact. The synthetic converter
check validates arithmetic and masks only. Complete real annotation acquisition,
training integration and actual simulator/checkpoint evaluation remain unfinished.

`annotated_dataset.AnnotatedDataset(source_dataset, label_root)` attaches reviewed
sidecars to an explicit `CurrentReleaseDataset`, emitting existing Sidecar EA
fields with link6 world-frame 10-D context per arm. Synthetic sample wiring is
verified; real annotation acquisition and complete training registration remain
unverified. Missing annotation files raise rather than silently disabling labels.

For visual proposals, download the pinned detector with `download.py grounding`,
then use `propose_boxes.py --episode PATH --text 'a block.' --output FRESH_DIR`.
This produces reviewable 2D boxes, not accepted identities, poses or contacts.

`track_masks.py` propagates explicitly reviewed visible seeds with the pinned SAM2
model (`download.py tracking`). `extract_depth_tracks.py` can range-read only an
aligned episode from the official depth release as annotation evidence, caching
frames and masked surface clouds under a separate auxiliary directory. It checks
source/calibration/JPEG alignment and does not download a second full corpus.
Surface points and model confidence are not accepted object poses or contacts.

### Explicit X5 TCP annotation endpoint

The original `link6_world_wxyz` annotation contract above remains available.
For interaction geometry at the X5 gripper center, review JSON may explicitly
select `endpoint: "tcp145_world_wxyz"`: the pinned official X5 robot config
sets `gripper_bias: 0.145`, along local X. Oracle EE positions must then agree
with observed link6 positions plus rotated `[0.145, 0, 0]`; orientation stays
unchanged. Conversion emits `robodojo_ea_rsig130_tcp145_v1` and records the offset.
Saved `eef_pose_world_wxyz` remains native link6, while `effectors` is TCP context.
Original action targets, proprioception and normalization remain unchanged.

Use `AnnotatedDataset(source_dataset, label_root, endpoint="tcp145_world_wxyz")`
and audit with `audit_corpus.py --endpoint tcp145_world_wxyz --output PATH`.
Both require matching explicit contracts; they do not mix link6 and TCP labels.
Synthetic geometry checks passed; real object pose/role/plan annotations still
require independent validation before training. Unknown contact can be excluded
with binary `track_contact_valid` instead of being labeled as negative contact.

`estimate_rgbd_motion.py --episode PATH --tracks TRACK_DIR --depth DEPTH_CACHE_DIR
--output FRESH_JSON` tests adjacent-frame optical-flow features with calibrated
metric depth and robust rigid fitting. Relative motion proposals do not resolve
absolute object axes, semantic roles or contact and are not training labels.

For objects entering a wrist view after frame0, seed JSON may include
`"frame_indices": {"cam_left_wrist": 194}`. Points for that camera refer to the
explicit frame; SAM2 propagates both forward and backward over the source
timeline. Review propagated masks before using them as annotation evidence.

`reproject_cached_depth.py --episode PATH --tracks REVISED_TRACKS --depth-cache
ORIGINAL_CACHE --output FRESH_DIR` rebuilds observed clouds for revised or
partial-camera tracks, reusing hash-checked depth without network access. It
preserves original cache/provenance and records each new input mask hash.

`build_oracle_proposal.py --episode PATH --poses POSE_JSON --spec ROLE_JSON
--output FRESH_DIR` assembles diagnostic130-D labels from explicit per-object
pose records and arm/object/goal intervals. Spec records source and pose hashes,
endpoint, role intervals `[start,end)`, and camera track directories/hashes.
Missing goals/contact remain masked. Output `review_pending.json` always has
`accepted: false`; independent review and `prepare_labels.py` are required before
training. Proposal generation does not certify object identity or pose accuracy.

`corpus_dataset.build_full_dataset(data_root, label_root, normalization_stats_path,
endpoint="tcp145_world_wxyz")` is the independent full-corpus reader entry point.
It requires all35 tasks/3500 pinned episodes and matching annotations, then
concatenates the unchanged source sampling with reviewed EA fields and released
all-task normalization. Incomplete corpora raise; it never chooses only available
tasks. Full construction/training remains pending actual data/label completion.

After installation completes, finite native rendering can be checked with:

```bash
env -u CUDA_VISIBLE_DEVICES OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1 \
  bash integrations/robodojo/run_direct_loader.sh -u \
  integrations/robodojo/runtime_render_smoke.py --device cuda:0 \
  --extension-folder "$PWD/integrations/robodojo/runtime_extensions" \
  --output outputs/robodojo_setup/native_render_FRESH
```

This checks RGB-D rendering of known built-in cube geometry and calibration.
It does not certify robot physics, benchmark success or recovered source poses.
Do not overlap the runtime check with dependency installation or occupied GPUs.
The current Fabric path requires native CUDA index 0; remapping with
`CUDA_VISIBLE_DEVICES` caused Kit CUDA/Vulkan device mismatch on this host.
Use a fresh output directory and inspect `result.json` and `failure.json`;
Kit can exit 0 after interruption, which alone does not prove success.
If needed, SIGUSR1 on this probe prints its current Python stack to the log.

The separate `runtime_robot_smoke.py --output FRESH_DIR`, launched through the
same direct loader and EULA environment, tests the unchanged official X5 USD
and actuator configuration over 200 physics steps. Its result does not certify
tabletop contacts, dual-arm planning or policy task success. Evidence for the
completed checks is in `outputs/robodojo_setup/native_render_gpu0_camera_reset/`
and `outputs/robodojo_setup/native_x5_physics/`.

`official_policy_server.py --port PORT --output FRESH_DIR` serves the actual
checkpoint through the pinned official localhost-only WebSocket server, reusing
the tested CPU-load/T5 placement. Expose two available policy/text GPUs. The
main `.venv` needs the official WS codec dependency `msgpack_numpy`; this host
reused its unchanged pure-Python module and metadata from the isolated env in
`outputs/robodojo_setup/policy_runtime_deps/` via process-local `PYTHONPATH`
(source hash recorded there), without installing into the baseline environment.
Wait for actual `ready.json` and official client HELLO/reset before evaluation.

`bash integrations/robodojo/run_official_eval.sh TASK PORT FRESH_RUN_ID 1`
invokes the unchanged official evaluator for one environment/episode by default.
The accepted functional run is `independent_envcheck_20261105_single_icd`;
the previous interrupted 57-step configuration diagnostic is excluded from results.
See `docs/ROBODOJO_DATA_AND_REPLAY_READINESS.md` for the remaining data/label decision.
