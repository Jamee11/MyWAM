# Latest single-arm push cube uploads (2026-11-16 UTC)

Source: outputs/real_robot/maniskill_original1epoch20872_split7_0_20261112T072126Z/inference_records/. Latest5 push requests received16:30:17,16:31:18,16:33:36,16:34:10,16:34:58 UTC onNov16 (Beijing Nov17 00:30:17 through00:34:58). Directory names record receipt time, not independently verified camera/execution time. Each response checkpoint identity matches original Sidecar20872 SHA62d66aea890035c98acd20728f6ff134e9bd6ea0368c8bd460f3934cfefc8eb8.

All5 front/wrist pairs are copied byte-for-byte into saved/, with source paths/SHA256 in saved_manifest.json. Three named aliases: push_initial (16:30:17), push_failure_candidate (16:33:36, fingers off-center beside cube), push_successful_push_candidate (16:34:58, cube nearer target-paper side / pushing-progress state). These are visible-state labels, not independently verified episode outcomes. The last frame does not show the cube clearly inside the bullseye; do not claim confirmed goal-reaching success from it. A low/off-center frame may be intermediate, so no task failure rate is inferred. The user requested initial/failure/success pictures; retain this qualification rather than inventing an outcome.

The comparison adds English labels outside original256×256 front images. Original uploads are unchanged; full-resolution copies and all wrist images remain. No image enhancement, model inference or robot command was performed.

## Exact selected record IDs
- push_initial: 20261116T163017Z_ac524dc6817a4b9ba27e14b4af16ffa6, 2026-11-17T00:30:17+08:00; Cube is outside the target paper, with raised fingers.
- push_failure_candidate: 20261116T163336Z_994a5d8518c84021916737bff91aa171, 2026-11-17T00:33:36+08:00; Fingers are beside the cube rather than centered behind it; visible off-center/uncompleted state, not a verified terminal failure.
- push_successful_push_candidate: 20261116T163458Z_064c50fa21b34a8ba96d452383ae3a77, 2026-11-17T00:34:58+08:00; Cube is nearer the target-paper side and in front of the fingers; positive pushing-progress candidate, not proven arrival inside the bullseye.

Next: use the experiment label or terminal video for definitive target-reaching success/failure.


## Newest user-labeled failure saved
User explicitly identified the newest push case as failure. Received 2026-11-16T16:41:50+00:00 / Beijing 2026-11-17T00:41:50+08:00, record 20261116T164150Z_b8ab8af3c3354cea9034d63dc701d7cc. Main camera shows fingers ahead/right of cube, cube still outside target rings; main/wrist images were inspected. Saved byte-identical original front/wrist images and SHA/source provenance to /remote-home/jinminghao/OpenWAM/outputs/analysis/maniskill_latest_push_states_20261116/failure_20261116T164150Z_b8ab8af3c3354cea9034d63dc701d7cc. Previous selections preserved; no robot/model action or source changes. Label provenance is user report plus visible frame, not an automatically measured success flag.
