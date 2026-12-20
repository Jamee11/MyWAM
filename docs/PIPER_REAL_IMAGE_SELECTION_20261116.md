# Piper real-image selection (2026-11-16)

Source primary directory: outputs/real_robot/piper21200_grounding_guide_flask/inference_records. Names are random UUID4 values, not timestamps. Sort record_meta.json received_unix_ns, not directory names or modification times. All349 request directories are indexed in piper21200_all_records_chronological.csv. UTC and Beijing UTC+8 are provided. No source images, folders or metadata were modified. Every selected front/left/right copy is byte-identical with SHA256 in selected_frames.json.

Bell:56 prompt-matched records,47 at640×480 and9 at320×240. Visual inspection identifies later9 as simulation/diagnostic input images; four earlier640×480 records show bowls instead of a bell and are not used. Selected initial plus4 main-camera candidates, with wrist images retained. Aligned/offcenter labels describe visible image alignment only. There is no audio, force/contact trace or verified per-trial success label here. Inference requests save pre-prediction observations, not guaranteed post-execution terminal frames; a separated view may be approach or withdrawal. Do not turn these candidate labels into confirmed hit/miss trials or a success rate.

Bowl/plate primary21200:61 matching records,52 real-photo-size and9 visually identified simulation/diagnostic images. Initial and visibly uncompleted placement states were found; no unambiguous bowl-resting-in-plate success terminal image was found in the21200 set. Supplemental21952 pool has51 plate-matched records, inspected separately. bowl21952_placed_candidate shows the bowl inside the plate in front and wrist views and must remain labeled checkpoint21952. It is a placement-state success candidate, not independently verified release/terminal success. No21952 image is attributed to21200. The two old-model candidate snapshots are from a different day/checkpoint; the bundle is not a single continuous trial.

Use original PNGs for paper selection. Overviews add labels outside the images and do not alter image content. Images from separate bursts/trials are not claimed to be one trajectory. No model inference or robot command was issued for this search.

## Selected files
- bell_initial: 217b8750cc3f40fb91016181ff565fdb, 2026-11-11T21:41:13.599359+08:00; Initial visible bell scene; no contact outcome label.
- bell_aligned_candidate_1: e1eb1ba22c1346509074a063b6ef7bde, 2026-11-11T21:46:40.412088+08:00; Wrist view places bell top closer to the finger tips; visual alignment candidate only, not verified ringing.
- bell_aligned_candidate_2: 20589537c2004a6f8f3198416ef15ed4, 2026-11-11T23:12:44.012250+08:00; Bell top and fingers approximately aligned in the wrist view; contact/sound unverified.
- bell_offcenter_candidate_1: 25973458c485499d807fe74a31ce7631, 2026-11-11T21:48:09.507116+08:00; Clear image-plane separation between wrist finger tips and bell button; phase/outcome unverified.
- bell_offcenter_candidate_2: d6fe3c8fd4be43bc8f736a8de07f2104, 2026-11-11T21:48:54.012166+08:00; Bell button remains offset from visible finger tips in wrist view; phase/outcome unverified.
- bowl21200_initial: 7bc9bb22f4ab4edb898aac320d7e6d9d, 2026-11-11T21:28:26.931920+08:00; Bowl and plate separated, arm at initial pose.
- bowl21200_uncompleted_candidate: 56b673100fc746f1842e30eb98f03af5, 2026-11-11T21:29:32.833007+08:00; Arm over plate while bowl remains outside; visible uncompleted state, not an episode outcome label.
- bowl21200_wrong_object_candidate: fae265d0c38347bd8ac11a0e79b5a101, 2026-11-11T21:37:53.403382+08:00; Arm above plate while intended gray bowl remains on its right; target/approach error candidate, not certified final failure.
- bowl21952_initial: 9130af2e8d694f3d9f2f0be231e9fd45, 2026-11-06T21:09:56.256095+08:00; Older checkpoint: bowl outside plate before this placement sequence.
- bowl21952_placed_candidate: 4876a31fb7744bfb8902a68a86ac5445, 2026-11-06T21:10:48.444452+08:00; Older checkpoint: bowl visibly inside plate in front and wrist views. Placement-state success candidate; release/terminal success not independently verified.
- bowl21952_uncompleted_candidate: 1f5eb85e1cd54a7ea3cc1767ad077482, 2026-11-06T21:09:25.281299+08:00; Older checkpoint: bowl remains outside plate while arm is over plate; not a verified episode outcome.

Next: cross-reference human trial/video/audio records before assigning definitive hit/miss or success/failure outcomes.

补充同段初始图：bell_click_sequence_initial，a3442fb8d60942318b6d20ac3de81fcf，2026-11-11 23:12:17 UTC+8，与bell_aligned_candidate_2同一Click the bell采集时间段。原最早初始图保留。全部所选记录的record_meta.model.checkpoint已核对与21200/21952标签一致，图片副本SHA一致。
