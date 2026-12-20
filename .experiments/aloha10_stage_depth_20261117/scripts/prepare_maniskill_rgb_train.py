"""Export selected simulation train RGB and numeric targets without re-encoding."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import h5py


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export_episode(job):
    source, destination, original = job
    source, destination = Path(source), Path(destination)
    record = dict(original)
    media = destination / 'rgb' / (record['id'] + '.h5')
    numeric = destination / 'numeric' / (record['id'] + '.npz')
    if media.exists() or numeric.exists():
        raise FileExistsError(f'Use a fresh export directory: {media}')
    source_media = source / record['media']
    with h5py.File(source_media, 'r') as src, h5py.File(media, 'x') as dst:
        assert source_media.stat().st_size == record['media_size']
        for name in record['camera_paths']:
            parent, leaf = name.rsplit('/', 1)
            # HDF5 object copy preserves the existing gzip chunks and pixel values.
            src.copy(name, dst.require_group(parent), name=leaf)
    with h5py.File(source_media, 'r') as src, h5py.File(media, 'r') as dst:
        actual = []
        dst.visititems(lambda name, obj: actual.append(name) if isinstance(obj, h5py.Dataset) else None)
        assert set(actual) == set(record['camera_paths'])
        for name in record['camera_paths']:
            a, b = src[name], dst[name]
            assert (a.shape, a.dtype, a.compression, a.chunks) == (b.shape, b.dtype, b.compression, b.chunks)
            assert a.shape[0] >= record['steps'] + 1
            # Check compressed payloads directly without decompressing long clips.
            if a.chunks:
                for frame in sorted({0, ((a.shape[0] - 1) // a.chunks[0]) * a.chunks[0]}):
                    offset = (frame,) + (0,) * (a.ndim - 1)
                    assert a.id.read_direct_chunk(offset) == b.id.read_direct_chunk(offset)
    shutil.copy2(source / record['numeric'], numeric)
    assert not media.is_symlink() and not numeric.is_symlink()
    assert sha(numeric) == record['numeric_sha256']
    record.update(media=str(media.relative_to(destination)), numeric=str(numeric.relative_to(destination)),
                  media_size=media.stat().st_size, media_mtime_ns=media.stat().st_mtime_ns,
                  media_sha256=sha(media))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--group', choices=['maniskill_franka', 'robotwin_piper'], default='maniskill_franka')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    manifest = json.loads((source / 'manifest.ready.json').read_text())
    selected = [r for r in manifest['episodes'] if r['group'] == args.group
                and r['split'] == 'train' and r.get('selected_for_midtrain', True)]
    expected_episodes, expected_windows = {'maniskill_franka': (16000, 2671589),
                                         'robotwin_piper': (9566, 1404781)}[args.group]
    assert len(selected) == expected_episodes and sum(r['steps'] for r in selected) == expected_windows
    assert len({r['id'] for r in selected}) == expected_episodes
    output.mkdir(parents=True, exist_ok=False)
    (output / 'rgb').mkdir()
    (output / 'numeric').mkdir()
    started = time.monotonic()
    records = []
    # GPFS/HDF5 native thread state must not be inherited from the parent.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool, (output / 'inventory.jsonl').open('x') as ledger:
        jobs = ((str(source), str(output), r) for r in selected)
        for record in pool.map(export_episode, jobs, chunksize=1):
            records.append(record)
            ledger.write(json.dumps(record, ensure_ascii=False) + '\n')
            if len(records) % 100 == 0:
                ledger.flush()
                status = dict(status='exporting', completed=len(records), total=expected_episodes,
                              elapsed_seconds=round(time.monotonic() - started, 1))
                (output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
                print(json.dumps(status), flush=True)
    stats = output / 'normalization_stats.npy'
    shutil.copy2(source / manifest['normalization_stats'], stats)
    assert sha(stats) == manifest['normalization_stats_sha256']
    release_kind = 'maniskill_train16k_rgb_only' if args.group == 'maniskill_franka' else 'piper_train_rgb_only'
    result = dict(contract=manifest['contract'], ready=True, release_kind=release_kind,
                  created_utc=datetime.now(timezone.utc).isoformat(), episodes=records,
                  preparation_sha256=manifest['preparation_sha256'], total_episodes=expected_episodes,
                  total_windows=sum(r['steps'] for r in records),
                  group_counts={args.group: expected_episodes}, split_counts={'train': expected_episodes},
                  counts=dict(Counter(r['collection'] for r in records)),
                  normalization_stats=stats.name, normalization_stats_sha256=sha(stats),
                  normalization_source=manifest['normalization_source'],
                  plan_steps=manifest['plan_steps'], video_anchors=manifest['video_anchors'],
                  runtime_paths_relative=True, physical_family_no_split_leak=True,
                  media_policy='independent RGB-only regular HDF5 copies; no symlinks or hardlinks',
                  source_manifest_sha256=sha(source / 'manifest.ready.json'),
                  archive_scope='train only; no full simulation replay; source provenance paths are historical, not runtime dependencies',
                  source_cleanup_authorized=False)
    assert {r['id'] for r in records} == {r['id'] for r in selected}
    (output / 'manifest.ready.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    status = dict(status='export_complete', episodes=expected_episodes, windows=result['total_windows'],
                  rgb_bytes=sum(r['media_size'] for r in records),
                  numeric_bytes=sum((output / r['numeric']).stat().st_size for r in records),
                  elapsed_seconds=round(time.monotonic() - started, 1))
    (output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    main()
