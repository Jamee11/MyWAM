"""Independent full released-corpus EA loader; never selects available tasks only."""
from pathlib import Path
import json

from audit_corpus import audit

REVISION = '1127bda94f172d757386945af3eb3a6754d1a4e6'


def build_full_dataset(data_root, label_root, normalization_stats_path, *, endpoint,
                       color_jitter=None):
    """Require all35 tasks/3500 episodes before constructing training readers.

    Source hashes are the downloader's verified LFS evidence; each annotation's
    source/content hashes and array shapes are rechecked by AnnotatedDataset on
    first use. This does not itself establish semantic annotation correctness.
    """
    data_root, label_root = Path(data_root), Path(label_root)
    coverage = audit(data_root, label_root, endpoint)
    expected = coverage['expected_episodes']
    if coverage['revision'] != REVISION or expected != 3500 or len(coverage['tasks']) != 35:
        raise ValueError('Expected pinned complete35-task/3500-episode simulation inventory')
    if coverage['downloaded_verified'] != expected or coverage['label_provenance_present'] != expected:
        raise RuntimeError(
            f"Full corpus pending: {coverage['downloaded_verified']}/{expected} verified downloads, "
            f"{coverage['label_provenance_present']}/{expected} annotation provenance. "
            'No partial training dataset was constructed.')

    # Avoid loading model/reader dependencies when only incomplete downloads exist.
    from torch.utils.data import ConcatDataset
    from source import CurrentReleaseDataset
    from annotated_dataset import AnnotatedDataset

    manifest = json.loads((data_root / 'download_manifest.json').read_text())
    dataset_root = data_root / 'data/RoboDojo'
    tasks = sorted(coverage['tasks'])
    readers = []
    for task in tasks:
        source = CurrentReleaseDataset(
            dataset_root, task_name=task, embodiment='arx_x5', variant='sim',
            num_frames=33, video_stride=4, window_stride=1, height=384, width=320,
            split='train', action_mode='eef', multiview=True,
            normalize_mode='min-max', normalization_stats_path=normalization_stats_path,
            normalization_stats_tasks=tasks, unify_action=True,
            unify_action_map=['0-9', '34-43'], color_jitter=color_jitter)
        expected_paths = {str((data_root / item['path']).resolve())
                          for item in manifest['files']
                          if item['path'].startswith(f'data/RoboDojo/{task}/')
                          and item['path'].endswith('.hdf5')}
        if {str(Path(path).resolve()) for path in source._episode_files} != expected_paths:
            raise ValueError(f'Discovered episode inventory differs from pinned manifest: {task}')
        readers.append(AnnotatedDataset(source, label_root, endpoint=endpoint))
    dataset = ConcatDataset(readers)
    dataset.task_names = tasks
    dataset.action_dim = readers[0].action_dim
    dataset.normalization_stats = readers[0].normalization_stats
    dataset.normalization_stats_path = str(Path(normalization_stats_path).resolve())
    dataset.annotation_endpoint = endpoint
    dataset.coverage = coverage
    return dataset
