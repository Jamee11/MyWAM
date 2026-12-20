"""Attach independently reviewed labels to a marker-aware RoboDojo reader."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class AnnotatedDataset(Dataset):
    """Use the existing Sidecar sample fields without changing shared readers.

    Caller supplies CurrentReleaseDataset with its explicit task and released
    normalization. Missing annotations raise; synthetic/unknown labels are never
    silently used as a completed training corpus.
    """
    def __init__(self, source_dataset, label_root, endpoint='link6_world_wxyz'):
        self.source = source_dataset
        self.label_root = Path(label_root)
        self._checked_sources = set()
        self.endpoint = endpoint
        self.contract = {'link6_world_wxyz': 'robodojo_ea_rsig130_link6_v1',
                         'tcp145_world_wxyz': 'robodojo_ea_rsig130_tcp145_v1'}[endpoint]

    @property
    def action_dim(self):
        return self.source.action_dim

    @property
    def normalization_stats(self):
        return self.source.normalization_stats

    def __len__(self):
        return len(self.source)

    @lru_cache(maxsize=8)
    def _labels(self, source_path):
        source = Path(source_path)
        label = self.label_root / source.parents[2].name / source.parents[1].name / (source.stem + '.npz')
        metadata = json.loads(label.with_suffix('.json').read_text())
        if (metadata.get('contract') != self.contract or metadata.get('endpoint') != self.endpoint
                or metadata.get('source') != str(source.resolve())):
            raise ValueError('Label endpoint/provenance contract mismatch')
        if source_path not in self._checked_sources:
            digest = hashlib.sha256()
            with source.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != metadata['source_sha256']:
                raise ValueError('Source episode changed since annotation')
            self._checked_sources.add(source_path)
        if hashlib.sha256(label.read_bytes()).hexdigest() != metadata['labels_sha256']:
            raise ValueError('Label content changed since preparation')
        with np.load(label, allow_pickle=False) as data:
            targets, effectors, arms = (data[key].copy() for key in ('targets', 'effectors', 'arm_present'))
        length = metadata['frames']
        for value, shape in ((targets, (length, 130)), (effectors, (length, 2, 10)), (arms, (length, 2))):
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Malformed Sidecar annotation arrays')
        return targets.astype(np.float32), effectors.astype(np.float32), arms.astype(np.float32)

    def __getitem__(self, index):
        sample = self.source[index]
        labels, effectors, arms = self._labels(sample['episode_path'])
        if len(labels) != sample['episode_length']:
            raise ValueError('Annotation/source timeline mismatch')
        start = sample['start_frame']
        sample.update(ea_effectors=torch.from_numpy(effectors[start].copy()),
                      ea_arm_present=torch.from_numpy(arms[start].copy()),
                      ea_targets=torch.from_numpy(labels[start:start + 1].copy()),
                      ea_plan_steps=[8, 16, 32], ea_video_anchors=list(range(0, 33, 4)))
        return sample
