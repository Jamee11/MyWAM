"""Report complete pinned simulation download and real annotation coverage.

Labels use <label_root>/<task>/<embodiment>/<episode>.npz and adjacent JSON
provenance emitted by prepare_labels.py. Synthetic fixtures never count here.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from download import ROOT


def audit(data_root, label_root, endpoint='link6_world_wxyz'):
    contract = {'link6_world_wxyz': 'robodojo_ea_rsig130_link6_v1',
                'tcp145_world_wxyz': 'robodojo_ea_rsig130_tcp145_v1'}[endpoint]
    manifest = json.loads((data_root / 'download_manifest.json').read_text())
    tasks = defaultdict(lambda: dict(expected=0, downloaded_verified=0, label_provenance_present=0))
    missing_labels = []
    for item in manifest['files']:
        path = Path(item['path'])
        if path.suffix != '.hdf5':
            continue
        _, corpus, task, embodiment, folder, episode = path.parts
        if corpus != 'RoboDojo' or folder != 'data':
            raise ValueError(f'Unexpected simulation layout: {path}')
        record = tasks[task]
        record['expected'] += 1
        source = data_root / path
        verified = (item.get('verified_sha256') == item.get('lfs', {}).get('oid')
                    and source.is_file() and source.stat().st_size == item['size'])
        record['downloaded_verified'] += int(verified)
        label = label_root / task / embodiment / (Path(episode).stem + '.npz')
        provenance = label.with_suffix('.json')
        present = False
        if label.is_file() and provenance.is_file():
            meta = json.loads(provenance.read_text())
            present = (meta.get('contract') == contract
                       and meta.get('endpoint') == endpoint
                       and meta.get('source_sha256') == item.get('lfs', {}).get('oid')
                       and meta.get('source') == str(source.resolve()))
        record['label_provenance_present'] += int(present)
        if not present:
            missing_labels.append(str(label))
    return dict(revision=manifest['revision'], endpoint=endpoint, contract=contract,
                tasks=dict(sorted(tasks.items())),
                expected_episodes=sum(t['expected'] for t in tasks.values()),
                downloaded_verified=sum(t['downloaded_verified'] for t in tasks.values()),
                label_provenance_present=sum(t['label_provenance_present'] for t in tasks.values()),
                missing_labels=missing_labels,
                note='Coverage inventory only. Label content/hash/semantics require separate validation; this report never certifies training readiness.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'datasets/robodojo')
    parser.add_argument('--label-root', type=Path, default=ROOT / 'datasets/robodojo_annotations')
    parser.add_argument('--endpoint', choices=('link6_world_wxyz', 'tcp145_world_wxyz'),
                        default='link6_world_wxyz')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data_root, args.label_root, args.endpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('tasks', 'missing_labels')}, indent=2))
