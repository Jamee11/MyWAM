"""Select train episodes without copying data or changing their normalization."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

TASKS = {'pick_cube', 'pull_cube', 'push_cube'}


def select(manifest):
    records = [r for r in manifest['episodes'] if r['group'] == 'maniskill_franka'
               and r['split'] == 'train' and r.get('selected_for_midtrain', True)
               and r['task'] in TASKS]
    assert Counter(r['task'] for r in records) == dict.fromkeys(TASKS, 2000)
    assert len({r['id'] for r in records}) == len(records)
    result = dict(manifest)
    result.update(episodes=records, total_episodes=len(records),
                  total_windows=sum(r['steps'] for r in records),
                  counts=dict(Counter(r['collection'] for r in records)),
                  group_counts={'maniskill_franka': len(records)},
                  split_counts={'train': len(records)},
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  subset_filter={'tasks': sorted(TASKS), 'split': 'train', 'all_training_domains': True},
                  archive_scope='Three-task train subset; shared full-training normalization and original files')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    source = args.manifest
    result = select(json.loads(source.read_text()))
    assert result['total_windows'] == 913391
    for record in result['episodes']:
        for field in ('numeric', 'media'):
            assert (source.parent / record[field]).is_file(), record['id']
    stats = source.parent / result['normalization_stats']
    assert hashlib.sha256(stats.read_bytes()).hexdigest() == result['normalization_stats_sha256']
    result['subset_parent_manifest_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    output = source.with_name('manifest.pick_pull_push_train_20261113.json')
    if output.exists():
        existing = json.loads(output.read_text())
        assert existing['episodes'] == result['episodes']
        assert existing['normalization_stats_sha256'] == result['normalization_stats_sha256']
    else:
        output.write_text(json.dumps(result, indent=2) + '\n')
    print('THREE_TASK_MANIFEST_READY', output, len(result['episodes']), result['total_windows'])


if __name__ == '__main__':
    main()
