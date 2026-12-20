"""Inventory the full official simulation corpus and its task object schemas.

Task configuration labels are semantic candidates, not episode instance truth.
"""
import argparse
import hashlib
import json
from pathlib import Path

import requests
import yaml

from mirror_network import configure_direct_mirror

HERE = Path(__file__).resolve().parent
REVISION = '1127bda94f172d757386945af3eb3a6754d1a4e6'


def catalog(output):
    configure_direct_mirror()
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(
            f'https://hf-mirror.com/api/datasets/RoboDojo-Benchmark/RoboDojo/tree/{REVISION}/data/RoboDojo',
            timeout=60)
        response.raise_for_status()
        items = response.json()
    records = []
    for item in items:
        if item['type'] != 'directory':
            continue
        task = Path(item['path']).name
        config_path = HERE / 'RoboDojo/task/RoboDojo/config' / (task + '.yml')
        source_path = HERE / 'RoboDojo/task/RoboDojo/tasks' / (task + '.py')
        record = dict(task=task, remote_path=item['path'], config_exists=config_path.exists(),
                      source_exists=source_path.exists(), annotation_status='pending')
        if config_path.exists():
            config = yaml.safe_load(config_path.read_text())
            record['config_sha256'] = hashlib.sha256(config_path.read_bytes()).hexdigest()
            record['object_groups'] = []
            for physics in ('Rigid', 'Articulation', 'Geometry', 'Garment', 'Fluid'):
                for group in config.get(physics, []) or []:
                    record['object_groups'].append(dict(
                        physics=physics, categories=group.get('category', []),
                        selection=group.get('select_mode', {})))
        records.append(record)
    result = dict(revision=REVISION, scope='all data/RoboDojo simulation tasks',
                  note='Config candidates only; roles, goal semantics, contact, visibility and episode identity need annotation.',
                  task_count=len(records), tasks=records)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(tasks=len(records), missing_configs=[r['task'] for r in records if not r['config_exists']],
                          output=str(output)), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    catalog(parser.parse_args().output)
