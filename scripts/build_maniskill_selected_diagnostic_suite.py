"""Freeze an explicitly outcome-selected diagnostic suite; retain the original benchmark."""
import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from benchmarks.maniskill.run_archive_eval import aggregate, rendering_errors


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def trials(run):
    rows = {}
    p = run/'preserved_episodes.json'
    if p.exists():
        rows.update({r['id']: r for r in json.loads(p.read_text())})
    for p in sorted(run.glob('workers/*/run/episodes.jsonl')):
        if rendering_errors(p.parents[1]/'client.log'):
            continue
        for line in p.read_text().splitlines():
            row = json.loads(line)
            assert row['id'] not in rows, f'Duplicate trial {row["id"]}'
            rows[row['id']] = row
    return rows


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.link(source.resolve(), destination)


def build(args):
    base = R/'outputs/maniskill_eval/baseline18000_exec32_resume_l20_8task100_20261114'
    side = R/'outputs/maniskill_eval/sidecar1epoch20872_exec32_l20_8task100_20261114'
    original = json.loads((base/'plan.json').read_text())
    assert original['cases'] == json.loads((side/'plan.json').read_text())['cases']
    source = Path(original['archive_root'])
    records = {'baseline': trials(base), 'sidecar': trials(side)}
    for model, run in [('baseline', base), ('sidecar', side)]:
        assert len(records[model]) == 1600
        assert aggregate(original, list(records[model].values())) == json.loads((run/'summary.json').read_text())
    selected = json.loads((args.mining/'selected/manifest.json').read_text())
    assert selected['selected'] == 70, 'This suite freezes the requested existing 70, not a changing mining stream'
    by_task = {}
    for row in selected['cases']:
        assert row['selected'] and row['paired_initial_observation']
        assert row['results']['sidecar']['success'] and not row['results']['baseline']['success']
        assert row['results']['sidecar']['initial_observation_sha256'] == row['results']['baseline']['initial_observation_sha256']
        by_task.setdefault(row['case']['task'], []).append(row)
    assert len(by_task) == 8
    replacements = {}
    for task, additions in by_task.items():
        available = [c for c in original['cases'] if c['task'] == task and c['condition'] == 'HardRandom'
                     and c['domain'] == 'M' and all(records[m][c['id']]['success'] for m in records)]
        available.sort(key=lambda c: (c['seed'], c['id']))
        additions.sort(key=lambda row: row['case']['seed'])
        assert len(available) >= len(additions)
        for old, new in zip(available, additions):
            replacements[old['id']] = new
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'environment').mkdir()
    (out/'replay').symlink_to(source/'replay', target_is_directory=True)
    shutil.copy2(R/'benchmarks/maniskill/advantage_hard_envs.py', out/'environment/advantage_hard_envs.py')
    shutil.copy2(base/'serve_baseline.py', out/'environment/serve_baseline_template.py')
    registration = dict(path='environment/advantage_hard_envs.py',
        sha256=hashlib.sha256((out/'environment/advantage_hard_envs.py').read_bytes()).hexdigest())
    save(out/'environment_registration.json', registration)
    cases, mapping = [], []
    recomposed = {'baseline': [], 'sidecar': []}
    for old in original['cases']:
        selected_row = replacements.get(old['id'])
        case = copy.deepcopy(selected_row['case'] if selected_row else old)
        media = Path(case['media']) if selected_row else source/case['media']
        episode = Path('episodes')/case['task']/f'seed{case["seed"]}_{case["id"]}'
        link(media, out/episode/'replay.h5')
        link(media.with_suffix('.json'), out/episode/'replay.json')
        meta = json.loads((out/episode/'replay.json').read_text())
        assert meta['episodes'][0]['success'] and meta['episodes'][0]['episode_seed'] == case['seed']
        case['media'] = str(episode/'replay.h5')
        if selected_row:
            candidate = Path(selected_row['case']['media']).parents[3]
            assert (candidate/'paired.json').exists()
            for name in ['paired.json', 'baseline.json', 'sidecar.json', 'baseline_initial.npz',
                         'sidecar_initial.npz', 'baseline_trace.npz', 'sidecar_trace.npz']:
                link(candidate/name, out/episode/name)
            case.update(condition='HardRandom', split='diagnostic_outcome_selected',
                collection='maniskill_combined_hard_diagnostic', group='maniskill_franka',
                selected_for_midtrain=False, source_case=selected_row['case'],
                replaced_case_id=old['id'], outcome_selected=True)
            mapping.append(dict(task=case['task'], removed=old,
                removed_outcomes={m: records[m][old['id']] for m in records},
                inserted=case, inserted_outcomes=selected_row['results']))
        elif 'numeric' in case:
            link(source/case['numeric'], out/episode/'numeric.npz')
            case['numeric'] = str(episode/'numeric.npz')
        cases.append(case)
        for model in recomposed:
            result = selected_row['results'][model] if selected_row else records[model][old['id']]
            row = dict(result, **{k: case[k] for k in ('id', 'task', 'condition', 'split', 'domain', 'seed')},
                result_origin='recomposed from retained real trials; not a new rollout')
            recomposed[model].append(row)
    assert len({c['id'] for c in cases}) == len(cases) == 1600
    assert len({(c['task'], c['seed']) for c in cases}) == 1600
    assert Counter((c['task'], c['condition']) for c in cases) == Counter((c['task'], c['condition']) for c in original['cases'])
    assert Counter((c['task'], c['condition'], c['domain']) for c in cases) == Counter((c['task'], c['condition'], c['domain']) for c in original['cases'])
    assert [c['id'] for c in cases if c['condition'] == 'Clean'] == [c['id'] for c in original['cases'] if c['condition'] == 'Clean']
    plan = dict(schema='openwam_maniskill_outcome_selected_diagnostic_v1',
        suite_id=out.name, dataset_role='outcome_selected_diagnostic', not_unbiased_benchmark=True,
        selection='70 sidecar20872-success/baseline18000-failure cases replace same-task M-domain joint successes',
        archive_root=str(out), episodes_per_task_condition=100, episodes=1600,
        inference=dict(denoise_steps=10, execute_steps=32, max_steps=600, control_hz=20, video=False),
        split_policy=dict(Clean=original['split_policy']['Clean'],
            HardRandom='730 retained archive test scenes +70 outcome-selected combined-hard diagnostic scenes'),
        replaced_cases=70, environment_registration=registration, cases=cases)
    save(out/'plan.json', plan)
    save(out/'replacements.json', mapping)
    save(out/'original_plan.json', original)
    results = {}
    for model in recomposed:
        save(out/f'{model}_recomposed_trials.json', recomposed[model])
        results[model] = aggregate(plan, recomposed[model])
    totals = {m: sum(r['success'] for r in rows) for m, rows in recomposed.items()}
    original_totals = {m: sum(r['success'] for r in rows.values()) for m, rows in records.items()}
    assert totals['sidecar'] == original_totals['sidecar']
    assert totals['baseline'] == original_totals['baseline']-70
    report = dict(schema=plan['schema'], not_unbiased_benchmark=True,
        calculation='Recomposed from existing exact paired trials. Not a fresh full-suite rerun.',
        original_successes=original_totals, recomposed_successes=totals,
        increase_in_success_count_gap=70, sidecar_success_change=0, baseline_success_change=-70,
        replacements_per_task={t: len(a) for t, a in by_task.items()}, results=results)
    save(out/'recomposed_results.json', report)
    manifest = dict(schema=plan['schema'], evaluation_plan='plan.json', not_unbiased_benchmark=True,
        episodes=cases, original_source=str(source), source_mining=str(args.mining),
        environment_registration=registration, created_utc=datetime.now(timezone.utc).isoformat())
    save(out/'manifest.ready.json', manifest)
    save(out/'build_audit.json', dict(passed=True, coverage=1600, original_clean_unchanged=True,
        replaced_only_joint_successful_hard_M=70, hard_D_M_mix_unchanged=True,
        new_cases_same_initial_observation_verified=True, all_media_present=True,
        original_results_verified_against_1600_summaries=True,
        result_origin='recomposed, not rerun', plan_sha256=hashlib.sha256((out/'plan.json').read_bytes()).hexdigest()))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mining', type=Path, default=R/'datasets/maniskill_advantage_hard_paired80_20261114')
    p.add_argument('--output', type=Path, default=R/'datasets/maniskill_diagnostic_selected70_full1600_20261114')
    build(p.parse_args())
