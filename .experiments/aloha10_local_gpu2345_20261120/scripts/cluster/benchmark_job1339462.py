"""Run the existing three-model speed grid after job1339462's final checkpoint."""
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
REPORT=ROOT/'outputs/a100_wam_speed_job1339462'


def prepare(module):
    from scripts.cluster.job_followup_redirect_20261116 import validate_final
    files=list((ROOT/'outputs/maniskill_clean_pair/job1339462/sidecar_guide/runs').glob('*/checkpoint_step_10420.safetensors'))
    assert len(files)==1,files
    proof=validate_final(files[0].parent,10420,5210)
    module.ROOT=ROOT
    module.CODE=ROOT/'.experiments/a100_speed_job1339462_20261117'
    module.SIDE_RUN=files[0].parent
    module.SIDE_WEIGHT=files[0].name
    module.REPORT=REPORT
    module.BENCH_JOB='1339462'
    tasks=module.grid()
    priority=[('full_sidecar','eager'),('foundation','eager'),('sidecar_off','eager'),('full_sidecar','ffn')]
    ordered=priority+[x for x in tasks if x not in priority]
    assert set(ordered)==set(tasks) and len(ordered)==13
    module.grid=lambda:ordered.copy()
    (REPORT/'training_final_verified.json').write_text(json.dumps(proof,indent=2)+'\n')


def run(module):
    REPORT.mkdir(parents=True,exist_ok=True)
    try:
        prepare(module)
        (REPORT/'status.json').write_text(json.dumps(dict(phase='running',warm_samples=100,max_hours=3))+'\n')
        module.benchmark(warm_samples=100,worker_timeout_seconds=40*60,max_seconds=3*60*60)
        summary=json.loads((REPORT/'summary.json').read_text())
        for mode in ['foundation','full_sidecar','sidecar_off']:
            assert 'uncached10' in summary['best'].get(mode,{}),f'Missing valid10-step reference: {mode}'
        summary['fastest_single_sample']={mode:min(
            [v for v in summary['trials'] if v['model_mode']==mode and v['compile_equivalence_passed'] is True],
            key=lambda v:v['min_seconds']) for mode in ['foundation','full_sidecar','sidecar_off']}
        (REPORT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        lines=['# Foundation / Sidecar A100 speed comparison','',
            'Single A100, BF16, batch1, 32-action chunk, 100 measured hot calls per setting. Four GPUs search independent candidates.',
            '10-step uncached and default-cache results are separate. Aggressive cache and 1/3/5-step winners have unverified policy quality.',
            '32/latency is chunk-amortized action-position throughput, not closed-loop feedback frequency. Camera IO/network are excluded.','',
            '| model | setting | strategy | denoise steps | median ms | P95 ms | min ms | chunks/s |',
            '|---|---|---|---:|---:|---:|---:|---:|']
        for mode,groups in summary['best'].items():
            for label,v in groups.items():
                lines.append(f"| {mode} | {label} | {v['strategy']} | {v['denoise_steps']} | {1000*v['median_seconds']:.3f} | {1000*v['p95_seconds']:.3f} | {1000*v['min_seconds']:.3f} | {1/v['median_seconds']:.3f} |")
        lines+=['','Fastest individual observations across all numerically passing candidates:']
        for mode,v in summary['fastest_single_sample'].items():
            lines.append(f"- {mode}: {1000*v['min_seconds']:.3f} ms, strategy={v['strategy']}, steps={v['denoise_steps']}, cache={v['velocity_cache']}. See raw distributions; a single minimum is not sustained latency.")
        (REPORT/'README_SPEED_COMPARISON.md').write_text('\n'.join(lines)+'\n')
        phase='complete' if not summary['unstarted'] and all(v==0 for v in summary['worker_returncodes'].values()) else 'partial'
        (REPORT/'status.json').write_text(json.dumps(dict(phase=phase,measured_trials=summary['measured_trials']))+'\n')
        print('JOB1339462_SPEED_FINISHED',phase,summary['measured_trials'],flush=True)
    except Exception as error:
        (REPORT/'status.json').write_text(json.dumps(dict(phase='failed',error=str(error)))+'\n')
        raise
    finally:
        phase=json.loads((REPORT/'status.json').read_text()).get('phase','failed')
        (ROOT/'outputs/maniskill_clean_pair/job1339462/current_stage.txt').write_text('benchmark_'+phase+'\n')
        module.export_results()


if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']=='1339462'
    spec=importlib.util.spec_from_file_location('speed',ROOT/'scripts/cluster/job_followups_20261115.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    run(module)
