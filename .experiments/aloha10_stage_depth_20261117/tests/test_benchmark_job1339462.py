import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('speed1339462',ROOT/'scripts/cluster/benchmark_job1339462.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Speed1339462Tests(unittest.TestCase):
    def test_keep_other_job_pi05_and_redirect_only_the_cancelled_followup(self):
        script=(ROOT/'scripts/cluster/pi05_clean_maniskill2ep_job1339462.sh').read_text()
        self.assertIn('[[ "${SLURM_JOB_ID:-}" == 1339462 ]]',script)
        self.assertLess(script.index('job1339462_benchmark_command.sh'),script.index('source setup_reports/environment.sh'))
        self.assertIn('train_weights_only_accum.py',script)
        self.assertNotIn('scancel',(ROOT/'scripts/cluster/job1339462_benchmark_command.sh').read_text())

    def test_missing_valid_baseline_is_failure_but_reports_are_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=root/'speed';stage=root/'outputs/maniskill_clean_pair/job1339462';stage.mkdir(parents=True)
            def benchmark(**kwargs):
                self.assertEqual(kwargs,dict(warm_samples=100,worker_timeout_seconds=2400,max_seconds=10800))
                (report/'summary.json').write_text(json.dumps(dict(best={},trials=[])))
            module=SimpleNamespace(benchmark=benchmark,export_results=Mock())
            with patch.object(m,'ROOT',root),patch.object(m,'REPORT',report),patch.object(m,'prepare'):
                with self.assertRaises(AssertionError):m.run(module)
            self.assertEqual(json.loads((report/'status.json').read_text())['phase'],'failed')
            module.export_results.assert_called_once()
            self.assertEqual((stage/'current_stage.txt').read_text().strip(),'benchmark_failed')

    def test_success_separates_median_winner_and_single_sample_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);report=root/'speed';(root/'outputs/maniskill_clean_pair/job1339462').mkdir(parents=True)
            row=dict(strategy='eager',denoise_steps=10,velocity_cache=False,median_seconds=.8,p95_seconds=.9,min_seconds=.7,compile_equivalence_passed=True)
            def benchmark(**kwargs):
                result=dict(best={mode:dict(uncached10=dict(row)) for mode in ['foundation','sidecar_off','full_sidecar']},trials=[dict(row,model_mode=mode) for mode in ['foundation','sidecar_off','full_sidecar']],unstarted=[],worker_returncodes={'worker':0},measured_trials=3)
                (report/'summary.json').write_text(json.dumps(result))
            module=SimpleNamespace(benchmark=benchmark,export_results=Mock())
            with patch.object(m,'ROOT',root),patch.object(m,'REPORT',report),patch.object(m,'prepare'):m.run(module)
            result=json.loads((report/'summary.json').read_text())
            self.assertEqual(result['fastest_single_sample']['full_sidecar']['min_seconds'],.7)
            self.assertEqual(json.loads((report/'status.json').read_text())['phase'],'complete')
            self.assertIn('not closed-loop',(report/'README_SPEED_COMPARISON.md').read_text())


if __name__=='__main__':unittest.main()
