import importlib.util
import datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('followups_new',ROOT/'scripts/cluster/job_followups_20261115.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class FollowupTests(unittest.TestCase):
    def test_resume_dependency_never_accepts_pi05_failure(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'ROOT',Path(tmp)/'OpenWAM'):
            marker=Path(tmp)/'openpi/setup_reports/job1331386_maniskill_after_piper_20261113/exit.json'
            marker.parent.mkdir(parents=True)
            self.assertFalse(m.ready('1331386'))
            marker.write_text('{"returncode":1}')
            with self.assertRaises(RuntimeError):m.ready('1331386')
            marker.write_text('{"returncode":0}')
            with self.assertRaises(RuntimeError):m.ready('1331386')
            ckpt=Path(tmp)/'openpi/checkpoints/finetune/pi05_openwam_maniskill/maniskill_2epoch_job1331386_effective256/20869/_CHECKPOINT_METADATA'
            ckpt.parent.mkdir(parents=True);ckpt.write_text('{}')
            self.assertTrue(m.ready('1331386'))

    def test_no_fresh_optimizer_or_extra_epoch_in_resume_launcher(self):
        text=(ROOT/'scripts/cluster/launch_pull_push_resume_job1331386.sh').read_text()
        self.assertIn('training.finetune_ckpt_path=null',text)
        self.assertIn('training.resume_ckpt_path=$run',text)
        self.assertIn('training.num_epochs=1',text)
        self.assertIn('pull_push_midtrain_1epoch_job1335509',text)

    def test_followups_share_the_original_job_without_overlap(self):
        for job in ('1331386','1334951'):
            cmd=m.srun(job,['bash','test.sh'])
            self.assertIn('--jobid='+job,cmd)
            self.assertNotIn('--overlap',cmd)
            self.assertNotIn('sbatch',cmd)

    def test_benchmark_reserves_five_minutes_before_slurm_deadline(self):
        end=datetime.datetime(2026,11,16,12)
        with patch.object(m.time,'time',return_value=end.timestamp()-2000):
            self.assertEqual(m.benchmark_seconds(end.isoformat()),1700)
        with patch.object(m.time,'time',return_value=end.timestamp()-100):
            self.assertEqual(m.benchmark_seconds(end.isoformat()),0)

    def test_summaries_separate_approximation_and_reject_failed_compile(self):
        def row(seconds,steps=10,cache=False,threshold=None,passed=True):
            return dict(model_mode='full_sidecar',median_seconds=seconds,denoise_steps=steps,
                        velocity_cache=cache,cache_threshold=threshold,max_skips=3,
                        compile_equivalence_passed=passed)
        rows=[row(.8),row(.3,cache=True,threshold=.99),row(.1,cache=True,threshold=.9),
              row(.01,passed=False),row(.05,steps=1)]
        best=m.summarize(rows)['full_sidecar']
        self.assertEqual(best['uncached10']['median_seconds'],.8)
        self.assertEqual(best['default_cache10']['median_seconds'],.3)
        self.assertEqual(best['any_cache10']['median_seconds'],.1)
        self.assertEqual(best['fastest_any_budget']['median_seconds'],.05)
        # Failed numerical checks remain raw observations, not validated10-step winners.
        self.assertEqual(len(m.grid()),13)
        self.assertNotIn(('full_sidecar','native'),m.grid())


if __name__=='__main__':unittest.main()
