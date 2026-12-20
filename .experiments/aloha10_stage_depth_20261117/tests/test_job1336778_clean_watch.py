import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('clean_watch',ROOT/'scripts/cluster/job1336778_clean_watch.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class CleanWatchTests(unittest.TestCase):
    def test_wait_then_run_only_the_original_allocation(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'REPORT',Path(tmp)):
            with patch.object(m.subprocess,'check_output',side_effect=['PENDING\n','RUNNING\n']),patch.object(m.time,'sleep'):
                with patch.object(m.subprocess,'run',return_value=subprocess.CompletedProcess([],0)) as run:
                    m.main()
                    self.assertIn('--jobid=1336778',run.call_args.args[0])
                    self.assertEqual(run.call_count,1)
                    self.assertEqual(json.loads((Path(tmp)/'default_status.json').read_text())['phase'],'idle_allocation_retained')

    def test_default_failure_does_not_cancel_or_resubmit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(m,'REPORT',Path(tmp)):
            with patch.object(m.subprocess,'run',return_value=subprocess.CompletedProcess([],2)) as run:
                m.run_default()
                self.assertEqual(json.loads((Path(tmp)/'default_exit.json').read_text())['returncode'],2)
                self.assertEqual(run.call_args.args[0][0],'srun')
                self.assertNotIn('scancel',run.call_args.args[0])

    def test_first_stage_only_is_opt_in_and_before_baseline(self):
        script=(ROOT/'scripts/cluster/launch_maniskill_clean_pair_job1339462.sh').read_text()
        self.assertIn('${OPENWAM_PAIR_SIDECAR_ONLY:-0}',script)
        self.assertLess(script.index('OPENWAM_PAIR_SIDECAR_ONLY'),script.index('echo baseline_colorjitter'))
        self.assertIn('aloha10_stage_sequence.py',(ROOT/'scripts/cluster/job1336778_command.sh').read_text())


if __name__=='__main__':unittest.main()
