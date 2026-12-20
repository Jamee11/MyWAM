import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('followups',ROOT/'scripts/cluster/job1335509_speed_then_pull_push.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class FollowupTest(unittest.TestCase):
    def test_benchmark_failure_still_starts_training_after_pi05_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pi=root/'openpi';record=pi/'setup_reports/piper_acc4_job1335509';record.mkdir(parents=True)
            (record/'exit.json').write_text('{"returncode":0}')
            with patch.object(m,'REPORT',root/'report'),patch.object(m,'OPENPI',pi), \
                 patch.object(m.subprocess,'run',side_effect=[subprocess.CompletedProcess([],1),subprocess.CompletedProcess([],0)]) as run:
                m.main()
                self.assertEqual(run.call_count,2)
                self.assertIn('--benchmark-worker',run.call_args_list[0].args[0])
                self.assertIn('launch_maniskill_pull_push',run.call_args_list[1].args[0][-1])
                self.assertTrue(all('--jobid=1335509' in c.args[0] for c in run.call_args_list))
                self.assertEqual(json.loads((root/'report/status.json').read_text())['stage'],'complete')

    def test_failed_pi05_does_not_start_followups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pi=root/'openpi';record=pi/'setup_reports/piper_acc4_job1335509';record.mkdir(parents=True)
            (record/'exit.json').write_text('{"returncode":1}')
            with patch.object(m,'REPORT',root/'report'),patch.object(m,'OPENPI',pi),patch.object(m.subprocess,'run') as run:
                with self.assertRaises(AssertionError):m.main()
                run.assert_not_called()


if __name__=='__main__':unittest.main()
