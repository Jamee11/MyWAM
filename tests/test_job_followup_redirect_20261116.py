import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('redirect',ROOT/'scripts/cluster/job_followup_redirect_20261116.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RedirectTests(unittest.TestCase):
 def test_no_release_until_training_complete(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(m,'ROOT',Path(tmp)),patch.object(m,'validate_final') as verify:
   p=Path(tmp)/'outputs/maniskill_sidecar/three_task_init_ablation_job1334951/status.json';p.parent.mkdir(parents=True)
   p.write_text('{"phase":"training"}');self.assertIsNone(m.dependency('release1334951'));verify.assert_not_called()
   p.write_text('{"phase":"complete"}');verify.return_value={'complete':True};self.assertTrue(m.dependency('release1334951'));verify.assert_called_once_with(m.PAIR_RUN,14272,7136)
 def test_cancel_is_only_after_persisting_final_proof(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)
   def cancel(cmd,**kw):
    self.assertEqual(cmd,['scancel','1334951'])
    self.assertTrue((out/'final_verified_before_release.json').exists())
   with patch.object(m.subprocess,'run',side_effect=cancel):m.release_after_verified({'complete':True},out)
   self.assertTrue((out/'released.json').exists())
 def test_benchmark_requires_resumed_training_final(self):
  with tempfile.TemporaryDirectory() as tmp,patch.object(m,'ROOT',Path(tmp)),patch.object(m,'validate_final') as verify:
   out=Path(tmp)/'outputs/pull_push_resume_job1331386';out.mkdir(parents=True)
   (out/'status.json').write_text('{"phase":"running"}');self.assertIsNone(m.dependency('benchmark1331386'))
   (out/'status.json').write_text('{"phase":"complete"}');(out/'exit.json').write_text('{"returncode":0}')
   m.dependency('benchmark1331386');verify.assert_called_once_with(m.PULL_RUN,5168,2584)

if __name__=='__main__':unittest.main()
