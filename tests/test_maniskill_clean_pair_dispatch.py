import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('pair',ROOT/'scripts/cluster/maniskill_clean_pair_rank_dispatch.py')
pair=importlib.util.module_from_spec(spec);spec.loader.exec_module(pair)


class PairDispatchTest(unittest.TestCase):
    def test_child_has_fresh_rendezvous_but_retains_allocation(self):
        env=dict(RANK='0',LOCAL_RANK='0',MASTER_PORT='10000',WORLD_SIZE='4',
                 TORCHELASTIC_RUN_ID='old',CUDA_VISIBLE_DEVICES='0,1,2,3',SLURM_JOB_ID='1339462')
        clean=pair.clean_child_environment(env)
        self.assertEqual(clean,dict(CUDA_VISIBLE_DEVICES='0,1,2,3',SLURM_JOB_ID='1339462'))

    def test_rank0_launches_one_pair_and_publishes_exit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(pair,'ROOT',Path(tmp)):
            with patch.dict('os.environ',dict(SLURM_JOB_ID='1339462',LOCAL_RANK='0',RANK='0',WORLD_SIZE='4',OPENWAM_KEEP_ALLOCATION='0')):
                with patch.object(pair.subprocess,'run',return_value=subprocess.CompletedProcess([],0)) as run:
                    with self.assertRaises(SystemExit) as result:pair.main()
                    self.assertEqual(result.exception.code,0)
                    run.assert_called_once()
                    self.assertNotIn('LOCAL_RANK',run.call_args.kwargs['env'])
                    self.assertEqual(json.loads((Path(tmp)/'outputs/maniskill_clean_pair/job1339462/pair_exit.json').read_text())['returncode'],0)

    def test_peer_waits_for_pair_result_without_launching_training(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(pair,'ROOT',Path(tmp)):
            folder=Path(tmp)/'outputs/maniskill_clean_pair/job1339462';folder.mkdir(parents=True)
            (folder/'pair_exit.json').write_text('{"returncode":17}')
            with patch.dict('os.environ',dict(SLURM_JOB_ID='1339462',LOCAL_RANK='1',OPENWAM_KEEP_ALLOCATION='0')):
                with patch.object(pair.subprocess,'run') as run:
                    with self.assertRaises(SystemExit) as result:pair.main()
                    self.assertEqual(result.exception.code,17)
                    run.assert_not_called()

    def test_default_keeps_allocation_after_success_or_training_failure(self):
        for code in (0,17):
            with self.subTest(code=code),tempfile.TemporaryDirectory() as tmp,patch.object(pair,'ROOT',Path(tmp)):
                folder=Path(tmp)/'outputs/maniskill_clean_pair/job1339462';folder.mkdir(parents=True)
                (folder/'pair_exit.json').write_text(json.dumps(dict(returncode=code)))
                with patch.dict('os.environ',dict(SLURM_JOB_ID='1339462',LOCAL_RANK='1')):
                    with patch.object(pair.time,'sleep',side_effect=KeyboardInterrupt) as sleep:
                        with self.assertRaises(KeyboardInterrupt):pair.main()
                        sleep.assert_called_once_with(60)


if __name__=='__main__':unittest.main()
