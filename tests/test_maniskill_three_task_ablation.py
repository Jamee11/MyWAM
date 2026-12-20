import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ThreeTaskAblationTest(unittest.TestCase):
    def test_exact_train_subset_keeps_normalization_and_domains(self):
        prepare = load('scripts/prepare_maniskill_three_task_manifest.py')
        records = [dict(id=f'{task}_{i}', task=task, steps=3, group='maniskill_franka',
                        split='train', collection='fixture', domain='Clean' if i % 2 else 'M')
                   for task in prepare.TASKS for i in range(2000)]
        excluded = [dict(records[0], id='val', split='val'),
                    dict(records[0], id='other', task='stack_cube'),
                    dict(records[0], id='unselected', selected_for_midtrain=False)]
        result = prepare.select(dict(episodes=records + excluded,
                                     normalization_stats_sha256='preserved'))
        self.assertEqual(result['episodes'], records)
        self.assertEqual(result['total_windows'], 18000)
        self.assertEqual(result['normalization_stats_sha256'], 'preserved')
        self.assertEqual({r['domain'] for r in result['episodes']}, {'Clean', 'M'})

    def test_successful_stages_are_sequential_in_existing_job(self):
        watch = load('scripts/cluster/maniskill_three_task_ablation_job1336778.py')
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp)
            def run(command, **kwargs):
                stage = command[-1]
                final = report / stage / 'runs/fixture/checkpoint_step_14272.safetensors'
                final.parent.mkdir(parents=True)
                with final.open('wb') as stream:
                    stream.truncate(24_862_363_126)
            with patch.object(watch, 'REPORT', report), patch.object(watch.subprocess, 'run', side_effect=run) as call:
                watch.run_pair()
                self.assertEqual([c.args[0][-1] for c in call.call_args_list], list(watch.STAGES))
                self.assertTrue(all('--jobid=1336778' in c.args[0] for c in call.call_args_list))
                self.assertTrue(all('--overlap' not in c.args[0] for c in call.call_args_list))

    def test_failed_first_training_does_not_start_second(self):
        watch = load('scripts/cluster/maniskill_three_task_ablation_job1336778.py')
        with tempfile.TemporaryDirectory() as temp, patch.object(watch, 'REPORT', Path(temp)):
            with patch.object(watch.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'srun')) as call:
                with self.assertRaises(subprocess.CalledProcessError):
                    watch.run_pair()
                self.assertEqual(call.call_count, 1)

    def test_existing_mhan_job_uses_independent_output(self):
        with patch.dict('os.environ', {'OPENWAM_ABLATION_JOB_ID': '1334951'}):
            watch = load('scripts/cluster/maniskill_three_task_ablation_job1336778.py')
        self.assertEqual(watch.JOB, '1334951')
        self.assertEqual(watch.REPORT.name, 'three_task_init_ablation_job1334951')


if __name__ == '__main__':
    unittest.main()
