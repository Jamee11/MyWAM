import importlib.util,json,os,runpy,unittest
from pathlib import Path
from unittest.mock import patch
from hydra import initialize_config_dir,compose
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('piper_clean',ROOT/'scripts/prepare_piper_clean_manifest.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class PiperCleanPlanTests(unittest.TestCase):
 def test_filters_train_clean_piper_without_changing_stats(self):
  base=dict(group='robotwin_piper',split='train',domain='Clean',selected_for_midtrain=True,steps=7,collection='robotwin_base',task='task')
  rows=[dict(base,id='ok'),dict(base,id='random',domain='DR/M'),dict(base,id='val',split='val'),dict(base,id='other',group='maniskill_franka'),dict(base,id='unused',selected_for_midtrain=False)]
  source=dict(episodes=rows,normalization_stats_sha256='same',normalization_stats='norm.npy')
  result=m.select(source)
  self.assertEqual([r['id'] for r in result['episodes']],['ok'])
  self.assertEqual(result['normalization_stats_sha256'],'same');self.assertEqual(len(source['episodes']),5)
 def test_warmup_and_fresh_five_epochs_are_separate(self):
  with patch.dict(os.environ,PIPER_INITIAL_CKPT='/tmp/example.safetensors'):
   with initialize_config_dir(version_base=None,config_dir=str(ROOT/'configs')):
    warm=compose(config_name='train_piper_clean_grounded_warmup500');joint=compose(config_name='train_piper_clean_grounded_joint5epochs')
   self.assertEqual(warm.model.architecture.relational_sidecar.backbone_warmup_updates,500)
   self.assertEqual(warm.training.stop_after_optimizer_updates,500)
   self.assertEqual(joint.model.architecture.relational_sidecar.backbone_warmup_updates,0)
   self.assertIsNone(joint.training.stop_after_optimizer_updates)
   self.assertEqual(joint.training.num_epochs,5);self.assertIsNone(joint.training.resume_ckpt_path)
   for cfg in (warm,joint):
    self.assertEqual(cfg.training.batch_size*cfg.training.gradient_accumulation_steps*4,256)
    self.assertTrue(cfg.model.architecture.relational_sidecar.grounding_guided_read.enabled)
    self.assertTrue(cfg.dataloader.patchwam_augmentation.enabled)
    self.assertFalse(cfg.training.save_full_states_for_resume)
 def test_editable_watcher_can_target_the_new_allocation(self):
  with patch.dict(os.environ,OPENWAM_DEFAULT_JOB_ID='1341926',OPENWAM_DEFAULT_REPORT='/tmp/piper-control',OPENWAM_DEFAULT_COMMAND='/tmp/piper.sh'):
   cfg=runpy.run_path(str(ROOT/'scripts/cluster/job1336778_clean_watch.py'))
  self.assertEqual(cfg['JOB'],'1341926');self.assertEqual(str(cfg['COMMAND']),'/tmp/piper.sh')

if __name__=='__main__':unittest.main()
