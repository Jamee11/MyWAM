from pathlib import Path
import os

from hydra import compose, initialize_config_dir
import pytest


def configs():
    os.environ.setdefault('ALOHA10_MANIFEST','/tmp/audited_clean50.json')
    os.environ.setdefault('ALOHA10_FOUNDATION','/tmp/foundation')
    os.environ.setdefault('ALOHA10_OUTPUT','/tmp/new_runs')
    with initialize_config_dir(config_dir=str(Path('configs').resolve()),version_base=None):
        return {name:compose(config_name=f'train_aloha10_stage_{name}_5epochs') for name in ['full','shallow','middle','deep','baseline']}


def test_five_groups_match_data_update_budget_and_backbone_optimizer():
    plans=configs();reference=plans['full']
    for name,c in plans.items():
        assert c.training.batch_size==32 and c.training.gradient_accumulation_steps==2
        assert c.training.num_epochs==5 and c.training.max_steps is None
        assert c.training.learning_rate==c.training.action_lr==c.training.video_lr==1e-4
        assert c.training.finetune_ckpt_path==reference.training.finetune_ckpt_path
        assert c.training.resume_ckpt_path is None and c.training.sidecar_lr_screen is None
        assert not c.training.save_full_states_for_resume and not c.training.keep_final_resume_state
        assert c.training.save_optimizer_steps==5000 and c.training.keep_last_k_ckpts==2
        assert c.dataloader.tasks==reference.dataloader.tasks and len(c.dataloader.tasks)==10
        assert c.dataloader.patchwam_augmentation==reference.dataloader.patchwam_augmentation
        assert c.dataloader.patchwam_augmentation.enabled and not c.dataloader.color_jitter.enabled
        assert c.dataloader.epoch_alignment==256 and c.project.seed==42
        if name=='baseline':
            assert c.model.architecture.variant=='joint_self_attn'
            assert c.model.architecture.relational_sidecar is None and not c.dataloader.auxiliary
        else:
            ea=c.model.architecture.relational_sidecar
            assert ea.stage=='joint' and ea.foundation_warmstart
            assert ea.backbone_warmup_updates==ea.isolation_warmup_updates==0
            assert not ea.grounding_guided_read.enabled and not ea.cross_appearance.enabled
            assert ea.aux_loss_scale==.5 and c.training.sidecar_lr==5e-5
    for name,index in [('shallow',0),('middle',1),('deep',2)]:
        assert list(plans[name].model.architecture.relational_sidecar.active_stage_indices)==[index]
        assert list(plans[name].model.architecture.relational_sidecar.stage_supervision_weights)==[1.]
    assert list(reference.model.architecture.relational_sidecar.active_stage_indices)==[0,1,2]
    assert reference.model.architecture.relational_sidecar.stage_supervision_weights is None


def test_dataset_default_len_is_unchanged_and_opt_in_pads_final_global_batch():
    from openwam.dataloader.ea_rsig_lite import EARSIGLiteDataset
    data=EARSIGLiteDataset.__new__(EARSIGLiteDataset);data.ends=[153133];data.epoch_alignment=1
    assert len(data)==153133
    data.epoch_alignment=256
    assert len(data)==153344
    assert len(data)//256*5==2995
