from pathlib import Path

from hydra import compose, initialize_config_dir


def test_piper_baseline_keeps_original_wam_and_full_train_contract():
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / 'configs'), version_base=None):
        cfg = compose(config_name='train_piper_archive_baseline_2epochs')
    assert cfg.model.architecture.variant == 'joint_self_attn'
    assert not cfg.model.architecture.get('relational_sidecar', {}).get('enabled', False)
    assert cfg.dataloader.type == 'piper_archive' and cfg.dataloader.epoch_alignment == 256
    assert not cfg.dataloader.auxiliary
    assert cfg.dataloader.color_jitter.enabled and not cfg.dataloader.patchwam_augmentation.enabled
    assert cfg.training.batch_size == 64 and cfg.training.gradient_accumulation_steps == 1
    assert cfg.training.num_epochs == 2 and cfg.training.resume_ckpt_path is None
    assert cfg.training.lambda_action == cfg.training.lambda_video == 1
    assert 'Foundation-Model/checkpoint_step_154000' in cfg.training.finetune_ckpt_path
