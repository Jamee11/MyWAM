from pathlib import Path

from hydra import compose, initialize_config_dir


def test_continue_preserves_sidecar_patchwam_and_one_epoch():
    with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
        old = compose(config_name='train_maniskill_archive_patchwam_1epoch')
        new = compose(config_name='train_maniskill_continue20872_rgb16k_1epoch')
    assert new.model == old.model
    assert new.model.architecture.relational_sidecar.backbone_warmup_updates == 0
    assert new.dataloader.patchwam_augmentation.enabled and not new.dataloader.color_jitter.enabled
    assert new.dataloader.type == 'maniskill_archive' and new.dataloader.epoch_alignment == 256
    t = new.training
    assert t.batch_size * t.gradient_accumulation_steps * 4 == 256
    assert t.num_epochs == 1 and t.max_steps is None and t.resume_ckpt_path is None
    assert t.save_steps == 10000 and t.save_optimizer_steps is None
    assert not t.save_full_states_for_resume and not t.keep_final_resume_state
    assert t.learning_rate == 1e-4 and t.sidecar_lr == 5e-5 and t.sidecar_lr_screen is None
