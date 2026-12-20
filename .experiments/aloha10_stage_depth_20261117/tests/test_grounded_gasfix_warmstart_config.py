"""Keep the successful Grounding joint recipe when loading its saved 2K weights."""
from pathlib import Path

from hydra import compose, initialize_config_dir


def test_grounded_gasfix_is_full_joint_training_from_existing_weights():
    with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
        old = compose(config_name='train_sidecar_grounded_joint10epoch_4gpu')
        new = compose(config_name='train_sidecar_grounded_gasfix_warmstart_4gpu_10epochs')
    assert new.model == old.model and new.dataloader == old.dataloader
    sidecar = new.model.architecture.relational_sidecar
    assert sidecar.backbone_warmup_updates == 0
    assert sidecar.isolation_warmup_updates == 0
    assert sidecar.grounding_guided_read.enabled
    assert sidecar.grounding_guided_read.strength == .5
    assert new.dataloader.patchwam_augmentation.enabled
    training = new.training
    assert training.num_epochs == 10 and training.max_steps is None
    assert training.resume_ckpt_path is None and training.stop_after_optimizer_updates is None
    assert training.batch_size * training.gradient_accumulation_steps * 4 == 256
    assert training.learning_rate == 1e-4 and training.sidecar_lr == 5e-5
    assert training.save_optimizer_steps == 5000
    assert not training.save_full_states_for_resume and not training.keep_final_resume_state
    assert training.keep_last_k_ckpts == 2
    old_training, new_training = dict(old.training), dict(training)
    for key in ('output_path', 'keep_last_k_ckpts'):
        old_training.pop(key)
        new_training.pop(key)
    assert old_training == new_training
