from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def test_midtrain_two_epochs_only_adds_guide_and_explicit_budget():
    with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
        previous = compose(config_name='train_maniskill_continue20872_rgb16k_1epoch')
        new = compose(config_name='train_maniskill_midtrain56892_grounded_2epochs')
    guide = new.model.architecture.relational_sidecar.grounding_guided_read
    assert guide.enabled and guide.strength == .5 and guide.uniform_mix == .5 and guide.ramp_updates == 1000
    model = OmegaConf.to_container(new.model, resolve=False)
    del model['architecture']['relational_sidecar']['grounding_guided_read']
    assert model == OmegaConf.to_container(previous.model, resolve=False)
    assert new.dataloader == previous.dataloader
    t = new.training
    assert t.num_epochs == 2 and t.batch_size * t.gradient_accumulation_steps * 4 == 256
    assert t.resume_ckpt_path is None and t.max_steps is None
    assert t.save_optimizer_steps == 5000 and t.save_steps
    assert not t.save_full_states_for_resume and not t.keep_final_resume_state
    assert new.model.architecture.relational_sidecar.backbone_warmup_updates == 0
    assert t.learning_rate == 1e-4 and t.sidecar_lr == 5e-5 and t.sidecar_lr_screen is None
