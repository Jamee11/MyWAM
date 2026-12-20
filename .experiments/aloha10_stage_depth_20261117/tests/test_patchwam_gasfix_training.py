"""Best-recipe contract and the numerical probe's production launch gate."""
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import pytest

from scripts.cluster.check_grad_accumulation import CASES, verify


def test_corrected_run_preserves_best_recipe_and_total_budget():
    with initialize_config_dir(config_dir=str(Path('configs').resolve()), version_base=None):
        old = compose(config_name='train_relational_sidecar_aloha50_patchwam_c2r_10epochs')
        new = compose(config_name='train_sidecar_patchwam_gasfix_4gpu_10epochs')
    assert new.model == old.model and new.dataloader == old.dataloader
    assert new.model.architecture.relational_sidecar.backbone_warmup_updates == 2000
    assert new.training.sidecar_lr_screen == 'wam_ramp' and new.training.sidecar_wam_ramp_updates == 100
    assert new.training.num_epochs == 10 and new.training.max_steps is None
    assert new.training.learning_rate == 1e-4 and new.training.sidecar_lr == 5e-5
    assert new.training.batch_size == 32 and new.training.gradient_accumulation_steps == 2
    assert new.training.warmup_ratio == .05 and new.training.resume_ckpt_path is None
    assert new.training.save_optimizer_steps == 5000 and not new.training.save_full_states_for_resume


@pytest.mark.parametrize('bad_gradient', [False, True])
def test_probe_checks_actual_gradient_vectors_and_allows_only_mean(tmp_path, bad_gradient):
    for name, (gas, fixed) in CASES.items():
        scale = 2 if name == 'acc2_old' else 1
        if bad_gradient and name == 'acc2_fixed': scale = 2
        row = dict(world_size=4, engine_forward_calls=0, deepspeed='0.18.9',
                   gradient=[.2 * scale, -.3 * scale], parameters_after=[.1, .2])
        (tmp_path / f'{name}.json').write_text(json.dumps(row))
    if bad_gradient:
        with pytest.raises(AssertionError): verify(tmp_path)
    else:
        result = verify(tmp_path)
        assert result['passed'] and result['gradient_norm_ratios']['acc2_old'] == pytest.approx(2)
