import torch
from safetensors.torch import save_file

from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture
from tests.test_ea_rsig_lite import target
from tests.test_relational_sidecar import inputs, make


def test_backbone_aux_heads_keep_policy_forward_and_supervision(make, tmp_path):
    backbone = make(cls=DualSystemSelfAttnArchitecture)
    model = make(backbone_aux_only=True, aux_loss_scale=0.5)
    weights = tmp_path / "foundation.safetensors"
    save_file(backbone.state_dict(), weights)
    model.load_checkpoint(weights)
    assert not any(k.startswith("sidecar.stages.") or k == "sidecar.role_tokens" for k in model.state_dict())

    data, actions = inputs(), torch.randn(1, 32, 80)
    reference = backbone(actions, torch.ones(1), **data)
    video, predicted, outputs = model.forward_with_aux(actions, torch.ones(1), **data)
    assert len(outputs) == 3
    for a, b in zip((video, predicted), reference, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    for output in outputs:
        output["read_hidden"].retain_grad()
    losses = [model.sidecar.heads.losses(output, target()) for output in outputs]
    weights = model.loss_weights
    loss = model.aux_loss_scale * (
        sum(weights[key] * value for key, value in losses[-1].items())
        + model.deep_supervision * (weights["ground"] * losses[0]["ground"] + weights["relation"] * losses[1]["relation"])
    )
    loss.backward()
    assert all(x["read_hidden"].grad.abs().sum().item() > 0 for x in outputs)
    assert model.sidecar.heads.plan.weight.grad.abs().sum().item() > 0
