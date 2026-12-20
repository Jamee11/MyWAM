"""Trainable single-stage ablations retain all EA objectives and matched initialization."""
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.test_relational_sidecar import make, inputs
from tests.test_ea_rsig_lite import target


@pytest.mark.parametrize('index',[0,1,2])
def test_one_stage_executes_only_the_selected_depth_and_preserves_initialization(make,monkeypatch,index):
    torch.manual_seed(123)
    full=make()
    torch.manual_seed(123)
    single=make(active_stages=[index])
    assert single.tap_blocks==(index,) and len(single.sidecar.stages)==1
    for k,v in full.sidecar.heads.state_dict().items():
        torch.testing.assert_close(single.sidecar.heads.state_dict()[k],v,rtol=0,atol=0)
    for k,v in full.sidecar.stages[index].state_dict().items():
        torch.testing.assert_close(single.sidecar.stages[0].state_dict()[k],v,rtol=0,atol=0)
    assert not any(k.startswith('sidecar.stages.1.') for k in single.state_dict())
    driver=single.build_mot_driver();single._mot_driver=driver
    step=driver.step;read=single.sidecar.read_refine;write=single.sidecar.write_action
    current=[];reads=[];writes=[]
    def record_step(layer,*a,**kw):
        current[:]=[layer]
        return step(layer,*a,**kw)
    def record_read(*a,**kw):
        reads.append((current[0],a[0]));return read(*a,**kw)
    def record_write(*a,**kw):
        writes.append((current[0],a[0]));return write(*a,**kw)
    monkeypatch.setattr(driver,'step',record_step)
    monkeypatch.setattr(single.sidecar,'read_refine',record_read)
    monkeypatch.setattr(single.sidecar,'write_action',record_write)
    x=inputs();video,actions=single(torch.randn(1,32,80),torch.ones(1),**x)
    assert reads==[(index,0)] and writes==[(index,0)]
    assert torch.isfinite(video).all() and torch.isfinite(actions).all()


@pytest.mark.parametrize('index',[0,1,2])
@pytest.mark.parametrize('allocation',[None,[1.]])
def test_single_stage_all_head_gradients_keep_full_three_stage_coefficient_budget(make,monkeypatch,index,allocation):
    model=make(active_stages=[index],stage_supervision_weights=allocation,aux_loss_scale=.5)
    leaves={k:torch.tensor(2.,requires_grad=True) for k in ['ground','relation','plan']}
    monkeypatch.setattr(model.sidecar.heads,'losses',lambda *_:leaves)
    x=inputs()
    result=model.compute_loss(actions=torch.randn(1,32,80),input_latents=x['latents'],first_frame_latents=x['first_frame_latents'],context=x['context'],context_mask=x['context_mask'],proprio=x['proprio'],proprio_mask=x['_proprio_sample_mask'],fuse_vae_embedding_in_latents=True,ea_targets=target())
    result['loss'].backward()
    for k,v in leaves.items():
        expected=.5*model.loss_weights[k]*(1.1 if k!='plan' else 1)
        assert v.grad.item()==pytest.approx(expected)
    assert all(f'loss_ea_{k}' in result for k in leaves)


def test_single_stage_loads_foundation_and_reloads_its_own_checkpoint(make,tmp_path):
    full=make();source=tmp_path/'foundation.safetensors'
    save_file({k:v.contiguous() for k,v in full.state_dict().items() if not k.startswith('sidecar.')},source)
    single=make(active_stages=[1]);single.load_checkpoint(source)
    other=make(active_stages=[1]);other.load_state_dict(single.state_dict(),strict=True)
    x=inputs();actions=torch.randn(1,32,80)
    for a,b in zip(single(actions,torch.ones(1),**x),other(actions,torch.ones(1),**x)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@pytest.mark.parametrize('indices',[[],[1,0],[0,0],[3],[True]])
def test_invalid_active_stage_indices(make,indices):
    with pytest.raises(ValueError,match='Active stage indices'):make(active_stages=indices)
