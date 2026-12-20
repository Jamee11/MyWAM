"""The existing metrics entrypoint with a per-rank contract for this matched ablation."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    from openwam.train.openwam_trainer import OpenWAMTrainer
    original=OpenWAMTrainer.prepare_accelerate
    def prepare(self,optimizer,dataloader,scheduler):
        variant=os.environ['ALOHA10_VARIANT'];arch=self.architecture;t=self.cfg.training
        assert len(self.dataset)==153344 and len(self.dataset.task_names)==10
        assert self.accelerator.num_processes==4 and t.batch_size==32 and t.gradient_accumulation_steps==2
        assert t.num_epochs==5 and t.resume_ckpt_path is None and not t.save_full_states_for_resume
        assert all(getattr(reader,'_patchwam_augmentation',None) is not None for reader in self.dataset.readers)
        component=os.environ.get('ALOHA10_COMPONENT')
        warmup=component=='guide_warmup100'
        warmstarted=component=='guide_full_after_warmup100'
        if warmstarted:
            source=Path(self._ckpt_source_dir)
            assert source.name=='checkpoint_step_100.safetensors'
            assert source.is_relative_to(Path(os.environ['ALOHA10_OUTPUT']).parents[1]/'guide_warmup100'/'runs')
        else:
            assert 'OpenWAM-Alpha-Pretrain-Foundation-Model' in str(self._ckpt_source_dir)
        assert t.stop_after_optimizer_updates == (100 if warmup else None)
        sidecar=getattr(arch,'sidecar',None)
        stages=len(getattr(sidecar,'stages',()))
        if variant=='baseline':
            assert sidecar is None and not self.dataset.auxiliary
        else:
            expected={'full':(7,15,23),'shallow':(7,),'middle':(15,),'deep':(23,)}[variant]
            assert arch.tap_blocks==expected
            assert arch.backbone_aux_only == (component == 'backbone_aux_only')
            assert stages == (0 if arch.backbone_aux_only else len(expected))
            assert arch.training_stage=='joint' and arch.guided_read_enabled == (component == 'guide_on' or warmup or warmstarted) and not arch.xa_enabled
            token_group = component.removeprefix('no_').removesuffix('_tokens') if component and component.endswith('_tokens') else None
            assert getattr(sidecar, 'disabled_token_group', None) == token_group
            assert arch.backbone_warmup_updates==(100 if warmup else 0)
            assert arch.isolation_warmup_updates==0
        report=Path(os.environ['ALOHA10_OUTPUT']).parent;report.mkdir(parents=True,exist_ok=True)
        proof=dict(variant=variant,rank=self._rank,source=str(self._ckpt_source_dir),windows=len(self.dataset),tasks=self.dataset.task_names,global_batch=256,epochs=5,optimizer_updates=100 if warmup else 2995,sidecar_stages=stages,taps=list(getattr(arch,'tap_blocks',[])),guide=getattr(arch,"guided_read_enabled",False),patchwam=True,full_states=False,foundation_load_report=getattr(arch,'foundation_load_report',None))
        if os.environ.get("ALOHA10_COMPONENT"):
            proof.update(component=os.environ["ALOHA10_COMPONENT"], token_group=getattr(sidecar,"disabled_token_group",None), backbone_aux_only=arch.backbone_aux_only,
                         loss_weights=arch.loss_weights, aux_loss_scale=arch.aux_loss_scale,
                         action_conditioning=getattr(sidecar,"action_conditioning",False), refine_attention=getattr(sidecar,"refine_attention",False))
        (report/f'cpu_contract_rank{self._rank}.json').write_text(json.dumps(proof,indent=2)+'\n')
        print('ALOHA10_CPU_CONTRACT',json.dumps(proof),flush=True)
        return original(self,optimizer,dataloader,scheduler)
    OpenWAMTrainer.prepare_accelerate=prepare
    from scripts.cluster.train_sidecar_metrics import main as metrics
    metrics()


if __name__=='__main__':main()
