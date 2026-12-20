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
        assert 'OpenWAM-Alpha-Pretrain-Foundation-Model' in str(self._ckpt_source_dir)
        sidecar=getattr(arch,'sidecar',None)
        if variant=='baseline':
            assert sidecar is None and not self.dataset.auxiliary
        else:
            expected={'full':(7,15,23),'shallow':(7,),'middle':(15,),'deep':(23,)}[variant]
            assert arch.tap_blocks==expected and len(sidecar.stages)==len(expected)
            assert arch.training_stage=='joint' and not arch.guided_read_enabled and not arch.xa_enabled
            assert arch.backbone_warmup_updates==arch.isolation_warmup_updates==0
        report=Path(os.environ['ALOHA10_OUTPUT']).parent;report.mkdir(parents=True,exist_ok=True)
        proof=dict(variant=variant,rank=self._rank,source=str(self._ckpt_source_dir),windows=len(self.dataset),tasks=self.dataset.task_names,global_batch=256,epochs=5,optimizer_updates=2995,sidecar_stages=len(sidecar.stages) if sidecar is not None else 0,taps=list(getattr(arch,'tap_blocks',[])),guide=False,patchwam=True,full_states=False,foundation_load_report=getattr(arch,'foundation_load_report',None))
        (report/f'cpu_contract_rank{self._rank}.json').write_text(json.dumps(proof,indent=2)+'\n')
        print('ALOHA10_CPU_CONTRACT',json.dumps(proof),flush=True)
        return original(self,optimizer,dataloader,scheduler)
    OpenWAMTrainer.prepare_accelerate=prepare
    from scripts.cluster.train_sidecar_metrics import main as metrics
    metrics()


if __name__=='__main__':main()
