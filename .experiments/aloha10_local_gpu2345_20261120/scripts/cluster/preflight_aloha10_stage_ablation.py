"""Check the shared real data and five resolved recipes without initializing a GPU model."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    import numpy as np
    from hydra import compose,initialize_config_dir
    from omegaconf import OmegaConf
    from openwam.dataloader.ea_rsig_lite import EARSIGLiteDataset
    manifest=Path(os.environ['ALOHA10_MANIFEST'])
    data=json.loads(manifest.read_text())
    report=Path(os.environ['ALOHA10_PREFLIGHT_REPORT']);report.mkdir(parents=True,exist_ok=True)
    with initialize_config_dir(config_dir=str(ROOT/'configs'),version_base=None):
        configs={name:compose(config_name=f'train_aloha10_stage_{name}_5epochs') for name in ['full','shallow','middle','deep','baseline']}
    base=configs['full'];names=set(base.dataloader.tasks)
    rows=[row for row in data['tasks'] if row['name'] in names]
    assert len(rows)==10 and all(len(row['episodes'])==50 for row in rows)
    episodes=[ep for row in rows for ep in row['episodes']]
    for ep in episodes:
        raw=Path(ep['path']);st=raw.stat()
        assert (st.st_size,st.st_mtime_ns)==(ep['size'],ep['mtime_ns']),raw
        labels=Path(ep['labels']);assert hashlib.sha256(labels.read_bytes()).hexdigest()==ep['labels_sha256'],labels
    dataset=EARSIGLiteDataset.from_config(base.dataloader)
    raw_windows=dataset.ends[-1]
    assert raw_windows==153133 and len(dataset)==153344
    offsets=[0]+dataset.ends[:-1]
    samples=[]
    for offset,name in zip(offsets,dataset.task_names):
        sample=dataset[offset]
        assert tuple(sample['action'].shape)==(32,80) and tuple(sample['ea_targets'].shape)==(1,130)
        assert np.isfinite(sample['action']).all() and np.isfinite(sample['ea_targets'].numpy()).all()
        samples.append(dict(task=name,actions_shape=list(sample['action'].shape),ea_target_shape=list(sample['ea_targets'].shape)))
    for name,c in configs.items():
        assert c.dataloader.tasks==base.dataloader.tasks and c.dataloader.patchwam_augmentation==base.dataloader.patchwam_augmentation
        assert c.training.batch_size==32 and c.training.gradient_accumulation_steps==2 and c.training.num_epochs==5
        assert not c.training.save_full_states_for_resume and not c.training.keep_final_resume_state
        assert c.training.finetune_ckpt_path==os.environ['ALOHA10_FOUNDATION']
        if name!='baseline':
            ea=c.model.architecture.relational_sidecar
            assert not ea.grounding_guided_read.enabled and ea.backbone_warmup_updates==ea.isolation_warmup_updates==0
        else:
            assert c.model.architecture.relational_sidecar is None and not c.dataloader.auxiliary
        OmegaConf.save(c,report/f'{name}_resolved.yaml',resolve=True)
    foundation=Path(os.environ['ALOHA10_FOUNDATION'])/'checkpoint_step_154000.safetensors'
    with foundation.open('rb') as f:n=int.from_bytes(f.read(8),'little');header=json.loads(f.read(n))
    assert not any(k.startswith('sidecar.') for k in header)
    assert 8+n+max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')==foundation.stat().st_size
    result=dict(episodes=500,tasks=dataset.task_names,raw_windows=raw_windows,aligned_windows=len(dataset),updates_per_epoch=599,epochs=5,optimizer_updates=2995,microsteps=5990,final_filename='checkpoint_step_2995.safetensors',source_manifest=str(manifest),source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),normalization_sha256=data['normalization_stats_sha256'],samples=samples,gpu_training_verified=False)
    (report/'READY.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ALOHA10_PREFLIGHT_READY',json.dumps(result),flush=True)


if __name__=='__main__':main()
