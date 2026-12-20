"""Measure full Guide+Sidecar generation on real train observations, without a simulator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--strategy', choices=['eager', 'ffn', 'sidecar', 'full_default', 'native', 'full_autotune'], required=True)
    parser.add_argument('--model-mode', choices=['full_sidecar', 'sidecar_off', 'foundation'], default='full_sidecar')
    parser.add_argument('--warm-samples', type=int, default=6)
    args = parser.parse_args()
    assert args.warm_samples >= 2
    args.output.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from benchmarks.robotwin.sidecar_fast_runtime import install
    from openwam.dataloader.maniskill_archive import ManiSkillArchiveDataset
    from openwam.deploy.optimizations import DiTVelocityCache
    from openwam.deploy.server import build_server_from_config, _log_attention_backends
    from openwam.model.architectures.dual_system.joint_self_attn import DualSystemSelfAttnArchitecture

    torch.set_num_threads(4)
    install()
    deploy = OmegaConf.load('configs/deploy.yaml')
    deploy.optimization.compile.enabled = False
    deploy.optimization.decode_video = False
    server = build_server_from_config(deploy, str(args.checkpoint), device='cuda:0')
    engine, arch = server.engine, server.engine.architecture
    if args.model_mode == 'foundation':
        assert not hasattr(arch, 'sidecar')
    else:
        assert arch.sidecar_enabled and arch.guided_read_enabled
        assert abs(arch.grounding_guidance_strength - 0.5) < 1e-6
        if args.model_mode == 'sidecar_off':
            arch.sidecar_enabled = False
            arch.sidecar.to('cpu')
    (args.output/'model_loaded.json').write_text(json.dumps(dict(mode=args.model_mode, pid=os.getpid()))+'\n')
    _log_attention_backends(__import__('logging').getLogger('benchmark'))
    data_cfg = OmegaConf.create(dict(manifest_path=str(args.manifest), epoch_alignment=256,
                                    auxiliary=False, color_jitter={'enabled': False},
                                    patchwam_augmentation={'enabled': False}))
    dataset = ManiSkillArchiveDataset.from_config(data_cfg)
    fixtures, seen, offset = [], set(), 0
    for record in dataset.records:
        if record['task'] not in seen:
            sample = dataset[offset]
            with np.load(dataset.root / record['numeric']) as raw:
                proprio = raw['state'][0].copy()
            fixtures.append(dict(prompt=sample['prompt'], first_frame_image=[sample['video'][0]],
                                 proprio=proprio, num_frames=33, video_num_frames=9,
                                 height=384, width=320, seed=42))
            seen.add(record['task'])
        offset += record['steps']
    assert len(fixtures) == 2
    fixture_provenance = [dict(prompt=f['prompt'], rgb_sha256=hashlib.sha256(np.asarray(f['first_frame_image'][0]).tobytes()).hexdigest(),
                               proprio_sha256=hashlib.sha256(np.asarray(f['proprio']).tobytes()).hexdigest()) for f in fixtures]
    report = dict(strategy=args.strategy, model_mode=args.model_mode, checkpoint=str(args.checkpoint), device=torch.cuda.get_device_name(0),
                  dtype=str(arch.dtype), sidecar_taps=list(arch.tap_blocks) if args.model_mode=='full_sidecar' else [],
                  fixtures=fixture_provenance,
                  guide_strength=getattr(arch, 'grounding_guidance_strength', 0), action_horizon=32,
                  full_sidecar=args.model_mode == 'full_sidecar', decode_video=False, batch_size=1, variants=[],
                  timing_scope='engine.generate includes RGB VAE, hot/cold text, full denoising and CPU actions; excludes sensor/network/image decoding',
                  gpu_visibility=os.environ.get('CUDA_VISIBLE_DEVICES'), quality_evaluation=False)
    calls = []
    read_refine = arch.sidecar.read_refine if hasattr(arch, 'sidecar') else None
    write_action = arch.sidecar.write_action if hasattr(arch, 'sidecar') else None
    writes = []
    def probe(*a, **kw):
        calls.append(dict(guidance_strength=float(kw.get('guidance_strength', 0)),
                          guided=kw.get('grounding_output') is not None))
        return read_refine(*a, **kw)
    def write_probe(*a, **kw):
        writes.append(True)
        return write_action(*a, **kw)
    if read_refine is not None:
        arch.sidecar.read_refine = probe
        arch.sidecar.write_action = write_probe
    engine._dit_cache = None
    with torch.inference_mode():
        baseline = engine.generate(dict(fixtures[0], denoise_steps=10))['actions']
    if read_refine is not None:
        arch.sidecar.read_refine = read_refine
        arch.sidecar.write_action = write_action
    if args.model_mode == 'full_sidecar':
        assert calls and writes and any(c['guided'] and c['guidance_strength'] > 0 for c in calls)
    else:
        assert not calls and not writes, 'Backbone-only inference invoked Sidecar'
    report['guide_probe'] = dict(calls=len(calls), write_calls=len(writes), guided_calls=sum(c['guided'] for c in calls))
    baseline = np.asarray(baseline)
    assert baseline.shape[0] == 32 and np.isfinite(baseline).all()
    engine._dit_cache = DiTVelocityCache(cosine_threshold=.99, max_consecutive_skips=3)
    with torch.inference_mode():
        cached_baseline = np.asarray(engine.generate(dict(fixtures[0], denoise_steps=10))['actions'])
    cache_references = {(.99, 3): cached_baseline}
    for threshold, skips in ((.95, 6), (.90, 9)):
        engine._dit_cache = DiTVelocityCache(cosine_threshold=threshold, max_consecutive_skips=skips)
        with torch.inference_mode():
            cache_references[(threshold, skips)] = np.asarray(engine.generate(dict(fixtures[0], denoise_steps=10))['actions'])
    budget_references = {}
    for steps in (5, 3, 1, 20):
        engine._dit_cache = DiTVelocityCache(cosine_threshold=.99, max_consecutive_skips=3)
        with torch.inference_mode():
            budget_references[steps] = np.asarray(engine.generate(dict(fixtures[0], denoise_steps=steps))['actions'])
    if args.strategy in ('full_default', 'full_autotune'):
        mode = 'reduce-overhead' if args.strategy == 'full_default' else 'max-autotune'
        arch.forward = torch.compile(arch.forward, dynamic=False, fullgraph=False, mode=mode)
    elif args.strategy == 'native':
        assert args.model_mode != 'full_sidecar', 'Native MoT compile omits Sidecar'
        DualSystemSelfAttnArchitecture.apply_compile_optimizations(arch, OmegaConf.create(dict(enabled=True)))
    else:
        arch.apply_compile_optimizations(OmegaConf.create(dict(enabled=args.strategy != 'eager',
                                                             sidecar_strategy=args.strategy)))
    # Main10-step result first; speed/quality tradeoffs are labelled separately.
    variants = [(10, False, True, .99, 3), (10, True, True, .99, 3), (5, True, True, .99, 3),
                (3, True, True, .99, 3), (1, True, True, .99, 3), (20, True, True, .99, 3),
                (10, True, False, .99, 3), (10, True, True, .95, 6), (10, True, True, .90, 9)]
    for steps, cached, text_cached, threshold, skips in variants:
        engine._dit_cache = DiTVelocityCache(cosine_threshold=threshold, max_consecutive_skips=skips) if cached else None
        saved_prompt_cache = engine._prompt_embed_cache
        if not text_cached:
            engine._prompt_embed_cache = None
        times, errors, same_setting_checks = [], [], []
        try:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                engine.generate(dict(fixtures[0], denoise_steps=steps))
            torch.cuda.synchronize()
            cold = time.perf_counter() - start
            for index in range(args.warm_samples + 2):
                condition = dict(fixtures[index % 2], denoise_steps=steps)
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    result = engine.generate(condition)['actions']
                if torch.is_tensor(result):
                    result = result.detach().float().cpu().numpy()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                assert np.asarray(result).shape == baseline.shape and np.isfinite(result).all()
                if index % 2 == 0:
                    errors.append(float(np.max(np.abs(np.asarray(result) - baseline))))
                    reference = (cache_references[(threshold, skips)] if cached else baseline) if steps==10 else budget_references[steps]
                    same_setting_checks.append(bool(np.allclose(result, reference, atol=.005, rtol=.01)))
                if index >= 2:
                    times.append(elapsed)
            median = float(np.median(times))
            variant = dict(denoise_steps=steps, velocity_cache=cached, prompt_cache=text_cached,
                           cache_threshold=threshold if cached else None, max_skips=skips if cached else None,
                           cache_is_approximate=cached, reduced_steps_quality_unverified=steps < 10,
                           cold_seconds=cold, warm_seconds=times, median_seconds=median,
                           p95_seconds=float(np.percentile(times,95)), min_seconds=min(times),
                           chunks_per_second=1/median, action_positions_per_second=32/median,
                           max_action_deviation_from_eager10=max(errors),
                           compile_equivalence_passed=all(same_setting_checks) if same_setting_checks else None,
                           cache_stats=engine._dit_cache.stats if cached else None,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated())
            report['variants'].append(variant)
            (args.output/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
            print('SPEED_VARIANT',json.dumps(variant),flush=True)
        finally:
            engine._prompt_embed_cache = saved_prompt_cache
    from torch._inductor import metrics
    report['generated_kernels'] = metrics.generated_kernel_count
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
