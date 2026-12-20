"""Piper EEF20 Flask adapter; does not connect to or move hardware."""
import argparse
import hmac
import io
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmarks.real_robot.piper.client_repo.inference.contract import SCHEMA, state20, action_chunk


def create_app(infer, token, metadata, record_dir):
    from flask import Flask, jsonify, request, g
    from PIL import Image
    if len(token) < 16:
        raise ValueError('Use a token of at least 16 characters')
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    lock = threading.Lock()
    record_dir = Path(record_dir)
    record_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    @app.before_request
    def auth():
        if not hmac.compare_digest(request.headers.get('Authorization', ''), 'Bearer '+token):
            return jsonify(error='Unauthorized'), 401

    @app.get('/health')
    def health():
        return jsonify(schema=SCHEMA, horizon=32, action_dim=20, **metadata)

    @app.post('/api/inference')
    def predict():
        if not lock.acquire(blocking=False):
            return jsonify(error='Model busy'), 409
        folder = None
        try:
            folder = record_dir / uuid.uuid4().hex
            folder.mkdir(mode=0o700)
            g.inference_record_dir = folder
            received = time.time_ns()
            (folder/'record_meta.json').write_text(json.dumps(dict(
                record_id=folder.name, received_unix_ns=received,
                received_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                model=metadata, scope='Request observation and all predicted action rows; not executed robot feedback'))+'\n')
            if set(request.files) != {'json', 'front', 'left', 'right'}:
                raise ValueError('Send multipart json, front, left, right')
            raw = request.files['json'].read()
            (folder/'request.json').write_bytes(raw)
            query = json.loads(raw)
            if query.get('schema') != SCHEMA or not isinstance(query.get('prompt'), str) or not query['prompt'].strip():
                raise ValueError('Expected EEF20 schema and nonempty prompt')
            state = state20(query['state'])
            images, raw_images = [], []
            for name in ('front', 'left', 'right'):
                content = request.files[name].read()
                with Image.open(io.BytesIO(content)) as image:
                    if image.width * image.height > 8000000:
                        raise ValueError('Image too large')
                    images.append(image.convert('RGB'))
                    suffix = '.jpg' if image.format == 'JPEG' else '.png' if image.format == 'PNG' else '.img'
                (folder/(name+suffix)).write_bytes(content)
                raw_images.append(content)
            started = time.monotonic()
            actions = action_chunk(infer(images, state, query['prompt']))
            result = dict(schema=SCHEMA, actions=actions.tolist(), **metadata,
                          record_id=folder.name, completed_unix_ns=time.time_ns(),
                          latency_ms=1000*(time.monotonic()-started))
            (folder/'response.json').write_text(json.dumps(result)+'\n')
            import numpy as np
            np.save(folder/'state.npy', state)
            np.save(folder/'actions.npy', actions)
            return jsonify(result)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            if folder is not None:
                (folder/'error.json').write_text(json.dumps(dict(error=str(exc),http_status=400))+'\n')
            return jsonify(error=str(exc)), 400
        except Exception as exc:
            if folder is not None:
                (folder/'error.json').write_text(json.dumps(dict(error='Inference failed',http_status=500,
                    exception_type=type(exc).__name__,detail=str(exc),traceback=traceback.format_exc()))+'\n')
            app.logger.exception('Inference failed')
            return jsonify(error='Inference failed; do not replay old actions'), 500
        finally:
            lock.release()
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=5902)
    p.add_argument('--token-file', type=Path, required=True)
    p.add_argument('--record-dir', type=Path, default=ROOT/'outputs/real_robot/piper12000/inference_records')
    p.add_argument('--min-free-gib', type=float, default=35)
    p.add_argument('--split-text-encoder', action='store_true', help='Policy on visible GPU0, T5 on visible GPU1')
    p.add_argument('--wait-for-capacity', action='store_true', help='Keep CPU-loaded model and wait for parameter memory plus runtime headroom')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from openwam.deploy.server import build_server_from_config
    from openwam.deploy.obs_preprocess import ObsPreprocessor
    from openwam.dataloader.transforms.multiview import format_prompt_for_inference
    from benchmarks.real_robot.serve_maniskill_flask import sha256

    checkpoint = args.checkpoint.resolve(strict=True)
    cfg = OmegaConf.load(checkpoint.parent/'config.yaml')
    contract = json.loads((checkpoint.parent/'relational_sidecar_contract.json').read_text())
    if (cfg.dataloader.type != 'piper_archive' or cfg.dataloader.action_mode != 'eef' or
            list(cfg.dataloader.unify_action_map) != ['0-9', '34-43'] or
            contract['embodiment'] != 'robotwin_piper' or contract['arm_present'] != [1, 1]):
        raise ValueError('Need a dual-arm absolute EEF20 Piper archive checkpoint')
    token = args.token_file.read_text().strip()
    if len(token) < 16:
        p.error('Token must be at least 16 characters')
    expected_devices = 2 if args.split_text_encoder else 1
    if not torch.cuda.is_available() or torch.cuda.device_count() != expected_devices:
        raise ValueError(f'Expose {expected_devices} GPU(s) using CUDA_VISIBLE_DEVICES')
    if torch.cuda.mem_get_info()[0] < args.min_free_gib * 2**30:
        raise RuntimeError(f'Need at least {args.min_free_gib}GiB free')
    deploy = OmegaConf.load(ROOT/'configs/deploy.yaml')
    deploy.optimization.compile.enabled = False
    deploy.optimization.dit_cache.enabled = False
    deploy.optimization.decode_video = False
    OmegaConf.update(deploy, 'inference.cfg_scale', 1.0)
    deploy.inference.inference_horizon = 32
    model = build_server_from_config(deploy, str(checkpoint.parent), device='cpu', ckpt_name=checkpoint.name)
    if args.wait_for_capacity:
        from benchmarks.real_robot.maniskill_split_placement import wait_for_capacity
        architecture = model.engine.architecture
        text_ids = {id(param) for param in architecture.video_backbone.text_encoder.parameters()}
        dtype_bytes = torch.empty((), dtype=architecture.dtype).element_size()
        model_bytes = sum(param.numel() * dtype_bytes for param in architecture.parameters()
                          if not args.split_text_encoder or id(param) not in text_ids)
        text_bytes = sum(param.numel() * dtype_bytes for param in architecture.parameters()
                         if id(param) in text_ids)
        wait_for_capacity(model_bytes / 2**30 + 2,
                          text_bytes / 2**30 + 2 if args.split_text_encoder else None)
    if torch.cuda.mem_get_info()[0] < args.min_free_gib * 2**30:
        raise RuntimeError('GPU capacity changed during CPU loading')
    if args.split_text_encoder:
        from benchmarks.real_robot.maniskill_split_placement import place_architecture
        placement = place_architecture(model.engine.architecture)
    else:
        model.engine.architecture.set_dtype_device(model.engine.architecture.dtype, torch.device('cuda:0'))
        placement = dict(model_device='cuda:0', text_encoder_device='cuda:0')
    logging.info('Piper model placement: %s', placement)
    if not model.engine.architecture.sidecar_enabled:
        raise ValueError('Sidecar must be enabled')
    model._init_policy()
    # Archive configs lack multiview; explicitly match the training reader, not its single-view default.
    preprocess = ObsPreprocessor(multiview=True, camera_layout=['head_camera', 'left_camera', 'right_camera'],
                                img_height=384, img_width=320, requires_proprio=True)
    normalizer = model.engine.architecture.normalizer
    if not np.array_equal(normalizer._dst_index, list(range(10))+list(range(34,44))):
        raise ValueError('Unexpected 20D -> 80D action slots')

    def infer(images, state, prompt):
        from flask import g
        model.reset()
        obs = preprocess.preprocess(dict(images=dict(head_camera=images[0], left_wrist_camera=images[1],
                                                     right_wrist_camera=images[2]),
                                         state=state, prompt=format_prompt_for_inference(prompt)))
        obs['image'].save(g.inference_record_dir/'model_input.png')
        np.save(g.inference_record_dir/'normalized_state.npy', normalizer.normalize(state))
        (g.inference_record_dir/'model_prompt.txt').write_text(obs['prompt'])
        with torch.inference_mode():
            return model.engine.generate(model._policy._build_conditions(obs))['actions']

    metadata = dict(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                    normalization_sha256=sha256(checkpoint.parent/'normalization_stats.npy'), pid=os.getpid(),
                    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),denoise_steps=10,
                    cfg_scale=1,compile=False,dit_cache=False,policy='piper_sidecar',**placement)
    app = create_app(infer, token, metadata, args.record_dir)
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == '__main__':
    main()
