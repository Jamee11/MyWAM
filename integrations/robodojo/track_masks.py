"""Track reviewed visible seeds; output masks/proposals, never contact oracles."""
import argparse
import hashlib
import json
from itertools import chain
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'RoboDojo'))
import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor
from XPolicyLab.utils.process_data import decode_image_bit
from download import verified_local_manifest


def main(args):
    manifest = verified_local_manifest(args.model)
    seeds = json.loads(args.seeds.read_text())
    digest = hashlib.sha256()
    with args.episode.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != seeds['source_sha256']:
        raise ValueError('Seed/source mismatch')
    if args.output.exists():
        raise FileExistsError('Use a fresh tracking destination')
    args.output.mkdir(parents=True)
    processor = Sam2VideoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Sam2VideoModel.from_pretrained(args.model, local_files_only=True).to(args.device).eval()
    records = []
    for camera, objects in seeds['cameras'].items():
        with h5py.File(args.episode, 'r') as source:
            frames = [Image.fromarray(decode_image_bit(frame)) for frame in source[f'vision/{camera}/colors']]
        ids = [item['id'] for item in objects]
        seed_frame = int(seeds.get('frame_indices', {}).get(camera, 0))
        if not 0 <= seed_frame < len(frames):
            raise ValueError('Seed frame outside source timeline')
        session = processor.init_video_session(
            video=frames, inference_device=args.device, inference_state_device='cpu',
            processing_device='cpu', video_storage_device='cpu')
        processor.add_inputs_to_inference_session(
            inference_session=session, frame_idx=seed_frame, obj_ids=ids,
            input_points=[[[item['xy']] for item in objects]],
            input_labels=[[[1] for _ in objects]])
        with torch.inference_mode():
            model(inference_session=session, frame_idx=seed_frame)
            predictions = chain(
                model.propagate_in_video_iterator(session, start_frame_idx=seed_frame),
                model.propagate_in_video_iterator(session, start_frame_idx=seed_frame, reverse=True),
            )
            seen = set()
            for prediction in predictions:
                index = prediction.frame_idx
                if index in seen:
                    continue
                seen.add(index)
                logits = processor.post_process_masks(
                    [prediction.pred_masks], original_sizes=[[session.video_height, session.video_width]],
                    binarize=False)[0]
                masks = (logits[:, 0] > 0).cpu().numpy()
                np.savez_compressed(args.output / f'{camera}_{index:04d}.npz',
                                    masks=masks, object_ids=np.asarray(prediction.object_ids))
                scores = prediction.object_score_logits.float().sigmoid().cpu().numpy().reshape(-1).tolist()
                boxes = []
                for mask in masks:
                    y, x = np.nonzero(mask)
                    boxes.append([int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if len(x) else None)
                records.append(dict(camera=camera, frame=index, object_ids=prediction.object_ids,
                                    presence_scores=scores, boxes_xyxy=boxes))
                if index in (0, seed_frame, len(frames) // 2, len(frames) - 1):
                    image = frames[index].copy()
                    draw = ImageDraw.Draw(image)
                    for obj_id, box in zip(prediction.object_ids, boxes):
                        if box is not None:
                            draw.rectangle(box, outline='lime', width=2)
                            draw.text((box[0], box[1]), str(obj_id), fill='lime')
                    image.save(args.output / f'{camera}_{index:04d}.png')
                if index % 25 == 0:
                    print(camera, index, boxes, flush=True)
        del session, frames
    result = dict(source=str(args.episode.resolve()), source_sha256=digest.hexdigest(),
                  model_revision=manifest['revision'], seeds_sha256=hashlib.sha256(args.seeds.read_bytes()).hexdigest(),
                  accepted_for_training=False, note='Predicted masks and presence, not verified visibility/identity/pose/contact',
                  records=records)
    (args.output / 'tracks.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True, type=Path)
    parser.add_argument('--seeds', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', type=Path, default=HERE.parents[1] / 'assets/robodojo_annotation/sam2.1-hiera-tiny')
    parser.add_argument('--device', default='cuda:5')
    main(parser.parse_args())
