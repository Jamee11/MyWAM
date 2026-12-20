"""Generate reviewable RGB grounding proposals, never accepted 3D oracles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'RoboDojo'))
import h5py
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from torchvision.ops import nms
from XPolicyLab.utils.process_data import decode_image_bit
from download import verified_local_manifest


def main(args):
    manifest = verified_local_manifest(args.model)
    if args.output.exists():
        raise FileExistsError('Use a fresh proposal destination')
    source_digest = hashlib.sha256()
    with args.episode.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            source_digest.update(block)
    args.output.mkdir(parents=True)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model, local_files_only=True, disable_custom_kernels=True).to(args.device).eval()
    records = []
    with h5py.File(args.episode, 'r') as source:
        instruction = source['instruction'][()].decode()
        for frame in args.frames:
            for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
                image = Image.fromarray(decode_image_bit(source[f'vision/{camera}/colors'][frame]))
                inputs = processor(images=image, text=args.text, return_tensors='pt').to(args.device)
                with torch.inference_mode():
                    predictions = model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    predictions, inputs.input_ids, threshold=args.threshold,
                    text_threshold=args.text_threshold, target_sizes=[image.size[::-1]])[0]
                boxes = result['boxes'].cpu().tolist()
                scores = result['scores'].cpu().tolist()
                labels = result['text_labels']
                raw = dict(boxes_xyxy=boxes, scores=scores, text_labels=labels)
                selected = list(range(len(boxes)))
                if args.max_box_area is not None:
                    selected = [i for i in selected if
                                (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
                                <= image.width * image.height * args.max_box_area]
                if args.nms_threshold is not None and selected:
                    kept = nms(torch.tensor([boxes[i] for i in selected]),
                               torch.tensor([scores[i] for i in selected]), args.nms_threshold).tolist()
                    selected = [selected[i] for i in kept]
                boxes, scores, labels = ([values[i] for i in selected] for values in (boxes, scores, labels))
                records.append(dict(frame=frame, camera=camera, boxes_xyxy=boxes,
                                    scores=scores, text_labels=labels, size=list(image.size),
                                    raw_proposals=raw, selected_raw_indices=selected))
                draw = ImageDraw.Draw(image)
                for box, score, label in zip(boxes, scores, labels):
                    draw.rectangle(box, outline='lime', width=2)
                    draw.text((box[0], box[1]), f'{label} {score:.2f}', fill='lime')
                image.save(args.output / f'{camera}_{frame:04d}.png')
                print(frame, camera, len(boxes), flush=True)
    provenance = dict(source=str(args.episode.resolve()), instruction=instruction,
                      source_sha256=source_digest.hexdigest(),
                      model_repo=manifest['repo'], model_revision=manifest['revision'],
                      query=args.text, threshold=args.threshold, text_threshold=args.text_threshold,
                      nms_threshold=args.nms_threshold, max_box_area=args.max_box_area,
                      accepted_for_training=False,
                      status='2D proposals only: identity, visibility, 3D pose and contact unverified',
                      records=records)
    (args.output / 'proposals.json').write_text(json.dumps(provenance, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=HERE.parents[1] / 'assets/robodojo_annotation/grounding-dino-tiny')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--text', required=True)
    parser.add_argument('--frames', nargs='+', type=int, default=[0])
    parser.add_argument('--device', default='cuda:5')
    parser.add_argument('--threshold', type=float, default=.25)
    parser.add_argument('--text-threshold', type=float, default=.25)
    parser.add_argument('--nms-threshold', type=float)
    parser.add_argument('--max-box-area', type=float, help='Optional task-specific fraction of image area')
    main(parser.parse_args())
