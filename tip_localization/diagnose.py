"""Evaluate saved tip checkpoint on its training and validation images without augmentation.

Writes identifying reports and image overlays: keep all outputs on Perlmutter.
Does not retrain, select checkpoints, or access held-out long-horizon images.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from tip_localization.data import TipDataset
from tip_localization.predict import TipPredictor
from tip_localization.train import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; use a new directory')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA unavailable; run inside a GPU allocation')
    predictor = TipPredictor(args.checkpoint, args.device)
    split = predictor.config['split']
    labels_hash = hashlib.sha256((args.data_root / 'labels.csv').read_bytes()).hexdigest()
    if labels_hash != split['labels_sha256']:
        parser.error('Labels changed since training')
    for case in split['train'] + split['validation']:
        digest = hashlib.sha256((args.data_root / 'frames' / (case + '.png')).read_bytes()).hexdigest()
        if digest != split['image_sha256'][case]:
            parser.error('Image changed since training: ' + case)
    args.output.mkdir(parents=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {'checkpoint': str(args.checkpoint), 'fold': predictor.config['fold'],
              'scope': 'Diagnostic train fit and checkpoint-selection validation; not test performance'}
    for partition in ('train', 'validation'):
        dataset = TipDataset(args.data_root, split[partition], predictor.config['size'], augment=False)
        metrics, records = validate(predictor.model, DataLoader(dataset, batch_size=1), predictor.device)
        folder = args.output / partition
        folder.mkdir()
        for record in records:
            with Image.open(args.data_root / 'frames' / (record['case'] + '.png')) as source:
                canvas = source.convert('RGB')
            draw = ImageDraw.Draw(canvas)
            px, py = record['predicted_xy']
            tx, ty = record['target_xy']
            draw.line((px, py, tx, ty), fill='yellow', width=2)
            draw.ellipse((px-9, py-9, px+9, py+9), outline='red', width=3)
            draw.ellipse((tx-9, ty-9, tx+9, ty+9), outline='lime', width=3)
            draw.rectangle((0, 0, canvas.width, 25), fill='black')
            draw.text((6, 6), f"RED prediction | GREEN label | error {record['error_px']:.1f} px", fill='white')
            canvas.save(folder / (record['case'] + '.png'))
        report[partition] = {'metrics': metrics, 'predictions': records}
        print(partition + ': ' + json.dumps(metrics), flush=True)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Overlays and report saved to', args.output)


if __name__ == '__main__':
    main()
