"""Export native-resolution red-tip overlays for the listed held-out raw frames."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from tip_localization.predict import TipPredictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists; use a new directory')
    cases = [line.strip() for line in (a.data_root/'heldout-cases.txt').read_text().splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    if not cases or len(cases) != len(set(cases)):
        p.error('Empty or duplicate held-out identifiers')
    for case in cases:
        if Path(case).name != case or not (a.data_root/'frames'/(case+'.png')).is_file():
            p.error('Invalid or missing raw frame: '+case)
    predictor = TipPredictor(a.checkpoint, a.device)
    split = predictor.config['split']
    if set(cases) & set(split['train'] + split['validation']):
        p.error('Held-out images were used for training or validation')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.output.mkdir(parents=True)
    records = []
    for case in cases:
        with Image.open(a.data_root/'frames'/(case+'.png')) as source:
            image = source.convert('RGB')
        result, _ = predictor.predict(image)
        x,y = result['xy']
        draw = ImageDraw.Draw(image)
        draw.ellipse((x-9,y-9,x+9,y+9),outline='red',width=3)
        image.save(a.output/(case+'.png'))
        records.append(dict(case=case, overlay=case+'.png', **result))
        print(case, result['xy'], flush=True)
    report = dict(checkpoint=str(a.checkpoint), mode=split.get('mode','action_fold'),
                  scope='Visual held-out review; no ground-truth localization metrics available',
                  predictions=records)
    (a.output/'predictions.json').write_text(json.dumps(report,indent=2))
    print('Saved',len(records),'red-tip overlays to',a.output)


if __name__ == '__main__':
    main()
