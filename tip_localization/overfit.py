"""Training-only memorization check, using a frozen encoder and freshly reset decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tip_localization.data import TipDataset, decode
from tip_localization.predict import TipPredictor
from tip_localization.model import heatmap_loss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, default=1)
    p.add_argument('--steps', type=int, default=300)
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists; use a new directory')
    if a.steps < 1 or a.count < 1:
        p.error('Steps and count must be positive')
    if not torch.cuda.is_available():
        p.error('Run inside a GPU allocation')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = TipPredictor(a.checkpoint)
    model = predictor.model
    split = predictor.config['split']
    if a.count > len(split['train']):
        p.error('Count exceeds training set size')
    cases = sorted(split['train'])[:a.count]
    if hashlib.sha256((a.data_root/'labels.csv').read_bytes()).hexdigest() != split['labels_sha256']:
        p.error('Labels changed since preparation')
    for case in cases:
        digest = hashlib.sha256((a.data_root/'frames'/(case+'.png')).read_bytes()).hexdigest()
        if digest != split['image_sha256'][case]:
            p.error('Image changed: '+case)
    # Reset decoder only; preserve the exact pretrained encoder from the saved run.
    torch.manual_seed(42)
    for module in model.decoder.modules():
        if hasattr(module, 'reset_parameters'):
            module.reset_parameters()
    torch.nn.init.constant_(model.decoder[-1].bias, -2.19)
    data = TipDataset(a.data_root, cases, predictor.config['size'], augment=False)
    images, target, native, transforms, names = next(iter(DataLoader(data,batch_size=a.count)))
    model.train()
    features = model.encode(images.cuda()).detach()
    target = target.cuda()
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=.001, weight_decay=.0001)
    a.output.mkdir(parents=True)
    history = []
    for step in range(a.steps+1):
        if step:
            optimizer.zero_grad()
            loss = heatmap_loss(model.decoder(features), target)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            optimizer.step()
        if step % 25 == 0 or step == a.steps:
            with torch.no_grad():
                logits = model.decoder(features)
                loss = heatmap_loss(logits,target)
                points,scores = decode(logits,transforms)
                errors = torch.linalg.vector_norm(points-native,dim=1)
            row = dict(step=step,loss=float(loss),errors_px=errors.tolist(),
                       predicted_xy=points.tolist(),confidence=scores)
            history.append(row)
            print(json.dumps(row),flush=True)
    report = dict(scope='Training-only memorization diagnostic; not validation or test accuracy',
                  cases=list(names),target_xy=native.tolist(),history=history,
                  frozen_encoder=True,fresh_decoder=True,augmentation=False,
                  all_within_10px=bool((errors<=10).all()))
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    for case,point,truth in zip(names,points,native):
        with Image.open(a.data_root/'frames'/(case+'.png')) as source:
            image=source.convert('RGB')
        draw=ImageDraw.Draw(image)
        for xy,color in ((point,'red'),(truth,'lime')):
            x,y=xy.tolist()
            draw.ellipse((x-9,y-9,x+9,y+9),outline=color,width=3)
        image.save(a.output/(case+'.png'))
    print('All training examples within 10 px:',report['all_within_10px'])
    print('Diagnostic only; no production checkpoint saved. Report:',a.output/'report.json')


if __name__ == '__main__':
    main()
