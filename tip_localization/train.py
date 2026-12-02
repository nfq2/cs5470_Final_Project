"""Train an independent, fold-specific tip detector; never consumes marked images."""
import argparse
import hashlib
import json
import random
from pathlib import Path
import torch
import timm
from torch.utils.data import DataLoader
from tip_localization.data import TipDataset, decode
from tip_localization.model import TipModel, heatmap_loss, MODEL_NAME


def validate(model, loader, device):
    model.eval()
    records, total = [], 0.
    with torch.no_grad():
        for images, target, native, transform, cases in loader:
            logits = model(images.to(device))
            total += float(heatmap_loss(logits, target.to(device))) * len(cases)
            points, scores = decode(logits, transform)
            for case, point, truth, score in zip(cases, points, native, scores):
                error = float(torch.linalg.vector_norm(point-truth))
                records.append(dict(case=case, predicted_xy=point.tolist(), target_xy=truth.tolist(),
                                    confidence=score, error_px=error, error_mm=error*.136))
    errors = torch.tensor([r['error_px'] for r in records])
    metrics = dict(n=len(records), loss=total/len(records), mean_error_px=float(errors.mean()),
                   median_error_px=float(errors.quantile(.5)),
                   mean_error_mm=float(errors.mean())*.136,
                   median_error_mm=float(errors.quantile(.5))*.136)
    for threshold in (5,10,20):
        metrics[f'pck_{threshold}px'] = float((errors <= threshold).float().mean())
    return metrics, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--size', type=int, default=768)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--no-augmentation', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists; use a new run directory')
    if a.epochs < 1 or a.patience < 1 or a.batch_size < 1 or a.workers < 0:
        p.error('Invalid training limits')
    if not torch.cuda.is_available():
        p.error('Run in a GPU allocation')
    split = json.loads(a.split.read_text())
    train, val = split['train'], split['validation']
    if not train or not val or set(train) & set(val):
        p.error('Empty or overlapping split')
    if {split['groups'][c] for c in train} & {split['groups'][c] for c in val}:
        p.error('Train/validation anatomy groups overlap')
    if hashlib.sha256((a.data_root/'labels.csv').read_bytes()).hexdigest() != split['labels_sha256']:
        p.error('Labels changed since split preparation; rerun the audit and preparation')
    for case in train+val:
        digest = hashlib.sha256((a.data_root/'frames'/(case+'.png')).read_bytes()).hexdigest()
        if digest != split['image_sha256'][case]:
            p.error('Image changed since preparation: '+case)
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    model = TipModel(a.size, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=1e-3, weight_decay=1e-4)
    train_loader = DataLoader(TipDataset(a.data_root, train, a.size, not a.no_augmentation),
        batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
        generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(TipDataset(a.data_root,val,a.size), batch_size=a.batch_size,
                            num_workers=a.workers)
    config = {k: str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(seed=42, backbone=MODEL_NAME, torch=str(torch.__version__), timm=timm.__version__,
                  precision='FP32; TF32 disabled', selection='minimum validation mean native pixel error',
                  learning_rate=.001, weight_decay=.0001, sigma_heatmap_pixels=2,
                  gpu=torch.cuda.get_device_name(), fold=split['fold'], split=split)
    digest = hashlib.sha256()
    for name,tensor in model.encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    config['encoder_sha256'] = digest.hexdigest()
    a.output.mkdir(parents=True)
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    best, stale = float('inf'), 0
    for epoch in range(1,a.epochs+1):
        model.train()
        total = 0.
        for images,target,_,_,_ in train_loader:
            optimizer.zero_grad()
            loss = heatmap_loss(model(images.to(device)),target.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            optimizer.step()
            total += float(loss)*len(images)
        metrics,records = validate(model,val_loader,device)
        row = dict(epoch=epoch,train_loss=total/len(train),**metrics)
        print(json.dumps(row),flush=True)
        with (a.output/'history.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        if metrics['mean_error_px'] < best:
            best,stale = metrics['mean_error_px'],0
            torch.save(dict(weights=model.state_dict(),config=config,epoch=epoch),a.output/'best.pt')
            (a.output/'validation.json').write_text(json.dumps(dict(epoch=epoch,metrics=metrics,
                predictions=records,scope='checkpoint-selection validation, not held-out test'),indent=2))
        else:
            stale += 1
        if stale >= a.patience:
            break
    print('Saved', a.output/'best.pt', flush=True)


if __name__ == '__main__':
    main()
