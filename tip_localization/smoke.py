"""Synthetic tests on Perlmutter; no sensitive data or downloads."""
import argparse
import torch
from PIL import Image
from tip_localization.data import preprocess, forward_xy, inverse_xy, target_heatmap, decode
from tip_localization.model import TipModel, heatmap_loss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size',type=int,default=768)
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('Run inside a GPU allocation')
    _,transform=preprocess(Image.new('RGB',(1065,1050)),a.size)
    for native in [(0.,0.),(1064.,1049.),(500.,600.)]:
        point=forward_xy(*native,transform)
        restored=inverse_xy(*point,transform)
        assert max(abs(x-y) for x,y in zip(native,restored)) < 1e-5
    x,y=forward_xy(500.,600.,transform)
    target=target_heatmap(x,y,a.size//4).unsqueeze(0)
    assert int(target.eq(1).sum()) == 1
    logits=torch.logit(target.clamp(.00001,.99999))
    points,_=decode(logits,torch.tensor([transform]))
    assert float(torch.linalg.vector_norm(points[0]-torch.tensor([500.,600.]))) < 5
    assert heatmap_loss(logits,target) < heatmap_loss(torch.zeros_like(logits),target)
    model=TipModel(a.size).cuda().train()
    assert not model.encoder.training
    output=model(torch.randn(1,3,a.size,a.size,device='cuda'))
    assert output.shape == (1,1,a.size//4,a.size//4)
    loss=heatmap_loss(output,target.cuda())
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert model.decoder[-1].weight.grad is not None
    print('PASS: coordinate inversion, heatmap peak, focal loss, spatial tokens, decoder gradients, frozen backbone')


if __name__ == '__main__':
    main()
