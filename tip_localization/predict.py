"""Tip inference on one raw frame. Outputs native xy, heatmap and overlay."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from tip_localization.data import preprocess, normalized, decode
from tip_localization.model import TipModel


class TipPredictor:
    """Reusable inference API for the downstream six-history-frame pipeline."""
    def __init__(self, checkpoint, device='cuda'):
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.config = saved['config']
        self.device = torch.device(device)
        self.model = TipModel(self.config['size'])
        self.model.load_state_dict(saved['weights'])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image):
        canvas, transform = preprocess(image.convert('RGB'),self.config['size'])
        logits = self.model(normalized(canvas).unsqueeze(0).to(self.device))
        points,scores = decode(logits,torch.tensor([transform]))
        return dict(xy=points[0].tolist(),confidence=scores[0],
                    confidence_is_calibrated=False,fold=self.config['fold'],
                    transform=list(transform)), logits.sigmoid()[0,0].cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output exists')
    predictor = TipPredictor(a.checkpoint,a.device)
    with Image.open(a.image) as source:
        image = source.convert('RGB')
    result,heatmap = predictor.predict(image)
    a.output.mkdir(parents=True)
    (a.output/'prediction.json').write_text(json.dumps(result,indent=2))
    torch.save(heatmap,a.output/'heatmap.pt')
    Image.fromarray((heatmap.numpy()*255).astype('uint8')).save(a.output/'heatmap.png')
    x,y = result['xy']
    ImageDraw.Draw(image).ellipse((x-8,y-8,x+8,y+8),outline='red',width=3)
    image.save(a.output/'overlay.png')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
