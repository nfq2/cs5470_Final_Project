"""Raw images only; invertible letterbox coordinates and training augmentation."""
import csv
import math
import random
import torch
from PIL import Image, ImageEnhance
from torchvision.transforms import functional as TF


def letterbox_geometry(width, height, size):
    scale = min(size / width, size / height)
    rw, rh = round(width * scale), round(height * scale)
    return rw / width, rh / height, (size-rw)//2, (size-rh)//2, rw, rh


def preprocess(image, size):
    width, height = image.size
    sx, sy, left, top, rw, rh = letterbox_geometry(width, height, size)
    canvas = Image.new('RGB', (size, size))
    canvas.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
    return canvas, (sx, sy, left, top, width, height)


def forward_xy(x, y, transform):
    sx, sy, left, top, _, _ = transform
    return (x+.5)*sx-.5+left, (y+.5)*sy-.5+top


def inverse_xy(x, y, transform):
    sx, sy, left, top, _, _ = transform
    return (x-left+.5)/sx-.5, (y-top+.5)/sy-.5


def target_heatmap(x, y, size, sigma=2):
    # Four input pixels per output cell, using pixel-center coordinates.
    hx, hy = (x+.5)/4-.5, (y+.5)/4-.5
    hx, hy = max(0, min(size-1, round(hx))), max(0, min(size-1, round(hy)))
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    return torch.exp(-((xx-hx)**2 + (yy-hy)**2)/(2*sigma*sigma)).unsqueeze(0)


def normalized(image):
    return TF.normalize(TF.to_tensor(image), [0.485,0.456,0.406], [0.229,0.224,0.225])


class TipDataset:
    def __init__(self, root, cases, size=768, augment=False):
        with (root / 'labels.csv').open(newline='') as f:
            rows = {r['case']: r for r in csv.DictReader(f)}
        self.rows = [rows[c] for c in cases]
        self.root, self.size, self.augment = root, size, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / 'frames' / (row['case']+'.png')) as source:
            image, transform = preprocess(source.convert('RGB'), self.size)
        native = torch.tensor([float(row['tip_x']), float(row['tip_y'])])
        x, y = forward_xy(*native.tolist(), transform)
        if self.augment:
            # Forward affine in image coordinates; PIL takes its inverse.
            angle = random.uniform(-10, 10) * math.pi / 180
            a, b = math.cos(angle), math.sin(angle)
            tx, ty = random.uniform(-.03,.03)*self.size, random.uniform(-.03,.03)*self.size
            center = (self.size-1)/2
            ox, oy = center + tx - a*center + b*center, center + ty - b*center - a*center
            nx, ny = a*x-b*y+ox, b*x+a*y+oy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                image = image.transform(image.size, Image.Transform.AFFINE,
                    (a,b,-a*ox-b*oy,-b,a,b*ox-a*oy), Image.Resampling.BILINEAR)
                x, y = nx, ny
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.85,1.15))
        tensor = TF.to_tensor(image)
        if self.augment:
            tensor = (tensor + torch.randn_like(tensor)*random.uniform(0,.02)).clamp(0,1)
        tensor = TF.normalize(tensor, [0.485,.456,.406], [.229,.224,.225])
        return tensor, target_heatmap(x,y,self.size//4), native, torch.tensor(transform), row['case']


def decode(logits, transforms):
    """Mask padding, return native xy and uncalibrated peak score."""
    maps = logits.sigmoid()[:,0]
    points, scores = [], []
    for heat, transform in zip(maps, transforms):
        sx, sy, left, top, width, height = transform.tolist()
        yy, xx = torch.meshgrid(torch.arange(heat.shape[0], device=heat.device),
                                torch.arange(heat.shape[1], device=heat.device), indexing='ij')
        px, py = (xx+.5)*4-.5, (yy+.5)*4-.5
        valid = (px >= left-.5) & (px < left+width*sx-.5) & (py >= top-.5) & (py < top+height*sy-.5)
        masked = heat.masked_fill(~valid, -1)
        index = int(masked.argmax())
        y, x = divmod(index, heat.shape[1])
        nx, ny = inverse_xy((x+.5)*4-.5, (y+.5)*4-.5, transform.tolist())
        points.append([max(0,min(width-1,nx)), max(0,min(height-1,ny))])
        scores.append(float(heat[y,x]))
    return torch.tensor(points), scores
