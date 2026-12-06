"""离线评测：MNIST 测试集 + 模拟画板书写，输出准确率。

python bench.py --model model.onnx --n 2000
"""
import argparse
import gzip
import os
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MEAN, STD = 0.1307, 0.3081


def read_idx(path):
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), np.uint8).reshape(dims).copy()


def load_mnist(n=None):
    x = read_idx(os.path.join(DATA, "t10k-images-idx3-ubyte.gz"))
    y = read_idx(os.path.join(DATA, "t10k-labels-idx1-ubyte.gz"))
    if n:
        x, y = x[:n], y[:n]
    return x, y


def prep(img):
    """与 app.py 完全一致的预处理：裁剪 → 20px → 按重心居中 → 32x32"""
    box = img.getbbox()
    if not box:
        return None
    img = img.crop(box)
    w, h = img.size
    k = 20 / max(w, h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    img = img.resize((nw, nh), Image.BOX)
    c = Image.new("L", (28, 28), 0)
    arr = np.asarray(img, dtype=np.float32)
    ys, xs = np.nonzero(arr > 40)
    cx = xs.mean() if len(xs) else nw / 2
    cy = ys.mean() if len(ys) else nh / 2
    c.paste(img, (int(round(14 - cx)), int(round(14 - cy))))
    img = c.resize((32, 32), Image.BILINEAR)
    v = (np.asarray(img, np.float32) / 255.0 - MEAN) / STD
    return v[None, None]


def clean_batch(x):
    out = []
    for a in x:
        im = Image.fromarray(a).resize((32, 32), Image.BILINEAR)
        out.append((np.asarray(im, np.float32) / 255.0 - MEAN) / STD)
    return np.stack(out)[:, None]


def canvas_one(a, rng):
    """把 28x28 数字放大到 280 画板，再做旋转/缩放/错切/平移/粗细扰动"""
    im = Image.fromarray(a).resize((280, 280), Image.BILINEAR)
    ang = rng.uniform(-12, 12)
    sc = rng.uniform(0.82, 1.18)
    sh = rng.uniform(-0.16, 0.16)
    tx, ty = rng.uniform(-16, 16), rng.uniform(-16, 16)

    im = im.rotate(ang, resample=Image.BILINEAR, fillcolor=0)
    im = im.transform((280, 280), Image.AFFINE, (1, sh, -sh * 140, 0, 1, 0),
                      resample=Image.BILINEAR, fillcolor=0)
    side = max(1, int(round(280 * sc)))
    im = im.resize((side, side), Image.BILINEAR)
    canvas = Image.new("L", (280, 280), 0)
    canvas.paste(im, (int(round(140 + tx - side / 2)), int(round(140 + ty - side / 2))))

    r = rng.random()
    if r < 0.3:
        canvas = canvas.filter(ImageFilter.MaxFilter(3))
    elif r < 0.6:
        canvas = canvas.filter(ImageFilter.MinFilter(3))
    return canvas


def canvas_batch(x, seed=0, canvas=True):
    rng = np.random.default_rng(seed)
    out = []
    for a in x:
        im = canvas_one(a, rng) if canvas else Image.fromarray(a).resize((280, 280), Image.BILINEAR)
        p = prep(im)
        out.append(p if p is not None else np.zeros((1, 1, 32, 32), np.float32))
    return np.concatenate(out)


class OnnxModel:
    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def __call__(self, x):
        outs = [self.s.run(None, {self.name: x[i:i + 1]})[0] for i in range(len(x))]
        return np.concatenate(outs)


class TorchModel:
    def __init__(self, path):
        import torch
        import train
        self.torch = torch
        self.nets, _ = train.load_models(path)

    def __call__(self, x):
        p = None
        with self.torch.no_grad():
            for n in self.nets:
                q = n(self.torch.from_numpy(x)).softmax(1).numpy()
                p = q if p is None else p + q
        return p / len(self.nets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "model.onnx"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = OnnxModel(args.model) if args.model.endswith(".onnx") else TorchModel(args.model)
    x, y = load_mnist(args.n)

    clean = clean_batch(x)
    acc = (model(clean).argmax(1) == y).mean()
    print(f"MNIST clean : {acc * 100:.2f}%  ({len(y)})")

    canv = canvas_batch(x, args.seed, canvas=True)
    ok = 0
    for i in range(0, len(canv), 256):
        ok += (model(canv[i:i + 256]).argmax(1) == y[i:i + 256]).sum()
    print(f"Canvas sim  : {ok / len(y) * 100:.2f}%  (rotate/scale/shear/shift/thickness)")


if __name__ == "__main__":
    main()
