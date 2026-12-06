"""MNIST 32x32 手写数字 CNN：数据下载 + 加载 + 训练（供 UI 调用）"""
import gzip
import os
import struct
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL = os.path.join(HERE, "model.pt")
MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/",
           "https://ossci-datasets.s3.amazonaws.com/mnist/",
           "https://raw.githubusercontent.com/fgnt/mnist/master/"]
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]

MSG = {
    "zh": {"device": "设备：{dev}", "downloading": "下载 {f} …",
           "mirror": "  镜像失败：{e}", "cannot": "无法下载 {f}",
           "loading": "加载数据集 …",
           "data": "训练集 {n_train} · 测试集 {n_test} · 集成 {k} 个模型",
           "model": "—— 模型 {i}/{k} ——",
           "epoch": "epoch {e}/{n}    loss {l:.4f}    测试集 {a:.2f}%",
           "model_done": "模型 {i}/{k} 完成 · 测试集 {a:.2f}%",
           "done": "训练完成 · {k} 模型集成 · 单模最高 {a:.2f}%"},
    "en": {"device": "Device: {dev}", "downloading": "Downloading {f} …",
           "mirror": "  mirror failed: {e}", "cannot": "Cannot download {f}",
           "loading": "Loading dataset …",
           "data": "Train {n_train} · Test {n_test} · {k} models",
           "model": "—— Model {i}/{k} ——",
           "epoch": "epoch {e}/{n}    loss {l:.4f}    test acc {a:.2f}%",
           "model_done": "Model {i}/{k} done · test acc {a:.2f}%",
           "done": "Done · {k} models · best single {a:.2f}%"},
}


def msg(lang):
    table = MSG.get(lang, MSG["zh"])

    def m(key, **kw):
        return table[key].format(**kw)
    return m


def download(log=print, m=None):
    if m is None:
        m = msg("zh")
    os.makedirs(DATA, exist_ok=True)
    for f in FILES:
        p = os.path.join(DATA, f)
        if os.path.exists(p) and os.path.getsize(p) > 1000:
            continue
        for base in MIRRORS:
            try:
                log(m("downloading", f=f))
                with urllib.request.urlopen(base + f, timeout=30) as r, open(p, "wb") as o:
                    while chunk := r.read(1 << 20):
                        o.write(chunk)
                if os.path.getsize(p) > 1000:
                    break
            except Exception as e:
                log(m("mirror", e=e))
        if not os.path.exists(p) or os.path.getsize(p) <= 1000:
            raise RuntimeError(m("cannot", f=f))


def read_idx(path):
    with gzip.open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims).copy()


def load_split(prefix):
    """返回 32x32、标准化后的图像与标签"""
    x = read_idx(os.path.join(DATA, f"{prefix}-images-idx3-ubyte.gz"))
    y = read_idx(os.path.join(DATA, f"{prefix}-labels-idx1-ubyte.gz"))
    x = torch.from_numpy(x).float().unsqueeze(1) / 255.0
    x = F.interpolate(x, size=32, mode="bilinear", align_corners=False)  # 28 -> 32
    x = (x - 0.1307) / 0.3081
    return x, torch.from_numpy(y).long()


class Net(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

        self.f = nn.Sequential(
            *block(1, 32), *block(32, 32), nn.MaxPool2d(2),          # 16
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),          # 8
            *block(64, 128), *block(128, 128), nn.MaxPool2d(2),       # 4
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 192), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(192, 10))

    def forward(self, x):
        return self.c(self.f(x))


def _gauss_kernel(k=5, sigma=4.0, dev="cpu"):
    xs = torch.arange(k, dtype=torch.float32, device=dev) - (k - 1) / 2
    g = torch.exp(-(xs ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, k, 1) * (g / g.sum()).view(1, 1, 1, k)
    return g.repeat(1, 1, 1, 1)


def elastic(x, alpha=2.2, sigma=4.0):
    """弹性形变：让模型容忍笔画走形"""
    b, c, h, w = x.shape
    k = _gauss_kernel(5, sigma, x.device)
    dx = F.conv2d(torch.randn(b, 1, h, w, device=x.device), k, padding=2) * alpha
    dy = F.conv2d(torch.randn(b, 1, h, w, device=x.device), k, padding=2) * alpha
    ys, xs = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device),
                            indexing="ij")
    gx = (xs.float() + dx[:, 0]) / (w - 1) * 2 - 1
    gy = (ys.float() + dy[:, 0]) / (h - 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), align_corners=True, padding_mode="zeros")


def augment(x, use_elastic=True):
    """随机旋转 / 错切 / 缩放 / 平移 + 粗细扰动 + 弹性形变，模拟手写差异"""
    b = x.size(0)
    dev = x.device
    ang = (torch.rand(b, device=dev) - 0.5) * (30 * 3.14159 / 180)
    shear = (torch.rand(b, device=dev) - 0.5) * (20 * 3.14159 / 180)
    tx = (torch.rand(b, device=dev) - 0.5) * 0.3
    ty = (torch.rand(b, device=dev) - 0.5) * 0.3
    sc = 1 + (torch.rand(b, device=dev) - 0.5) * 0.4
    cos, sin, sh = torch.cos(ang), torch.sin(ang), torch.tan(shear)
    theta = torch.stack([
        torch.stack([cos / sc, (cos * sh - sin) / sc, tx], 1),
        torch.stack([sin / sc, (sin * sh + cos) / sc, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")

    if torch.rand(1).item() < 0.45:          # 笔画变粗 / 变细
        pick = torch.rand(b, 1, 1, 1, device=dev) < 0.5
        dil = F.max_pool2d(x, 3, 1, 1)
        ero = -F.max_pool2d(-x, 3, 1, 1)
        x = torch.where(pick, dil, ero)

    if use_elastic and torch.rand(1).item() < 0.35:
        x = elastic(x)
    return x


@torch.no_grad()
def evaluate(net, x, y, dev):
    net.eval()
    ok = 0
    for i in range(0, len(x), 512):
        ok += (net(x[i:i + 512].to(dev)).argmax(1) == y[i:i + 512].to(dev)).sum().item()
    return ok / len(x)


def save_models(nets, accs, epochs, path=MODEL):
    with open(path, "wb") as f:  # 用文件对象保存，兼容中文路径
        torch.save({"models": [n.state_dict() for n in nets], "accs": accs,
                    "acc": max(accs), "epochs": epochs,
                    "time": time.strftime("%Y-%m-%d %H:%M")}, f)


def load_models(path=MODEL):
    """返回 ([net, ...], 测试集准确率 或 None)；兼容旧的单模型文件"""
    with open(path, "rb") as f:
        obj = torch.load(f, map_location="cpu")
    if isinstance(obj, dict) and "models" in obj:
        sds, acc = obj["models"], obj.get("acc")
    elif isinstance(obj, dict) and "state_dict" in obj:
        sds, acc = [obj["state_dict"]], obj.get("acc")
    else:
        sds, acc = [obj], None
    nets = []
    for sd in sds:
        net = Net()
        net.load_state_dict(sd)
        net.eval()
        nets.append(net)
    return nets, acc


def _train_one(seed, epochs, batch, lr, dev, aug, xtr, ytr, xte, yte, log, m, ls=0.05):
    torch.manual_seed(seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr))
        total = 0.0
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            xb = xtr[idx].to(dev)
            if aug:
                xb = augment(xb)
            loss = F.cross_entropy(net(xb), ytr[idx].to(dev), label_smoothing=ls)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        acc = evaluate(net, xte, yte, dev)
        log(m("epoch", e=ep + 1, n=epochs, l=total / len(xtr), a=acc * 100))
    return net.cpu(), acc


def train(epochs=8, batch=128, lr=2e-3, device=None, aug=True, log=print, path=MODEL,
          ensemble=5, lang="zh", label_smoothing=0.05):
    m = msg(lang)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log(m("device", dev=dev.upper()))
    download(log, m)
    log(m("loading"))
    xtr, ytr = load_split("train")
    xte, yte = load_split("t10k")
    log(m("data", n_train=len(xtr), n_test=len(xte), k=ensemble))

    nets, accs = [], []
    for k in range(ensemble):
        log(m("model", i=k + 1, k=ensemble))
        net, acc = _train_one(k * 7 + 1, epochs, batch, lr, dev, aug, xtr, ytr, xte, yte,
                              log, m, label_smoothing)
        nets.append(net)
        accs.append(acc)
        save_models(nets, accs, epochs, path)   # 每训完一个就落盘，可随时中断
        log(m("model_done", i=k + 1, k=ensemble, a=acc * 100))

    log(m("done", k=ensemble, a=max(accs) * 100))
    return max(accs)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="训练 MNIST 32x32 手写数字集成模型")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--out", default=MODEL)
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    a = ap.parse_args()
    train(epochs=a.epochs, ensemble=a.ensemble, batch=a.batch, lr=a.lr,
          device=a.device, aug=not a.no_aug, path=a.out, lang=a.lang)


if __name__ == "__main__":
    main()

