"""把训练好的 model.pt（多模型集成）导出为单文件 model.onnx。

用法：
    python tools/export_onnx.py --pt model.pt --out model.onnx
"""
import argparse
import inspect
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import train  # noqa: E402


class Ensemble(nn.Module):
    """把多个模型的 softmax 平均包成一个图，导出后仍是单输入单输出"""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        p = None
        for n in self.nets:
            q = n(x).softmax(1)
            p = q if p is None else p + q
        return p / len(self.nets)


def export(pt_path, out_path, version="1.0.0"):
    nets, acc = train.load_models(pt_path)
    model = Ensemble(nets).eval()
    dummy = torch.randn(1, 1, 32, 32)

    kwargs = dict(input_names=["input"], output_names=["prob"], opset_version=12,
                  do_constant_folding=True,
                  dynamic_axes={"input": {0: "batch"}, "prob": {0: "batch"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, out_path, **kwargs)

    # torch>=2.9 可能把权重写到同名 .data 文件，这里合并回单文件
    import onnx
    from onnx.external_data_helper import convert_model_from_external_data

    m = onnx.load(out_path)
    convert_model_from_external_data(m)
    params = sum(p.numel() for p in nets[0].parameters()) / 1e6
    for k, v in (("n_models", str(len(nets))), ("acc", f"{acc or 0:.4f}"),
                 ("params_m", f"{params:.4f}"), ("version", version)):
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(m)
    onnx.save(m, out_path)
    data_file = out_path + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)
    print(f"saved {out_path}  {os.path.getsize(out_path) / 1e6:.1f} MB  "
          f"{len(nets)} models  acc={acc}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default=os.path.join(ROOT, "model.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "model.onnx"))
    ap.add_argument("--version", default="1.0.0")
    a = ap.parse_args()
    export(a.pt, a.out, a.version)


if __name__ == "__main__":
    main()
