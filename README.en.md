[简体中文](README.md) | **English**

# Handwritten Digit Recognizer

一个 Windows 单窗口小工具：鼠标在 32×32 手写板上写 0–9，CNN 集成模型实时识别。
<br>
A single-window Windows utility: draw a digit (0–9) on a 32×32 canvas, and a CNN ensemble recognizes it in real time.

- **Ready to run**: `发布/` contains just two files — `手写数字识别.exe` + `model.onnx`. Double-click, no Python required.
- **Single window**: Win11 light-gray theme, no console; switchable Chinese / English UI.
- **Accurate**: 5-CNN ensemble, **99.72%** on the MNIST test set and **99.66%** on a simulated canvas (rotation / scale / shear / jitter / stroke-width changes).
- **Lightweight**: 0.68 M parameters per model, ~4 ms ONNX CPU inference.

> Repository: **[lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)**

![Chinese UI](docs/main-zh.png)
![English UI](docs/main-en.png)

## Quick start

### Option 1: run the packaged app (recommended)

1. Clone the repo: `git clone https://github.com/lijie-gh/handwritten-digit-recognizer.git`
2. Enter `发布/` (or download the two files from Releases) and keep them in the same folder
3. Double-click `手写数字识别.exe`

On first launch the runtime is extracted to `%LOCALAPPDATA%\HandDigit` (about 10–15 s, with a progress window); later launches take about 3–4 s.

### Option 2: run from source

```bash
pip install -r requirements.txt
python app.py
```

`app.py` loads `model.onnx` from the same directory by default; use `--model PATH` to point to another model.

## Usage

- Draw with the left mouse button; **auto-recognizes 350 ms after pen-up** (multi-stroke digits are kept together)
- `Enter` re-run recognition, `Esc` clear, `Ctrl+Z` undo the last stroke
- Adjust stroke width (8–40 px) on the right; toggle "center by centroid"
- "History" keeps the last 8 results; copy "预测数字是：X"
- When confidence is below 90%, the log shows the second candidate, which helps with messy handwriting

Settings (top-right):

- Language: 中文 / English — applies to the whole UI immediately after saving
- Default stroke width and the pen-up auto-recognize toggle
- Stored in `settings.json` next to the exe

![Settings](docs/settings-zh.png)

## Model

| Item | Details |
| --- | --- |
| Input | 32×32 grayscale, mean 0.1307 / std 0.3081 |
| Architecture | 6 conv layers (32-32-64-64-128-128) + BN + 3 pooling, FC 2048→192→10 |
| Parameters | 0.68 M per model, ensemble of 5 (different random seeds) |
| Training | MNIST 60k, 8 epochs, Adam + cosine annealing, label smoothing 0.05 |
| Augmentation | rotation ±15°, shear ±10°, scale 0.8–1.2, shift ±15%, stroke dilation/erosion, elastic distortion |
| Inference | ONNX Runtime CPU, softmax averaging |

Preprocessing follows the official MNIST pipeline: crop the bounding box → resize to 20×20 (BOX area averaging) → center by centroid in 28×28 → bilinear upscale to 32×32.

### Benchmark

```bash
python bench.py --model model.onnx --n 10000
```

| Test | 3-model (old) | 5-model (current) |
| --- | --- | --- |
| MNIST test set (10k) | 99.64% | **99.72%** |
| Simulated canvas (10k, random rotation/scale/shear/shift/stroke width) | 99.44% | **99.66%** |

> The simulated canvas upscales MNIST images to a 280 px canvas, applies random affine transforms and stroke-width perturbations, then runs exactly the same preprocessing as the GUI — an approximation of real handwriting.

## Train your own model

```bash
python train.py --epochs 8 --ensemble 5 --out model.pt
```

MNIST is downloaded automatically from three mirrors (skipped if already present) into `data/`. Training 5 models takes about 11 minutes on a GTX 1650; each model is saved as soon as it finishes, so you can interrupt at any time.

Export to ONNX:

```bash
python tools/export_onnx.py --pt model.pt --out model.onnx
```

The script packs the 5 models into a single-input, single-output graph, writes `n_models / acc / params_m / version` metadata, and validates the result.

## Project structure

```
app.py                 GUI (Tkinter) + ONNX inference
train.py               MNIST download / loading / CNN / augmentation / ensemble training
bench.py               offline benchmark (MNIST + simulated canvas)
tools/export_onnx.py   multi-model ensemble → single ONNX file
tools/build_exe.ps1    one-command exe build (PyInstaller + launcher)
tools/Launcher.cs      single-file launcher source (extract-on-first-run cache)
model.pt               PyTorch ensemble weights (training output)
model.onnx             inference model (used by the exe)
docs/                  screenshots
发布/                   build output: exe + model.onnx
```

## Packaging notes

`发布/手写数字识别.exe` is a self-extracting launcher: it embeds the PyInstaller directory build and extracts it to `%LOCALAPPDATA%\HandDigit` on first run, then launches directly. This avoids the 20+ second cold start of onefile builds. The model is not embedded, so it can be replaced independently.

Rebuild:

```powershell
pip install -r requirements.txt pyinstaller
pwsh tools/build_exe.ps1
```

After changing the app, bump `Ver` in `tools/Launcher.cs` so the launcher refreshes its cache.

## Known limitations

- Single digit only (0–9); multi-digit numbers are not segmented
- Very messy handwriting or badly proportioned digits can still be misclassified — check the second candidate
- MNIST-style only (white on black, centered); photos/scans of paper digits need binarization and inversion first

## Author

lijie-gh · GitHub: [lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)

## License

MIT
