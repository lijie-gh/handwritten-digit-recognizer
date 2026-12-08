# 手写数字识别 · Handwritten Digit Recognizer

一个 Windows 单窗口小工具：鼠标在 32×32 手写板上写 0–9，CNN 集成模型实时识别。<br>
A single-window Windows utility: draw a digit (0–9) on a 32×32 canvas, and a CNN ensemble recognizes it in real time.

- **开箱即用**：`发布/` 里只有 `手写数字识别.exe` + `model.onnx` 两个文件，双击运行，无需 Python<br>**Ready to run**: `发布/` contains just two files — `手写数字识别.exe` + `model.onnx`. Double-click, no Python required.
- **单窗口**：Win11 白灰主题，无控制台；中 / 英双语，可切换<br>**Single window**: Win11 light-gray theme, no console; switchable Chinese / English UI.
- **识别**：5 个 CNN 集成，MNIST 测试集 **99.72%**，模拟画板（旋转/缩放/错切/抖动/粗细变化）**99.66%**<br>**Accurate**: 5-CNN ensemble, **99.72%** on the MNIST test set and **99.66%** on a simulated canvas (rotation / scale / shear / jitter / stroke width).
- **轻量**：单个模型 0.68 M 参数，ONNX CPU 推理约 4 ms<br>**Lightweight**: 0.68 M parameters per model, ~4 ms ONNX CPU inference.

> 仓库地址 / Repository：**[lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)**

![主界面 / Chinese UI](docs/main-zh.png)
![English UI](docs/main-en.png)

## 快速开始 · Quick Start

### 方式一：直接运行（推荐） · Option 1: Run the packaged app (recommended)

1. 克隆仓库：`git clone https://github.com/lijie-gh/handwritten-digit-recognizer.git`<br>Clone the repo: `git clone https://github.com/lijie-gh/handwritten-digit-recognizer.git`
2. 进入 `发布/`（或从 Releases 下载这两个文件），保持在同一个文件夹<br>Enter `发布/` (or download the two files from Releases) and keep them in the same folder
3. 双击 `手写数字识别.exe`<br>Double-click `手写数字识别.exe`

首次启动会把运行时解压到 `%LOCALAPPDATA%\HandDigit`（约 10–15 秒，有进度窗口），之后启动约 3–4 秒。<br>
On first launch the runtime is extracted to `%LOCALAPPDATA%\HandDigit` (about 10–15 s, with a progress window); later launches take about 3–4 s.

### 方式二：源码运行 · Option 2: Run from source

```bash
pip install -r requirements.txt
python app.py
```

`app.py` 默认读取同目录的 `model.onnx`，可用 `--model 路径` 指定其他模型。<br>
`app.py` loads `model.onnx` from the same directory by default; use `--model PATH` to point to another model.

## 使用 · Usage

- 鼠标左键书写，**抬笔 350 ms 自动识别**（多笔数字不会被拆开）<br>Draw with the left mouse button; **auto-recognizes 350 ms after pen-up** (multi-stroke digits are kept together)
- `Enter` 重新识别，`Esc` 清空，`Ctrl+Z` 撤销最后一笔<br>`Enter` re-run recognition, `Esc` clear, `Ctrl+Z` undo the last stroke
- 右侧调节笔迹粗细（8–40 px），勾选「按重心居中」<br>Adjust stroke width (8–40 px) on the right; toggle "center by centroid"
- 「历史」保留最近 8 次结果，可复制「预测数字是：X」<br>"History" keeps the last 8 results; copy "预测数字是：X"
- 置信度低于 90% 时，日志里会给出第二候选，便于判断是不是写得太潦草<br>When confidence is below 90%, the log shows the second candidate, which helps with messy handwriting

设置（右上角）/ Settings (top-right):

- 语言：中文 / English，保存后立即整体切换<br>Language: 中文 / English — applies to the whole UI immediately after saving
- 默认笔迹粗细、抬笔自动识别开关<br>Default stroke width and the pen-up auto-recognize toggle
- 保存在 exe 同目录的 `settings.json`<br>Stored in `settings.json` next to the exe

![设置 / Settings](docs/settings-zh.png)

## 模型 · Model

| 项目 Item | 说明 Description |
| --- | --- |
| 输入 Input | 32×32 灰度，mean 0.1307 / std 0.3081<br>32×32 grayscale, mean 0.1307 / std 0.3081 |
| 结构 Architecture | 6 层卷积（32-32-64-64-128-128）+ BN + 3 次池化，FC 2048→192→10<br>6 conv layers (32-32-64-64-128-128) + BN + 3 pooling, FC 2048→192→10 |
| 参数量 Parameters | 0.68 M / 模型，集成 5 个（不同随机种子）<br>0.68 M per model, ensemble of 5 (different seeds) |
| 训练 Training | MNIST 60k，8 epoch，Adam + 余弦退火，label smoothing 0.05<br>MNIST 60k, 8 epochs, Adam + cosine annealing, label smoothing 0.05 |
| 增强 Augmentation | 旋转 ±15°、错切 ±10°、缩放 0.8–1.2、平移 ±15%、笔画膨胀/腐蚀、弹性形变<br>rotation ±15°, shear ±10°, scale 0.8–1.2, shift ±15%, stroke dilation/erosion, elastic distortion |
| 推理 Inference | ONNX Runtime CPU，softmax 平均<br>ONNX Runtime CPU, softmax averaging |

预处理与 MNIST 官方一致：裁剪包围盒 → 缩放到 20×20（BOX 面积平均）→ 按重心居中放进 28×28 → 双线性放大到 32×32。<br>
Preprocessing follows the official MNIST pipeline: crop the bounding box → resize to 20×20 (BOX area averaging) → center by centroid in 28×28 → bilinear upscale to 32×32.

### 评测 · Benchmark

```bash
python bench.py --model model.onnx --n 10000
```

| 测试 Test | 3 模型旧版 3-model | 5 模型现版 5-model |
| --- | --- | --- |
| MNIST 测试集（10k）<br>MNIST test set (10k) | 99.64% | **99.72%** |
| 模拟画板（10k，随机旋转/缩放/错切/平移/粗细）<br>Simulated canvas (10k, random rotation/scale/shear/shift/stroke width) | 99.44% | **99.66%** |

> 模拟画板会把 MNIST 图放大到 280px 画板，随机做仿射变换和笔画粗细扰动，再走与 GUI 完全相同的预处理，用来近似真人书写。<br>
> The simulated canvas upscales MNIST images to a 280 px canvas, applies random affine transforms and stroke-width perturbations, then runs exactly the same preprocessing as the GUI — an approximation of real handwriting.

## 训练自己的模型 · Train Your Own Model

```bash
python train.py --epochs 8 --ensemble 5 --out model.pt
```

数据会自动从三个镜像下载 MNIST（已存在则跳过），保存在 `data/`。训练 5 个模型在 GTX 1650 上约 11 分钟；每训完一个就落盘，可随时中断。<br>
MNIST is downloaded automatically from three mirrors (skipped if already present) into `data/`. Training 5 models takes about 11 minutes on a GTX 1650; each model is saved as soon as it finishes, so you can interrupt at any time.

导出 ONNX / Export to ONNX:

```bash
python tools/export_onnx.py --pt model.pt --out model.onnx
```

脚本会把 5 个模型包成单输入单输出的图，写入 `n_models / acc / params_m / version` 元数据，并校验模型。<br>
The script packs the 5 models into a single-input, single-output graph, writes `n_models / acc / params_m / version` metadata, and validates the result.

## 项目结构 · Project Structure

```
app.py                 GUI（Tkinter）+ ONNX 推理 / GUI (Tkinter) + ONNX inference
train.py               MNIST 下载 / 加载 / CNN / 增强 / 集成训练
                       MNIST download / loading / CNN / augmentation / ensemble training
bench.py               离线评测（MNIST + 模拟画板）/ offline benchmark (MNIST + simulated canvas)
tools/export_onnx.py   多模型集成 → 单文件 ONNX / multi-model ensemble → single ONNX file
tools/build_exe.ps1    一键打包 exe / one-command exe build (PyInstaller + launcher)
tools/Launcher.cs      单文件启动器源码 / single-file launcher source (extract-on-first-run cache)
model.pt               PyTorch 集成权重 / ensemble weights (training output)
model.onnx             推理模型 / inference model (used by the exe)
docs/                  截图 / screenshots
发布/                  打包产物：exe + model.onnx / build output: exe + model.onnx
```

## 打包说明 · Packaging Notes

`发布/手写数字识别.exe` 是一个自解压启动器：内嵌 PyInstaller 目录版运行时，首次运行解压到 `%LOCALAPPDATA%\HandDigit`，之后直接启动，避免 onefile 每次解压导致的 20 秒以上冷启动。模型不内嵌，方便单独替换。<br>
`发布/手写数字识别.exe` is a self-extracting launcher: it embeds the PyInstaller directory build and extracts it to `%LOCALAPPDATA%\HandDigit` on first run, then launches directly. This avoids the 20+ second cold start of onefile builds. The model is not embedded, so it can be replaced independently.

重新打包 / Rebuild:

```powershell
pip install -r requirements.txt pyinstaller
pwsh tools/build_exe.ps1
```

改程序后要同步把 `tools/Launcher.cs` 里的 `Ver` 加一，启动器才会刷新缓存。<br>
After changing the app, bump `Ver` in `tools/Launcher.cs` so the launcher refreshes its cache.

## 已知限制 · Known Limitations

- 只支持单个数字（0–9），不分割多位数字<br>Single digit only (0–9); multi-digit numbers are not segmented
- 写得过于潦草、或数字比例严重失调时仍可能认错，此时看第二候选更可靠<br>Very messy handwriting or badly proportioned digits can still be misclassified — check the second candidate
- 仅针对 MNIST 风格（黑底白字、居中）；拍照/扫描的纸张数字需要先二值化并反色<br>MNIST-style only (white on black, centered); photos/scans of paper digits need binarization and inversion first

## 作者 · Author

lijie-gh · GitHub: [lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)

## License

MIT
