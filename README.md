**简体中文** | [English](README.en.md)

# 手写数字识别 · Handwritten Digit Recognizer

一个 Windows 单窗口小工具：鼠标在 32×32 手写板上写 0–9，CNN 集成模型实时识别。

- **开箱即用**：`发布/` 里只有 `手写数字识别.exe` + `model.onnx` 两个文件，双击运行，无需 Python
- **单窗口**：Win11 白灰主题，无控制台；中 / 英双语，可切换
- **识别**：5 个 CNN 集成，MNIST 测试集 **99.72%**，模拟画板（旋转/缩放/错切/抖动/粗细变化）**99.66%**
- **轻量**：单个模型 0.68 M 参数，ONNX CPU 推理约 4 ms

> 仓库地址：**[lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)**

**English**: A single-window Windows app that recognizes handwritten digits (0–9) in real time with a 5-model CNN ensemble — **99.72%** on MNIST. Full English documentation: [README.en.md](README.en.md).

![主界面](docs/main-zh.png)
![English UI](docs/main-en.png)

## 快速开始

### 方式一：直接运行（推荐）

1. 克隆仓库：`git clone https://github.com/lijie-gh/handwritten-digit-recognizer.git`
2. 进入 `发布/`（或从 Releases 下载这两个文件），保持在同一个文件夹
3. 双击 `手写数字识别.exe`

首次启动会把运行时解压到 `%LOCALAPPDATA%\HandDigit`（约 10–15 秒，有进度窗口），之后启动约 3–4 秒。

### 方式二：源码运行

```bash
pip install -r requirements.txt
python app.py
```

`app.py` 默认读取同目录的 `model.onnx`，可用 `--model 路径` 指定其他模型。

## 使用

- 鼠标左键书写，**抬笔 350 ms 自动识别**（多笔数字不会被拆开）
- `Enter` 重新识别，`Esc` 清空，`Ctrl+Z` 撤销最后一笔
- 右侧调节笔迹粗细（8–40 px），勾选「按重心居中」
- 「历史」保留最近 8 次结果，可复制「预测数字是：X」
- 置信度低于 90% 时，日志里会给出第二候选，便于判断是不是写得太潦草

设置（右上角）：

- 语言：中文 / English，保存后立即整体切换
- 默认笔迹粗细、抬笔自动识别开关
- 保存在 exe 同目录的 `settings.json`

![设置](docs/settings-zh.png)

## 模型

| 项目 | 说明 |
| --- | --- |
| 输入 | 32×32 灰度，mean 0.1307 / std 0.3081 |
| 结构 | 6 层卷积（32-32-64-64-128-128）+ BN + 3 次池化，FC 2048→192→10 |
| 参数量 | 0.68 M / 模型，集成 5 个（不同随机种子） |
| 训练 | MNIST 60k，8 epoch，Adam + 余弦退火，label smoothing 0.05 |
| 增强 | 旋转 ±15°、错切 ±10°、缩放 0.8–1.2、平移 ±15%、笔画膨胀/腐蚀、弹性形变 |
| 推理 | ONNX Runtime CPU，softmax 平均 |

预处理与 MNIST 官方一致：裁剪包围盒 → 缩放到 20×20（BOX 面积平均）→ 按重心居中放进 28×28 → 双线性放大到 32×32。

### 评测

```bash
python bench.py --model model.onnx --n 10000
```

| 测试 | 3 模型旧版 | 5 模型现版 |
| --- | --- | --- |
| MNIST 测试集（10k） | 99.64% | **99.72%** |
| 模拟画板（10k，随机旋转/缩放/错切/平移/粗细） | 99.44% | **99.66%** |

> 模拟画板会把 MNIST 图放大到 280px 画板，随机做仿射变换和笔画粗细扰动，再走与 GUI 完全相同的预处理，用来近似真人书写。

## 训练自己的模型

```bash
python train.py --epochs 8 --ensemble 5 --out model.pt
```

数据会自动从三个镜像下载 MNIST（已存在则跳过），保存在 `data/`。训练 5 个模型在 GTX 1650 上约 11 分钟；每训完一个就落盘，可随时中断。

导出 ONNX：

```bash
python tools/export_onnx.py --pt model.pt --out model.onnx
```

脚本会把 5 个模型包成单输入单输出的图，写入 `n_models / acc / params_m / version` 元数据，并校验模型。

## 项目结构

```
app.py                 GUI（Tkinter）+ ONNX 推理
train.py               MNIST 下载 / 加载 / CNN / 增强 / 集成训练
bench.py               离线评测（MNIST + 模拟画板）
tools/export_onnx.py   多模型集成 → 单文件 ONNX
tools/build_exe.ps1    一键打包 exe（PyInstaller + 启动器）
tools/Launcher.cs      单文件启动器源码（首次解压缓存）
model.pt               PyTorch 集成权重（训练产物）
model.onnx             推理模型（exe 使用）
docs/                  截图
发布/                  打包产物：exe + model.onnx
```

## 打包说明

`发布/手写数字识别.exe` 是一个自解压启动器：内嵌 PyInstaller 目录版运行时，首次运行解压到 `%LOCALAPPDATA%\HandDigit`，之后直接启动，避免 onefile 每次解压导致的 20 秒以上冷启动。模型不内嵌，方便单独替换。

重新打包：

```powershell
pip install -r requirements.txt pyinstaller
pwsh tools/build_exe.ps1
```

改程序后要同步把 `tools/Launcher.cs` 里的 `Ver` 加一，启动器才会刷新缓存。

## 已知限制

- 只支持单个数字（0–9），不分割多位数字
- 写得过于潦草、或数字比例严重失调时仍可能认错，此时看第二候选更可靠
- 仅针对 MNIST 风格（黑底白字、居中）；拍照/扫描的纸张数字需要先二值化并反色

## 作者

lijie-gh · GitHub：[lijie-gh/handwritten-digit-recognizer](https://github.com/lijie-gh/handwritten-digit-recognizer)

## License

MIT
