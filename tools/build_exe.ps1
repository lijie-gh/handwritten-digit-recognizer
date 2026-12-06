# 打包成「一个 exe + 一个 model.onnx」
# 依赖：pip install pyinstaller onnxruntime numpy pillow
# 用法：pwsh tools/build_exe.ps1            （默认用 python）
#       pwsh tools/build_exe.ps1 -Py "D:\python\python.exe"
param(
    [string]$Py = "python",
    [string]$Name = "手写数字识别"
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$stage = Join-Path $env:TEMP "digit-build"
$payload = Join-Path $root ".build\payload"
$zip = Join-Path $root ".build\payload.zip"
$out = Join-Path $root "发布"

# 1) PyInstaller 目录版（启动快，onefile 每次解压太慢）
& $Py -m PyInstaller --noconfirm --clean --windowed --name $Name `
    --icon "$root\app.ico" `
    --exclude-module torch --exclude-module torchvision --exclude-module torchaudio `
    --exclude-module transformers --exclude-module onnxruntime.transformers `
    --distpath $payload --workpath "$root\.build\work" --specpath "$root\.build" `
    "$root\app.py"

# 2) 压成 zip，作为启动器资源
Add-Type -AssemblyName System.IO.Compression.FileSystem
Remove-Item $zip -Force -ErrorAction SilentlyContinue
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    (Join-Path $payload $Name), $zip,
    [System.IO.Compression.CompressionLevel]::SmallestSize, $false)

# 3) csc 对中文路径不友好，先复制到 ASCII 临时目录再编译
Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $stage | Out-Null
Copy-Item $zip "$stage\payload.zip"
Copy-Item "$PSScriptRoot\Launcher.cs" "$stage\Launcher.cs"
Copy-Item "$root\app.ico" "$stage\app.ico"

$fw = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319"
$cscArgs = @("/nologo", "/target:winexe", "/platform:anycpu", "/codepage:65001", "/optimize+",
             "/r:$fw\System.IO.Compression.dll", "/r:$fw\System.IO.Compression.FileSystem.dll",
             "/win32icon:$stage\app.ico", "/resource:$stage\payload.zip,payload.zip",
             "/out:$stage\app.exe", "$stage\Launcher.cs")
& "$fw\csc.exe" @cscArgs
if ($LASTEXITCODE -ne 0) { throw "csc 编译失败" }

# 4) 输出：exe + model.onnx
New-Item -ItemType Directory -Force -Path $out | Out-Null
Copy-Item "$stage\app.exe" (Join-Path $out "$Name.exe") -Force
Copy-Item "$root\model.onnx" (Join-Path $out "model.onnx") -Force
Get-ChildItem $out | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 2) } }
