# ==============================================================================
# OpenMOSS MOSS-Image 跨 PC 智能环境安装与复用引导脚本 (PowerShell 5.1+ 兼容)
# 支持：
#   1) 零重复优先检索已有 ComfyUI / Conda / AI 整合包 CUDA/XPU 环境 -> 隔离层补齐；
#   2) 无系统 Python 纯净新机自动拉取独立 uv + 自带 Tkinter 的 Python 3.12 建包内 venv；
#   3) 按 nvidia-smi 自动匹配 cu130 / cu128 (RTX 50) / cu126 或 Intel Arc XPU；
#   4) 无独显轻薄本支持纯云端轻量模式（免下载 3GB PyTorch）。
# ==============================================================================
param(
    [ValidateSet("auto", "reuse", "isolated", "cloud")]
    [string]$Mode = "auto"
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Host.UI.RawUI.WindowTitle = "OpenMOSS MOSS-Image 跨 PC 智能环境配置工具"
$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$appVersion = "1.10.6"
$versionFile = Join-Path $projectRoot "VERSION"
if (Test-Path $versionFile) {
    $rawVer = (Get-Content $versionFile -Raw -Encoding UTF8).Trim()
    if ($rawVer) { $appVersion = $rawVer }
}

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "  OpenMOSS MOSS-Image 本地/云端跨 PC 智能环境配置工具 (v$appVersion)" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Cyan

# 1. 初始化资产标准目录
foreach ($d in @("models\diffusion_models", "models\text_encoders", "models\vae", "dataset", "output", "KohakuMossTrainer", "runtime")) {
    $full = Join-Path $projectRoot $d
    if (-not (Test-Path $full)) { New-Item -ItemType Directory -Path $full | Out-Null }
}

# 2. 定位或包内自动拉取便携 uv.exe（无需预装 Python）
function Get-UvBinary {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $localUv = Join-Path $projectRoot "runtime\uv.exe"
    if (Test-Path $localUv) { return $localUv }

    Write-Host "`n[引导] 未检测到系统 uv，正在往包内 runtime\uv.exe 自动获取单文件环境管理器..." -ForegroundColor Yellow
    $uvUrls = @(
        "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip",
        "https://ghfast.top/https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
    )
    $tmpZip = Join-Path $projectRoot "runtime\uv_tmp.zip"
    $tmpExt = Join-Path $projectRoot "runtime\_uv_ext"
    try { [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12 } catch {}
    foreach ($u in $uvUrls) {
        try {
            Invoke-WebRequest -Uri $u -OutFile $tmpZip -UseBasicParsing -TimeoutSec 60
            if (Test-Path $tmpExt) { Remove-Item $tmpExt -Recurse -Force }
            Expand-Archive -Path $tmpZip -DestinationPath $tmpExt -Force
            $foundUv = Get-ChildItem -Path $tmpExt -Recurse -Filter "uv.exe" | Select-Object -First 1
            if ($foundUv) {
                Copy-Item $foundUv.FullName $localUv -Force
                Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
                Remove-Item $tmpExt -Recurse -Force -ErrorAction SilentlyContinue
                Write-Host "[OK] 已就绪包内 uv: $localUv" -ForegroundColor Green
                return $localUv
            }
        } catch {
            Write-Host "  ↳ 镜像尝试失败 ($u): $($_.Exception.Message)" -ForegroundColor DarkGray
        }
    }
    throw "未能自动获取 uv.exe，请检查网络或代理设置后重试。"
}

# 3. 准备用于运行 core.env_manager 探测的引导 Python（已有系统 python 则直接用，纯净机则由 uv 秒拉 Python 3.12）
$bootPy = ""
$sysPy = Get-Command python -ErrorAction SilentlyContinue
if ($sysPy -and ($sysPy.Source -notmatch "WindowsApps")) {
    $is64 = & $sysPy.Source -c "import sys; print(sys.maxsize > 2**32)" 2>$null
    if ($is64 -eq "True") { $bootPy = $sysPy.Source }
}

$uvExe = ""
if (-not $bootPy) {
    $uvExe = Get-UvBinary
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot "runtime\python"
    $env:UV_CACHE_DIR = Join-Path $projectRoot "runtime\uv_cache"
    Write-Host "`n[1/4] 检测到本机无预装 64 位 Python，正在往包内安装自带 Tkinter 的独立 Python 3.12..." -ForegroundColor Yellow
    & $uvExe python install 3.12
    if ($LASTEXITCODE -ne 0) { throw "uv 拉取独立 Python 3.12 失败" }
    if (-not (Test-Path (Join-Path $projectRoot "venv\Scripts\python.exe"))) {
        & $uvExe venv --python 3.12 (Join-Path $projectRoot "venv")
    }
    $bootPy = Join-Path $projectRoot "venv\Scripts\python.exe"
} else {
    Write-Host "[1/4] 检测到可用系统 Python: $bootPy" -ForegroundColor Green
}

# 确保 gui_python 存在独立 ./venv（即使后续训练复用他人无 Tk 的 python_embeded）
if (-not (Test-Path (Join-Path $projectRoot "venv\Scripts\python.exe"))) {
    $hasTk = & $bootPy -c "import importlib.util; print(importlib.util.find_spec('tkinter') is not None)" 2>$null
    if ($hasTk -eq "True") {
        Write-Host "      正在基于当前 Python 创建轻量 ./venv 以保护系统全局环境..." -ForegroundColor Cyan
        & $bootPy -m venv (Join-Path $projectRoot "venv")
    } else {
        $uvExe = Get-UvBinary
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $projectRoot "runtime\python"
        & $uvExe python install 3.12
        & $uvExe venv --python 3.12 (Join-Path $projectRoot "venv")
    }
}
$guiVenvPy = Join-Path $projectRoot "venv\Scripts\python.exe"

# 4. 运行核心跨机探测器，检查本机 GPU 与已有 AI 整合包环境
Write-Host "`n[2/4] 正在全盘检索本机显卡架构与已有 ComfyUI / AI 整合包环境..." -ForegroundColor Yellow
$probeScript = @"
import json, sys
sys.path.insert(0, r'$($projectRoot.Replace("'","''"))')
from core.env_manager import detect_local_gpus, select_best_train_python
res = select_best_train_python(include_drive_scan=True)
gpus = detect_local_gpus()
out = {"mode": res.get("mode"), "selected": res.get("selected"), "gpus": gpus}
print(json.dumps(out, ensure_ascii=False))
"@
$probeJsonRaw = & $bootPy -c $probeScript | Select-Object -Last 1
$probe = $probeJsonRaw | ConvertFrom-Json

$hasGpu = ($probe.gpus -and $probe.gpus.Count -gt 0)
if ($hasGpu) {
    foreach ($g in $probe.gpus) {
        Write-Host ("      • 发现显卡 [{0}]: {1} ({2} GB, 推荐轮子={3})" -f $g.index, $g.name, $g.total_gb, $g.recommended_wheel) -ForegroundColor Green
    }
} else {
    Write-Host "      • 未检测到本地 NVIDIA/Arc 独显（适合“纯云端 Kaggle 遥控模式”，免下载 3GB PyTorch）" -ForegroundColor Yellow
}

$chosenMode = $Mode
$reuseTargetPy = ""
if ($probe.selected -and $probe.selected.usable_for_train) {
    $reuseTargetPy = $probe.selected.path
    Write-Host "`n[发现可复用 GPU Python] $($probe.selected.label)" -ForegroundColor Green
    Write-Host "  路径: $reuseTargetPy" -ForegroundColor Gray
}

if ($chosenMode -eq "auto") {
    if ($reuseTargetPy -and ($reuseTargetPy -ne $guiVenvPy)) {
        Write-Host "`n请选择环境部署方式：" -ForegroundColor Cyan
        Write-Host "  [1] 零污染直接复用上述已有整合包 GPU 环境（推荐：免重下 3GB PyTorch，仅往包内隔离补齐训练包）"
        Write-Host "  [2] 在项目 ./venv 单独完整安装一套独立训练环境"
        $sel = Read-Host "请输入数字 [默认 1]"
        if ($sel -eq "2") { $chosenMode = "isolated" } else { $chosenMode = "reuse" }
    } elseif ($reuseTargetPy -eq $guiVenvPy) {
        $chosenMode = "reuse"
    } elseif (-not $hasGpu) {
        Write-Host "`n当前机器无独立炼丹显卡，是否仅安装【纯云端轻量模式】（免下 3GB PyTorch，直接驱动 6-Tab GUI + Kaggle/HF 云端训练）？" -ForegroundColor Cyan
        $sel = Read-Host "输入 Y 确认轻量安装 / N 强制按 CPU 安装完整包 [默认 Y]"
        if ($sel -match "^[Nn]$") { $chosenMode = "isolated" } else { $chosenMode = "cloud" }
    } else {
        $chosenMode = "isolated"
    }
}

# 5. 执行核心安装/复用自举
Write-Host "`n[3/4] 正在执行包内环境部署 ($chosenMode)..." -ForegroundColor Yellow
$bootArgs = @"
import sys
sys.path.insert(0, r'$($projectRoot.Replace("'","''"))')
from pathlib import Path
from core.env_manager import bootstrap_local_runtime
mode_map = {"reuse": "reuse_overlay", "isolated": "install_isolated", "cloud": "cloud_lightweight"}
res = bootstrap_local_runtime(
    mode=mode_map[r'$chosenMode'],
    target_python=r'$reuseTargetPy' if r'$chosenMode' == 'reuse' else '',
    trainer_dir=Path(r'$($projectRoot.Replace("'","''"))') / 'KohakuMossTrainer',
    project_root=Path(r'$($projectRoot.Replace("'","''"))'),
    on_log=lambda s: print(s, end='', flush=True),
)
print('BOOTSTRAP_RESULT:', res)
"@
& $bootPy -c $bootArgs
if ($LASTEXITCODE -ne 0) { throw "包内环境部署失败" }

# 确保 ./venv 也具备轻量云端/UI依赖（当复用外部无 Tk 整合包作为 train_python 时）
if ($chosenMode -eq "reuse" -and $reuseTargetPy -and ($reuseTargetPy -ne $guiVenvPy)) {
    Write-Host "`n      正在为图形控制台 ./venv 同步轻量依赖 (Pillow / kaggle / huggingface_hub)..." -ForegroundColor Cyan
    & $bootPy -c "import sys; sys.path.insert(0, r'$($projectRoot.Replace("'","''"))'); from core.env_manager import bootstrap_local_runtime; bootstrap_local_runtime(mode='cloud_lightweight', target_python=r'$guiVenvPy', project_root=Path(r'$($projectRoot.Replace("'","''"))') if 'Path' in globals() else __import__('pathlib').Path(r'$($projectRoot.Replace("'","''"))'))" 2>$null
}

# 若选中 reuse 外部整合包，自动写入或更新 local_config.json 的 train_python 记忆（不覆写用户已有其它字段）
if ($chosenMode -eq "reuse" -and $reuseTargetPy) {
    $cfgScript = @"
import json, pathlib
cfg_p = pathlib.Path(r'$($projectRoot.Replace("'","''"))') / 'local_config.json'
data = json.loads(cfg_p.read_text(encoding='utf-8')) if cfg_p.is_file() else {}
if not isinstance(data, dict): data = {}
data['train_python'] = r'$reuseTargetPy'
cfg_p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
print('[OK] 已记住训练解释器路径到 local_config.json')
"@
    & $bootPy -c $cfgScript
}

# 6. 编译或校验零黑框启动器与模型/引擎说明
Write-Host "`n[4/4] 校验 Windows 启动器与本地资产引导..." -ForegroundColor Yellow
$buildPs1 = Join-Path $projectRoot "scripts\build_exe.ps1"
if ((Test-Path $buildPs1) -and -not (Test-Path (Join-Path $projectRoot "MOSS_LoRA_Trainer.exe"))) {
    try { & $buildPs1 } catch {}
}

Write-Host "`n================================================================================" -ForegroundColor Green
Write-Host "  环境安装与跨机适配完成！您现在可以直接双击 MOSS_LoRA_Trainer.exe 启动控制台。" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
