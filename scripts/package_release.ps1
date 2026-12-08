<#
.SYNOPSIS
    一键构建 Windows 原生 EXE 与纯净可分发便携压缩包 MOSS_LoRA_Trainer_v<VER>_Windows.zip，并生成双条目 SHA256SUMS.txt。
.DESCRIPTION
    自动调用 build_exe.ps1 编译最新 MOSS_LoRA_Trainer.exe，随后按纯净清单剔除开发机私有配置
    (local_config.json / task_profiles / .kaggle / workspace / output / models / venv / runtime / KohakuMossTrainer / .git)，
    确保发给其他 Windows PC 解压双击即可使用。
#>
param(
    [switch]$CreateDesktopShortcut
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VersionFile = Join-Path $ProjectRoot "VERSION"
$Version = (Get-Content $VersionFile -Raw -Encoding UTF8).Trim()
if (-not $Version) { $Version = "1.10.6" }

$BuildScript = Join-Path $PSScriptRoot "build_exe.ps1"
& $BuildScript -CreateDesktopShortcut:$CreateDesktopShortcut
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$ExePath = Join-Path $ProjectRoot "MOSS_LoRA_Trainer.exe"
$ZipName = "MOSS_LoRA_Trainer_v${Version}_Windows.zip"
$ZipPath = Join-Path $ProjectRoot $ZipName
$StageDir = Join-Path $ProjectRoot "workspace\_release_stage\MOSS_LoRA_Trainer_v${Version}"
$ChecksumFile = Join-Path $ProjectRoot "SHA256SUMS.txt"

if (Test-Path (Join-Path $ProjectRoot "workspace\_release_stage")) {
    Remove-Item -Path (Join-Path $ProjectRoot "workspace\_release_stage") -Recurse -Force -ErrorAction SilentlyContinue
}
New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

# 显式排除私有数据、大型模型、构建缓存与临时包
$ExcludedTop = @(
    ".git",
    "__pycache__",
    ".pytest_cache",
    "venv",
    ".venv",
    "env",
    "runtime",
    "workspace",
    "output",
    "models",
    "dataset",
    "runs",
    "checkpoints",
    "KohakuMossTrainer",
    "task_profiles",
    "local_config.json",
    "kaggle.json",
    "r2_credentials.json",
    ".kaggle",
    "SHA256SUMS.txt"
)

Get-ChildItem -Path $ProjectRoot -Force | ForEach-Object {
    $name = $_.Name
    if ($ExcludedTop -contains $name) { return }
    if ($name -like "MOSS_LoRA_Trainer_*_Windows.zip") { return }
    if ($name -like "*.safetensors" -or $name -like "*.zip" -or $name -like "*.log") { return }

    $dst = Join-Path $StageDir $name
    if ($_.PSIsContainer) {
        Copy-Item -Path $_.FullName -Destination $dst -Recurse -Force
        # 清理目录内部 __pycache__ 与 *.pyc
        Get-ChildItem -Path $dst -Recurse -Force -Include "__pycache__","*.pyc","*.pyo" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    } else {
        Copy-Item -Path $_.FullName -Destination $dst -Force
    }
}

# 确保纯净包自带空的标准落盘目录结构
foreach ($emptySub in @("models\diffusion_models", "models\text_encoders", "models\vae", "dataset", "output", "KohakuMossTrainer")) {
    New-Item -ItemType Directory -Path (Join-Path $StageDir $emptySub) -Force | Out-Null
}

if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory((Split-Path -Parent $StageDir), $ZipPath, [System.IO.Compression.CompressionLevel]::Optimal, $false)

Remove-Item -Path (Join-Path $ProjectRoot "workspace\_release_stage") -Recurse -Force -ErrorAction SilentlyContinue

$ShaExe = (Get-FileHash -Path $ExePath -Algorithm SHA256).Hash.ToLowerInvariant()
$ShaZip = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$SumText = "$ShaExe  MOSS_LoRA_Trainer.exe`n$ShaZip  $ZipName`n"
[System.IO.File]::WriteAllText($ChecksumFile, $SumText, (New-Object System.Text.UTF8Encoding($false)))

$ZipKB = [math]::Round((Get-Item $ZipPath).Length / 1024, 1)
Write-Host ""
Write-Host "[发行包] 已生成纯净 Windows 便携包: $ZipPath ($ZipKB KB)" -ForegroundColor Green
Write-Host "         SHA-256 (ZIP): $ShaZip" -ForegroundColor DarkGray
Write-Host "         SHA-256 (EXE): $ShaExe" -ForegroundColor DarkGray
Write-Host "[校验] 已写入双条目校验和文件: $ChecksumFile" -ForegroundColor Green
