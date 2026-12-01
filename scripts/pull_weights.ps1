param (
    [string]$Kernel = "",
    [string]$OutputDir = "$PSScriptRoot\..\output",
    [ValidateSet("comfy", "all_exports", "full")]
    [string]$Scope = "comfy"
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host ">>> Pulling LoRA Weights & Checkpoints from Kaggle <<<" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

if (-not $Kernel) {
    $metaFile = Join-Path $PSScriptRoot "..\kernel-metadata.json"
    if (Test-Path $metaFile) {
        $meta = Get-Content $metaFile -Raw -Encoding UTF8 | ConvertFrom-Json
        $Kernel = $meta.id
    }
}

if (-not $Kernel -or $Kernel -match "YOUR_KAGGLE_USERNAME") {
    Write-Host "[ERROR] Please pass -Kernel 'username/kernel-slug' or configure 'id' in kernel-metadata.json!" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $OutputDir)) {
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
}

$pattern = $null
if ($Scope -eq "comfy") {
    $pattern = "^(?!.*(?:^|/)(?:checkpoints|resume_latest|ema_snapshots)/).*(?:[-_]comfy\.safetensors$|metrics\.jsonl$|training_summary\.json$|/samples/[^/]+\.(?:png|jpe?g|webp)$)"
} elseif ($Scope -eq "all_exports") {
    $pattern = "^(?!.*(?:^|/)(?:resume_latest|ema_snapshots)/).*(?:(?:[-_](?:comfy|lycoris))\.safetensors$|metrics\.jsonl$|training_summary\.json$|/samples/[^/]+\.(?:png|jpe?g|webp)$)"
}

if ($pattern) {
    Write-Host "Using selective pull scope '$Scope' (--file-pattern enabled)..." -ForegroundColor DarkCyan
    kaggle kernels output $Kernel -p "$OutputDir" --force --page-size 200 --file-pattern "$pattern"
} else {
    Write-Host "Using full pull scope (downloading all output files)..." -ForegroundColor Yellow
    kaggle kernels output $Kernel -p "$OutputDir" --force --page-size 200
}

if ($LASTEXITCODE -eq 0) {
    Write-Host "`nWeights downloaded successfully to: $OutputDir (Scope=$Scope)" -ForegroundColor Green
    Get-ChildItem -Recurse -Path "$OutputDir" -Filter "*.safetensors" | Select-Object Name, Length, LastWriteTime
    Get-ChildItem -Recurse -Path "$OutputDir" -Filter "metrics.jsonl" | Select-Object Name, Length, LastWriteTime
} else {
    Write-Host "`nFailed to download kernel output. Ensure kernel status is COMPLETE (or retry with -Scope full)." -ForegroundColor Red
}
