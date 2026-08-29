# Phase 1: Architecture comparison at 40k images
# Default hyperparams, no quality gate (--no_clahe), early stopping patience=15

Write-Host "=== ARCHITECTURE COMPARISON (40k, early stopping) ===" -ForegroundColor Cyan
& "$PSScriptRoot\venv\Scripts\Activate.ps1"

$logDir = "$PSScriptRoot\results\experiment_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# backbone, batch, tag
$runs = @(
    @{ backbone = "mnv4_medium"; batch = 64; tag = "arch_mnv4_medium_40k" },
    @{ backbone = "effnet_b0";   batch = 64; tag = "arch_effnet_b0_40k" },
    @{ backbone = "convnext_t";  batch = 32; tag = "arch_convnext_t_40k" }
)

foreach ($r in $runs) {
    Write-Host ""
    Write-Host "---- Training $($r.tag) ----" -ForegroundColor Yellow
    $logFile = "$logDir\$($r.tag).log"
    try {
        py src/train.py `
            --backbone $r.backbone `
            --batch $r.batch `
            --epochs 80 `
            --patience 15 `
            --max_samples 40000 `
            --no_clahe `
            --tag $r.tag 2>&1 | Tee-Object -FilePath $logFile
        Write-Host "  [OK] $($r.tag)" -ForegroundColor Green
    } catch {
        Write-Host "  [FAIL] $($r.tag): $_" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "=== DONE. Best AUC per architecture: ===" -ForegroundColor Green
foreach ($r in $runs) {
    $logFile = "$logDir\$($r.tag).log"
    if (Test-Path $logFile) {
        $line = Select-String -Path $logFile -Pattern "Best validation AUC:" | Select-Object -Last 1
        Write-Host "  $($r.tag): $($line.Line.Trim())" -ForegroundColor White
    }
}