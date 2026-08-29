# Phase 2: Hyperparameter ablation on EfficientNet-B0 (winner of Phase 1)
# One variable changed per run vs baseline. Early stopping patience=15.

Write-Host "=== HYPERPARAMETER ABLATION (EfficientNet-B0, 40k) ===" -ForegroundColor Cyan
& "$PSScriptRoot\venv\Scripts\Activate.ps1"

$logDir = "$PSScriptRoot\results\experiment_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Common args for all runs
$common = @(
    "--backbone", "effnet_b0",
    "--epochs", "80",
    "--patience", "15",
    "--max_samples", "40000",
    "--no_clahe"
)

# Each run: change ONE variable from baseline
$runs = @(
    # Baseline (re-run for consistency in this batch)
    @{ tag = "ab_baseline";     extra = @("--batch","64","--lr","1e-3","--wd","1e-4","--dropout","0",   "--optimizer","adamw") },

    # 1. Learning rate ablation (3 runs)
    @{ tag = "ab_lr_5e-4";      extra = @("--batch","64","--lr","5e-4","--wd","1e-4","--dropout","0",   "--optimizer","adamw") },
    @{ tag = "ab_lr_3e-4";      extra = @("--batch","64","--lr","3e-4","--wd","1e-4","--dropout","0",   "--optimizer","adamw") },
    @{ tag = "ab_lr_1e-4";      extra = @("--batch","64","--lr","1e-4","--wd","1e-4","--dropout","0",   "--optimizer","adamw") },

    # 2. Weight decay ablation (2 runs)
    @{ tag = "ab_wd_5e-4";      extra = @("--batch","64","--lr","1e-3","--wd","5e-4","--dropout","0",   "--optimizer","adamw") },
    @{ tag = "ab_wd_1e-3";      extra = @("--batch","64","--lr","1e-3","--wd","1e-3","--dropout","0",   "--optimizer","adamw") },

    # 3. Batch size ablation (2 runs)
    @{ tag = "ab_batch_32";     extra = @("--batch","32","--lr","1e-3","--wd","1e-4","--dropout","0",   "--optimizer","adamw") },
    @{ tag = "ab_batch_128";    extra = @("--batch","128","--lr","1e-3","--wd","1e-4","--dropout","0",  "--optimizer","adamw") },

    # 4. Dropout ablation (2 runs)
    @{ tag = "ab_dropout_0.1";  extra = @("--batch","64","--lr","1e-3","--wd","1e-4","--dropout","0.1", "--optimizer","adamw") },
    @{ tag = "ab_dropout_0.2";  extra = @("--batch","64","--lr","1e-3","--wd","1e-4","--dropout","0.2", "--optimizer","adamw") },

    # 5. Optimizer ablation (1 run, optional)
    @{ tag = "ab_sgd";          extra = @("--batch","64","--lr","1e-2","--wd","1e-4","--dropout","0",   "--optimizer","sgd") }
)

$totalRuns = $runs.Count
$runNum = 0

foreach ($r in $runs) {
    $runNum++
    Write-Host ""
    Write-Host "---- Run $runNum / $totalRuns : $($r.tag) ----" -ForegroundColor Yellow
    $logFile = "$logDir\$($r.tag).log"
    $allArgs = $common + $r.extra + @("--tag", $r.tag)
    try {
        py src/train.py @allArgs 2>&1 | Tee-Object -FilePath $logFile
        Write-Host "  [OK] $($r.tag)" -ForegroundColor Green
    } catch {
        Write-Host "  [FAIL] $($r.tag): $_" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "=== ABLATION RESULTS ===" -ForegroundColor Green
foreach ($r in $runs) {
    $logFile = "$logDir\$($r.tag).log"
    if (Test-Path $logFile) {
        $line = Select-String -Path $logFile -Pattern "Best validation AUC:" | Select-Object -Last 1
        if ($line) {
            Write-Host "  $($r.tag): $($line.Line.Trim())" -ForegroundColor White
        } else {
            Write-Host "  $($r.tag): (no result)" -ForegroundColor Red
        }
    }
}