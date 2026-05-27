# Synapse — full learning curve experiment runner
# Runs 20 training experiments back-to-back automatically.
#
# If any run crashes, the script continues to the next one
# (so one failure doesn't kill the whole night).

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  SYNAPSE FULL EXPERIMENT MATRIX" -ForegroundColor Cyan
Write-Host "  20 runs: 5 dataset sizes x 4 epoch counts" -ForegroundColor Cyan
Write-Host "  Estimated total time: ~20 hours" -ForegroundColor Cyan
Write-Host "  Started at: $(Get-Date)" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""

# Make sure venv is active (in case script is run from fresh terminal)
& "$PSScriptRoot\venv\Scripts\Activate.ps1"

# Define all experiments
$experiments = @(
    # Batch 1: 10k dataset
    @{ size = 10000; epochs = 10;  tag = "size10k_ep10" },
    @{ size = 10000; epochs = 30;  tag = "size10k_ep30" },
    @{ size = 10000; epochs = 100; tag = "size10k_ep100" },
    @{ size = 10000; epochs = 300; tag = "size10k_ep300" },

    # Batch 2: 20k dataset
    @{ size = 20000; epochs = 10;  tag = "size20k_ep10" },
    @{ size = 20000; epochs = 30;  tag = "size20k_ep30" },
    @{ size = 20000; epochs = 100; tag = "size20k_ep100" },
    @{ size = 20000; epochs = 300; tag = "size20k_ep300" },

    # Batch 3: 30k dataset
    @{ size = 30000; epochs = 10;  tag = "size30k_ep10" },
    @{ size = 30000; epochs = 30;  tag = "size30k_ep30" },
    @{ size = 30000; epochs = 100; tag = "size30k_ep100" },
    @{ size = 30000; epochs = 300; tag = "size30k_ep300" },

    # Batch 4: 40k dataset
    @{ size = 40000; epochs = 10;  tag = "size40k_ep10" },
    @{ size = 40000; epochs = 30;  tag = "size40k_ep30" },
    @{ size = 40000; epochs = 100; tag = "size40k_ep100" },
    @{ size = 40000; epochs = 300; tag = "size40k_ep300" },

    # Batch 5: 50k dataset
    @{ size = 50000; epochs = 10;  tag = "size50k_ep10" },
    @{ size = 50000; epochs = 30;  tag = "size50k_ep30" },
    @{ size = 50000; epochs = 100; tag = "size50k_ep100" },
    @{ size = 50000; epochs = 300; tag = "size50k_ep300" }
)

# Make sure the log folder exists
$logDir = "$PSScriptRoot\results\experiment_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$totalRuns = $experiments.Count
$runNum = 0
$startTimeOverall = Get-Date

foreach ($exp in $experiments) {
    $runNum++
    $startTime = Get-Date

    Write-Host ""
    Write-Host "=======================================================" -ForegroundColor Yellow
    Write-Host "  RUN $runNum / $totalRuns : $($exp.tag)" -ForegroundColor Yellow
    Write-Host "  Dataset size: $($exp.size)  Epochs: $($exp.epochs)" -ForegroundColor Yellow
    Write-Host "  Started at: $startTime" -ForegroundColor Yellow
    Write-Host "=======================================================" -ForegroundColor Yellow

    $logFile = "$logDir\$($exp.tag).log"

    # Run the training, capture output to log file AND show on screen
    try {
        py src/train.py `
            --epochs $exp.epochs `
            --tag $exp.tag `
            --max_samples $exp.size 2>&1 | Tee-Object -FilePath $logFile

        $exitCode = $LASTEXITCODE

        if ($exitCode -eq 0) {
            $elapsed = (Get-Date) - $startTime
            Write-Host ""
            Write-Host "  [OK] $($exp.tag) finished in $([math]::Round($elapsed.TotalMinutes, 1)) min" -ForegroundColor Green
        } else {
            Write-Host ""
            Write-Host "  [FAIL] $($exp.tag) crashed (exit code $exitCode). Continuing..." -ForegroundColor Red
        }
    } catch {
        Write-Host ""
        Write-Host "  [FAIL] $($exp.tag) threw exception. Continuing..." -ForegroundColor Red
        Write-Host "  Error: $_" -ForegroundColor Red
    }

    $totalElapsed = (Get-Date) - $startTimeOverall
    $remaining = $totalRuns - $runNum
    Write-Host ""
    Write-Host "  Progress: $runNum / $totalRuns runs done" -ForegroundColor Cyan
    Write-Host "  Total time so far: $([math]::Round($totalElapsed.TotalHours, 1)) hours" -ForegroundColor Cyan
    Write-Host "  Runs remaining: $remaining" -ForegroundColor Cyan
}

Write-Host ""
Write-Host "=======================================================" -ForegroundColor Green
Write-Host "  ALL EXPERIMENTS COMPLETE" -ForegroundColor Green
Write-Host "  Finished at: $(Get-Date)" -ForegroundColor Green
Write-Host "  Total time: $([math]::Round(((Get-Date) - $startTimeOverall).TotalHours, 1)) hours" -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Logs saved to: $logDir" -ForegroundColor Cyan
Write-Host "  Checkpoints in: checkpoints\" -ForegroundColor Cyan
Write-Host "  Results in: results\" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Best validation AUC summary:" -ForegroundColor Cyan

# Print a summary table of best AUCs from each run
foreach ($exp in $experiments) {
    $logFile = "$logDir\$($exp.tag).log"
    if (Test-Path $logFile) {
        $bestLine = Select-String -Path $logFile -Pattern "Best validation AUC:" | Select-Object -Last 1
        if ($bestLine) {
            Write-Host "    $($exp.tag): $($bestLine.Line.Trim())" -ForegroundColor White
        } else {
            Write-Host "    $($exp.tag): (no result - likely crashed)" -ForegroundColor Red
        }
    }
}