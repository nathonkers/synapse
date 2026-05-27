# Synapse - run evaluate.py on all 20 trained models
# Generates: confusion matrix PNG, ROC curve PNG, training curves PNG, metrics.json
# Run this AFTER run_all_experiments.ps1 finishes.

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "  SYNAPSE - EVALUATING ALL TRAINED MODELS" -ForegroundColor Cyan
Write-Host "  Generates confusion matrix, ROC curve, metrics for each" -ForegroundColor Cyan
Write-Host "  Started at: $(Get-Date)" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""

& "$PSScriptRoot\venv\Scripts\Activate.ps1"

$tags = @(
    "size10k_ep10",  "size10k_ep300",
    "size20k_ep10",  "size20k_ep300",
    "size30k_ep10",  "size30k_ep300",
    "size40k_ep10",  "size40k_ep300",
    "size50k_ep10",  "size50k_ep300"
)

$runNum = 0
$totalRuns = $tags.Count

foreach ($tag in $tags) {
    $runNum++
    $ckpt = "checkpoints\$tag\${tag}_best.pt"
    $out = "results\$tag\eval"

    Write-Host ""
    Write-Host "---- Evaluating $runNum / $totalRuns : $tag ----" -ForegroundColor Yellow

    if (Test-Path $ckpt) {
        py src/evaluate.py --ckpt $ckpt --out $out
        Write-Host "  [OK] $tag evaluated" -ForegroundColor Green
    } else {
        Write-Host "  [SKIP] $tag - checkpoint not found at $ckpt" -ForegroundColor Red
    }
}

Write-Host ""
Write-Host "=======================================================" -ForegroundColor Green
Write-Host "  ALL EVALUATIONS COMPLETE" -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  For each tag, check: results\<tag>\eval\" -ForegroundColor Cyan
Write-Host "  Files generated per run:" -ForegroundColor Cyan
Write-Host "    - confusion_threshold_050.png" -ForegroundColor White
Write-Host "    - confusion_threshold_bestF1.png" -ForegroundColor White
Write-Host "    - roc_curve.png" -ForegroundColor White
Write-Host "    - training_curves.png" -ForegroundColor White
Write-Host "    - metrics.json" -ForegroundColor White