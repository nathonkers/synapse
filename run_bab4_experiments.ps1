# =====================================================================
#  run_bab4_experiments.ps1
#  Menjalankan SELURUH eksperimen yang mengisi tabel Bab 4 laporan,
#  lalu menulis hasilnya ke salinan dokumen Word.
#
#  Pakai:
#     .\run_bab4_experiments.ps1                    # semua tahap
#     .\run_bab4_experiments.ps1 -Only stage1       # satu tahap saja
#     .\run_bab4_experiments.ps1 -SkipBlackbox      # lewati uji web
#
#  Tahap yang tersedia:
#     census    sensus kualitas citra + sensus pasien      -> Tabel 6,7,8,9
#     sweep     12 kombinasi clip x tile CLAHE             -> Tabel 11
#     stage1    evaluasi akhir CLAHE + uji statistik       -> Tabel 12,13,14,15,16
#     stage2    evaluasi MobileNetV4 pada 3 kondisi citra  -> Tabel 17,18,19,21
#     gradcam   analisis Grad-CAM TP/TN/FP/FN              -> Tabel 20
#     blackbox  uji fungsional website                     -> Tabel 22
#     fill      menulis semua hasil ke dokumen Word
# =====================================================================

param(
    [string]$Only = "all",
    [switch]$SkipBlackbox,
    [string]$Docx = "C:\Users\natha\OneDrive\Documents\.RISET S2\LAPORAN\LAPORAN - SYNAPSE FULL REVISI.docx",
    [int]$Sample = 400,
    [string]$Degradation = "contrast_local",
    [double]$Clip = 2.0,
    [int]$Tile = 8
)

$ErrorActionPreference = "Stop"
$PY = "D:\synapse\venv\Scripts\python.exe"
Set-Location "D:\synapse"

# --- sumber data ---
$CSV = "data/processed_384/metadata.csv"
$IMG = "data/processed_384/images"
$DCM = "F:/rsna_data/rsna-intracranial-hemorrhage-detection/stage_2_train"
$RS_CSV = "F:/CT SCAN ONLY/DATASET_RS/labels.csv"
$RS_IMG = "F:/CT SCAN ONLY/DATASET_RS/images"

# --- tag keluaran ---
$TAG_VAL = "rsna_val_lokal"
$TAG_TEST = "rsna_test_lokal"

function Step($name) {
    Write-Host ""
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  $name" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
}

function Want($stage) { return ($Only -eq "all" -or $Only -eq $stage) }

# ---------------------------------------------------------------- census
if (Want "census") {
    Step "1/7  Kalibrasi estimator noise untuk quality gate"
    & $PY src\calibrate_noise.py --csv $CSV --img_dir $IMG --split test `
        --sample 300 --tag rsna
    Write-Host "  Kalau ambang usulan berbeda, perbarui NOISE_THRESHOLD di" -ForegroundColor Yellow
    Write-Host "  src\quality_gate.py DAN deploy_model\app.py, lalu ulangi." -ForegroundColor Yellow

    Step "     Sensus kualitas citra (Tabel 8 & 9)"
    & $PY src\quality_census.py --csv $CSV --img_dir $IMG --split all --contrast_thresh 72.2 --tag rsna_40k

    Step "2/7  Sensus pasien + cek kebocoran antar-split (Tabel 6 & 7)"
    if (Test-Path $DCM) {
        & $PY src\patient_census.py --csv $CSV --dicom_dir $DCM --tag rsna_40k --rebuild_split
    } else {
        Write-Host "  Drive DICOM RSNA tidak ada - dilewati." -ForegroundColor Yellow
    }
    if (Test-Path $RS_CSV) {
        & $PY src\patient_census.py --csv "$RS_CSV" --patient_col patient_anon --tag rs_local
    }
}

# ---------------------------------------------------------------- sweep
if (Want "sweep") {
    Step "3/7  Sweep 12 kombinasi parameter CLAHE pada data validasi (Tabel 11)"
    $alasan = "kombinasi standar literatur untuk CT brain window; juga konfigurasi " +
              "yang dipakai melatih Model B dan yang berjalan pada sistem web, " +
              "sehingga tidak ada ketidaksesuaian antara pelatihan dan inferensi"
    & $PY src\clahe_param_sweep.py --csv $CSV --img_dir $IMG --split val `
        --sample $Sample --pool 6000 --degradation $Degradation `
        --adopt_clip $Clip --adopt_tile $Tile --adopt_reason $alasan --tag $TAG_VAL
}

# ---------------------------------------------------------------- stage 1
if (Want "stage1") {
    Step "4/7  Evaluasi akhir CLAHE pada data uji (Tabel 12, 13, 14)"
    & $PY src\clahe_final_eval.py --csv $CSV --img_dir $IMG --split test `
        --sample $Sample --pool 6000 --clip $Clip --tile $Tile `
        --primary_type $Degradation --tag $TAG_TEST

    Step "     Uji normalitas & uji beda berpasangan (Tabel 15, 16)"
    & $PY src\clahe_stats.py `
        --per_image "results/clahe_final/$TAG_TEST/${TAG_TEST}_per_image.csv" `
        --jenis $Degradation --tag $TAG_TEST
}

# ---------------------------------------------------------------- stage 2
if (Want "stage2") {
    Step "5/7  Evaluasi MobileNetV4 pada tiga kondisi citra (Tabel 17, 18, 19, 21)"
    & $PY src\eval_conditions.py `
        --ckpt_a checkpoints/hybrid_large_384_reg/hybrid_large_384_reg_best.pt `
        --ckpt_b checkpoints/hybrid_large_384_clahe/hybrid_large_384_clahe_best.pt `
        --csv $CSV --img_dir $IMG --split test `
        --degradation $Degradation --grade sedang --clip $Clip --tile $Tile `
        --tag $TAG_TEST
}

# ---------------------------------------------------------------- gradcam
if (Want "gradcam") {
    Step "6/7  Analisis Grad-CAM TP/TN/FP/FN (Tabel 20)"
    & $PY src\gradcam_cases.py --ckpt deploy_model/synapse_model.pt `
        --csv $CSV --img_dir $IMG --split test --scan 600 --per_case 5 --tag rsna_test
}

# ---------------------------------------------------------------- blackbox
if ((Want "blackbox") -and (-not $SkipBlackbox)) {
    Step "7/7  Uji fungsional website / black-box (Tabel 22)"
    Write-Host "  Menjalankan backend FastAPI di port 8000..." -ForegroundColor Yellow
    $job = Start-Process -FilePath $PY `
        -ArgumentList "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory "D:\synapse\deploy_model" -PassThru -WindowStyle Hidden
    try {
        # tunggu backend siap (maks 180 detik)
        $siap = $false
        for ($i = 0; $i -lt 90; $i++) {
            Start-Sleep -Seconds 2
            try {
                Invoke-RestMethod "http://127.0.0.1:8000/health" -TimeoutSec 3 | Out-Null
                $siap = $true; break
            } catch { }
        }
        if (-not $siap) { throw "Backend tidak siap dalam 180 detik." }
        Write-Host "  Backend siap." -ForegroundColor Green
        & $PY src\blackbox_test.py --base_url http://127.0.0.1:8000 `
            --csv $CSV --img_dir $IMG --split test --tag lokal
    } finally {
        if ($job -and -not $job.HasExited) {
            Stop-Process -Id $job.Id -Force -ErrorAction SilentlyContinue
            Write-Host "  Backend dihentikan." -ForegroundColor Yellow
        }
    }
}

# ---------------------------------------------------------------- fill
if (Want "fill") {
    Step "Menulis seluruh hasil ke dokumen Word"
    & $PY src\fill_report_tables.py --docx "$Docx" `
        --params_tag $TAG_VAL --final_tag $TAG_TEST --stats_tag $TAG_TEST `
        --kondisi_tag $TAG_TEST --gradcam_tag rsna_test --blackbox_tag lokal
}

Write-Host ""
Write-Host "Selesai." -ForegroundColor Green
