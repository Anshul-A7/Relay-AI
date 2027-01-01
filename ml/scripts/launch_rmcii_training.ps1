$ErrorActionPreference = 'Continue'
$Host.UI.RawUI.WindowTitle = 'Relay RMCII v2 (Fixed RMSNorm + Diff-LR) - FLAN-T5-small'
Set-Location 'C:\Relay'

$log = 'C:\Relay\models\experiments\relay_final\rmcii_glosl_flant5_small_v2\train.log'
New-Item -ItemType Directory -Path (Split-Path $log) -Force | Out-Null

Write-Host '================================================================' -ForegroundColor Cyan
Write-Host '  RELAY RMCII v2 - FIXED CONTINUOUS ISL POSE -> ENGLISH         ' -ForegroundColor Cyan
Write-Host '  Fix 1   : mem_to_t5 RMSNorm scale (~0.11 std, not 1.0!)       ' -ForegroundColor Cyan
Write-Host '  Fix 2   : Diff LR (enc=5e-4, dec=1e-4) + 10% warmup           ' -ForegroundColor Cyan
Write-Host '  Fix 3   : Drop <3w OCR noise in train (dev stays unfiltered!) ' -ForegroundColor Cyan
Write-Host '  Fix 4   : HF_HUB_OFFLINE=1 (no kernel API 429 stalls)         ' -ForegroundColor Cyan
Write-Host '  Out dir : models/experiments/relay_final/rmcii_..._v2/        ' -ForegroundColor Cyan
Write-Host '  Log     : ' $log -ForegroundColor DarkGray
Write-Host '================================================================' -ForegroundColor Cyan
Write-Host ''

$env:PYTHONUNBUFFERED = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

& 'C:\Relay\.venv\Scripts\python.exe' -u ml/scripts/train_rmcii.py --out models/experiments/relay_final/rmcii_glosl_flant5_small_v2 --epochs 10 --batch-size 4 --accum 2 --lr 5e-4 --decoder-lr 1e-4 --max-frames 128 --min-train-words 3 --train-limit 1200 --dev-limit 160 --resume 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
Write-Host ''
if ($code -eq 0) {
    Write-Host 'DONE. Candidate v2 saved under models/experiments/relay_final/rmcii_glosl_flant5_small_v2/' -ForegroundColor Green
} else {
    Write-Host "STOPPED with exit code $code. Check $log" -ForegroundColor Red
}
1..5 | ForEach-Object {
    [console]::Beep(880, 320)
    Start-Sleep -Milliseconds 180
}
[console]::Beep(1175, 550)
Read-Host 'Press Enter to close this window'
