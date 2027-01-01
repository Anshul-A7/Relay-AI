$ErrorActionPreference = 'Continue'
$Host.UI.RawUI.WindowTitle = 'Relay RMCII - Continuous Pose-to-English (FLAN-T5-small)'
Set-Location 'C:\Relay'

$log = 'C:\Relay\models\experiments\relay_final\rmcii_glosl_flant5_small_v1\train.log'
New-Item -ItemType Directory -Path (Split-Path $log) -Force | Out-Null

Write-Host '================================================================' -ForegroundColor Cyan
Write-Host '  RELAY RMCII - REAL CONTINUOUS ISL POSE -> ENGLISH TRAINING    ' -ForegroundColor Cyan
Write-Host '  Dataset : pedroodb/glosl-isl (pinned SHA 4e739415...)         ' -ForegroundColor Cyan
Write-Host '  Shards  : train-00000.tar + dev-00000.tar (CC BY-NC 4.0)      ' -ForegroundColor Cyan
Write-Host '  Decoder : google/flan-t5-small (Apache-2.0, pretrained)       ' -ForegroundColor Cyan
Write-Host '  Schema  : glosl-holistic-543x4-v1 (hierarchical graph pose)   ' -ForegroundColor Cyan
Write-Host '  Out dir : models/experiments/relay_final/                     ' -ForegroundColor Cyan
Write-Host '  Log     : ' $log -ForegroundColor DarkGray
Write-Host '================================================================' -ForegroundColor Cyan
Write-Host ''

$env:PYTHONUNBUFFERED = '1'
& 'C:\Relay\.venv\Scripts\python.exe' -u ml/scripts/train_rmcii.py --epochs 4 --batch-size 4 --accum 4 --train-limit 1200 --dev-limit 160 --resume 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
Write-Host ''
if ($code -eq 0) {
    Write-Host 'DONE. Candidate saved under models/experiments/relay_final/rmcii_glosl_flant5_small_v1/' -ForegroundColor Green
} else {
    Write-Host "STOPPED with exit code $code. Check $log" -ForegroundColor Red
}
Add-Type -AssemblyName System.Media
1..4 | ForEach-Object {
    [System.Media.SystemSounds]::Exclamation.Play()
    [console]::Beep(880, 350)
    Start-Sleep -Milliseconds 250
}
Read-Host 'Press Enter to close this window'
