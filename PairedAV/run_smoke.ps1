# Run the full smoke pipeline: tokenizers -> token cache -> AR -> super-res -> eval -> sample.
# Usage:  ./run_smoke.ps1  [config]
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $root

$config = if ($args.Count -ge 1) { $args[0] } else { "configs/multimodal_smoke.yaml" }
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Venv not found. Run ./setup.ps1 first."
    exit 1
}

Write-Host "==> Train video VQ tokenizer"
& $py -m src.train_tokenizer --config $config
Write-Host "==> Train audio VQ tokenizer"
& $py -m src.train_audio_vq  --config $config
Write-Host "==> Cache discrete tokens"
& $py -m src.tokenize_dataset --config $config
Write-Host "==> Train AR transformer"
& $py -m src.train_ar         --config $config
Write-Host "==> Train super-resolution head"
& $py -m src.train_superres   --config $config
Write-Host "==> Evaluate tokenizer reconstruction"
& $py -m src.evaluate         --config $config --num 16
Write-Host "==> Sample all tasks"
& $py -m src.sample           --config $config --num 1

Write-Host "`nDone. Check outputs/ for checkpoints, metrics and samples."
