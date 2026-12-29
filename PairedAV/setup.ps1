# PowerShell: create venv and install MiniVideoPoet dependencies.
# Usage:  ./setup.ps1
#
# On a CUDA-capable Windows machine this installs the CUDA build of PyTorch
# (cu132 wheels matching the RTX 3050 Laptop GPU). On a machine without an
# NVIDIA GPU, the CUDA wheel still installs and falls back to CPU at runtime.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $root

if (-not (Test-Path ".\.venv")) {
    python -m venv .\.venv
}

$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# CUDA-enabled PyTorch first (index serves cu132 builds). Already-satisfied
# torch/torchvision in requirements.txt will not be reinstalled after this.
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

# Remaining project dependencies.
& $py -m pip install -r requirements.txt

# Verify the visible device.
& $py -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Write-Host "`nSetup complete. Activate with: . .\.venv\Scripts\Activate.ps1"
Write-Host "Then run: ./run_smoke.ps1"
