<#
anymove on Windows, with Comfy Router as the video provider.

  powershell -ExecutionPolicy Bypass -File setup_anymove_windows.ps1 [-Target C:\anymove] [-NoExamples]

What it does
  1. Checks for an NVIDIA card, Git for Windows (Git Bash), Blender 5.x and Python 3.11.
  2. Clones https://github.com/pixelartistry/anymove (Patch's anymove plus the Comfy Router provider) into -Target.
  3. Makes anymove's OWN virtual environment in <Target>\.venv and installs PyTorch 2.11.0 (CUDA 12.8) and
     requirements.txt into it. It never touches ComfyUI or any other Python environment.
  4. Writes <Target>\.env (empty COMFY_API_KEY line) and <Target>\anymove_env.sh (BLENDER path, own Blender profile, provider switch).
  5. Unless -NoExamples: downloads the example dragon (13 MB mesh, 355 MB reader, 4 MB clip) from anymove's release,
     with anymove's own checksums.

Safe to run twice: finished steps are skipped. Nothing is installed outside -Target, except Python 3.11 through uv
when no Python 3.11 is found and uv is present (uv keeps it in its own folder).

Tested on: Windows 11 Home 22631, RTX 5080 16 GB, driver 621.40, Git 2.56, Blender 5.1.2, Python 3.11.14 (uv).
Not tested on: a clean PC, Windows 10, AMD or Intel cards (anymove needs CUDA), Blender 5.0 or 5.2.

Licences: anymove is Apache-2.0. The clips come from hosted video models under their makers' terms and Comfy's;
check them before shipping what you make.
#>
param(
  [string]$Target = (Join-Path (Get-Location) "anymove"),
  [switch]$NoExamples
)
# "Continue": git, pip and uv write progress to stderr, which Windows PowerShell 5.1 would treat as a failure under
# "Stop". Every step checks its own exit code instead.
$ErrorActionPreference = "Continue"

function Step($t) { Write-Host "`n== $t" -ForegroundColor Cyan }
function Fail($t) { Write-Host "STOP: $t" -ForegroundColor Red; exit 1 }

Step "Checking the machine"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) { Fail "nvidia-smi not found. anymove needs an NVIDIA card with CUDA; there is no CPU or AMD path for the joint reader." }
$gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1)
Write-Host "GPU: $gpu"

$git = Get-Command git -ErrorAction SilentlyContinue
if (-not $git) { Fail "Git for Windows not found. Install it from https://git-scm.com/downloads/win (it brings Git Bash, which anymove's tools need)." }
$bash = $null
foreach ($c in @((Join-Path (Split-Path (Split-Path $git.Source)) "bin\bash.exe"), "C:\Program Files\Git\bin\bash.exe")) {
  if (Test-Path $c) { $bash = $c; break }
}
if (-not $bash) { Fail "Git Bash (bash.exe) not found next to git. Reinstall Git for Windows with Git Bash." }
Write-Host "Git Bash: $bash"

$blender = $null
if ($env:BLENDER -and (Test-Path $env:BLENDER)) { $blender = $env:BLENDER }
else {
  $found = Get-ChildItem "C:\Program Files\Blender Foundation" -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match "^Blender 5\." } | Sort-Object Name -Descending | Select-Object -First 1
  if ($found) { $blender = Join-Path $found.FullName "blender.exe" }
}
if (-not $blender -or -not (Test-Path $blender)) {
  Fail "Blender 5.x not found in C:\Program Files\Blender Foundation. Install it from https://www.blender.org, or set BLENDER to blender.exe and run this again."
}
Write-Host "Blender: $blender"

# Python 3.11: the py launcher can list a 3.11 that was deleted, so run it rather than trust the list.
$py = $null
$launcher = Get-Command py -ErrorAction SilentlyContinue
if ($launcher) {
  try { $v = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null); if ($LASTEXITCODE -eq 0 -and $v) { $py = $v.Trim() } } catch {}
}
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $py -and -not $uv) {
  Fail "Python 3.11 not found. Install it from https://www.python.org/downloads/release/python-3119/ (tick 'py launcher'), or install uv, then run this again."
}
if ($py) { Write-Host "Python 3.11: $py" } else { Write-Host "Python 3.11: will come from uv" }

Step "Getting anymove into $Target"
if (Test-Path (Join-Path $Target "tools\capture.sh")) {
  Write-Host "already cloned"
} else {
  if ((Test-Path $Target) -and (Get-ChildItem $Target -Force | Select-Object -First 1)) { Fail "$Target exists and is not an anymove checkout. Choose another -Target." }
  & git -c core.autocrlf=false clone -b comfy-router https://github.com/pixelartistry/anymove $Target
  if ($LASTEXITCODE -ne 0) { Fail "git clone failed" }
}
Push-Location $Target
try {
  if (-not (Test-Path "mocap\comfy.py")) { Fail "$Target holds an anymove without the Comfy Router provider. Choose another -Target." }

  Step "anymove's own Python environment (.venv)"
  $vpy = Join-Path $Target ".venv\Scripts\python.exe"
  if (-not (Test-Path $vpy)) {
    if ($py) { & $py -m venv .venv } else { & uv venv --python 3.11 --seed .venv }
    if (-not (Test-Path $vpy)) { Fail "could not create .venv" }
  }
  $has = (& $vpy -c "import torch, transformers, cv2; print(torch.__version__)" 2>$null)
  if ($LASTEXITCODE -eq 0 -and $has -like "2.11.0*") {
    Write-Host "PyTorch $has and the requirements are already installed"
  } else {
    Write-Host "Installing PyTorch 2.11.0 for CUDA 12.8 (a 2.8 GB download) and the requirements..."
    & $vpy -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed" }
    & $vpy -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { Fail "requirements install failed" }
  }
  $cuda = (& $vpy -c "import torch; print(torch.cuda.is_available())")
  if ($cuda -ne "True") { Fail "PyTorch does not see the GPU (torch.cuda.is_available() is False). Update the NVIDIA driver." }

  Step "Settings"
  if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "wrote .env: put your key after COMFY_API_KEY= (git ignores this file)" }
  else { Write-Host ".env kept as it is" }
  $unix = "/" + $blender.Substring(0,1).ToLower() + $blender.Substring(2).Replace("\", "/")
  # anymove starts Blender with --factory-startup. In Blender 5.1 that clears the unpacked Python packages of the
  # user's own extensions, so anymove gets an empty Blender profile of its own.
  $prof = (Join-Path $Target ".blender_profile")
  New-Item -ItemType Directory -Force $prof | Out-Null
  $prof = $prof.Replace("\", "/")
  $envsh = "# Source this in Git Bash before anymove's tools:  source anymove_env.sh`nexport BLENDER=`"$unix`"`nexport BLENDER_USER_RESOURCES=`"$prof`"`nexport ANYMOVE_VIDEO_PROVIDER=comfy`n"
  [IO.File]::WriteAllText((Join-Path $Target "anymove_env.sh"), $envsh)
  Write-Host "wrote anymove_env.sh (Blender path, own Blender profile, Comfy Router as provider)"

  if (-not $NoExamples) {
    Step "Example dragon (372 MB from anymove's GitHub release, checksums checked)"
    & $bash "tools/fetch_examples.sh" dragon --readers --clips
    if ($LASTEXITCODE -ne 0) { Fail "example download failed; run it again, finished files are kept" }
  }
} finally { Pop-Location }

Step "Done"
Write-Host @"
Open Git Bash and try the example (no API key needed, about 5 minutes):

  cd "$Target"
  source anymove_env.sh
  tools/prep.sh dragon && tools/rig.sh dragon
  tools/capture.sh dragon runs/dragon/videos/roar/s1/h3max.mp4 roar

A new clip through Comfy Router (needs COMFY_API_KEY in .env, and costs credits):

  tools/new_move.sh dragon stomp "the dragon stomps its front legs, then stands still."

To undo everything: delete the folder $Target. Nothing else was changed.
"@
