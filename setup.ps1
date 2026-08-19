<#
.SYNOPSIS
  One-time setup for On Screen Caption: find an x64 Python, build a venv, install
  the CUDA build of llama.cpp, fetch Gemma 4.

.DESCRIPTION
  Nothing here needs a GPU-aware Python package. The model runs inside
  llama-server, and all this script has to get right is which llama.cpp build
  lands in runtime\: the CUDA one when there is an NVIDIA driver to talk to,
  the CPU one otherwise. The two ship the same llama-server.exe, so the
  difference shows up only as ggml-cuda.dll being present or not.

.EXAMPLE
  .\setup.ps1
  .\setup.ps1 -Model E2B          # fetch the lighter variant instead
  .\setup.ps1 -Cpu                # skip CUDA, CPU build, works anywhere
  .\setup.ps1 -CudaVersion 13.3   # newer toolkit build (needs a newer driver)
  .\setup.ps1 -SkipModel          # runtime and venv only
  .\setup.ps1 -PythonExe C:\Path\To\python.exe
#>
[CmdletBinding()]
param(
    [switch]$InstallPython,
    [switch]$Cpu,
    [switch]$SkipModel,
    [string]$Model = '',
    [string]$CudaVersion = '12.4',
    [string]$PythonExe
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$VenvDir = Join-Path $Root '.venv'
$RuntimeDir = Join-Path $Root 'runtime'
$LlamaDir = Join-Path $RuntimeDir 'llama.cpp-cuda'
$LlamaRepo = 'ggml-org/llama.cpp'

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

function Invoke-Quiet {
    <#
      Run a native exe without letting it kill the script.

      Under $ErrorActionPreference='Stop', ANY native command that writes to
      stderr raises a terminating NativeCommandError -- including the perfectly
      normal "that Python isn't installed" probes below. Errors are handled by
      inspecting the exit code instead.
    #>
    param(
        [Parameter(Mandatory)][string]$Exe,
        [string[]]$Arguments = @()
    )
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @Arguments 2>$null
        [pscustomobject]@{ Ok = ($LASTEXITCODE -eq 0); Output = $out }
    } catch {
        [pscustomobject]@{ Ok = $false; Output = $null }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Get-PyInfo([string]$exe) {
    <# Returns @{ Platform; Version } or $null. sysconfig.get_platform() is the
       build target, which is what decides whether a wheel fits; platform.machine()
       reports the OS and would say the same thing under emulation. #>
    if (-not (Test-Path -LiteralPath $exe)) { return $null }
    # No double quotes in this probe, deliberately: PowerShell 5.1 strips them
    # when handing an argument to a native exe, so a quoted format string would
    # reach Python as bare %d.%d and die with a SyntaxError.
    $probe = 'import sys,sysconfig;print(sysconfig.get_platform());print(sys.version_info[0],sys.version_info[1],sep=chr(46))'
    $r = Invoke-Quiet -Exe $exe -Arguments @('-c', $probe)
    if (-not $r.Ok -or -not $r.Output) { return $null }
    $lines = @($r.Output)
    if ($lines.Count -lt 2) { return $null }
    return @{ Platform = "$($lines[0])".Trim(); Version = "$($lines[1])".Trim() }
}

Write-Host "=== On Screen Caption setup ===" -ForegroundColor Cyan
Write-Host "machine: $env:PROCESSOR_ARCHITECTURE"

# --------------------------------------------------------------------------- #
# 1. GPU
# --------------------------------------------------------------------------- #

$gpuName = $null
$smi = Invoke-Quiet -Exe 'nvidia-smi' -Arguments @('--query-gpu=name,memory.total,driver_version', '--format=csv,noheader')
if ($smi.Ok -and $smi.Output) {
    $gpuName = "$(@($smi.Output)[0])".Trim()
    Write-Host "gpu    : $gpuName" -ForegroundColor Green
} else {
    Write-Host "gpu    : no NVIDIA driver found" -ForegroundColor Yellow
    if (-not $Cpu) {
        Write-Host "         Captions will run on the CPU, several times slower."
        Write-Host "         Install the GeForce driver and re-run this script to use the card."
    }
}
$useCuda = (-not $Cpu) -and ($null -ne $gpuName)

# --------------------------------------------------------------------------- #
# 2. Find candidate interpreters
# --------------------------------------------------------------------------- #

$candidates = [System.Collections.Generic.List[string]]::new()
if ($PythonExe) { $candidates.Add($PythonExe) }

# Ask the py launcher what it actually has. `py -0p` is supported by every
# launcher version; the per-version "-3.12-64" tags are NOT, and probing
# with them is what broke earlier.
$inv = Invoke-Quiet -Exe 'py' -Arguments @('-0p')
if ($inv.Ok -and $inv.Output) {
    foreach ($line in @($inv.Output)) {
        $m = [regex]::Match([string]$line, '([A-Za-z]:\\[^\r\n]*?python\.exe)')
        if ($m.Success) { $candidates.Add($m.Groups[1].Value) }
    }
}

foreach ($pattern in @(
        "$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe",
        "$env:ProgramFiles\Python3*\python.exe",
        "${env:ProgramFiles(x86)}\Python3*\python.exe",
        "C:\Python3*\python.exe"
    )) {
    Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue |
        ForEach-Object { $candidates.Add($_.FullName) }
}

$onPath = Get-Command python -ErrorAction SilentlyContinue
if ($onPath) { $candidates.Add($onPath.Source) }

# --------------------------------------------------------------------------- #
# 3. Classify them
# --------------------------------------------------------------------------- #

$x64Py = $null
$anyPy = $null
$seen = @{}

Write-Host "`nInterpreters found:" -ForegroundColor Cyan
foreach ($cand in $candidates) {
    if ([string]::IsNullOrWhiteSpace($cand)) { continue }
    $key = $cand.ToLowerInvariant()
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true

    $info = Get-PyInfo $cand
    if (-not $info) { continue }
    if ([version]$info.Version -lt [version]'3.11') {
        Write-Host ("  {0,-11} {1,-6} {2}  (too old)" -f $info.Platform, $info.Version, $cand) -ForegroundColor DarkGray
        continue
    }

    $isX64 = ($info.Platform -eq 'win-amd64')
    if ($isX64) { $tag = 'x64' } else { $tag = $info.Platform }
    if ($isX64) { $colour = 'Green' } else { $colour = 'DarkGray' }
    Write-Host ("  {0,-11} {1,-6} {2}  [{3}]" -f $info.Platform, $info.Version, $cand, $tag) -ForegroundColor $colour

    if (-not $anyPy) { $anyPy = $cand }
    if ($isX64 -and -not $x64Py) { $x64Py = $cand }
}

if (-not $anyPy -and -not $x64Py) {
    if ($InstallPython) {
        Write-Host "`nInstalling Python 3.12 (x64) via winget..." -ForegroundColor Yellow
        $wg = Invoke-Quiet -Exe 'winget' -Arguments @(
            'install', '--id', 'Python.Python.3.12', '--architecture', 'x64',
            '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity'
        )
        $wg.Output | ForEach-Object { Write-Host "  $_" }
        Write-Host "`nClose and reopen this terminal, then run .\setup.ps1 again." -ForegroundColor Yellow
        exit 0
    }
    Write-Error "No Python 3.11+ found. Install one (.\setup.ps1 -InstallPython), then re-run."
    exit 1
}

if (-not $x64Py) {
    Write-Warning "No x64 Python found; using $anyPy. Everything works, but this is not the tested target."
}
if ($x64Py) { $python = $x64Py } else { $python = $anyPy }
$want = (Get-PyInfo $python).Platform
Write-Host "`nusing: $python  [$want]" -ForegroundColor Green

# --------------------------------------------------------------------------- #
# 4. Virtual environment
# --------------------------------------------------------------------------- #

$VPy = Join-Path $VenvDir 'Scripts\python.exe'

if (Test-Path -LiteralPath $VPy) {
    # A venv left over from a different architecture cannot run at all here,
    # and reusing one silently is how you spend an hour on a confusing error.
    $have = (Get-PyInfo $VPy).Platform
    if ($have -ne $want) {
        Write-Host "existing venv is $have but we want $want - rebuilding" -ForegroundColor Yellow
        Remove-Item -Recurse -Force -LiteralPath $VenvDir
    }
}
if (-not (Test-Path -LiteralPath $VPy)) {
    Write-Host "creating venv at $VenvDir [$want]" -ForegroundColor Cyan
    & $python -m venv $VenvDir
    if (-not (Test-Path -LiteralPath $VPy)) { Write-Error "venv creation failed"; exit 1 }
}

& $VPy -m pip install --upgrade pip --quiet

Write-Host "installing On Screen Caption and dependencies..." -ForegroundColor Cyan
& $VPy -m pip install --quiet -e $Root
if ($LASTEXITCODE -ne 0) { Write-Error "dependency install failed"; exit 1 }

# --------------------------------------------------------------------------- #
# 5. llama.cpp runtime
# --------------------------------------------------------------------------- #

function Get-LlamaAsset {
    <# Pick one asset out of the latest llama.cpp release by name fragment. #>
    param([Parameter(Mandatory)][object]$Release, [Parameter(Mandatory)][string]$Match)
    foreach ($a in $Release.assets) {
        if ($a.name -like $Match) { return $a }
    }
    return $null
}

function Expand-Into {
    param([Parameter(Mandatory)][string]$Url,
          [Parameter(Mandatory)][string]$Name,
          [Parameter(Mandatory)][string]$Dest)
    $zip = Join-Path $env:TEMP $Name
    Write-Host "  downloading $Name" -ForegroundColor DarkGray
    $prev = $ProgressPreference
    # Invoke-WebRequest's progress bar makes a large download several times
    # slower in PowerShell 5.1; it repaints the console on every chunk.
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -Uri $Url -OutFile $zip -UseBasicParsing
    } finally {
        $ProgressPreference = $prev
    }
    Write-Host "  unpacking into $Dest" -ForegroundColor DarkGray
    Expand-Archive -LiteralPath $zip -DestinationPath $Dest -Force
    Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
}

$serverExe = Join-Path $LlamaDir 'llama-server.exe'
$haveCudaDll = @(Get-ChildItem -Path (Join-Path $LlamaDir 'ggml-cuda*.dll') -ErrorAction SilentlyContinue).Count -gt 0
$runtimeOk = (Test-Path -LiteralPath $serverExe) -and ((-not $useCuda) -or $haveCudaDll)

if ($runtimeOk) {
    Write-Host "`nllama.cpp already installed at $LlamaDir" -ForegroundColor DarkGray
} else {
    Write-Host "`ninstalling llama.cpp runtime..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $LlamaDir | Out-Null
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$LlamaRepo/releases/latest" -UseBasicParsing
        Write-Host "  release $($rel.tag_name)" -ForegroundColor DarkGray

        # The 'llama-' prefix matters. Every binary archive is named
        # llama-<build>-bin-win-<flavour>-x64.zip, but so is the CUDA runtime:
        # cudart-llama-bin-win-cuda-12.4-x64.zip ENDS with the same text, so a
        # leading-wildcard match picks the cudart archive, unpacks 560 MB of
        # DLLs, and leaves you without llama-server.exe.
        if ($useCuda) {
            $bin = Get-LlamaAsset -Release $rel -Match "llama-*-bin-win-cuda-$CudaVersion-x64.zip"
            if (-not $bin) {
                Write-Warning "no CUDA $CudaVersion build in $($rel.tag_name); falling back to the CPU build"
                $useCuda = $false
            }
        }
        if ($useCuda) {
            # The CUDA runtime DLLs ship separately from the binaries, and
            # llama-server will not start without them.
            $cudart = Get-LlamaAsset -Release $rel -Match "cudart-llama-bin-win-cuda-$CudaVersion-x64.zip"
            Expand-Into -Url $bin.browser_download_url -Name $bin.name -Dest $LlamaDir
            if ($cudart) {
                Expand-Into -Url $cudart.browser_download_url -Name $cudart.name -Dest $LlamaDir
            } else {
                Write-Warning "no cudart archive found; install the CUDA runtime yourself if the server fails to start"
            }
        } else {
            $bin = Get-LlamaAsset -Release $rel -Match 'llama-*-bin-win-cpu-x64.zip'
            if (-not $bin) { Write-Error "no Windows x64 build in release $($rel.tag_name)"; exit 1 }
            Expand-Into -Url $bin.browser_download_url -Name $bin.name -Dest $LlamaDir
        }
    } catch {
        Write-Warning "could not install llama.cpp automatically: $($_.Exception.Message)"
        Write-Host "  Download a Windows x64 build yourself from" -ForegroundColor Yellow
        Write-Host "  https://github.com/$LlamaRepo/releases and unpack it into $LlamaDir"
    }

    # Say so here rather than letting the first caption attempt fail: an
    # unpacked archive that produced no server is exactly the state this
    # section exists to prevent.
    if (-not (Test-Path -LiteralPath $serverExe)) {
        Write-Warning "llama-server.exe is still missing from $LlamaDir"
        Write-Host "  Unpack a Windows x64 build from https://github.com/$LlamaRepo/releases there," -ForegroundColor Yellow
        Write-Host "  or point gemma4.server_bin in config.toml at one you already have." -ForegroundColor Yellow
    }
}

# --------------------------------------------------------------------------- #
# 6. Model
# --------------------------------------------------------------------------- #

if ($SkipModel) {
    Write-Host "`nskipping the model download (-SkipModel)" -ForegroundColor DarkGray
} else {
    # Ask the registry what is configured and whether it is present, rather than
    # hard-coding a filename here that goes stale every time the list changes.
    $probe = 'from onscreencaption.config import Config; from onscreencaption.models import get; m = get(Config.load().gemma4.model); print(m.name); print(1 if m.installed() else 0)'
    $info = Invoke-Quiet -Exe $VPy -Arguments @('-c', $probe)
    $modelName = $Model
    if (-not $modelName -and $info.Ok -and $info.Output) { $modelName = "$(@($info.Output)[0])".Trim() }
    if (-not $modelName) { $modelName = 'E4B' }

    $installed = $false
    if (-not $Model -and $info.Ok -and $info.Output) {
        $installed = ("$(@($info.Output)[1])".Trim() -eq '1')
    }
    if ($installed) {
        Write-Host "`nGemma 4 '$modelName' already present" -ForegroundColor DarkGray
    } else {
        Write-Host "`ndownloading Gemma 4 '$modelName' (several GB, resumable)..." -ForegroundColor Cyan
        & $VPy (Join-Path $Root 'tools\fetch_models.py') --model $modelName
    }
}

Write-Host ""
& $VPy -m onscreencaption --check
Write-Host ""
Write-Host "Done. Start captions with:  .\run.ps1" -ForegroundColor Green
Write-Host "Or open the control panel:  .\gui.ps1" -ForegroundColor Green
