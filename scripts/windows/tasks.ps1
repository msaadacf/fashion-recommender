# Everyday commands on Windows (the Makefile does the same on Mac/Linux).
# Run them through the shortcut in the project folder:  .\fr <command>
# No param() block on purpose: every word after the command goes to Python untouched, even ones like -c or -m.
$Command = if ($args.Count -gt 0) { [string]$args[0] } else { "help" }
$Rest = if ($args.Count -gt 1) { @($args[1..($args.Count - 1)]) } else { @() }

$ErrorActionPreference = "Stop"
# Show problems as one short red line instead of a PowerShell stack trace.
trap { Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }
$Root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"

function Check-VCRedist {
    # LightGBM and implicit need Microsoft's Visual C++ runtime (vcomp140.dll), which some PCs don't have.
    if (-not (Test-Path (Join-Path $env:WINDIR "System32\vcomp140.dll"))) {
        Write-Host "Microsoft Visual C++ Redistributable is missing (LightGBM needs it)." -ForegroundColor Yellow
        Write-Host "Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe , then open a new PowerShell window (guide step 1.4)." -ForegroundColor Yellow
        return $false
    }
    return $true
}
function Need-Venv {
    if (-not (Test-Path $Py)) { throw "No .venv yet. Run:  .\fr setup" }
}
function Run([string[]]$ArgList) {
    & $Py @ArgList
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit code $LASTEXITCODE): python $($ArgList -join ' ')" }
}

switch ($Command) {
    "help" {
        Write-Host ""
        Write-Host "  .\fr setup     create .venv (Python 3.12, or 3.13 if that is what you have) and install everything (once, about 10 minutes)"
        Write-Host "  .\fr check     print the Python and library versions in .venv"
        Write-Host "  .\fr sample    make the synthetic H&M-format sample in data\sample"
        Write-Host "  .\fr train     train, evaluate and export every model on the sample"
        Write-Host "  .\fr serve     start the web app at http://localhost:8080 (Ctrl+C stops it)"
        Write-Host "  .\fr test      run the automated tests"
        Write-Host "  .\fr notebook  rebuild kaggle\fashionrec_train.ipynb after you edit kaggle\build_notebook.py"
        Write-Host "  .\fr docker    build the API image (needs Docker Desktop running)"
        Write-Host "  .\fr python ...  run any Python command inside .venv, e.g.  .\fr python scripts\load_postgres.py --artifacts artifacts\sample"
        Write-Host "  .\fr clean     delete the sample data, artifacts and caches (keeps .venv)"
        Write-Host ""
    }
    "setup" {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) { throw "The 'py' command was not found. Install the Python install manager (guide step 1.2), then open a new PowerShell window." }
        if (-not (Test-Path $Py)) {
            # Use Python 3.12 if it's there, else 3.13 (both tested), else try to install 3.12.
            function Has-Python([string]$v) {
                $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"   # Windows PowerShell 5.1 would stop on the redirected error text
                & py "-$v" -c "pass" 2>$null | Out-Null
                $ok = ($LASTEXITCODE -eq 0); $ErrorActionPreference = $prev
                return $ok
            }
            $Ver = $null
            foreach ($v in @("3.12", "3.13")) { if (Has-Python $v) { $Ver = $v; break } }
            if (-not $Ver) {
                Write-Host "Python 3.12 is not installed yet. Installing it with: py install 3.12"
                & py install 3.12
                if ($LASTEXITCODE -ne 0) {
                    throw ("Could not install Python 3.12. If the message above says 'legacy py.exe', open Settings > Apps > Installed apps, " +
                           "uninstall 'Python Launcher', install the Python install manager (guide step 1.2), open a new PowerShell window and run .\fr setup again.")
                }
                $Ver = "3.12"
            }
            Write-Host "Creating .venv with Python $Ver ..."
            & py "-$Ver" -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw "Could not create .venv with Python $Ver (guide step 1.2)." }
        }
        Run @("-m", "pip", "install", "--upgrade", "pip")
        Run @("-m", "pip", "install", "-r", "requirements-dev.txt")
        Run @("-m", "pip", "install", "-e", ".", "--no-deps")
        Write-Host ""
        if (Check-VCRedist) { Write-Host "Setup finished. Next:  .\fr sample" }
        else { Write-Host "Setup finished, but install the Visual C++ Redistributable above before .\fr sample." }
    }
    "check" {
        Need-Venv
        if (-not (Check-VCRedist)) { exit 1 }
        Run @("-c", "import sys, torch, numpy, pandas, lightgbm, implicit, onnxruntime, fastapi, open_clip; print('Python', sys.version.split()[0]); print('torch', torch.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__); print('lightgbm', lightgbm.__version__, '| implicit', implicit.__version__, '| onnxruntime', onnxruntime.__version__); print('fastapi', fastapi.__version__, '| open_clip', open_clip.__version__); print('All libraries import correctly.')")
    }
    "sample" {
        Need-Venv
        Run @("-m", "fashionrec.data.synth", "--out", "data/sample")
    }
    "train" {
        Need-Venv
        Run @("-m", "fashionrec.pipeline.train_all", "--config", "configs/sample.yaml")
    }
    "serve" {
        Need-Venv
        if (-not (Test-Path "artifacts\sample\manifest.json")) { throw "No trained sample yet. Run:  .\fr sample   then   .\fr train" }
        $env:ARTIFACTS_URI = "artifacts/sample"
        $env:THUMBS_DIR = "data/work_sample/thumbs"
        Write-Host "Open http://localhost:8080 in your browser. Press Ctrl+C here to stop."
        & $Py -m uvicorn fashionrec.serving.app:app --port 8080    # stopping with Ctrl+C is normal, not an error
    }
    "test" {
        Need-Venv
        Run @("-m", "pytest", "-q")
    }
    "notebook" {
        Need-Venv
        Run @("kaggle/build_notebook.py")
    }
    "docker" {
        docker build -t fashionrec-api .
        if ($LASTEXITCODE -ne 0) { throw "docker build failed. Is Docker Desktop running?" }
    }
    "python" {
        Need-Venv
        $env:PYTHONPATH = (Join-Path $Root "src")
        & $Py @Rest
        exit $LASTEXITCODE
    }
    "clean" {
        foreach ($d in @("data\sample", "data\work_sample", "artifacts\sample", ".pytest_cache")) {
            if (Test-Path $d) { Remove-Item -Recurse -Force $d; Write-Host "removed $d" }
        }
    }
    default { Write-Host "Unknown command '$Command'. Run:  .\fr help"; exit 1 }
}
