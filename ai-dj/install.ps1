# Installs AI DJ on Windows, or updates it. No administrator rights needed. In PowerShell:
#   irm https://raw.githubusercontent.com/jakesilverthorn-a11y/Golf-Sim/claude/ai-dj-song-transform-ggbjab/ai-dj/install.ps1 | iex
& {
    $ErrorActionPreference = 'Stop'
    $branch = 'claude/ai-dj-song-transform-ggbjab'
    $source = "ai-dj[desktop] @ https://github.com/jakesilverthorn-a11y/Golf-Sim/archive/refs/heads/$branch.zip#subdirectory=ai-dj"
    $folder = Join-Path $env:USERPROFILE 'AI-DJ'
    $venv = Join-Path $folder 'venv'
    $python = Join-Path $venv 'Scripts\python.exe'

    function Find-Python {
        $found = @(Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\Python31[123]\python.exe", "$env:ProgramFiles\Python31[123]\python.exe" -ErrorAction SilentlyContinue)
        if ($found.Count) { return $found[-1].FullName }
    }

    if (Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$folder*" }) {
        Write-Host 'AI DJ is open. Close it, then run this again.' -ForegroundColor Yellow
        return
    }
    if (-not (Test-Path $python)) {
        $base = Find-Python
        if (-not $base) {
            Write-Host 'Installing Python 3.12 (AI DJ runs on it)...'
            if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
                Write-Host 'Please install Python 3.12 from https://www.python.org/downloads/ and run this again.' -ForegroundColor Yellow
                return
            }
            winget install --id Python.Python.3.12 --exact --source winget --scope user --silent --accept-package-agreements --accept-source-agreements | Out-Host
            $base = Find-Python
        }
        if (-not $base) {
            Write-Host 'Python did not install. Get 3.12 from https://www.python.org/downloads/ and run this again.' -ForegroundColor Yellow
            return
        }
        New-Item -ItemType Directory -Force $folder | Out-Null
        & $base -m venv $venv
        if ($LASTEXITCODE) { Write-Host 'Could not set up the AI DJ folder.' -ForegroundColor Red; return }
    }

    Write-Host 'Installing AI DJ. The first time takes a few minutes...'
    # never from pip's saved downloads: an old copy of the app would name an old list of the parts it needs
    & $python -m pip install --quiet --disable-pip-version-check --upgrade --no-cache-dir $source
    if (-not $LASTEXITCODE) {  # the version number may not have changed, so always refresh the app itself
        & $python -m pip install --quiet --disable-pip-version-check --force-reinstall --no-deps --no-cache-dir $source
    }
    if ($LASTEXITCODE) { Write-Host 'The install did not finish. Copy the red text above and send it to Claude.' -ForegroundColor Red; return }

    $icon = Join-Path $venv 'Lib\site-packages\djai\static\icon.ico'
    $shell = New-Object -ComObject WScript.Shell
    foreach ($place in 'Desktop', 'Programs') {
        $link = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($place)) 'AI DJ.lnk'))
        $link.TargetPath = Join-Path $venv 'Scripts\pythonw.exe'
        $link.Arguments = '-m djai.desktop'
        $link.WorkingDirectory = $folder
        if (Test-Path $icon) { $link.IconLocation = $icon }
        $link.Save()
    }

    Write-Host 'Checking that it works...'
    & $python -W ignore -m djai.desktop --self-test
    if ($LASTEXITCODE) { Write-Host 'The check failed. Copy the text above and send it to Claude.' -ForegroundColor Red; return }
    Write-Host 'Done. Open "AI DJ" from your desktop or the Start menu.' -ForegroundColor Green
}
