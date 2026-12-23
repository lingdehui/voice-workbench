param(
    [string]$RuntimeRoot = '',
    [ValidateSet('huggingface', 'modelscope')][string]$ModelSource = 'huggingface',
    [switch]$DownloadModels,
    [switch]$Cpu,
    [switch]$UseBundledSources
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    $env:PSModulePath = (Join-Path $PSHOME 'Modules') + ';' + $env:PSModulePath
}
$taskRoot = Split-Path -Parent $PSScriptRoot
if (-not $RuntimeRoot) { $RuntimeRoot = Join-Path $taskRoot '.runtime' }
$RuntimeRoot = [System.IO.Path]::GetFullPath($RuntimeRoot)
$taskRuntime = Join-Path $RuntimeRoot 'runtime'
$taskUv = Join-Path $taskRuntime 'bin/uv.exe'
$taskSources = Get-Content -LiteralPath (Join-Path $taskRoot 'config/sources.lock.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$taskDesktop = Join-Path $taskRoot 'vendor/indextts25-desktop'
$taskLockName = if ($Cpu) { 'desktop.cpu.uv.lock' } else { 'desktop.uv.lock' }
$taskLockedEnvironment = Join-Path $taskRoot ('config/' + $taskLockName)

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code ${LASTEXITCODE}: $Executable" }
}

if ($UseBundledSources) {
    # The deployment entry point verifies the complete package manifest. Here we
    # only check the files needed to reuse the already-patched bundled source.
    foreach ($taskBundledFile in @(
        (Join-Path $taskRoot 'PACKAGE-MANIFEST.json'),
        (Join-Path $taskDesktop 'desktop_webui.py'),
        (Join-Path $taskDesktop 'pyproject.toml'),
        $taskLockedEnvironment
    )) {
        if (-not (Test-Path -LiteralPath $taskBundledFile -PathType Leaf)) {
            throw "Required bundled file is missing: $taskBundledFile"
        }
    }
} else {
    foreach ($taskTool in @('git', 'node')) {
        if (-not (Get-Command $taskTool -ErrorAction SilentlyContinue)) { throw "Required developer tool is missing: $taskTool" }
    }
}
New-Item -ItemType Directory -Path (Join-Path $taskRuntime 'bin') -Force | Out-Null
if (-not (Test-Path -LiteralPath $taskUv)) {
    $taskUvPackage = Invoke-RestMethod -Uri 'https://pypi.org/pypi/uv/0.14.0/json' -TimeoutSec 45
    $taskWheel = $taskUvPackage.urls | Where-Object { $_.filename -like '*win_amd64.whl' } | Select-Object -First 1
    if (-not $taskWheel) { throw 'No Windows x64 uv wheel was found.' }
    $taskArchive = Join-Path $taskRuntime 'uv-wheel.zip'
    Invoke-WebRequest -Uri $taskWheel.url -OutFile $taskArchive -TimeoutSec 180 -UseBasicParsing
    if ((Get-FileHash -LiteralPath $taskArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $taskWheel.digests.sha256) {
        throw 'uv wheel integrity check failed.'
    }
    $taskUnpack = Join-Path $taskRuntime 'uv-wheel'
    Expand-Archive -LiteralPath $taskArchive -DestinationPath $taskUnpack -Force
    $taskUvBinary = Get-ChildItem -LiteralPath $taskUnpack -Recurse -Filter uv.exe | Select-Object -First 1
    Copy-Item -LiteralPath $taskUvBinary.FullName -Destination $taskUv
}

Push-Location $taskRoot
try {
    if (-not $UseBundledSources) {
        $env:GIT_LFS_SKIP_SMUDGE = '1'
        foreach ($taskSource in $taskSources.sources) {
            $taskRepository = Join-Path $taskRoot $taskSource.directory
            if (-not (Test-Path -LiteralPath (Join-Path $taskRepository '.git'))) {
                New-Item -ItemType Directory -Path $taskRepository -Force | Out-Null
                Invoke-Checked 'git' @('-C', $taskRepository, 'init')
                Invoke-Checked 'git' @('-C', $taskRepository, 'remote', 'add', 'origin', $taskSource.repository)
                Invoke-Checked 'git' @('-C', $taskRepository, 'fetch', '--depth', '1', '--filter=blob:none', 'origin', $taskSource.commit)
                Invoke-Checked 'git' @('-C', $taskRepository, 'update-ref', 'HEAD', $taskSource.commit)
            }
            $taskHead = (& git -C $taskRepository rev-parse HEAD).Trim()
            if ($taskHead -ne $taskSource.commit) {
                throw "Source revision mismatch in $taskRepository. Preserve local changes and select the locked commit first."
            }
            $taskOwnerRepo = ($taskSource.repository -replace '^https://github.com/', '') -replace '\.git$', ''
            Invoke-Checked 'node' @((Join-Path $PSScriptRoot 'restore-source.mjs'), $taskRepository, $taskOwnerRepo, $taskSource.commit, '--code-only', '--keep-local')
        }

        foreach ($taskPatch in Get-ChildItem -LiteralPath (Join-Path $taskRoot 'patches') -Filter '*.patch' | Sort-Object Name) {
            & git -C $taskDesktop apply --reverse --check $taskPatch.FullName 2>$null
            if ($LASTEXITCODE -eq 0) { continue }
            Invoke-Checked 'git' @('-C', $taskDesktop, 'apply', '--check', $taskPatch.FullName)
            Invoke-Checked 'git' @('-C', $taskDesktop, 'apply', $taskPatch.FullName)
        }
    }

    $env:UV_PYTHON_INSTALL_DIR = Join-Path $taskRuntime 'python'
    $env:UV_CACHE_DIR = Join-Path $taskRuntime 'uv-cache'
    $taskEnvironmentName = if ($Cpu) { 'venv-cpu' } else { 'venv' }
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $taskRuntime $taskEnvironmentName
    $env:HF_HOME = Join-Path $taskRuntime 'huggingface'
    $env:MODELSCOPE_CACHE = Join-Path $taskRuntime 'modelscope'
    $env:MODELSCOPE_DOWNLOAD_PARALLELS = '4'
    $env:PYTHONUTF8 = '1'
    Invoke-Checked $taskUv @('python', 'install', '3.10.22')
    if (Test-Path -LiteralPath $taskLockedEnvironment) {
        Copy-Item -LiteralPath $taskLockedEnvironment -Destination (Join-Path $taskDesktop 'uv.lock') -Force
    }
    Push-Location $taskDesktop
    try {
        $taskSyncArgs = @('sync', '--extra', 'webui', '--python', '3.10.22', '--default-index', 'https://pypi.org/simple')
        if (Test-Path -LiteralPath $taskLockedEnvironment) { $taskSyncArgs += '--frozen' }
        elseif ($Cpu) { $taskSyncArgs += @('--index', 'pytorch-cuda=https://download.pytorch.org/whl/cpu', '--index-strategy', 'unsafe-best-match') }
        $taskTorchVariant = if ($Cpu) { 'cpu' } else { 'cu128' }
        $taskCachedTorch = Join-Path $taskRuntime "wheels/torch-2.8.0+$taskTorchVariant-cp310-cp310-win_amd64.whl"
        $taskCachedTorchHash = if ($Cpu) {
            '7cc4af6ba954f36c2163eab98cf113c137fc25aa8bbf1b06ef155968627beed2'
        } else {
            '43938e9a174c90e5eb9e906532b2f1e21532bbfa5a61b65193b4f54714d34f9e'
        }
        $taskUseCachedTorch = Test-Path -LiteralPath $taskCachedTorch -PathType Leaf
        if ($taskUseCachedTorch) {
            $taskUseCachedTorch = (Get-FileHash -LiteralPath $taskCachedTorch -Algorithm SHA256).Hash.ToLowerInvariant() -eq $taskCachedTorchHash
        }
        if ($taskUseCachedTorch) { $taskSyncArgs += @('--no-install-package', 'torch') }
        Invoke-Checked $taskUv $taskSyncArgs
        # uv sync may remove the direct-file installation even with --no-install-package;
        # install the verified local wheel last, after synchronizing the remaining lock.
        if ($taskUseCachedTorch) {
            Invoke-Checked $taskUv @('pip', 'install', '--python', (Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'), '--no-deps', $taskCachedTorch)
        }
    } finally { Pop-Location }

    $taskPython = Join-Path $env:UV_PROJECT_ENVIRONMENT 'Scripts/python.exe'
    $taskConfigFile = Join-Path $taskRoot 'config/workbench.local.json'
    if (-not (Test-Path -LiteralPath $taskConfigFile)) {
        $taskConfig = Get-Content -LiteralPath (Join-Path $taskRoot 'config/workbench.example.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        $taskConfig.model_dir = Join-Path $RuntimeRoot 'models/IndexTTS-2.5'
        $taskConfig.data_dir = Join-Path $RuntimeRoot 'data'
        $taskConfig.output_dir = Join-Path $RuntimeRoot 'outputs'
        $taskConfig.references_dir = Join-Path $RuntimeRoot 'references'
        $taskConfig.python_executable = $taskPython
        $taskConfig | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $taskConfigFile -Encoding utf8
    }
    $taskSelectedConfig = Get-Content -LiteralPath $taskConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json
    $taskSelectedConfig | Add-Member -NotePropertyName python_executable -NotePropertyValue $taskPython -Force
    $taskSelectedConfig | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $taskConfigFile -Encoding utf8
    Invoke-Checked $taskPython @((Join-Path $PSScriptRoot 'workbench.py'), '--config', $taskConfigFile, 'init')
    Push-Location $taskDesktop
    try {
        Invoke-Checked $taskPython @('-c', 'import torch, torchaudio, gradio, av, desktop_api; print("Runtime imports OK")')
        if ($DownloadModels) {
            $taskLocal = Get-Content -LiteralPath $taskConfigFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $taskModels = [string]$taskLocal.model_dir
            if (-not [System.IO.Path]::IsPathRooted($taskModels)) {
                $taskModels = [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $taskConfigFile) $taskModels))
            }
            Invoke-Checked $taskPython @('desktop_model_download.py', '--source', $ModelSource, '--target', $taskModels)
        }
    } finally { Pop-Location }
    Write-Output 'Setup completed. Use scripts/workbench.ps1 status, seed-voices, then serve.'
} finally { Pop-Location }
