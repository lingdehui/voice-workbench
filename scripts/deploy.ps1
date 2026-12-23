[CmdletBinding()]
param(
    [string]$RuntimeRoot = '',
    [string]$ModelArchive = '',
    [ValidateSet('huggingface', 'modelscope')][string]$ModelSource = 'modelscope',
    [switch]$Cpu,
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSEdition -eq 'Desktop') {
    # A .cmd started from PowerShell 7 can inherit its incompatible module path.
    $env:PSModulePath = (Join-Path $PSHOME 'Modules') + ';' + $env:PSModulePath
}
$taskRoot = Split-Path -Parent $PSScriptRoot
if (-not $RuntimeRoot) { $RuntimeRoot = Join-Path $taskRoot '.runtime' }
$RuntimeRoot = [System.IO.Path]::GetFullPath($RuntimeRoot)
$taskManifestPath = Join-Path $taskRoot 'PACKAGE-MANIFEST.json'
if (-not (Test-Path -LiteralPath $taskManifestPath -PathType Leaf)) {
    throw 'Run deploy.ps1 from the extracted release source package. Developers can use bootstrap.ps1.'
}

# Verify the bundled source before running an installer. uv.lock is the only
# packaged file bootstrap replaces, with one of the two verified profile locks.
$taskPrefix = $taskRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
$taskEntries = Get-Content -LiteralPath $taskManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$taskChecked = 0
foreach ($taskEntry in $taskEntries) {
    $taskRelative = [string]$taskEntry.path
    if ([System.IO.Path]::IsPathRooted($taskRelative)) { throw "Invalid package path: $taskRelative" }
    $taskFile = [System.IO.Path]::GetFullPath((Join-Path $taskRoot $taskRelative))
    if (-not $taskFile.StartsWith($taskPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Package path escapes the source directory: $taskRelative"
    }
    if (-not (Test-Path -LiteralPath $taskFile -PathType Leaf)) { throw "Package file missing: $taskRelative" }
    $taskHash = (Get-FileHash -LiteralPath $taskFile -Algorithm SHA256).Hash.ToLowerInvariant()
    $taskMatches = $taskHash -eq $taskEntry.sha256 -and (Get-Item -LiteralPath $taskFile).Length -eq $taskEntry.size
    if (-not $taskMatches -and $taskRelative -eq 'vendor/indextts25-desktop/uv.lock') {
        foreach ($taskProfile in @('desktop.uv.lock', 'desktop.cpu.uv.lock')) {
            $taskProfileHash = (Get-FileHash -LiteralPath (Join-Path $taskRoot ('config/' + $taskProfile)) -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($taskHash -eq $taskProfileHash) { $taskMatches = $true }
        }
    }
    if (-not $taskMatches) { throw "Package integrity check failed: $taskRelative" }
    $taskChecked++
}
Write-Output "Bundled source verified: $taskChecked files."
if ($VerifyOnly) { return }

if (-not $ModelArchive) {
    foreach ($taskCandidate in @((Join-Path $taskRoot 'voice-workbench-models.zip'), (Join-Path (Split-Path -Parent $taskRoot) 'voice-workbench-models.zip'))) {
        if (Test-Path -LiteralPath $taskCandidate -PathType Leaf) { $ModelArchive = $taskCandidate; break }
    }
}
if ($ModelArchive) { $ModelArchive = [System.IO.Path]::GetFullPath($ModelArchive) }
$taskBootstrapArgs = @{ RuntimeRoot = $RuntimeRoot; UseBundledSources = $true }
if ($Cpu) { $taskBootstrapArgs.Cpu = $true }
if (-not $ModelArchive) {
    Write-Output 'No model ZIP found. The pinned downloader will verify existing models and download missing files.'
    $taskBootstrapArgs.DownloadModels = $true
    $taskBootstrapArgs.ModelSource = $ModelSource
}
& (Join-Path $PSScriptRoot 'bootstrap.ps1') @taskBootstrapArgs

$taskConfigPath = Join-Path $taskRoot 'config/workbench.local.json'
$taskConfig = Get-Content -LiteralPath $taskConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
$taskPython = [string]$taskConfig.python_executable
function Resolve-ConfigPath([string]$Value) {
    if ([System.IO.Path]::IsPathRooted($Value)) { return [System.IO.Path]::GetFullPath($Value) }
    return [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $taskConfigPath) $Value))
}
$taskPython = Resolve-ConfigPath $taskPython
$taskModelDir = Resolve-ConfigPath ([string]$taskConfig.model_dir)
$taskReferenceDir = Resolve-ConfigPath ([string]$taskConfig.references_dir)
$taskModelArgs = @((Join-Path $PSScriptRoot 'prepare_models.py'), '--target', $taskModelDir)
if ($ModelArchive) { $taskModelArgs += @('--archive', $ModelArchive) }
& $taskPython @taskModelArgs
if ($LASTEXITCODE -ne 0) { throw 'Model preparation failed. Keep the model archive next to this source folder, then retry setup.' }

$taskExampleSource = Join-Path $taskRoot 'references/examples/voice_06.wav'
if (Test-Path -LiteralPath $taskExampleSource -PathType Leaf) {
    $taskExampleDir = Join-Path $taskReferenceDir 'examples'
    New-Item -ItemType Directory -Path $taskExampleDir -Force | Out-Null
    $taskExampleTarget = Join-Path $taskExampleDir 'voice_06.wav'
    if (-not (Test-Path -LiteralPath $taskExampleTarget)) { Copy-Item -LiteralPath $taskExampleSource -Destination $taskExampleTarget }
    & $taskPython (Join-Path $PSScriptRoot 'workbench.py') --config $taskConfigPath seed-voices --reference 'examples/voice_06.wav'
    if ($LASTEXITCODE -ne 0) { throw 'Voice preset initialization failed.' }
}
& $taskPython (Join-Path $PSScriptRoot 'workbench.py') --config $taskConfigPath status
if ($LASTEXITCODE -ne 0) { throw 'Workbench status check failed.' }
Write-Output 'Setup completed. Run start.cmd, then open http://127.0.0.1:7861 after model loading finishes.'
