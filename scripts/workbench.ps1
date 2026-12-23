[CmdletBinding(PositionalBinding = $false)]
param(
    [Parameter(Position = 0)]
    [ValidateSet('init', 'status', 'serve', 'seed-voices', 'synthesize')]
    [string]$Action = 'status',
    [string]$Config = '',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CommandArguments
)

$ErrorActionPreference = 'Stop'
$taskProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $Config) { $Config = Join-Path $taskProjectRoot 'config/workbench.local.json' }
$Config = [System.IO.Path]::GetFullPath($Config)
if (-not (Test-Path -LiteralPath $Config)) {
    throw 'Local configuration is missing. Complete setup or run workbench.py init with your project Python.'
}
$taskSettings = Get-Content -LiteralPath $Config -Raw -Encoding UTF8 | ConvertFrom-Json
$taskPython = [string]$taskSettings.python_executable
if (-not [System.IO.Path]::IsPathRooted($taskPython)) {
    $taskPython = Join-Path (Split-Path -Parent $Config) $taskPython
}
if (-not (Test-Path -LiteralPath $taskPython -PathType Leaf)) {
    throw "Project Python is not installed: $taskPython"
}
$env:PYTHONUTF8 = '1'
& $taskPython (Join-Path $PSScriptRoot 'workbench.py') --config $Config $Action @CommandArguments
exit $LASTEXITCODE
