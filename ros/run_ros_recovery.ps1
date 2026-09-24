param(
    [Parameter(Mandatory = $true)][string]$Out,
    [ValidateSet('fixed_route', 'native_recovery', 'native_adaptive')][string]$Method = 'native_recovery',
    [string]$ProfileJson = '',
    [ValidateScript({ -not [double]::IsNaN($_) -and -not [double]::IsInfinity($_) -and $_ -ge 0 })]
    [double]$ExtraDelaySeconds = 0,
    [ValidateRange(0, 200)][int]$StaleCommandStartTick = 60,
    [ValidateRange(0, 200)][int]$StaleCommandTicks = 0,
    [string]$Docker = 'docker'
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$benchmarkRoot = $PSScriptRoot
$evidencePath = [System.IO.Path]::GetFullPath($Out)
if (Test-Path -LiteralPath $evidencePath) { throw 'Evidence output already exists; refusing to overwrite.' }
$profilePath = $null
$profileHash = ''
if ($ProfileJson) {
    $profilePath = (Resolve-Path -LiteralPath $ProfileJson).Path
    if (-not (Test-Path -LiteralPath $profilePath -PathType Leaf)) { throw 'Profile must be a JSON file.' }
    $profileHash = (Get-FileHash -LiteralPath $profilePath -Algorithm SHA256).Hash.ToLowerInvariant()
}
if ($StaleCommandStartTick + $StaleCommandTicks -gt 200) {
    throw 'The stale-command injection must fit inside the original 200-tick mission.'
}

# Copy only this compatible subset: the project still requires Python 3.11.
$modulePaths = @(
    'control/benchmark_gate.py',
    'control/benchmark_routes.py',
    'planning/benchmark_recovery.py',
    'planning/benchmark_adaptive.py',
    'gp/exact.py',
    'gp/_linalg.py',
    'gp/protocol.py',
    'integrations/benchmark.py',
    'integrations/benchmark_async.py',
    'sim/benchmark_profile.py'
)
$sourcePaths = [ordered]@{}
foreach ($module in $modulePaths) {
    $sourcePaths["attain_sampling/$module"] = Join-Path $projectRoot "src/attain_sampling/$module"
}
$sourcePaths['ros_recovery.py'] = Join-Path $benchmarkRoot 'ros_recovery.py'
foreach ($sourcePath in $sourcePaths.Values) {
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) { throw "Required source is missing: $sourcePath" }
}
& $Docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker runtime is unavailable; this script does not start services.' }
& $Docker image inspect 'fieldwork-ros-control:79e77ce' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Build the pinned ROS control-chain base image before running recovery.' }

New-Item -ItemType Directory -Path $evidencePath -ErrorAction Stop | Out-Null
$stageDirectory = [System.IO.Path]::GetFullPath((Join-Path $benchmarkRoot 'generated/recovery'))
$workspacePrefix = $projectRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar
if (-not $stageDirectory.StartsWith($workspacePrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Recovery staging directory resolved outside the project.'
}
New-Item -ItemType Directory -Path $stageDirectory -Force | Out-Null
$hashes = [ordered]@{}
foreach ($relativePath in $sourcePaths.Keys) {
    $sourcePath = $sourcePaths[$relativePath]
    $stagedPath = Join-Path $stageDirectory $relativePath
    New-Item -ItemType Directory -Path (Split-Path -Parent $stagedPath) -Force | Out-Null
    $sourceHash = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
    Copy-Item -LiteralPath $sourcePath -Destination $stagedPath -Force
    if ((Get-FileHash -LiteralPath $stagedPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $sourceHash) {
        throw "Source changed while staging: $relativePath"
    }
    $hashes["/checks/$relativePath"] = $sourceHash
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
foreach ($package in @('attain_sampling', 'attain_sampling/control', 'attain_sampling/planning', 'attain_sampling/gp', 'attain_sampling/integrations', 'attain_sampling/sim')) {
    $relativePath = "$package/__init__.py"
    $stagedPath = Join-Path $stageDirectory $relativePath
    [System.IO.File]::WriteAllText($stagedPath, '', $utf8)
    $hashes["/checks/$relativePath"] = (Get-FileHash -LiteralPath $stagedPath -Algorithm SHA256).Hash.ToLowerInvariant()
}
$manifest = [ordered]@{
    schema_version = 1
    scope = 'isolated_subset_python310_not_full_project'
    files = $hashes
}
$manifestPath = Join-Path $stageDirectory 'source-manifest.json'
[System.IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 5), $utf8)
$manifestHash = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
Copy-Item -LiteralPath $manifestPath -Destination (Join-Path $evidencePath 'source-manifest.json')
$snapshotRoot = Join-Path $evidencePath 'source-snapshot'
foreach ($containerPath in $hashes.Keys) {
    $relativePath = $containerPath.Substring('/checks/'.Length)
    $snapshotPath = Join-Path $snapshotRoot $relativePath
    New-Item -ItemType Directory -Path (Split-Path -Parent $snapshotPath) -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $stageDirectory $relativePath) -Destination $snapshotPath
}
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $snapshotRoot 'run_ros_recovery.ps1')
Copy-Item -LiteralPath (Join-Path $benchmarkRoot 'Dockerfile.recovery') -Destination (Join-Path $snapshotRoot 'Dockerfile.recovery')
if ($profilePath) {
    Copy-Item -LiteralPath $profilePath -Destination (Join-Path $evidencePath 'mission-profile.json')
    if ((Get-FileHash -LiteralPath (Join-Path $evidencePath 'mission-profile.json') -Algorithm SHA256).Hash.ToLowerInvariant() -ne $profileHash) {
        throw 'Profile changed during staging.'
    }
}
[ordered]@{
    method = $Method
    profile_source = $profilePath
    profile_sha256 = $profileHash
    extra_delay_seconds = $ExtraDelaySeconds
    stale_command_start_tick = $StaleCommandStartTick
    stale_command_ticks = $StaleCommandTicks
    source_manifest_sha256 = $manifestHash
} | ConvertTo-Json | Out-File -LiteralPath (Join-Path $evidencePath 'run-settings.json') -Encoding utf8

$imageTag = 'fieldwork-ros-recovery:79e77ce'
& $Docker image inspect 'fieldwork-ros-control:79e77ce' |
    Out-File -LiteralPath (Join-Path $evidencePath 'base-image.json') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Could not record base image identity.' }
# A dedicated minimal context excludes upstream archives and prior evidence.
& $Docker build --tag $imageTag --file (Join-Path $benchmarkRoot 'Dockerfile.recovery') $stageDirectory 2>&1 |
    Tee-Object -FilePath (Join-Path $evidencePath 'build.log')
if ($LASTEXITCODE -ne 0) { throw 'Recovery image build failed; retained build log is not validation.' }
& $Docker image inspect $imageTag | Out-File -LiteralPath (Join-Path $evidencePath 'image.json') -Encoding utf8
if ($LASTEXITCODE -ne 0) { throw 'Could not record recovery image identity.' }
$delayText = $ExtraDelaySeconds.ToString('R', [System.Globalization.CultureInfo]::InvariantCulture)
& $Docker run --rm --network none `
    --env "BENCHMARK_METHOD=$Method" `
    --env "EXPECTED_PROFILE_SHA256=$profileHash" `
    --env "EXPECTED_SOURCE_MANIFEST_SHA256=$manifestHash" `
    --env "RECOVERY_EXTRA_DELAY_S=$delayText" `
    --env "RECOVERY_STALE_START_TICK=$StaleCommandStartTick" `
    --env "RECOVERY_STALE_TICKS=$StaleCommandTicks" `
    --mount "type=bind,source=$evidencePath,target=/evidence" $imageTag 2>&1 |
    Tee-Object -FilePath (Join-Path $evidencePath 'runtime.log')
if ($LASTEXITCODE -ne 0) { throw 'ROS recovery run failed; inspect retained logs and raw evidence.' }
if ($profilePath -and (Get-FileHash -LiteralPath $profilePath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $profileHash) {
    throw 'Profile changed during validation; retained run refers to staged bytes only.'
}
foreach ($relativePath in $sourcePaths.Keys) {
    $currentHash = (Get-FileHash -LiteralPath $sourcePaths[$relativePath] -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($currentHash -ne $hashes["/checks/$relativePath"]) {
        throw "Source changed during validation; retained run refers to staged bytes only: $relativePath"
    }
}
Write-Output $evidencePath
