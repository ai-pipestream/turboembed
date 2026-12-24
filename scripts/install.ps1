# Installs the turboembed release archive for Windows x86_64 after checking
# it (docs/setup/verify-downloads.md):
#
#   1. its SHA-256 against the release's SHA256SUMS manifest, and
#   2. its build provenance with `gh attestation verify`, when the GitHub
#      CLI is on PATH: the archive must have been built by
#      .github/workflows/release.yml of ai-pipestream/turboembed, from the
#      release's tag, on a GitHub-hosted runner.
#
# A check that fails always stops the install. A check that cannot run (no
# manifest, no gh, no provenance file) stops it only when its switch is 1:
#
#   TURBO_INSTALL_REQUIRE_CHECKSUM     1 (the default) or 0
#   TURBO_INSTALL_REQUIRE_ATTESTATION  0 (the default) or 1
#
# The archive is unpacked as <Dir>\turboembed-<version>-windows-x86_64; an
# existing directory of that name is never replaced. Nothing outside it is
# touched: no PATH, profile or system directory. Runs on Windows PowerShell
# 5.1 and on PowerShell 7.
#
# usage: install.ps1 [-Version <tag>] [-Dir <dir>] [-From <dir>] [-SourceRef <ref>]
#
#   -Version    the release tag, such as v0.2.0; default: the latest release
#   -Dir        where to unpack; default: the current directory
#   -From       a directory that already holds the archive, SHA256SUMS and
#               turboembed-<version>-provenance.jsonl; nothing is downloaded
#   -SourceRef  the git ref the archive must have been built from; default:
#               refs/tags/<version> for a v<digit> version, and
#               refs/heads/<version> for any other (a dry-run build)
[CmdletBinding()]
param(
  [string]$Version = 'latest',
  [string]$Dir = '.',
  [string]$From = '',
  [string]$SourceRef = ''
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Repo = 'ai-pipestream/turboembed'
$Workflow = "$Repo/.github/workflows/release.yml"
$Platform = 'windows-x86_64'

function Say([string]$Message) {
  [Console]::Error.WriteLine("install.ps1: $Message")
}

function Fail([string]$Message) {
  Say $Message
  exit 1
}

function Switch-Value([string]$Name, [string]$Default) {
  $value = [Environment]::GetEnvironmentVariable($Name)
  if ([string]::IsNullOrEmpty($value)) { $value = $Default }
  if ($value -cne '0' -and $value -cne '1') { Fail "$Name must be 0 or 1, not '$value'" }
  return $value
}

$requireChecksum = Switch-Value 'TURBO_INSTALL_REQUIRE_CHECKSUM' '1'
$requireAttestation = Switch-Value 'TURBO_INSTALL_REQUIRE_ATTESTATION' '0'

if ($PSVersionTable.PSVersion.Major -lt 6) {
  # Windows PowerShell 5.1 offers TLS 1.2 to GitHub only when asked.
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
}

if ($Version -ceq 'latest') {
  if ($From) { Fail '-From needs -Version' }
  # The latest release's page is where /releases/latest leads.
  try {
    $response = Invoke-WebRequest -Uri "https://github.com/$Repo/releases/latest" -Method Head -UseBasicParsing
  } catch {
    Fail "cannot find the latest release at https://github.com/$Repo/releases/latest"
  }
  $base = $response.BaseResponse
  if ($base.PSObject.Properties['ResponseUri']) { $uri = $base.ResponseUri } else { $uri = $base.RequestMessage.RequestUri }
  $Version = $uri.AbsolutePath.Split('/')[-1]
  if ($Version -cnotmatch '^v[0-9]') { Fail "$Repo has no latest release" }
}
if ($Version -cnotmatch '^[A-Za-z0-9._][A-Za-z0-9._-]*$') { Fail "'$Version' is not a release tag" }
if (-not $SourceRef) {
  if ($Version -cmatch '^v[0-9]') { $SourceRef = "refs/tags/$Version" } else { $SourceRef = "refs/heads/$Version" }
}

$name = "turboembed-$Version-$Platform"
$archive = "$name.zip"
$provenance = "turboembed-$Version-provenance.jsonl"
$Dir = [IO.Path]::GetFullPath([IO.Path]::Combine((Get-Location).ProviderPath, $Dir))
$dest = Join-Path $Dir $name
if (Test-Path -LiteralPath $dest) { Fail "$dest already exists; remove it or pick another -Dir" }

$work = Join-Path ([IO.Path]::GetTempPath()) ('turboembed-install.' + [IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $work | Out-Null
$stage = $null

# Puts the release's <file> in $work and says whether it could.
function Get-ReleaseFile([string]$File) {
  $target = Join-Path $work $File
  if ($From) {
    $source = Join-Path $From $File
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { return $false }
    Copy-Item -LiteralPath $source -Destination $target
    return $true
  }
  try {
    Invoke-WebRequest -Uri "https://github.com/$Repo/releases/download/$Version/$File" -OutFile $target -UseBasicParsing
    return $true
  } catch {
    return $false
  }
}

try {
  if ($From) {
    if (-not (Test-Path -LiteralPath $From -PathType Container)) { Fail "-From $From is not a directory" }
    $From = (Resolve-Path -LiteralPath $From).ProviderPath
    $where = $From
  } else {
    $where = "https://github.com/$Repo/releases/tag/$Version"
  }

  Say "$archive from $where"
  if (-not (Get-ReleaseFile $archive)) { Fail "cannot get $archive from $where" }
  $archivePath = Join-Path $work $archive

  # 1. The SHA-256 against SHA256SUMS.
  if (Get-ReleaseFile 'SHA256SUMS') {
    $expected = @()
    foreach ($line in [IO.File]::ReadAllLines((Join-Path $work 'SHA256SUMS'))) {
      if ($line -cmatch '^([0-9a-fA-F]{64}) [ *](\S+)$' -and $Matches[2] -ceq $archive) {
        $expected += $Matches[1].ToLowerInvariant()
      }
    }
    if ($expected.Count -ne 1) { Fail "SHA256SUMS does not list $archive exactly once; nothing is installed" }
    $actual = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -cne $expected[0]) {
      Fail "$archive has SHA-256 $actual, but SHA256SUMS says $($expected[0]): refused, nothing is installed"
    }
    $checksum = 'matches SHA256SUMS'
  } elseif ($requireChecksum -ceq '1') {
    Fail "cannot get SHA256SUMS from $where; nothing is installed (TURBO_INSTALL_REQUIRE_CHECKSUM=1)"
  } else {
    Say "warning: cannot get SHA256SUMS from $where; the SHA-256 is NOT checked (TURBO_INSTALL_REQUIRE_CHECKSUM=0)"
    $checksum = 'NOT checked: no SHA256SUMS'
  }

  # 2. The build provenance, offline from the release's own attestation
  # bundle, so gh needs no login. gh writes progress to stderr, which
  # Windows PowerShell turns into errors under 'Stop'.
  $unchecked = $null
  $gh = Get-Command gh -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $gh) {
    $unchecked = 'the GitHub CLI (gh) is not on PATH'
  } else {
    $ErrorActionPreference = 'Continue'
    $help = (& $gh.Source attestation verify --help 2>$null) | Out-String
    $ErrorActionPreference = 'Stop'
    if ($help -notmatch '--source-ref') {
      $unchecked = "this gh is too old for 'gh attestation verify --source-ref'; update it"
    } elseif (-not (Get-ReleaseFile $provenance)) {
      $unchecked = "cannot get $provenance from $where"
    }
  }
  if (-not $unchecked) {
    $ErrorActionPreference = 'Continue'
    & $gh.Source attestation verify $archivePath --hostname github.com --repo $Repo `
      --bundle (Join-Path $work $provenance) --signer-workflow $Workflow --source-ref $SourceRef `
      --deny-self-hosted-runners | ForEach-Object { [Console]::Error.WriteLine($_) }
    $verified = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($verified -ne 0) {
      Fail "gh attestation verify refused ${archive}: it is not the archive $Workflow built from $SourceRef; nothing is installed"
    }
    $attestation = "built by $Workflow from $SourceRef"
  } elseif ($requireAttestation -ceq '1') {
    Fail "the build provenance cannot be checked: $unchecked; nothing is installed (TURBO_INSTALL_REQUIRE_ATTESTATION=1)"
  } else {
    Say "warning: the build provenance is NOT checked: $unchecked (TURBO_INSTALL_REQUIRE_ATTESTATION=0)"
    $attestation = "NOT checked: $unchecked"
  }

  # Every entry sits under the archive's own directory.
  Add-Type -AssemblyName System.IO.Compression.FileSystem
  try {
    $zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
  } catch {
    Fail "$archive is not a ZIP archive"
  }
  try {
    foreach ($entry in $zip.Entries) {
      $path = $entry.FullName.Replace('\', '/')
      $inside = $path -ceq $name -or $path -ceq "$name/" -or $path.StartsWith("$name/", [StringComparison]::Ordinal)
      if (-not $inside -or $path -match '(^|/)\.\.(/|$)' -or $path.Contains(':')) {
        Fail "$archive holds an entry outside $name/; nothing is installed"
      }
    }
  } finally {
    $zip.Dispose()
  }

  New-Item -ItemType Directory -Force -Path $Dir | Out-Null
  $stage = Join-Path $Dir ('.turboembed-install.' + [IO.Path]::GetRandomFileName())
  New-Item -ItemType Directory -Path $stage | Out-Null
  Expand-Archive -LiteralPath $archivePath -DestinationPath $stage
  if (-not (Test-Path -LiteralPath (Join-Path $stage $name) -PathType Container)) { Fail "$archive does not hold $name/" }
  if (Test-Path -LiteralPath $dest) { Fail "$dest already exists; remove it or pick another -Dir" }
  Move-Item -LiteralPath (Join-Path $stage $name) -Destination $dest
  Remove-Item -LiteralPath $stage -Force
  $stage = $null

  Say "SHA-256: $checksum"
  Say "provenance: $attestation"
  $build = Join-Path $dest 'BUILD'
  if (Test-Path -LiteralPath $build -PathType Leaf) { Say (Get-Content -LiteralPath $build -TotalCount 1) }
  Write-Output $dest
} finally {
  Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
  if ($stage) { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue }
}
