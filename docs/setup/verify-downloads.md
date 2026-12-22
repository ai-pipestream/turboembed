# Verifying a release download

Every library release carries what is needed to check its downloads
before anything runs ([../release.md](../release.md)):

- `SHA256SUMS`: the SHA-256 of every asset of the release, the archives,
  the proto archive, the Java and Python packages and the two installers,
  one `<sha256>  <name>` line each, as `sha256sum` prints them. Each
  archive also keeps its own `<archive>.sha256` beside it, with the same
  value.
- `turboembed-v<version>-provenance.jsonl`: the build provenance of
  `SHA256SUMS` and of every asset it lists. It is one
  [SLSA provenance](https://slsa.dev/spec/v1.0/provenance) attestation,
  signed by the release workflow with its own GitHub Actions identity
  through Sigstore and recorded in Sigstore's public transparency log.
  GitHub keeps the same attestation with the repository's attestations.
- `install.sh` (Linux and macOS) and `install.ps1` (Windows): installers
  that check both before they unpack anything.

The two checks answer different questions. The SHA-256 shows that a
download is the file the manifest names, but the manifest comes from the
same release page, so it does not show who built the file. The
provenance does: it names the repository, the workflow
(`.github/workflows/release.yml`), the git ref and commit it was built
from, and the run, and only that workflow, running in this repository,
can sign for it. An archive changed after the build, with a manifest
changed to match it, passes the first check and fails the second.

## With the installers

`install.sh` picks the archive for the machine (Linux x86_64 or aarch64,
macOS on Apple silicon), downloads it with `SHA256SUMS` and the
provenance file, checks both, and unpacks it as
`turboembed-v<version>-<platform>/` in the current directory:

```
curl -fLO https://github.com/ai-pipestream/turboembed/releases/download/v<version>/install.sh
sh install.sh --version v<version>
```

On Windows, in PowerShell (Windows PowerShell 5.1 or PowerShell 7):

```powershell
Invoke-WebRequest https://github.com/ai-pipestream/turboembed/releases/download/v<version>/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File install.ps1 -Version v<version>
```

The provenance check runs `gh attestation verify` with the provenance
file the release carries, so it needs the
[GitHub CLI](https://cli.github.com) on `PATH` and the network to reach
Sigstore, and no GitHub login. The archive must have been built by
`ai-pipestream/turboembed/.github/workflows/release.yml`, from the tag
`refs/tags/v<version>`, on a GitHub-hosted runner.

A check that fails always stops the install, and nothing is unpacked.
A check that cannot run, because the release has no `SHA256SUMS`, `gh`
is not installed or the provenance file cannot be fetched, stops it only
when its switch is `1`:

| Variable | Default | With `1` |
|---|---|---|
| `TURBO_INSTALL_REQUIRE_CHECKSUM` | `1` | no install without the `SHA256SUMS` check |
| `TURBO_INSTALL_REQUIRE_ATTESTATION` | `0` | no install without the provenance check |

Any other value than `0` or `1` is refused. To refuse anything that is
not checked both ways:

```
TURBO_INSTALL_REQUIRE_ATTESTATION=1 sh install.sh --version v<version>
```

```powershell
$env:TURBO_INSTALL_REQUIRE_ATTESTATION = '1'
powershell -ExecutionPolicy Bypass -File install.ps1 -Version v<version>
```

The installers write their report to stderr and the installed directory
to stdout, and exit 0 when installed and 1 when refused. On a usage
error `install.sh` exits 2; `install.ps1` exits 1, as PowerShell does
when it cannot bind a parameter. They never replace an existing
directory and change nothing outside the one they unpack: no `PATH`,
profile or system directory.

| `install.sh` | `install.ps1` | |
|---|---|---|
| `--version <tag>` | `-Version <tag>` | the release; default: the latest one |
| `--dir <dir>` | `-Dir <dir>` | where to unpack; default: the current directory |
| `--platform <name>` | | `linux-x86_64`, `linux-aarch64`, `macos-arm64` or `android`; default: the machine's |
| `--from <dir>` | `-From <dir>` | use the files already in `<dir>` and download nothing |
| `--source-ref <ref>` | `-SourceRef <ref>` | the git ref the archive must come from; default: `refs/tags/<version>` for a `v<digit>` version, `refs/heads/<version>` for any other |

`install.ps1` installs the Windows x86_64 archive. The Android archive
holds libraries for an application module (`clients/java-jni/README.md`,
"Android"); `--platform android` checks and unpacks it like the others.

To check the installer itself before running it, download it and check
it the way the next section checks an archive: `install.sh` and
`install.ps1` are listed in `SHA256SUMS` and covered by the provenance.

## By hand

Download the assets you want, `SHA256SUMS` and
`turboembed-v<version>-provenance.jsonl` into one directory, for example
with `gh release download v<version> --repo ai-pipestream/turboembed`.

Check the SHA-256 of what was downloaded:

```
sha256sum --check --ignore-missing SHA256SUMS          # Linux
shasum -a 256 --check --ignore-missing SHA256SUMS      # macOS
```

```powershell
$line = Select-String -LiteralPath SHA256SUMS -SimpleMatch ' turboembed-v<version>-windows-x86_64.zip' | Select-Object -First 1
$expected = $line.Line.Split(' ')[0]
(Get-FileHash turboembed-v<version>-windows-x86_64.zip -Algorithm SHA256).Hash.ToLower() -eq $expected
```

Check the provenance of an asset, here the Linux x86_64 archive:

```
gh attestation verify turboembed-v<version>-linux-x86_64.tar.gz \
    --repo ai-pipestream/turboembed \
    --bundle turboembed-v<version>-provenance.jsonl \
    --signer-workflow ai-pipestream/turboembed/.github/workflows/release.yml \
    --source-ref refs/tags/v<version> \
    --deny-self-hosted-runners
```

Without `--bundle`, `gh` fetches the same attestation from GitHub
instead, which needs a GitHub login. `--format json` prints what was
verified, including the commit (`sourceRepositoryDigest`) and the run.
With the attestation checked, the `BUILD` file in the archive names the
same commit. For a machine without network, `gh attestation trusted-root`
writes Sigstore's trusted root to a file that
`--custom-trusted-root` reads.

## Dry runs

The daily build on `main` and a manual run of the release workflow make
`SHA256SUMS`, the provenance and the installers too, and keep them with
the archives as the run's artifacts; they publish nothing. Their
archives are named after the branch (`turboembed-main-linux-x86_64`, for
example), and their provenance names `refs/heads/<branch>`, which is
what the installers expect for a version that is not a `v<digit>` tag.
With the archive's artifact and the run's `release-checksums` artifact
unpacked into one directory:

```
sh install.sh --version main --from <dir>
```

A branch whose name holds a `/` has a `-` in its place in the archive
names; give its real ref with `--source-ref refs/heads/<branch>`.

## What this does not cover

The GHCR images are named by digest in the release notes and carry no
attestation of their own. The Rust crates are not published, and the
Java and Python packages are not signed for a package registry. The
macOS library and server are signed ad hoc and not notarized
([release-archive.md](release-archive.md)): the provenance says who
built them, and Gatekeeper still refuses a copy a browser marked as
quarantined.
