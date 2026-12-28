# Hailo-10H on a Raspberry Pi 5

The `hailo` backend runs on Hailo accelerators through HailoRT. A Hailo
board runs a graph compiled ahead of time for its architecture, a HEF,
in 8-bit integers. This page covers a Hailo-10H on a Raspberry Pi 5. Backend reference:
[../hailo.md](../hailo.md).

## Prerequisites

On the Pi (Raspberry Pi OS, 64-bit):

- `hailo-h10-all` from the Raspberry Pi repository: HailoRT 5.1.1, its
  headers, `hailortcli`, the `hailo1x_pci` driver and firmware. Reboot
  after installing.
- Rust and a C++17 compiler.

```
scripts/setup/hailo.sh --device hailo10h             # check
scripts/setup/hailo.sh --device hailo10h --install   # apt-get install hailo-h10-all, on Raspberry Pi OS
```

The check finds the board on the PCI bus (`1e60:45c4`), the driver, the
device node (`/dev/hailo*`, or `/dev/h1x-*` with HailoRT 5.5.0) and
that you can read and write it, HailoRT's header and library, and that
HailoRT is 5.x. `hailortcli scan` should list the device.

The Raspberry Pi repository has HailoRT 5.1.1. For a newer release, see
[HailoRT 5.5.0 from Hailo's sources](#hailort-550-from-hailos-sources).

Making a HEF needs an x86_64 Linux machine with Docker and Hailo's
Dataflow Compiler 5.5.0, which needs a Hailo Developer Zone account
(below).

## HailoRT 5.5.0 from Hailo's sources

Hailo publishes each HailoRT release on GitHub. 5.5.0 also runs this
backend on a Hailo-10H. The driver, the firmware and HailoRT must be the
same version. The board keeps no firmware of its own: the driver loads
it from `/lib/firmware/hailo/hailo10h/` every time it starts, so new
files and a reboot are the whole firmware update.

1. Remove the Pi packages:
   `sudo apt-get remove hailo-h10-all h10-hailort h10-hailort-pcie-driver python3-h10-hailort`.
   If apt installs `hailort` 4.23.0 (the Hailo-8 runtime) in their place
   for `rpicam-apps-hailo-postprocess`, remove those two as well: they
   bring a second `hailortcli`, header and library.
2. HailoRT, from <https://github.com/hailo-ai/hailort> at tag `v5.5.0`:
   ```
   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build
   sudo cmake --install build --prefix /usr
   sudo ldconfig
   ```
   This installs `libhailort.so.5.5.0`, the headers and `hailortcli`. It
   installs no Python bindings (`hailo_platform`). The Rust
   [DeBERTa capture tool](../hailo.md#fitting-a-gliner-package-to-its-hef)
   runs with this installation. A script that still needs the bindings
   can have them in a virtual environment: `pip install .` in
   `hailort/libhailort/bindings/python/platform` of the same checkout
   builds `hailo_platform` 5.5.0 against the installed library.
3. The driver, from <https://github.com/hailo-ai/hailort-drivers> at tag
   `v5.5.0`. `make pcie` builds `hailo1x_pci.ko` for the running kernel
   and `sudo make install` installs it. That release has no DKMS target,
   so the driver does not follow a kernel update unless you register it
   with DKMS yourself: copy the tree to `/usr/src/hailo1x_pci-5.5.0`, add
   this `dkms.conf` there, and run
   `sudo dkms add -m hailo1x_pci -v 5.5.0 && sudo dkms install -m hailo1x_pci -v 5.5.0`.
   ```
   PACKAGE_NAME="hailo1x_pci"
   PACKAGE_VERSION="5.5.0"
   BUILT_MODULE_NAME[0]="hailo1x_pci"
   DEST_MODULE_LOCATION[0]="/updates/dkms"
   MAKE[0]="make -C ${kernel_source_dir} M=${dkms_tree}/${PACKAGE_NAME}/${PACKAGE_VERSION}/build HAILO_DRIVER=pcie modules"
   CLEAN="true"
   AUTOINSTALL="yes"
   ```
4. The firmware: download
   <https://hailo-hailort.s3.eu-west-2.amazonaws.com/Hailo10H/5.5.0/FW/hailo10h_fw.tar.gz>,
   verify its SHA-256, and unpack it into `/lib/firmware/hailo/hailo10h/`.
   Hailo publishes no separate checksum file for this release, so the pin
   below matches the archive served from that URL (37,899,283 bytes,
   `Last-Modified: Mon, 26 Oct 2026 13:36:19 GMT`,
   `ETag: "9b4e0efcb085b067c43ed8d35a587cd0-5"`):
   ```
   curl -fsSLO https://hailo-hailort.s3.eu-west-2.amazonaws.com/Hailo10H/5.5.0/FW/hailo10h_fw.tar.gz && \
   printf '4194522c75c4a7dce2c1aebe61c5d8aff2f354b3dde07c466113087394533fca  hailo10h_fw.tar.gz\n' | sha256sum -c - && \
   sudo mkdir -p /lib/firmware/hailo/hailo10h && \
   sudo tar -xzf hailo10h_fw.tar.gz -C /lib/firmware/hailo/hailo10h && \
   rm hailo10h_fw.tar.gz
   ```
5. The 5.5.0 driver names the device `/dev/h1x-0` (udev subsystem
   `hailo1x`) and lets only root open it, so HailoRT fails with error 13
   for anyone else. Create a `hailo` group (`sudo groupadd -f hailo`), add
   the user that runs HailoRT (`sudo usermod -aG hailo "$USER"`, then log
   back in), and add a rule in `/etc/udev/rules.d/` so only that group
   can open the device. The `SYMLINK` part keeps `/dev/hailo0` for
   programs that look for it:
   ```
   SUBSYSTEM=="hailo1x", GROUP="hailo", MODE="0660", SYMLINK+="hailo%n"
   ```
6. Reboot. `hailortcli fw-control identify` then reports
   `Firmware Version: 5.5.0`, and device ids carry a `pci/` prefix
   (`pci/0001:01:00.0`).
7. Rebuild every program built against 5.1.1: it links
   `libhailort.so.5.1.1` by name and no longer starts. For this
   library, run `cargo clean --release -p turbo` before building again,
   because the build script does not notice new HailoRT headers.

On a Raspberry Pi 5 with HailoRT 5.5.0 installed this way, the `hailo`,
`hailo_release` and `hailo_scheduler` tests and
`a_real_bundle_matches_its_reference` passed with the all-MiniLM-L6-v2
bundle, and so did the strict device run of
`analysis/embed/tests/dispatch.rs`. HEFs that ran on 5.1.1 (that bundle's
and Hailo's ResNet-50) ran unchanged.

The calibrated S128 bundle that [conformance.md](../conformance.md) names
for the Hailo-10H (manifest `3beb33a0`, compiled for 5.1.1) also ran
unchanged on 5.5.0. Both commands under [Conformance](#conformance)
passed with it, and the minimum cosines matched the 5.1.1 run to four
decimal places: 0.9672 over 181 token vectors, 0.9737 pooled and 0.9925
for sparse weights, for single rows and full batches alike.

## Build

On the Pi:

```
cargo build --release -p turbo --features hailo
```

| Variable | Meaning |
|---|---|
| `TURBO_HAILORT_ROOT` | HailoRT's prefix, with `include/hailo/hailort.h` and `libhailort.so` in `lib/`, `lib/<arch>-linux-gnu/` or `lib64/`. Unset: `/usr`, where the Pi packages put it. |
| `CXX` | The C++ compiler. Unset: `c++`. |

The library links `libhailort.so` with its directory as a run path.
`turbo_version()` names `hailo`. Load the driver before a program
starts: the device list is made once per process.

## A bundle

The backend loads `FORMAT_HEF` artifacts only. The all-MiniLM-L6-v2
recipe's `hef-hailo10h-s128` is one: target `hailo10h`, I8, one row of
128 tokens a frame, from the word-embedding lookup (gathered on the
host, from the bundle's F32 table) to the hidden states. No prebuilt
bundle carries a HEF, because the compiler may not be redistributed.

To make it, on an x86_64 machine:

1. Download the Dataflow Compiler 5.5.0 wheel (Linux x86_64, Python
   3.12) from Hailo's Developer Zone into `bundle/hailo/`.
2. `scripts/setup/bundle-tool.sh --hailo --install` builds the
   `turbo-hailo-dfc` image from `bundle/hailo/Dockerfile` and prints its
   id.
3. Put `turbo-hailo-dfc@<id>` in the HEF artifact's
   `produced_by.container`, and the reference image's id in
   `reference.produced_by.container` ([bundles.md](bundles.md)).
4. `cargo run --release -p turbo-bundle -- make bundle/recipes/all-minilm-l6-v2.json models/upstream/all-minilm-l6-v2 models/bundles/all-minilm-l6-v2`

The compile quantizes on the calibration texts the recipe carries and
runs twice to record whether it is reproducible. Copy the sealed bundle
directory to the Pi.

## Conformance

```
# The full suite includes CPU conformance on the bundled fixtures.
env -u TURBO_TEST_REQUIRE_HAILO -u TURBO_TEST_DEVICE -u TURBO_TEST_BUNDLE \
    cargo test -p turbo --features hailo

export TURBO_TEST_REQUIRE_HAILO=1
TURBO_TEST_BUNDLE="$PWD/models/bundles/all-minilm-l6-v2" \
    cargo test --release -p turbo --features hailo --test hailo -- --include-ignored --nocapture
TURBO_TEST_BUNDLE="$PWD/models/bundles/all-minilm-l6-v2" TURBO_TEST_DEVICE=hailo \
    cargo test --release -p turbo --features hailo --test conformance -- --include-ignored --nocapture
```

I8 is held to cosine 0.93 against the reference. Reference cases longer
than 128 tokens are checked to be refused and are not compared. HailoRT
writes `hailort.log` into the directory a program runs in.

## Tiers

| Tier | Computes in |
|---|---|
| MODEL | I8, as compiled |
| FASTEST | I8, the same path |
| EXACT | refused: a HEF never computes in F32 |

## Environment

The backend reads no variable of its own.

## Limits

- I8 only; no EXACT.
- At about 80 °C the chip lowers its clock and runs 10% slower until it
  has cooled to 75 °C. Constant load reached that in under three minutes
  on a Pi 5 ([../hailo.md](../hailo.md#heat-on-the-hailo-10h)).
- One row of `fixed_seq` tokens (128 in the recipe) per frame. A text
  longer than that is refused with `TURBO_E_CAPACITY` unless the caller
  cuts it with `turbo_embed_options.max_tokens = 128`; with
  `max_tokens` 0 the core cuts at the bundle's `max_seq` (256), not the
  HEF's.
- BERT-family models with token type 0 only.
- Host buffers only.
- A frame that does not come back within 10 seconds fails the run. The
  session can be written and run again
  ([Sessions](../hailo.md#what-it-does)).

## Serving

`cargo build --release -p turbo-kserve --features hailo`, then
[../grpc.md](../grpc.md), with each model's `max_seq` set to 128. For GLiNER
and GLiNER2 packages with a sealed Hailo HEF artifact, see
[../gliner.md#device-and-precision-in-the-server](../gliner.md#device-and-precision-in-the-server).
