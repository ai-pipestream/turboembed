# Hailo-8 and Hailo-8L

The `hailo` backend lists and runs Hailo-8 and Hailo-8L boards the same
way it runs a Hailo-10H ([hailo-10h.md](hailo-10h.md)): through HailoRT,
on a HEF compiled for the board's architecture, in 8-bit integers. What
differs is the runtime generation, the driver and the compiler. Backend
reference: [../hailo.md](../hailo.md).

## Prerequisites

On the machine with the board (a Raspberry Pi 5 with Raspberry Pi OS, or
any Linux host with the PCIe board):

- HailoRT 4.x with its headers and the `hailo_pci` driver, of the same
  version. On Raspberry Pi OS: `hailo-all` (HailoRT 4.23.0). Elsewhere:
  HailoRT and its PCIe driver from Hailo's Developer Zone, which needs
  an account.
- Rust and a C++17 compiler.

```
scripts/setup/hailo.sh --device hailo8             # check
scripts/setup/hailo.sh --device hailo8 --install   # apt-get install hailo-all, on Raspberry Pi OS
```

The check finds the board on the PCI bus (`1e60:2864`, both the Hailo-8
and the Hailo-8L), the `hailo_pci` driver, the `/dev/hailo*` node,
HailoRT's header and library, and that HailoRT is 4.x. HailoRT 4.x and
5.x are separate generations: a Hailo-8 does not run on 5.x, and a
Hailo-10H does not run on 4.x.

## Build

```
cargo build --release -p turbo --features hailo
```

`TURBO_HAILORT_ROOT` names HailoRT's prefix when it is not `/usr`
([hailo-10h.md](hailo-10h.md), Build). The device's `arch` is `hailo8`
or `hailo8l`, as HailoRT's identify reports it.

## A bundle

The bundle needs a `FORMAT_HEF` artifact whose `target` is the board's
architecture, compiled by Hailo's Dataflow Compiler 3.34.0 (the 3.x
generation pairs with HailoRT 4.x; 5.x compiles for the Hailo-10H). Three
recipes in `bundle/recipes/` carry one for each chip, `hef-hailo8-s128`
and `hef-hailo8l-s128`: `all-minilm-l6-v2.json`,
`bge-small-en-v1.5-hailo.json` and `bge-base-en-v1.5-hailo.json`.
[hailo.md](../hailo.md) has what each scores; BGE-base's two do not yet
pass the check against the reference vectors. The loader passes over an
artifact whose `target` is not the device's `arch`, and a bundle left with
none is refused (`TURBO_E_BUNDLE_NO_ARTIFACT`). The match is exact: a HEF
for `hailo8` does not load on a `hailo8l`, and the other way round.

`produced_by.container` names the compiler image, which is built locally
from `bundle/hailo/Dockerfile.hailo8` with the 3.34.0 wheel for Python
3.10. `scripts/setup/bundle-tool.sh --hailo` reports the wheel it finds in
`bundle/hailo/` and its generation.

## Conformance

```
# The full suite includes CPU conformance on the bundled fixtures.
env -u TURBO_TEST_REQUIRE_HAILO -u TURBO_TEST_DEVICE -u TURBO_TEST_BUNDLE \
    cargo test -p turbo --features hailo     # the listing test checks each board's arch against its PCI id

export TURBO_TEST_REQUIRE_HAILO=1
TURBO_TEST_BUNDLE=<bundle with a hailo8 HEF> TURBO_TEST_DEVICE=hailo \
    cargo test --release -p turbo --features hailo --test conformance -- --include-ignored --nocapture
```

## Tiers, environment and limits

The same as the Hailo-10H: MODEL and FASTEST compute in I8, EXACT is
refused, a frame holds one row of `fixed_seq` tokens, and longer texts need
`turbo_embed_options.max_tokens` set to cut them.

With HailoRT 4 loaded, the first call that finds a device sets
`HAILO_DISABLE_IDLE_OPT=1` in the process's environment, unless you have set
the variable. HailoRT 4 then waits for the frames of a pass, and a run of a
few rows loads the model's contexts once and not twice or more
([hailo.md](../hailo.md#rows-a-run)).

## Serving

`cargo build --release -p turbo-kserve --features hailo`, then
[../grpc.md](../grpc.md).
