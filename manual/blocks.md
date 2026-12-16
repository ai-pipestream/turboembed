# Live blocks

A lesson places a Run button or an interactive figure with a fenced
block whose first line is `turbo run NAME` or `turbo figure NAME`. The
lines inside the block are `key: value` settings.

This table is the list of every block and the settings each one reads.
A lesson that names a block or a setting that is not here fails
`turbo-manual check`. A setting followed by `+` may be given more than
once.

| Block | Settings | What the reader gets |
|---|---|---|
| `run embed` | `model`, `text+` | Sends each `text` to `ModelInfer` on the served embedding model named by `model` (the first one served when it is left out) and shows the cosine between every pair of vectors. |

Every `run` block is also a Rust program, `examples/NAME.rs` beside
this file: `run embed` is `examples/embed.rs`. A lesson page shows the
program under the block, with the command that runs it.

Every block also takes two settings that are not listed per block:

- `caption`: one sentence that says what the block shows. It is the
  text under the block and what a screen reader reads.
- `image`: a picture under `manual/figures/` that stands in for the
  block wherever it cannot run, such as on GitHub. A block with an
  `image` needs a `caption`.

The format is described in [docs/manual.md](../docs/manual.md).
