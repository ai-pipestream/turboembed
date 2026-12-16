# The manual's run blocks as Rust programs

Every Run button in the [manual](../../manual/SUMMARY.md) makes one
gRPC call. Each of those calls is also a small Rust program here, so
what a lesson shows in the browser can be run from a terminal and
copied into a service of your own.

| Piece | Where | What it is |
|---|---|---|
| The programs | [`manual/examples/`](../../manual/examples) | One file per run block, named as the block is. They sit with the lessons, which show them |
| This crate | `examples/manual/` | Builds each program as an example, reads its settings from the command line, and tests it |

## Running one

Start a server as the lesson does, then run the block's program with
the block's settings. A lesson page prints this line under each block,
with the texts and the model you have set there:

```sh
cargo run -p turbo-manual-examples --example embed -- --text 'The cat sat on the mat.' --text 'A kitten rested on the rug.'
```

```text
potion-base-8M: 2 vectors of 256 numbers
1.000  0.400
0.400  1.000
```

Each setting of the block is one `--key value`, and a setting that may
repeat is given once per value. The quotes are for a POSIX shell (sh,
bash, zsh): another shell needs its own. The programs call
`http://127.0.0.1:8081`, where the lessons start their server. Name
another with `--server URL`.

A program that fails prints why, with every cause, and exits with
status 1. A setting its block does not have is such a failure, named
before any call is made: `--modle is not a setting of this block: it
takes --model, --text, --server`. A line it cannot read as settings
exits with status 2.

## What a program looks like

[`manual/examples/embed.rs`](../../manual/examples/embed.rs) is the
whole of `run embed`: it builds a `ModelInferRequest` with the generated
stubs from `turbo-client`, sends it, and prints the cosine between every
pair of vectors. Nothing is wrapped: the request you read is the
request that is sent. It reads the vectors as four-byte floats (`FP32`)
and refuses an answer in another datatype. A text with nothing in it to
embed may come back as zeros, and its cosine with any vector prints as
0.000, as the lesson's page draws it.

## Tests

```sh
cargo test -p turbo-manual-examples
```

starts a `turbo-kserve` in the process with the repository's small test
model, runs each program's call against it, and holds what the program
prints against the same vectors fetched through the client library. It
also holds the programs to `manual/blocks.md`: every run block has a
program and a build target, every program is some run block's, and a
program takes its block's settings and refuses any other. On
Unix it hands a block's command to a real shell and checks that the
program receives the block's settings unchanged.

How to add a program with a new run block is in
[docs/manual.md](../../docs/manual.md), Adding a run block or a figure.
