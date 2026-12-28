---
title: Bundles, the zoo and licences
summary: Make a bundle yourself, then find out what the catalog can install for you.
time: 15 min, plus the downloads
needs: write RecordLicenceAcceptance, write InstallModel, write LoadBundle
---

# Bundles, the zoo and licences

Can you see a model before you have it? **Run** reads the
[catalog](#start-a-local-catalog). It downloads no model and
agrees to nothing.

```turbo run catalog
artifact: minishlab-potion-base-8m
caption: The catalog describes Potion even on a server with nothing installed.
image: figures/catalog-read.webp
```

Try `minishlab-potion-base-8m@1`. The `@1` asks for version 1.
The [catalog](../../docs/zoo.md#reference-forms-and-resolution) lists
the latest revision. If you ask for an older revision, the answer
above the list tells you whether that particular one is installed.

## Make one yourself

A **recipe** says where to get the files, which versions to
take and how to turn them into a **bundle** the server can
load. From the repository root, with Rust and Cargo installed
and two fresh folder names, try

```sh
cargo run -p turbo-bundle -- make minishlab/potion-base-8M upstream-potion my-potion
cargo run -p turbo-bundle -- verify my-potion
```

Look inside the two folders. The first has the files we fetched.
In `my-potion`, look for `manifest.json`. It names the tokenizer,
the weights and a reference for checking the model. This is a
[static model](../../docs/static.md#the-potion-models). The
builder can make its reference itself.

Read the catalog again. Did making those files put the model
on the installed list? The catalog checks its own store. It
doesn't go looking for directories you made elsewhere.

## What is the licence class?

Expand **All** under the result. Pick a row. The licence
belongs to the artifact itself. The class tells you how the
zoo handles it. Why have both?

Try `deepset-roberta-base-squad2`. Copy that id into the box
and run it. The model has a CC BY licence. The training data
includes SQuAD 2.0 with share-alike terms. The zoo takes
the most restrictive class it finds among the artifact and
its training sources.

```rust source=analysis/zoo/src/licence/kind.rs item=class_of
pub fn class_of(licences: impl IntoIterator<Item = Licence>) -> LicenceClass {
    licences.into_iter().map(Licence::class).max().unwrap_or(LicenceClass::Permissive)
}
```

Compare `CLASS_SHARE_ALIKE` there with `CLASS_PERMISSIVE`
for Potion. For `CLASS_LOCAL_ONLY`, keep the model local and
check its terms before you use it. The
[class table](../../docs/zoo.md#licence-classes) gives the
project rules for all the classes. Read the terms themselves
to see what they allow you to do.

## Start a local catalog

Use a separate server with a fresh catalog directory. Keep
both listeners on the loopback address. The workbench user
names the person making decisions here. Anyone who can use
this workbench can act under that name.

```sh
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --zoo --admin --catalog-dir my-zoo --workbench-user "$USER" \
  --workbench-allow /turbo.training.v1.TurboCatalogService/RecordLicenceAcceptance \
  --workbench-allow /turbo.training.v1.TurboCatalogService/InstallModel \
  --workbench-allow /turbo.result.v1.AnalysisService/LoadBundle
```

The [loading lesson](../start/loading-models.md) explains
the switches.

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/models/bundles-zoo-licences`
and click **Run** to read the catalog.

## Install a copy from the zoo

1. Follow **Open in the Models tab**. Click **Read the catalog**
   and filter by `minishlab-potion-base-8m`. This is the
   catalog id. The recipe above uses the publisher's name.
2. Choose **Install** on that card. Watch the progress as
   `InstallModel` streams updates. The catalog has a ready-made
   bundle for this entry. You don't need the recipe to install it.
3. Look under **Installed** and copy the directory. In the
   **Server** tab, give the name `potion-base-8M` and paste
   that directory into **Bundle path on the server**. Choose
   **Load**. The server opens the bundle with `LoadBundle`.
4. Check that name under **Bundles**. Now you can make
   [your first call](../start/first-call.md).

The other cards may have terms to read. Leave them alone
for this exercise. If you later decide to accept a set of
terms, the control on the card sends `RecordLicenceAcceptance`
for the workbench user. Installing is a separate action.

## Show the call

`ListModelCatalog` gives the rows. **Show the call** shows
`DescribeModel` for the id in the box. We check its id and
version against `ListInstalledModels`. A copy can stay
installed even after you stop serving it.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example catalog -- --artifact minishlab-potion-base-8m
```

## Where to go next

1. Read the catalog after the install. Which part changed?
2. Load the bundle you made in `my-potion` under a different
   name. How many entries for it do you see under **Installed**?
   How many names do you see under **Bundles**?

See [the bundle format](../../docs/bundle.md),
[licences](../../docs/licences.md) and
[the catalog calls](../../docs/grpc-catalog.md).
