---
title: Bundles, the zoo and licences
summary: One model has the friendliest licence there is and stands on the strictest shelf. Find out who put it there.
time: 15 min, plus the downloads
needs: write RecordLicenceAcceptance, write InstallModel, write LoadBundle
---

# Bundles, the zoo and licences

Where do models come from, and what are you allowed to do with one once
you have it? Click **Run**. It only reads the
[catalog](#start-a-local-catalog). It fetches no model and agrees to
nothing.

```turbo run catalog
artifact: minishlab-potion-base-8m
caption: Potion stands on the permissive shelf. The catalog lists it whether or not you have it.
image: figures/catalog-read.webp
```

## Three shelves

The **zoo** is TurboEmbed's list of models, word lists and data it knows
how to fetch. Each tile is one of them. The shelves are **licence
classes**: what you have to do before you fetch something, and whether it
may be passed on afterwards. Point at a shelf to read what it asks.

Potion is the model from [your first call](../start/first-call.md). Its
own licence is MIT and its training text came under ODC-By, which asks for
credit. Both are fine with being passed on, so it's on the top shelf.

Now one that isn't so simple. `urchade-gliner-small-v2.1` is the model
that finds [names with your labels](../entities/three-ways.md). It's
published under Apache-2.0, about as friendly as a licence gets. Which
shelf would you put it on?

```turbo run catalog
artifact: urchade-gliner-small-v2.1
caption: The model's own licence is Apache-2.0. One of its training sources puts it on the strictest shelf.
image: figures/catalog-gliner.webp
```

It's on the last one. Look at the licences in the picture. Among the
training data is The Pile, which isn't under any open licence as a whole.
The people who made the model picked Apache-2.0 for their work, and the
catalog still tells you what went in.

The rule fits in one line. Take the class of the artifact and the class of
everything it was trained on, and keep the strictest.

```rust source=analysis/zoo/src/licence/kind.rs item=class_of
pub fn class_of(licences: impl IntoIterator<Item = Licence>) -> LicenceClass {
    licences.into_iter().map(Licence::class).max().unwrap_or(LicenceClass::Permissive)
}
```

A class isn't legal advice, and it isn't the licence. It says how the zoo
treats an entry. The [class table](../../docs/zoo.md#licence-classes) has
the rule for each, and the terms themselves are linked on the model's card
in the **Models** tab.

## Listed, installed, loaded

The last frame has three boxes, and they're easy to mix up.

- **Listed** means that the catalog knows where to get it.
- **Installed** means that its files are in the catalog's own folder.
- **Loaded** means that the server has it in memory and answers with it.

You can have any mix of the last two. If you started the workbench with
`--learn`, Potion is loaded and yet not installed: the server took it from
another folder, and the catalog doesn't go looking for it. And a model you
install stays on the disk after you stop using it.

Try `minishlab-potion-base-8m@1` in the first block. The part after the
`@` asks for a version. Without it you get the
[latest one](../../docs/zoo.md#reference-forms-and-resolution).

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

This one downloads about 31 MB.

1. Follow **Open in the Models tab** under the first block. Click **Read
   the catalog** and filter by `minishlab-potion-base-8m`.
2. Choose **Install** on that card and watch the files arrive.
3. Come back here and run the first block again. *Installed* now says yes.
   What does *loaded* say?
4. To load it, look under **Installed** in the Models tab and copy the
   directory. In the **Server** tab, give the name `potion-base-8M`, paste
   the directory into **Bundle path on the server** and choose **Load**.

Now all three say yes, and you can make
[your first call](../start/first-call.md) with it.

Other cards may have terms to read, and an **Accept** button of their own.
Leave those alone for now. Accepting is a decision, and it's yours.
Installing something is a separate step after it.

## Make a bundle yourself

What did you just download? A **bundle**: a folder with the weights, the
tokenizer, and a file called `manifest.json` that says what they are and
how to load them. You can make the same thing from the publisher's
original files. That's what a **recipe** is for. From the repository root,
with Rust and Cargo and two folder names that don't exist yet, run

```sh
cargo run -p turbo-bundle -- make minishlab/potion-base-8M upstream-potion my-potion
cargo run -p turbo-bundle -- verify my-potion
```

`upstream-potion` has the files as the publisher made them. In `my-potion`
open `manifest.json` and look for the tokenizer, the weights and the
**reference**. The reference holds a few answers that the model has to
reproduce, and `verify` checks that it does.

Did this put the model on the installed list? Run the first block and see.
The catalog only counts what's in its own folder.

## Show the call

Each run is three reads. `ListModelCatalog` gives the tiles,
`DescribeModel` the entry you named, and `ListInstalledModels` what's in
the folder. Installing uses `InstallModel`, accepting uses
`RecordLicenceAcceptance`, and loading uses `LoadBundle`. This page calls
none of those three.

From a terminal:

```sh
cargo run -p turbo-manual-examples --example catalog -- --artifact minishlab-potion-base-8m
```

## Where to go next

1. Open **All 54 entries** and pick one with a permissive licence and a
   class that isn't. Run it. Which source is to blame?
2. Think of a model you use at work. Do you know what it was trained on?
   Where would you look?
3. Load `my-potion` under a second name. How many entries do you see under
   **Installed**, and how many names under **Bundles**?

See [the bundle format](../../docs/bundle.md),
[licences](../../docs/licences.md) and
[the catalog calls](../../docs/grpc-catalog.md).
