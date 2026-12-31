---
title: Relations and the entity graph
summary: Two sentences, five names, two arrows. Follow them and you know something that neither sentence says.
time: 15 min
needs: task open-span, task relation
---

# Relations and the entity graph

*Maya Chen founded Birch Labs in London. Birch Labs is based in Paris.*

In which city is the company that Maya Chen founded? You knew it before I
asked. You went from Maya to Birch Labs, from there to the next sentence,
and on to Paris. Neither sentence says it by itself.

Let's have the server make the same walk. **Run** needs two models,
GLiNER small v2.1 and GLiNER2 base v1. This page fetches neither, so check
the [terms](#setting-up) first, or step through the picture.

```turbo run relations
labels: founded, based in
text: Maya Chen founded Birch Labs in London. Birch Labs is based in Paris.
caption: From Maya Chen to Birch Labs and on to Paris, over two arrows from two sentences.
image: figures/relations.webp
```

## Names first, then arrows

The first model finds the names, as in
[Named entities three ways](three-ways.md). It gets five: one person, two
places and an organization that comes up twice. Each **mention** has a
number, starting at 0. After that step we know who is there and nothing
of what goes on between them.

The second model gets your labels, *founded* and *based in*. It takes two
names of one sentence at a time and asks whether a label fits, and which
way round. If it does, you get an arrow, called a **relation**. Read it as
a sentence: the arrow starts at the one that does it. *Maya Chen, founded,
Birch Labs.* The other way round it would be nonsense, and the model has
to know that.

Look at **London**. It stands right there in the first sentence and gets no
arrow. The model tried it and found neither label good enough.

## Two names, one company

The first arrow ends at mention 1. The second starts at mention 3. Both
say *Birch Labs*, but for the server they are two places in a text. If we
leave it at that, the walk ends before it starts.

So the page puts equal names in one row. The names and arrows together
are now a **graph**, and in a graph you can walk: Maya Chen, Birch Labs,
Paris. That's an answer nobody wrote down.

It's also a bet. Same name, same thing? There are plenty of people called
Maya Chen. If the next document has another one, the graph will give her
this company as well. The server keeps the numbers of the mentions, so you
can always go back and look.

## Make it fall over

Both arrows score 1.000. That looks like certainty. Let's test it.

**Say the opposite.** Change *founded* to *did not found* and leave the
labels as they are. I still got the *founded* arrow, with 0.968. The model
saw the two names and the word between them, and *not* didn't stop it.

**Take the second sentence away.** Now the text says only that Maya
founded the company in London. The arrow *based in* appears all the same,
from Birch Labs to London, with 1.000. A minute ago London had no arrow.

**Ask for something odd.** Try the labels `based in, left` on *Phileas Fogg
left London. Passepartout works for Phileas Fogg.* The first model takes
Passepartout for a place. The second one tells you, with 0.954, that he's
based in Phileas Fogg. (Anyone who has read the book may see its point.)

The second mistake began in the first model. Two models in a row don't
check each other. The second believes what it's told.

So treat a score as a way to sort the arrows, not as proof. Before you
trust them, take fifty of your own sentences and count how many arrows are
right.

## Show the call

`AnalyzeDocumentProgressive` runs `turbo-sentdetect:rules`,
`turbo-tokenize:uax29-untyped`, `turbo:subwords` and `turbo:gliner` to
find the names. It asks for person, organization and location, with a
cutoff of 0.5. Then `turbo:zero-shot-relations` tries your labels on the
mentions of each sentence. A name the first model missed can't get an
arrow.

Here is how the [Rust program](../examples/relations.rs)
asks for those relations. The two models each have their own
cutoff. This one applies to the arrows.

```rust source=manual/examples/relations.rs item=schema
pub fn schema(labels: &str) -> Result<OpenRelationSchema, String> {
    let names: Vec<_> = labels.split(',').map(str::trim).collect();
    if names.len() > 4 || names.iter().any(|s| s.is_empty()) {
        return Err("give one to four relation labels separated by commas".into());
    }
    let labels = names.into_iter().map(|name| OpenRelationLabel { name: name.into(), ..Default::default() }).collect();
    Ok(OpenRelationSchema { labels, threshold: Some(0.5), within_sentence: true })
}
```

`InspectDocumentGraph` reads the resulting graph. Each relation
indexes two mentions in the entity layer. Look up those mentions
before grouping names. The browser reads offsets in UTF-16
code units and the program reads UTF-8 bytes.

## Setting up

Use [the catalog](../../docs/zoo.md) to read the cards.

```sh
turbo-zoo show urchade-gliner-small-v2.1
turbo-zoo show microsoft-deberta-v3-small-tokenizer
turbo-zoo show fastino-gliner2-base-v1
```

Review the [training data terms](../../docs/licences.md)
before deciding whether to accept them and fetch the files.
These are local models. The page accepts no terms for you.

The GLiNER small weights and `gliner_config.json` go with
`config.json` and `spm.model` from the small DeBERTa tokenizer.
GLiNER2 also needs the separate [publisher tokenizer](https://huggingface.co/fastino/gliner2-base-v1/blob/f9634218e53580c56edf0de97ca1a7d3f1c2354e/tokenizer.json)
for the conversion used here. Pass it as `--upstream-tokenizer`.
Use the [GLiNER package instructions](../../docs/gliner.md)
and the [GLiNER2 conversion instructions](../../docs/gliner2-relations.md).
I used revision `4e091416cf7c3481db542c2a3d26156916f3a47f` of
the first model and `f9634218e53580c56edf0de97ca1a7d3f1c2354e`
of the second, with the latter's upstream tokenizer. With
the packages in `new-gliner-small` and `new-gliner2`, start
the workbench from the repository root.

```sh
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model name=gliner-small,bundle=new-gliner-small,device=cpu,sessions=1 \
  --model name=relations,bundle=new-gliner2,device=cpu,sessions=1
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/entities/relations`
and click **Run** above the passage.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example relations -- \
  --model gliner-small --relation-model relations \
  --labels 'founded, based in' \
  --text 'Maya Chen founded Birch Labs in London. Birch Labs is based in Paris.'
```

## Where to go next

1. Write a third sentence that takes the walk one step further, such as
   what Paris is the capital of. Which label do you need for it?
2. Write two sentences about two people with the same name. What does the
   graph make of them?
3. Take a sentence from your own mail and one label. Does the arrow point
   the way you'd read it?

See [named entities](three-ways.md), [analysis steps](../../docs/grpc-analysis.md)
and [the document graph](../graph/document-graph.md).
