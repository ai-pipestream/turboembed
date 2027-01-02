---
title: Relations and the entity graph
summary: Who founded the company? Ask for two kinds of arrows between the names in a story.
time: 15 min
needs: task open-span, task relation
---

# Relations and the entity graph

Try **Run** with GLiNER small v2.1 and GLiNER2 base v1.
Check the [terms](#setting-up) before getting either model.
This page fetches neither.

```turbo run relations
labels: founded, based in
text: Maya Chen founded Birch Labs in London. Birch Labs is based in Paris.
caption: Follow the arrows from Maya Chen to Birch Labs and from Birch Labs to Paris. London occurs in the first sentence too.
image: figures/relations.webp
```

## Read an arrow

Start with the first sentence. GLiNER marks a person, an
organization and a location. A dotted line means two names
appeared in the same sentence. It says nothing about which
person started which company.

Give the second model the labels “founded” and “based in”.
The arrow points from the subject to the object. Read it
as a sentence. **Maya Chen founded Birch Labs.** Where is
Birch Labs based? Check the second sentence against the
second arrow.

## Count the company twice

Read the numbers in brackets, starting at zero. The first
arrow ends at mention 1. The second starts at mention 3.
Both say “Birch Labs”. The picture puts them at one dot.
Point at the dot or use Tab to see both relations. On a phone
you can scroll the drawing sideways.

The list keeps every prediction. The drawing groups names and
combines repeated arrows with the same label and endpoints.
An arrow between two mentions at one dot is a loop. Two
companies might share a name, so check the mentions before
you follow a chain.

## Take a sentence away

Remove the second sentence. Where is the company based now?
All we know is where Maya started it. On my CPU the second
arrow now pointed to London, with a score that rounded to
1.000. That conclusion goes beyond the sentence.

Now change “founded” in the text to “did not found”.
Keep both labels. I still got the “founded” arrow, with a
score of 0.935. The model missed the negation. A high score
alone won't tell you whether to trust an arrow. These two
edits test this passage. They tell us little about how often
this happens in other writing.

## Show the call

`AnalyzeDocumentProgressive` runs `turbo-sentdetect:rules`,
`turbo-tokenize:uax29-untyped`, `turbo:subwords` and
`turbo:gliner` to find the names. It asks for person,
organization and location, with a cutoff of 0.5. Then
`turbo:zero-shot-relations` tries the labels you supplied
on mentions in the same sentence. If either mention is
missing, there's no pair to score.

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

1. Restore the text. Ask only for “founded”. Which names and
   which arrows stayed?
2. Try a sentence with no names. How can you tell whether there
   were names to pair?
3. Write two sentences that use the same name for two people.
   Where would the drawing lead you astray?

See [named entities](three-ways.md), [analysis steps](../../docs/grpc-analysis.md)
and [the document graph](../graph/document-graph.md).
