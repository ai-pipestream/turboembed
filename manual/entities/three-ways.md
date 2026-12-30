---
title: Named entities three ways
summary: Compare the names, dates and prices three programs find in two sentences.
time: 10 min
---

# Named entities three ways

Which words name a person? Which say how much he paid?
Click **Run** to see what a set of rules finds.

```turbo run entities
method: rules
text: Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.
caption: The rules mark the date of departure and the price of the elephant.
image: figures/entities-rules.png
```

## A rule knows what a date looks like

The rules find *October 2, 1872* and *£2,000*. Pick either mark to
read its label. The rule for money took the pound sign with the number.
Would you have included it? Before comparing two answers, decide where
you want a name or an amount to begin and end.

A stretch of text with a label is a **mention**. The two sentences
mention Fogg twice. Neither mention is marked. These rules look for
dates, times, money and percentages. There is no rule here for people.

A dot below the text stands for a name or a value. The more often it
appears with the same label, the larger the dot. A dotted line joins
two that occur in the same sentence. Here there is no line. Try moving
the date to the second sentence and run the block again.

## A model with a fixed list of labels

A **tagger** gives each word a tag. One tag can say that a person's name
starts here, another that it continues here. The list is fixed when the
model is trained.

This button needs a loaded model with the step `turbo-tagger:entities`.
The picture uses a tagger trained on [WNUT-17](../../trainer/recipes/wnut17.md)
with the English MiniLM model. The tagger is a small part added to
the model, called a **head**. You can [make this one
locally](../../docs/manual.md#checking-named-entities-three-ways).
If a **Model** menu appears, choose `wnut17-minilm` to follow along.

```turbo run entities
method: head
text: Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.
caption: The WNUT-17 tagger marks Phileas Fogg as a person and misses Fogg on his own.
image: figures/entities-head.png
```

The tagger finds *Phileas Fogg*. It misses *Fogg* in the next sentence.
It also misses *London* and *Bombay*, though it has a tag for places.
That is a different sort of miss from the date and price. There are no
tags for those in its list.

## Give the model the labels

What if you want a city instead of any place? An **open-label** model
takes the names of the things to find with the text. Look at the labels
in the box before you click **Run**.

This button needs a loaded GLiNER package. Choose GLiNER small v2.1
if you have a choice. Check its terms and those
of its training data before accepting them and fetching the package.
This page downloads no model and accepts no terms. If the model is
missing, the picture stays in place.

```turbo run entities
method: open
labels: person, city, date, price
text: Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.
caption: GLiNER small v2.1 finds both cities, the date, the full name and the digits of the price.
image: figures/entities-open.png
```

With GLiNER small v2.1, *London* and *Bombay* are cities. *Phileas
Fogg* is a person. Both models missed the second *Fogg*. The price is
*2,000*. The pound sign is outside the mark. If you mean to convert the
price, keep the sign too, as [the money lesson](../values/currencies.md)
does.

The line between *Phileas Fogg* and *London* says only that they occur
together. It cannot tell you whether Fogg arrived in London or left it.
For that you need the verb and how the words go together, the subject
of [Dependency parsing](../syntax/dependency-parsing.md).

## Make the call

Each button sends the two sentences to `AnalyzeDocumentProgressive`.
The first two steps find sentences and words. Then the first button
asks for `turbo-namefind:rule-entities`, the second for
`turbo-tagger:entities`. The third asks for `turbo:subwords` and
`turbo:gliner` with the labels you give it and a score threshold of 0.5.
That threshold is a cutoff for this model. A mark is no guarantee that
the answer is right.

The three calls return the same kind of annotation. Look for `kind`,
the label, and `token_start` and `token_end`, the range of words.

```proto source=server/proto/turbo_typed_annotations.proto item=EntityAnnotation
message EntityAnnotation
{
  string tagset = 1;
  string kind = 2;
  uint32 token_start = 3;
  uint32 token_end = 4;
  string canonical = 5;
  optional string kb_id = 6;
  repeated EntityVote votes = 7;
  optional string iri = 8;
  optional string scheme = 9;
  // The ISO 3166-1 alpha-2 code of the country an entity of
  // turbo-geo:countries names: that of a country ("Australia"), a region
  // ("Queensland") or a nationality word ("Australian"). Unset for a city,
  // whose country is in the turbo:locations layer.
  optional string country_code = 10;
}
```

In **Show the call** you can copy the command for any block that runs.
Here is the first one with the server on its usual port.

```sh
cargo run -p turbo-manual-examples --example entities -- \
    --method rules \
    --text 'Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.'
```

```text
turbo-namefind:rule-entities (UTF-8 bytes)
28..43  date  October 2, 1872
66..73  money  £2,000
```

The program prints the span of each mention in bytes, starting at
zero and stopping just before the second number. The price takes seven
bytes for six characters because *£* takes two. See
[Views and offsets](../start/views-and-offsets.md).

## Try it

- Put *Fogg* in place of *Phileas Fogg* in each box. Which mentions
  does each method miss now?
- In the last box replace *price* with *animal*. Does the elephant
  get a mark? Do any other marks change?
- Read [the steps and the models they need](../../docs/grpc-analysis.md)
  and [how to load a GLiNER package](../../docs/gliner.md).
