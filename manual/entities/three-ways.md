---
title: Named entities three ways
summary: Rules, a tagger and a model you can give your own words to. One of them finds the vehicle Fogg bought in Bombay.
time: 12 min
---

# Named entities three ways

Phileas Fogg buys an elephant. Who, where, when and how much? Count what
you'd want a program to find in the text below. Then click **Run** and see
how three programs do.

```turbo run entities
method: all
labels: person, city, date, price
text: Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.
caption: The rules see dates and money, the tagger sees one person, and the model with your labels finds the most.
image: figures/entities-ways.webp
```

A stretch of text with a label on it is called a **mention**, and what it
names is an **entity**. You need no model for the first way. For the other
two you need one each, and without them their lines stay empty. The
picture shows what I got.

## Rules know what a date looks like

A month, a day, a year: you can write down what a date looks like, and
what a sum of money looks like, and that's what the first program does. It
finds *October 2, 1872* and *£2,000*, with the pound sign. It's fast, and
when it's wrong you can find out why.

Now write down what a *person* looks like. A capital letter? *London* has
one too, and so does *October*. Rules stop where the spelling stops
helping.

## A tagger has a fixed list

A **tagger** has seen texts in which people marked the names, and learned
to do the same. It gives every word a tag, such as *a person's name starts
here* or *it goes on here*. What it can mark was fixed when it was
trained.

Ours is a small part, called a **head**, on top of the English MiniLM
model. It was trained on [WNUT-17](../../trainer/recipes/wnut17.md), which
is mostly posts from the web. It finds *Phileas Fogg* and nothing else.
It has a tag for places and still walks past *London* and *Bombay*. The
date is another matter: there is no tag for dates on its list, so it isn't
even trying.

A miss and a missing label look the same in the output. When you compare
two programs, look at their lists first.

## A model that takes your words

The third program gets the text and your labels together. Nobody trained
it for these four in particular. It reads the word *price* as it reads the
text, and looks for a stretch that goes with it. That's called an
**open-label** model, and this one is GLiNER.

It finds both cities, the date and Fogg. For the price it marks *2,000*
and leaves out the pound sign. Is that wrong? It depends on what you do
next. If you want to convert the sum, you need the sign, as
[the money lesson](../values/currencies.md) shows. Two programs can agree
on what they found and still not agree on where it ends.

The fun is in the labels. Here is only this model, with a box for them.
What do you think it does with *vehicle*?

```turbo run entities
method: open
labels: person, vehicle, price
text: Phileas Fogg left London on October 2, 1872. In Bombay, Fogg paid £2,000 for an elephant.
caption: Asked for a vehicle, the model marks the elephant.
image: figures/entities-open.webp
```

It marks the elephant. If you know the book, you'll find that hard to
argue with: the railway had stopped, and Fogg bought the animal to ride
on. Put `animal` in the box too and see which label wins.

Try a few of your own. Nothing is trained, so a new label costs you one
run.

## Who paid for the elephant?

Did you notice the last frame? *Fogg* stands in the second sentence, all
by himself, and nobody marks him. Three programs out of three. You read
the first sentence, and you know who he is. They read *Fogg paid* and see
a word.

Take *Phileas* out of the first sentence and run the first block again.
Now the model with your labels marks *Fogg* both times. I'd have expected
the full name to help.

A mark also comes with a score, and we ask for at least 0.5. That's a
cutoff that suits this model. It's no promise that the mark is right.
And no mark says that Fogg *left* London or arrived there. For that you
need the verb, which is the subject of
[Dependency parsing](../syntax/dependency-parsing.md), or arrows between
the names, as in [Relations](relations.md).

## Show the call

All three are steps of the same call, `AnalyzeDocumentProgressive`. Each
run of the first block makes it three times.

| way | steps after sentences and words | needs |
| --- | --- | --- |
| rules | `turbo-namefind:rule-entities` | nothing |
| tagger | `turbo-tagger:entities` | a model with a head for it |
| your labels | `turbo:subwords`, `turbo:gliner` | a GLiNER package |

They return the same kind of annotation, so your program can swap one for
another. Look for `kind`, the label, and `token_start` and `token_end`,
the range of words.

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

From a terminal, the rules alone need no model at all.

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

## Setting up

The tagger is the one you train in
[Checking named entities three ways](../../docs/manual.md#checking-named-entities-three-ways).
Load it as `wnut17-minilm`.

For the label model, look at GLiNER small v2.1 in
[how to load a GLiNER package](../../docs/gliner.md). Check its terms and
those of its training data before you accept them and fetch the package.
This page downloads no model and accepts no terms.

## Where to go next

1. Take two sentences from your own mail. Which labels would you want?
   Write them down first, and only then run them.
2. Ask for `thing`. How much do you get? What does that tell you about
   choosing a label?
3. Spell a date in a way the rules might not know. Does the model with
   your labels still find it?

See [the steps and the models they need](../../docs/grpc-analysis.md) and
[named entities in a graph](relations.md).
