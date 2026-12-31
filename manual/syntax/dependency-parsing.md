---
title: Dependency parsing
summary: Find out who did what to whom. Watch a model turn a sentence into a tree, learn to read the tree, and fill a table from a story.
time: 15 min
needs: step turbo-tagger:dependencies
---

# Dependency parsing

*The detective who followed Fogg arrested him.* Who did the arresting? The
word in front of *arrested* is *Fogg*, and he's the one who got caught.

To see how a program can tell, install the card **Dependencies** in
[Loading models](../start/loading-models.md). It's 574.0 MiB, and first you
agree to the licence of its training data. Then click **Run**.

```turbo run parse
text: The detective who followed Fogg arrested him in Liverpool.
caption: The sentence hangs from its verb, arrested, whose subject is the detective who followed Fogg and whose object is him.
image: figures/parse-detective.webp
```

If a **Model** menu appears, choose
`turbo-en-ewt-deps-modernbert-base-lora16-1`. It finds the subject of
*arrested*. It's *detective*, with three words between the two.

Now a harder pair. *The detective followed Fogg. Fogg followed the
detective.* The same four words tell two different stories.
A search for the words finds both sentences.
The small model from
[Embeddings and similarity](../vectors/embeddings-and-similarity.md),
which averages the vectors of the words, gives the pair 1.000, the
score of a text and its own copy. The words stayed the same when their
order changed.

To know who followed whom, a program has to find out how the words of a
sentence belong together. A model that does this is called a
**dependency parser**.

Use **Back** and **Step** to go through the picture at your own pace. On
a narrow screen, and for a long sentence, the words stand one to a line,
and the tree grows to the right.

## How to read the tree

Every arrow between two words is an **arc**. It starts at the **head**
and points at the word that belongs to it, the **dependent**. The label
on it is the **relation**, and it says what the dependent is to its head.
The arc from *arrested* to *detective* has the label `nsubj`, short for
*nominal subject*, so *detective* is the subject of *arrested*.

One word has no head. It is the **root** of the sentence, usually the
main verb, and the arrow labelled `root`, which starts at no word, points
at it. Every other word has exactly one head. Start at any word, go from
head to head, and you always end up at the root. That makes it a tree:
the whole sentence hangs from a single word.

These are the relations in this sentence:

| Relation | What the dependent is | In the sentence |
|---|---|---|
| `nsubj` | the subject | *detective* of *arrested*, *who* of *followed* |
| `obj` | the object | *him* of *arrested*, *Fogg* of *followed* |
| `obl` | a further detail, here the place | *Liverpool* of *arrested* |
| `case` | the preposition | *in* of *Liverpool* |
| `det` | the article | *The* of *detective* |
| `acl:relcl` | a clause that says which one | *followed* of *detective* |

The names come from
[Universal Dependencies](https://universaldependencies.org), a project
that describes the grammar of more than 200 languages with one set of
relations. A subject is `nsubj` in Finnish and in Japanese as well.

*In* hangs from *Liverpool*, although many grammars have it the other way
round. Universal Dependencies makes the words that carry the meaning the
heads, and hangs the small ones from them. That way the place is one arc
away from the verb, whatever the preposition is. The same rule decides
sentences with *is*: in *Fogg is a gentleman* the root is *gentleman*,
and *is* hangs from it.

## A word and everything under it

*Detective* is only half an answer. Which detective? Point at the word
in the picture, and a dashed box goes round everything that hangs under
it: *The detective who followed Fogg*. A word together with all the
words under it is a **phrase**, or in a program the word's **subtree**.
It takes you from the one word at the end of an arc to the words you
would say if someone asked you.

Try *Liverpool* too. Its phrase is *in Liverpool*, the answer to
"where?".

## Two sentences, two trees

These two begin with the same five words. Who has the telescope, and
what has the masts?

```turbo run parse
text: Fogg saw the ship with his telescope.
text: Fogg saw the ship with two masts.
caption: Two sentences that begin with the same five words: the telescope hangs from the verb saw, and the masts hang from the ship.
image: figures/parse-telescope.webp
```

You knew at once, although the two sentences have the same pattern:
*with*, a short word, a noun. Only the meaning of the nouns tells them
apart. Click the tab of the second sentence and compare the trees:

- *Telescope* hangs from *saw* as `obl`, because it says how he saw the
  ship, and the object of *saw* is *the ship*.
- *Masts* hangs from *ship* as `nmod`, a noun that describes another
  noun, so the object of *saw* is now *the ship with two masts*.

No list of rules covers every case like this one, so the model learned
from examples. A collection of sentences with their trees is called a
**treebank**. In the English Web Treebank people have corrected the head
and the relation of every word by hand, in blogs, newsgroups, emails,
reviews and answers to questions. The model was trained on 12,544 of its
sentences.

## From a story to a table

A verb with its subject and its object says who did what. The three
together are called a **subject-verb-object triple**. Here is Jules
Verne's *Around the World in Eighty Days*, retold in six sentences. Click
**Run** and watch their trees fill a table.

```turbo run triples
text: Phileas Fogg bet half his fortune on a trip around the world.
text: A detective took him for a bank robber and followed him.
text: In India, Passepartout rescued a young widow, Aouda.
text: The detective arrested Fogg in Liverpool.
text: The real robber had been caught by the police in Edinburgh.
text: Aouda married Fogg.
caption: Six sentences of a story become seven rows of a table with the columns who, did and what, and three of the rows say what the detective did.
image: figures/triples-story.webp
```

Each row comes from one verb. If the verb has an arc `nsubj` and an arc
`obj`, the phrase at the end of the first goes under **who** and the
phrase at the end of the second goes under **what**. Five of the seven
rows are made this way. The other two take one more step:

- *A detective took him for a bank robber and followed him.* *Followed*
  has no subject of its own, but the parser joins it to *took* with the
  relation `conj`, so the row gets the subject of *took*. A dashed
  outline marks it in the picture.
- *The real robber had been caught by the police.* The robber comes
  first, although he didn't catch anyone. The sentence is passive, and
  the parser has relations for that: `nsubj:pass` for the subject of a
  passive verb, and `obl:agent` for the one who did it, after *by*. In
  the table the two change places.

Now you can ask the text a question. What did the detective do? Look for
*detective* under **who**, and you have three rows.

A row says less than the sentence it came from. *In Liverpool* is gone,
and without *for a bank robber* the row *A detective, took, him* means
something else. A *not* is lost too. Put `Fogg did not rob the bank.` in
the box, and the row is *Fogg, rob, the bank*. You get the same kind of
row from `The detective thought that Fogg robbed the bank.` The trees
still have what the rows leave out: *not* hangs from *rob*, and *robbed*
hangs from *thought*. Look there before your program treats a row as a
fact. In *didn't* the *not* is part of the word, so look for that as
well.

Some verbs would need a step of their own.
`Fogg was given a medal by the queen.` makes the row *the queen, given,
Fogg*, and nobody who reads it would guess the medal.

Leave out *by the queen*. In *Fogg was given a medal.*, the parser
finds a subject and an object. But none of the three patterns gives
a row, because the sentence is passive and doesn't say who gave the
medal.

And *him* is still *him*. That it stands for Phileas Fogg is not in any
tree. Finding the name behind a pronoun is a step of its own, called
**coreference resolution**.

## How the parser decides

The parser gives a score to every pair of words: how well would this one
do as the head of that one? It also scores each word as the root. For the nine
words in the first picture, count eight possible heads and one way to
be the root for each word, 81 scores in all. That leaves out the full
stop. The [parser reads it too](../../docs/grpc-analysis.md) and
leaves it out of the tree you get back.

It isn't enough to take the best head for each word. Here is a sentence
of two words, *They won*, with scores that are made up to keep the sums
short:

| | Under *They* | Under *won* | As the root |
|---|---|---|---|
| *They* | | 5 | 1 |
| *won* | 4.5 | | 4 |

The best place for *They* is under *won*, and the best place for *won*
is under *They*. Take both, and the two words hang from each other and
there is no root.

So the parser looks for the best tree instead, the one with the highest
sum. With *won* as the root and *They* under it, the sum is 4 + 5 = 9.
The other way round it is 1 + 4.5 = 5.5. The first tree wins.

Two words can make two trees. Nine words can make 43,046,721, and for
twenty words the number has 25 digits. An algorithm from the 1960s,
Chu-Liu/Edmonds, finds the best one without trying them all. The picture
draws the short arcs first, but the parser finds them all together. When
the tree is there, the model picks the relation of each word, one of 51.

## Where it goes wrong

Read this one slowly:

```turbo run parse
text: The old man the boats.
caption: The parser takes the word man in "The old man the boats" for a noun, so the tree has that noun as its root and no verb.
image: figures/parse-old-man.webp
```

It is a correct sentence. The old are the people, and what they do is
man the boats. Nearly everyone trips over it, because *the old man* is
so much more common. Linguists call this a **garden-path sentence**. The
parser goes the same way: it takes *man* for the noun, makes it the root,
and finds no subject and no object.

Its everyday mistakes are smaller. Put
`Fogg paid the captain with the beard.` in the first example, and the
beard hangs from *paid*, as if Fogg had paid with it. Parsers are
compared by their **labelled attachment score** (LAS), the share of words
that get the right head and the right relation. On the test set of the
English Web Treebank this one gets 91 of 100, punctuation marks included.
A rule that never looks at the sentence, and attaches every word the way
it was attached most often in the training data, gets 33. Those are
averages over a test set. In a single sentence several mistakes can go
together, or the whole tree can be right.

There is always a tree with the highest sum, so the parser always gives
you one, and nothing in the answer says how sure it is. It was trained on
English only. Give it `El detective arrestó a Fogg en Liverpool.`, and
you get a tree all the same, but *detective* isn't the subject in it and
*Fogg* isn't the object. The server doesn't check the language, so find
it out before you parse. The library has
[a detector](../../docs/langdetect.md), but you train its model yourself.
And when people act on what is in your table, show them the sentence next
to the row.

## When to use a parser

Use one when the answer depends on how the words of a sentence belong
together. `Fogg bought the ship.` and `The ship was bought by Fogg.` give
two different trees, and the buyer and the purchase are the same in both.
In
`The screen is great but the battery died after two days.`, *screen* is
the subject of *great* and *battery* is the subject of *died*, so a
program that reads reviews knows which of the two the praise is about.

Other questions need less. To find the people and places in a text, use a
model for named entities. To find texts about a topic, search for words
or compare embeddings. Neither has to know which word hangs from which.

The parser runs a neural network over every sentence. Run the six
sentences of the story again and look beside **Run** for the time it
took. That includes the trip to the server and back.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [parse program](../examples/parse.rs) makes the same
call as the first example:

```sh
cargo run -p turbo-manual-examples --example parse -- \
    --model turbo-en-ewt-deps-modernbert-base-lora16-1 \
    --text 'The detective who followed Fogg arrested him in Liverpool.'
```

It prints the words in their order, each indented by its distance from
the root. In every sentence the count starts at 1:

```text
#  word          head           relation
1      The       detective (2)  det
2    detective   arrested (6)   nsubj
3        who     followed (4)   nsubj
4      followed  detective (2)  acl:relcl
5        Fogg    followed (4)   obj
6  arrested      none           root
7    him         arrested (6)   obj
8      in        Liverpool (9)  case
9    Liverpool   arrested (6)   obl
subject of arrested: The detective who followed Fogg
object of arrested: him
```

In the server's answer, every word has one of these:

```proto source=server/proto/turbo_typed_annotations.proto item=DependencyAnnotation
message DependencyAnnotation
{
  string tagset = 1;
  uint32 target_index = 2;
  optional uint32 head_index = 3;
  string relation = 4;
}
```

`target_index` is the word and `head_index` its head. Here the count
starts at 0 and runs through the whole text, so *detective* is word 1.
The root is the word that has no `head_index`, and `tagset` is the
model's name for its set of relations.

The [triples program](../examples/triples.rs) makes the table. It
describes what it is looking for as a pattern, and the library's
`DependencyMatcher` finds every place in the trees that fits. This is the
pattern for the passive:

```rust source=manual/examples/triples.rs item=PASSIVE
pub const PASSIVE: &str = r#"[
    {"RIGHT_ID": "verb", "RIGHT_ATTRS": {}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "what", "RIGHT_ATTRS": {"DEP": "nsubj:pass"}},
    {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "who", "RIGHT_ATTRS": {"DEP": "obl:agent"}}
]"#;
```

It names three words. The first can be any word and is called `verb`.
The other two are dependents of it (`>`), one with the relation
`nsubj:pass` and one with `obl:agent`. Run it on the story:

```sh
cargo run -p turbo-manual-examples --example triples -- \
    --model turbo-en-ewt-deps-modernbert-base-lora16-1 \
    --text 'Phileas Fogg bet half his fortune on a trip around the world. A detective took him for a bank robber and followed him. In India, Passepartout rescued a young widow, Aouda. The detective arrested Fogg in Liverpool. The real robber had been caught by the police in Edinburgh. Aouda married Fogg.'
```

```text
who            did       what                  pattern
Phileas Fogg   bet       half his fortune      active
A detective    took      him                   active
A detective    followed  him                   shared subject
Passepartout   rescued   a young widow, Aouda  active
The detective  arrested  Fogg                  active
the police     caught    The real robber       passive
Aouda          married   Fogg                  active
```

The patterns are written in spaCy's format, so you can bring your own.
spaCy's English models build their trees a little differently, though.
Some relations have older names: `obj` is `dobj`, and `nsubj:pass` is
`nsubjpass`. And a noun hangs from its preposition there. *By* hangs from
*caught* as `agent`, and *police* hangs from *by* as `pobj`, so a pattern
for the passive needs one more step.

## Where to go next

Try these in the story example:

- `The detective followed Fogg. Fogg followed the detective.` The two
  sentences from the top, and now they give you two different rows.
- `The police caught the robber. The robber was caught by the police.`
  Two orders of the words. Who caught whom stays the same.
- A few sentences about a book or a film you know. Which verbs give no
  row? A passive without *by* gives none, and neither does *decided to
  buy the ship*, because *buy* has no subject of its own.

[The document graph](../graph/document-graph.md) shows how sentences,
words and other annotations of a text are stored side by side.

For the details, [Dependency pattern matching](../../docs/dependency-matcher.md)
has all the operators a pattern can use,
[the analysis service](../../docs/grpc-analysis.md#bundle-head-steps)
lists the steps that run on a model, and
[Coreference](../../docs/coref.md) is about finding out who *him* is.
