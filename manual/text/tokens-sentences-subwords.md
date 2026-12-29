---
title: Tokens, sentences and subwords
summary: Line up the sentences, words and subwords of one paragraph.
time: 15 min
needs: task embed
---

# Tokens, sentences and subwords

How long is a paragraph? A reader counts 3 sentences. A search engine
counts 29 words. The model that turns it into a vector counts 51
subwords. Click **Run** to see where each one begins and ends.

```turbo run tokens
model: potion-base-8M
text: Mr. Phileas Fogg lived at No. 7, Saville Row. His new servant Passepartout carried the carpet bag with £20,000 in banknotes. The eighty-day journey began at 8.45 p.m.
caption: One paragraph with three rows under it: the 3 sentences, the 29 words and the 51 subwords the server split it into, each under the characters it covers.
image: figures/tokens-rows.webp
```

## One text, three rows

The picture is built like the second one in
[Views and offsets](../start/views-and-offsets.md). The top row is the
text, one character to a cell. It was written for this lesson, after
Jules Verne's *Around the World in Eighty Days*. Under it are the three
ways the server split it:

| Row | What one bar is | Who reads it |
|---|---|---|
| `sentences` | one sentence | people: a search result shows a sentence, and a chunk ends at one |
| `words` | one word | a search engine: it's what you type into a search box |
| `subwords` | a whole word or a part of one | a model: it's all a model can read |

Every bar is a span: the byte where it starts and the byte after its
last. All three rows are spans of the same text, so they line up, and
you can ask of any character which sentence, which word and which
subword it is in. Point at a word, or move through the words with the
arrow keys, and the line under the picture tells you about that word.

Splitting a text into words or subwords is called **tokenization**,
and what comes out are **tokens**. People use the name for both rows,
which causes a lot of confusion. The tokens of a search engine are
words. The bottom row shows the subwords that this model's tokenizer
returned. Later we'll see what it left out.

The three steps are separate. In the call under **Show the call** they
are three names in `steps`: `turbo-sentdetect:rules` finds the
sentences, `turbo-tokenize:uax29-untyped` finds the words and
`turbo:subwords` finds the subwords. Only the last one needs a model.

## Sentences: seven full stops, three endings

The paragraph has 7 full stops, and 3 sentences. A program that split
at every full stop would make `Mr.` a sentence. This is what the
server made of each one:

| The full stop after | Ends a sentence | Why |
|---|---|---|
| `Mr` | no | `Mr.` is a title, and a name follows it |
| `No` | no | `No.` is the short form of "number", and a number follows it |
| `Row` | yes | a space and a capital letter follow |
| `banknotes` | yes | a space and a capital letter follow |
| `8` | no | a digit follows it directly, so it is part of a number |
| `p` | no | it is inside `p.m.`, with a letter straight after it |
| `m` | yes | the text ends |

The server starts from the sentence rules of the Unicode standard,
which already know that `8.45` is one number. Then it looks for the
word before the full stop in its lists of abbreviations. The lists are
sorted by subject, into four kinds:

```rust source=analysis/sentdetect/src/inventory/mod.rs item=AbbreviationClass
/// The four kinds of abbreviation the bundled inventories hold.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AbbreviationClass {
    /// `etc.`, `vs.`, `e.g.`, `i.e.`, `fig.`, months, `a.m.`.
    General = 0,
    /// `Mr.`, `Mrs.`, `Dr.`, `Prof.`, `Sen.`, `Rep.`, `Gen.`.
    Titles = 1,
    /// `et al.`, `op. cit.`, `ib.`, `cf.`, `Ph.D.`, `vol.`, `no.`, `pp.`.
    Academic = 2,
    /// `Inc.`, `Corp.`, `Ltd.`, `Co.`, `v.`, `Sec.`, `Art.`, `No.`,
    /// `U.S.C.`, `Fed. Reg.`.
    LegalTechnical = 3,
}
```

Each abbreviation also has one of three rules for its full stop.
`Mr.` ends no sentence when a word follows. `No.` ends none when a
number follows, so `No. 7` stays together, and a sentence that ends in
the word "no" still ends. For an abbreviation that can close a
sentence, such as `p.m.`, it depends on what comes next: a small
letter means the sentence goes on, and a capital letter lets it end.
You'll try both at the end of this page.

A sentence's span leaves out the space after it. The first sentence
is bytes 0 to 45 and the second starts at byte 46.

## Words: what you type into a search box

The second row has 29 bars. Most of them are what you would expect:
letters with spaces around them. The rest show the rules, which are
the word rules of the same Unicode standard:

| In the text | Words | The rule |
|---|---|---|
| `eighty-day` | `eighty` and `day` | a hyphen splits a word in two |
| `£20,000` | `20,000` | a comma between two digits stays; a currency sign is left out |
| `8.45` | `8.45` | a full stop between two digits stays |
| `p.m.` | `p.m` | a full stop between two letters stays; the last one has no letter after it |
| `No. 7,` | `No` and `7` | punctuation at the end of a word is left out |

Spaces are left out too: the text has 166 characters, and the 29 words
cover 131 of them.

These are the words a search index stores. Somebody who types `day`
finds this paragraph, and somebody who types `20,000` finds it too.
The server also says which sentence each word is in, so a program can
go from a word to its sentence without comparing spans.

## Subwords: what the model reads

A model can't keep a row of numbers for every word of every language.
`potion-base-8M` has a **vocabulary** of 29,528 subwords instead. Each
one has a row of 256 numbers, and the vector of a text is an average of
the rows of its subwords. That is the whole model: 29,528 rows of 256
numbers are 7,559,168 numbers, the 8M of its name.

So before the model can read a text, its tokenizer has to split the
text into subwords from that vocabulary. 21 of the 29 words are in the
vocabulary whole, and each is one subword. The other 8 are split into
smaller ones:

| Word | Subwords | Their ids |
|---|---|---|
| `Phileas` | `Phil` `ea` `s` | 5322, 4249, 1021 |
| `Fogg` | `Fog` `g` | 8672, 1296 |
| `Saville` | `Sa` `ville` | 6848, 2083 |
| `Passepartout` | `Pass` `ep` `art` `out` | 2419, 12705, 7451, 4839 |
| `20,000` | `£2` `0` `,` `000` | 20859, 1698, 16, 1205 |
| `banknotes` | `bank` `notes` | 1930, 19570 |
| `8.45` | `8` `.` `45` | 28, 18, 2435 |
| `p.m` | `p` `.` `m` | 58, 18, 55 |

A name the model has never seen is not lost. `Passepartout` reaches it
as `Pass`, `ep`, `art` and `out`, four rows of its table. The **id**
of a subword is the number of its row, and the id is all the model
sees.

Three things in the third row are worth a second look.

- **Punctuation is read.** 7 of the 51 subwords are in no word: five
  full stops, a comma and a hyphen. Every full stop is the same
  subword, 18. With the 44 subwords that are in words, that makes 51.
- **Capital letters are not.** `the` and `The` both have the id 1002.
  This model's vocabulary is all in lower case, so its tokenizer turns
  the text into lower case before it looks anything up. A model like
  this is called **uncased**. A **cased** model would give the two
  words different ids.
- **A subword is not always inside one word.** `£2` starts before the
  word `20,000` does. The model's tokenizer split the text its own way,
  and the word step split it another way. The server lists a subword
  with the first word it touches. If it touches no word, it goes
  with the word before it, or with the first word if there is none
  before it. In `“Fogg”.` the opening quote and the full stop both
  go with Fogg. In `!!!` there's no word to give any of the three
  marks to.

This is what the server sends for one subword:

```proto source=server/proto/turbo_typed_annotations.proto item=SubwordAnnotation
message SubwordAnnotation
{
  int32 vocab_id = 1;
  optional uint32 token_index = 2;
  string surface = 3;
}
```

`vocab_id` is the id, `token_index` is the word it belongs to, counted
from 0 (absent when there are no words), and `surface` is the text under its span. The span itself
comes with it, as it does with a sentence and a word. In the model's
own vocabulary the subwords that continue a word are written `##ep`,
`##art` and `##out`. That is how **WordPiece** writes them, the kind of
tokenizer this model shares with BERT. The server gives you the text
they cover instead, so `surface` is always text you can find in what
you sent.

## Why the number of subwords matters

The table under the picture counts the words and subwords of each
sentence. Look at the third one. Eight words take fourteen subwords.

| sentence | bytes | words | subwords |
|---|---|---|---|
| 1 | 0..45 | 9 | 17 |
| 2 | 46..125 | 12 | 20 |
| 3 | 126..167 | 8 | 14 |
| all | 167 | 29 | 51 |

In [Chunking as an exact optimization](../chunking/exact-cuts.md) a
chunk may hold at most 64 tokens. Those tokens are these subwords. Ask
that lesson's chunker to split this paragraph with a budget of 20
tokens, and each sentence gets a chunk of its own, of 17, 20 and 14
tokens.

You can't work that number out from the words. The second sentence has
12 words and 20 subwords, and a paragraph full of names, numbers or
another language has more subwords for each word than this one.

## Optional: another model, another vocabulary

The subwords belong to the model. Another model has another
vocabulary, and it splits the same text in other places. This part
needs the second model of [Embeddings and similarity](../vectors/embeddings-and-similarity.md#optional-match-across-languages),
`potion-multilingual-128M`. That lesson says how to add it.

```turbo run tokens
model: potion-multilingual-128M
text: フォッグ氏は八十日間で世界を一周した。パスパルトゥーは彼の後を追った。
caption: Two Japanese sentences split into 24 words and into the 27 subwords of a model that learned Japanese.
image: figures/tokens-japanese.webp
```

The two sentences were written for this lesson. They say "Mr. Fogg went
round the world in eighty days. Passepartout followed him." There is no
space in them, and the server still finds both sentences, because `。` ends a sentence as a full
stop does. The second sentence starts at byte 57, the byte where the
first one ends.

The word row has 24 bars. A run of katakana, the script Japanese
writes foreign names in, is one word: `フォッグ` is Fogg and
`パスパルトゥー` is Passepartout. Every other character is a word of
its own, except the two `。`, which are no words. This step has no
dictionary, so it can't know that `世界`, "world", is one word of two
characters.

The model can. Its vocabulary has `世界` as one subword, and `八十`,
"eighty", and `一周`, "one lap". Its 27 subwords cover every word. A
subword over two words belongs to the first of them, so the table
under the picture lists `世界` on the line of `世` and repeats it in
brackets on the line of `界`. One of the 27 is `▁`, id 4, which this
model's vocabulary uses to say that a word starts here. It is drawn on
the first character together with the subword after it, which is why
the subword row has two bars there. Its span is that character, so the
table lists it as `フ 4`.

Now choose `potion-base-8M` in the **Model** menu under the text and
click **Run** again. The sentences and the words stay as they were,
because those steps use no model. The subword row has 19 bars, and 7
words have nothing under them:

| Word | What it is |
|---|---|
| `フォッグ` | Fogg |
| `界` | the second half of "world" |
| `周` | the second half of "one lap" |
| `パスパルトゥー` | Passepartout |
| `は` | the particle after his name |
| `彼` | "him" |
| `追` | the stem of "followed" |

This model learned English, and its vocabulary has few Japanese
subwords. A word that its tokenizer can't build from the vocabulary is
**out of vocabulary**. The whole word becomes one unknown token,
`[UNK]`, and this model drops it.

The order matters. When you ask Potion to make a vector with
`TRUNCATE_MODEL`, it first cuts long texts by character count. It
then keeps the first 512 tokens, including the unknown ones, and
only then drops `[UNK]`. So even a short bottom row doesn't tell
you whether the whole text fit.

The vocabulary does have `は`, and the first `は` of the text, after
`氏`, is read. The second one stands straight after the name. This
tokenizer breaks a text at spaces, at punctuation and around each
Chinese character, and it sees no break between the name and `は`,
which are both written in Japan's sound scripts. The two reach it as
one word, it can't build that word, and all of it is dropped.

So the vector this model makes for the two sentences is an average with
both travellers left out. You get no error and no warning. The picture
is how you find out: run a sample of your own text against the model
you plan to use, and look for words with nothing under them.

Run the paragraph at the top of the page with the second model as
well. `Passepartout` is `Passe`, `part` and `out` there, with the ids
98755, 17363 and 6054. An id means something only together with the
name of its model.

The subword row has 60 bars now, and every full stop and comma has
two. Before it splits a text, this model's tokenizer puts a space on
both sides of each punctuation mark, so the mark becomes a word of its
own: first `▁`, id 4, and then the mark itself. The subword after it
starts a word too. The space that was added is not in your text, so the
picture draws that subword, such as `45` in `8.45`, from the full stop
onwards.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example tokens -- \
    --model potion-base-8M \
    --text 'Mr. Phileas Fogg lived at No. 7, Saville Row. His new servant Passepartout carried the carpet bag with £20,000 in banknotes. The eighty-day journey began at 8.45 p.m.'
```

The [tokens program](../examples/tokens.rs) makes the call the page
makes and prints the three rows as two tables. A subword in no word is
listed with the word the server gave it to, so the full stop after
`Mr` is on the line of `Mr`:

```text
3 sentences, 29 words and 51 subwords in 167 bytes, with the tokenizer of potion-base-8M

sentence     bytes  words  subwords
       1     0..45      9        17
       2   46..125     12        20
       3  126..167      8        14

word  sentence     bytes  text          subwords
   1         1      0..2  Mr            Mr 1726, . 18
   2         1     4..11  Phileas       Phil 5322, ea 4249, s 1021
   3         1    12..16  Fogg          Fog 8672, g 1296
   4         1    17..22  lived         lived 1979
   5         1    23..25  at            at 1018
   6         1    26..28  No            No 1059, . 18
   7         1    30..31  7             7 27, , 16
   8         1    33..40  Saville       Sa 6848, ville 2083
   9         1    41..44  Row           Row 4222, . 18
  10         2    46..49  His           His 1016
  11         2    50..53  new           new 1053
  12         2    54..61  servant       servant 6953
  13         2    62..74  Passepartout  Pass 2419, ep 12705, art 7451, out 4839
  14         2    75..82  carried       carried 2350
  15         2    83..86  the           the 1002
  16         2    87..93  carpet        carpet 9141
  17         2    94..97  bag           bag 3530
  18         2   98..102  with          with 1013
  19         2  105..111  20,000        £2 20859, 0 1698, , 16, 000 1205
  20         2  112..114  in            in 1005
  21         2  115..124  banknotes     bank 1930, notes 19570, . 18
  22         3  126..129  The           The 1002
  23         3  130..136  eighty        eighty 11027, - 17
  24         3  137..140  day           day 1160
  25         3  141..148  journey       journey 3996
  26         3  149..154  began         began 1217
  27         3  155..157  at            at 1018
  28         3  158..162  8.45          8 28, . 18, 45 2435
  29         3  163..166  p.m           p 58, . 18, m 55, . 18
```

## Where to go next

Three things to try in the box at the top of the page:

1. Add ` on Wednesday.` after `p.m.` and run it. There are still 3
   sentences, because a small letter follows `p.m.` Then put
   ` The train was late.` there instead. Now there are 4: a capital
   letter follows, and `p.m.` is allowed to end its sentence.
2. Replace the text with `Fogg's well-known punctuality cost him nothing.`
   It has 7 words. `Fogg's` is one, because an apostrophe between two
   letters stays, and `well-known` is two.
3. Replace it with `Herr Fogg wettete z. B. 20.000 Pfund.` and look at
   the sentence row. The server splits after `z.`, in the middle of the
   German for "for example". Its sentence step uses the English lists
   for every text today. The library has lists for other languages,
   and [the reference page](../../docs/segmentation.md#rule-and-abbreviation-inventory-sentence-detection)
   says where they are.

The reference pages say more:

- [Segmentation](../../docs/segmentation.md) describes the sentence
  rules, the word rules and the other tokenizers the library has,
  among them dictionary tokenizers for Japanese and Chinese.
- [The tokenizer](../../docs/tokenizer.md) describes how a model's
  vocabulary is read and how a subword gets its span.
- [Static models](../../docs/static.md) describes how
  `potion-base-8M` makes a vector from its subwords, and what it does
  with a text that is all out of vocabulary.

The **Analyze** tab of the workbench highlights sentences, words,
subwords and much more in any text you paste into it.
