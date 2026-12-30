---
title: Normalization in depth
summary: Put a text through four normalization steps, see which searches each one fixes, and map what you find back to the text you sent.
time: 15 min
---

# Normalization in depth

Detective Fix has found his man in Suez, and he telegraphs London for a
warrant. His telegram is in the box below. Its last word is `détective`,
although the box spells out the accent as `\u{301}`. Search the telegram
for `détective` and you get nothing. Click **Run** to see why, and what
fixes it.

You need a workbench.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. This lesson needs no model.

```turbo run normalize
text: Suez a\u{300} Londres. Rowan, directeur police, adminis\u{AD}tration centrale, Scotland place.
text: Je \u{FB01}le voleur de Banque, Phileas\u{A0}Fogg. Envoyez sans retard mandat \u{200B}
text: d'arrestation a\u{300} Bombay (Inde anglaise). Fix, de\u{301}tective.
query: administration
query: détective
query: file
query: Phileas Fogg
query: mandat d'arrestation
query: londres
step: turbo:normalize:invisible
step: turbo:normalize:nfkc
step: turbo:normalize:whitespace
step: turbo:normalize:case-fold
caption: A telegram goes through four normalization steps, and each step lets a search find more of the six queries in it.
image: figures/normalize-telegram.webp
```

Use **Back** and **Step** to go through the picture at your own pace, or
click one of the dots above the text. The first dot is the text you
sent, and each of the others is the text after one more step. The grey
labels stand for characters you can't make out on a screen: `SHY` is a
soft hyphen, `NBSP` a no-break space, `ZWSP` a zero width space and `LF`
a line break. A space next to one of them is drawn as `·`, and a dotted
circle shows an accent that is a character of its own. Point at a query
or at a marked place, and the line under the picture says which bytes it
is. Below that, the first table has the place of every query after every
step, and the second one lists all 21 changes.

## Why the search finds nothing

Jules Verne wrote *Around the World in Eighty Days* in French, and this
is the telegram from chapter 5 of [the original](https://www.gutenberg.org/ebooks/800).
In our translation it says:

> Suez to London. Rowan, commissioner of police, central office,
> Scotland Yard. I am following the bank robber, Phileas Fogg. Send a
> warrant of arrest to Bombay (British India) without delay. Fix,
> detective.

For this lesson, some of its characters were swapped for others that
look the same, and two that draw nothing were added. The same thing
happens by accident every day, in PDF files, web pages, e-books and word
processors. On a screen the text looks right. A search compares bytes,
and some of the bytes have changed:

| You search for | The telegram has | Where you meet this |
|---|---|---|
| `administration` | a soft hyphen (U+00AD) after `adminis`. It draws nothing unless the word is split there at the end of a line. | web pages, e-books |
| `détective` | an `e` and then a combining accent (U+0301): two characters for one letter | file names on a Mac, some PDFs |
| `file` (French for "I am following") | `ﬁ` (U+FB01), one character for two letters | PDFs |
| `Phileas Fogg` | a no-break space (U+00A0) between the two names | web pages, word processors |
| `mandat d'arrestation` | a space, a zero width space (U+200B) and a line break | text that was wrapped or pasted |
| `londres` | a capital `L`, which Verne wrote himself | everywhere |

Take `détective`. In your query the `é` is two bytes long. In the
telegram it is three, one for the `e` and two for the accent. The bytes
differ, so there is no match, and the other five searches fail the same
way.

## Four steps fix it

**Text normalization** rewrites a text so that the different ways of
writing a word get the same bytes. The server does it in steps. Each
step reads the text the step before it made, and makes a new one. The
text you sent is the first **view**, every step adds another, and each
change a step makes is an **edit**.

| Step | What it does | Edits | Bytes of text | Queries found |
|---|---|---|---|---|
| | the text you sent | | 218 | 0 |
| `turbo:normalize:invisible` | deletes the soft hyphen, the zero width space and 24 other characters that draw nothing. It keeps the joiners that Persian, Hindi and many emoji need (U+200C and U+200D). | 2 | 213 | 1 |
| `turbo:normalize:nfkc` | writes a letter and its accent as one character, `ﬁ` as `fi`, and the no-break space as a space | 5 | 208 | 4 |
| `turbo:normalize:whitespace` | turns a run of spaces, or a line break, into one space, and a blank line into one line break. It deletes the spaces at the two ends. | 2 | 207 | 5 |
| `turbo:normalize:case-fold` | turns the telegram's capital letters into lower case | 12 | 207 | 6 |

The bytes add up: a soft hyphen takes two and a zero width space three,
so the first step leaves 5 fewer. The last one changes 12 letters and no
length, since `S` is one byte and so is `s`.

NFKC is one of the four normalization forms of the Unicode standard, and
other text tools know it by the same name. The C stands for composition:
an `e` and its accent are joined into one `é`. The K stands for
compatibility, which is what turns `ﬁ` into `fi`.

## Normalize the query too

After the last step the telegram says `phileas fogg`, in lower case.
Your query is `Phileas Fogg`, and it is still found. That works because
the query went through the same four steps, in a separate call.
The page starts seven calls together, one for the telegram and one
for each of the six queries. The time above the picture is how long
you waited for the whole set. **Show the call** shows the telegram.

Now set **Queries** to **Leave them as typed** and click **Run**.
`Phileas Fogg` is found after `nfkc` and lost again after `case-fold`,
so the last view has 5 of the 6. Set **Queries** back to **Normalize
them too** before you go on.

In a query, `\u{A}` stands for a line break. The picture writes
a double space as `\u{20}\u{20}` so you can tell it from a single
space.

Queries that miss a step are a common bug in search systems. One program
normalizes the documents, another one normalizes the queries, and one
day somebody adds a step to only one of them. Nothing fails. The search
just finds less. So keep the list of steps in one place and use it for
both, and when you change the list, index your documents again.

## Show the text you sent

A normalized text is good for searching, but you wouldn't show it to
anyone. Show the text you sent, and mark in it what the search found.
The edits make that possible. The server's answer has every one of them,
so a place in the last view can be mapped back, step by step. The last
frame of the picture does that:

| Query | In the last view | In the text you sent |
|---|---|---|
| `administration` | 42..56, 14 bytes | 43..59, 16 bytes |
| `détective` | 196..206, 10 bytes | 206..217, 11 bytes |
| `mandat d'arrestation` | 143..163, 20 bytes | 148..172, 24 bytes |

`43..59` means from byte 43 up to byte 59, not counting byte 59. The
soft hyphen, the combining accent and the line break are all back.
[Views and offsets](../start/views-and-offsets.md#map-a-word-back-to-your-text)
shows how the mapping works.

Two finds can take you back to the same letter. Try the text `🦉ß`
with just `s` in the query box. The owl takes four bytes. The last
step writes `ß` as `ss`, so the search finds `s` at both `4..5` and
`5..6`. Each points back to the same `4..6` in the text you sent.
The table shows the first match and `+1` for the other. Click
**The lesson's own** above both boxes to restore the telegram and
its queries.

The range in the original covers the match. It can include more.
For instance, `nfkc` rewrites the fullwidth letters `ＡＢ` as `AB`
in one edit. Look for `a` after the four steps and the match is
`0..1`, but it maps back to the whole edit, `0..6`. Keep that in
mind if you plan to replace the text you found.

## The order matters

In the box with the steps, move `turbo:normalize:whitespace` to the top
and click **Run**. Now `mandat d'arrestation` is never found. When the
whitespace step ran, the zero width space still stood between the space
and the line break, so the step left a space on each side of it. Then
`invisible` deleted the character in the middle, and two spaces stayed
where your query has one.

So delete the invisible characters first and tidy up the spaces later.
Click **The lesson's own** above the box to put the steps back.

There is also one step that does the first three for you.
`turbo:normalize`, with nothing after it, deletes the invisible
characters, then does what `nfkc` does, then tidies up the spaces. It
keeps your line breaks, though, so here it would miss
`mandat d'arrestation`. Adding `turbo:normalize:whitespace` after it
finds the phrase, but it costs you the paragraphs: `turbo:normalize` has
already made one line break of every blank line, and the second step
makes a space of that. For a text with wrapped lines and paragraphs,
name the three steps yourself.

## How much is too much?

Each step makes texts equal that weren't equal before. That's its job,
but it can go too far. Here are eight pairs of words and three steps
that change characters. Click **Run** to see which step, if any, makes
the two words of a pair equal.

```turbo run pairs
pair: Việt Nam | Vie\u{323}\u{302}t Nam
pair: ８０日間 | 80日間
pair: 10² | 102
pair: Straße | STRASSE
pair: φως | ΦΩΣ
pair: İSTANBUL | istanbul
pair: résumé | resume
pair: l’Inde | l'Inde
step: turbo:normalize:nfc
step: turbo:normalize:nfkc
step: turbo:normalize:case-fold
caption: Eight pairs of words go through three normalization steps: five pairs become equal, and three never do.
image: figures/normalize-pairs.webp
```

- **`turbo:normalize:nfc`** is another of the four Unicode forms. It
  writes a letter and its accents as one character wherever Unicode has
  one, so the two spellings of `Việt Nam` become equal, and nobody can
  see a difference on the screen. NFC is safe for a text that you keep
  or show.
- **`turbo:normalize:nfkc`** does the same, and it also replaces
  **compatibility characters**, which Unicode treats as other forms of
  characters it already has. The fullwidth digits in `８０日間`,
  Japanese for "80 days", are a form of `80`, so a search for either
  spelling finds both. But `²` counts as a form of `2`, so `10²` becomes
  `102`, and those are different numbers. Use NFKC for the text you
  search in, and keep the original.
- **`turbo:normalize:case-fold`** does more than lower case. The German
  `ß` becomes `ss`, so `Straße` and `STRASSE` are equal. The Greek `ς`,
  an `s` that only stands at the end of a word, becomes the ordinary
  `σ`, and so `φως` ("light") is found in capitals, as `ΦΩΣ`, too.

Three pairs never become equal. `İSTANBUL` is `istanbul` in Turkish
capitals, which keep the dot of the `i`. Case folding has one rule for
all languages, and it turns that `İ` into an `i` followed by a combining
dot (U+0307). You can hardly see the dot, but the word is 10 bytes long
with it, and `istanbul` has 8.

`résumé` and `resume` stay different too, and so do the curly and the
straight apostrophe in `l’Inde`: none of these steps removes an accent
or straightens a quote. The TurboEmbed library can do both
([Text normalizers](../../docs/normalizers.md)), but the server has no
step for either.

## Which steps should you use?

| You want to | Use |
|---|---|
| keep a text, or show it | `turbo:normalize:nfc`, or no step at all |
| find words and phrases in it | the four steps of this lesson, on the text and on the queries |
| do that in a text where `10²` must not become `102` | the same, with `turbo:normalize:nfc` in place of `turbo:normalize:nfkc` |
| make embeddings of it | start with the text the model expects. Check how its tokenizer treats spaces, accents and case before adding steps. Some models read `Fix` and `fix` as different words. |
| also find places, dates or amounts of money in it | the four steps, and after them, in the same request, the steps that find those ([Numbers, dates, money and quantities](../values/numbers-dates-money.md) has the ones for dates and money). They read the text as it was before `case-fold`, because capitals can matter: `CHF 20` is an amount of money, and `chf 20` isn't. |

The steps go into the request as a list, in the order they run. Expand
**Show the call** under either block to see it.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example normalize -- \
    --text 'Suez a\u{300} Londres. Rowan, directeur police, adminis\u{AD}tration centrale, Scotland place.' \
    --text 'Je \u{FB01}le voleur de Banque, Phileas\u{A0}Fogg. Envoyez sans retard mandat \u{200B}' \
    --text "d'arrestation a\u{300} Bombay (Inde anglaise). Fix, de\u{301}tective." \
    --query administration --query détective --query file \
    --query 'Phileas Fogg' --query "mandat d'arrestation" --query londres \
    --step turbo:normalize:invisible --step turbo:normalize:nfkc \
    --step turbo:normalize:whitespace --step turbo:normalize:case-fold
```

The [normalize program](../examples/normalize.rs) sends the telegram and
each query through one function, so they can't end up with different
steps:

```rust source=manual/examples/normalize.rs item=normalized
/// The views of `text`: the text as sent, then one view for each step,
/// each with its edits to the view before it. The text and every query
/// go through this one function, so they get the same steps.
pub async fn normalized(
    server: &str,
    text: &str,
    steps: &[String],
) -> Result<Vec<ViewRecord>, Box<dyn std::error::Error>> {
    let request = AnalyzePipelineRequest {
        doc_id: "lesson".into(),
        text: text.into(),
        steps: steps.to_vec(),
        // Each step makes one view, so this asks for the last one.
        typed_result: Some(TypedResultOptions {
            view: steps.len() as u32,
            offsets: OffsetMode::Utf8 as i32,
            ..Default::default()
        }),
        ..Default::default()
    };
    let answer = analyzed(server, request).await?;
    let graph = DocumentGraph::from_bytes(&answer.graph)?;
    Ok(in_order(graph.views, steps.len())?)
}
```

It prints how many queries each view has, and then where each one is:

```text
218 bytes sent, 4 views made with 21 edits

bytes  edits  found   view
  218         0 of 6  as sent
  213      2  1 of 6  invisible
  208      5  4 of 6  nfkc
  207      2  5 of 6  whitespace
  207     12  6 of 6  case-fold

last view  text sent  query
   42..56     43..59  administration
 196..206   206..217  détective
   86..90     89..94  file
 109..121   113..126  Phileas Fogg
 143..163   148..172  mandat d'arrestation
    8..15      9..16  londres
```

The [pairs program](../examples/pairs.rs) makes the second block's call:

```sh
cargo run -p turbo-manual-examples --example pairs -- \
    --pair 'Việt Nam | Vie\u{323}\u{302}t Nam' --pair '８０日間 | 80日間' \
    --pair '10² | 102' --pair 'Straße | STRASSE' \
    --pair 'φως | ΦΩΣ' --pair 'İSTANBUL | istanbul' \
    --pair 'résumé | resume' --pair "l’Inde | l'Inde" \
    --step turbo:normalize:nfc --step turbo:normalize:nfkc \
    --step turbo:normalize:case-fold
```

```text
5 of the 8 pairs are equal after the last step

    bytes  equal since  pair
10 and 12  nfc          Việt Nam | Việt Nam
 12 and 8  nfkc         ８０日間 | 80日間
  4 and 3  nfkc         10² | 102
  7 and 7  case-fold    Straße | STRASSE
  6 and 6  case-fold    φως | ΦΩΣ
  9 and 8  never        İSTANBUL | istanbul
  8 and 6  never        résumé | resume
  8 and 6  never        l’Inde | l'Inde
```

## Where to go next

- In the first block, delete `turbo:normalize:nfkc` and click **Run**.
  You lose only `détective`. The whitespace step makes a space of the
  no-break space too, and `case-fold` writes `ﬁ` as `fi`. Then write
  `turbo:normalize:nfc` in its place, and all six are found again.
- Paste a paragraph from a PDF or a web page into the box, with a few
  words from it as queries, and see what was hiding in it. The block
  takes up to 2,000 Unicode code points after reading the escapes.
  A letter and a separate accent count as two.

The reference pages say more:

- [Text normalizers](../../docs/normalizers.md) describes every
  normalizer the library has.
- [The analysis service](../../docs/grpc-analysis.md) describes the call
  that runs these steps, and which steps read which view.
