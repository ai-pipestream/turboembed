---
title: Views and offsets
summary: Find a word in the normalized text and trace it back to the original.
time: 15 min
---

# Views and offsets

Why does Passepartout take 16 bytes one time and 12 the next?
[Start a workbench](first-call.md#start-a-local-workbench) and click
**Run**. No model is needed.

```turbo run views
text: Passe\u{AD}par\u{AD}tout packed the carpet bag, and Mr.\u{A0}Fogg \u{FB01}lled it with bank\u{AD}notes.
text: \u{AB}\u{A0}Le tour du monde en quatre-vingts jours\u{A0}!\u{A0}\u{BB} s\u{2019}e\u{301}cria Passepartout.
text: フォッグ氏は８０日間で世界を一周した。
caption: Three lines of text as they were sent, the normalized copy the server read, and each word joined to its place in both.
image: figures/views-text.webp
```

## What normalization changes

The text above has the name Passepartout in it twice. It's twelve
letters both times, but the server says that the first one is 16 bytes
long and the second one 12. Both numbers are right.

The three lines in the box are text as it really arrives: copied from
a web page, taken out of a PDF, typed on a Japanese keyboard. Such
text has characters that you can't see, and characters that look like
other characters. **Text normalization** replaces them with plain ones,
so that the same word is always the same bytes. (The lines were written
for this lesson, about the people in Jules Verne's *Around the World in
Eighty Days*.)

The box writes the odd characters by number so that you can see them:
`\u{AD}` stands for the one character U+00AD. That is its number in
Unicode, the list of every character a computer can write, and the
number is in base 16.

The upper panel is the text you sent, all 217 bytes of it. Ten places
in it are marked:

- **`SHY`** is the soft hyphen, U+00AD. It says where a word may be
  broken at the end of a line, and it shows nothing unless the line
  breaks there. Web pages and e-books put it inside long words.
  There are three here, in `Passepartout` and in `banknotes`.
- **`NBSP`** is the no-break space, U+00A0. It looks like a space and
  keeps the words on both sides of it on one line. There are four:
  one after `Mr.`, and three around the French quotation marks and
  the exclamation mark, where French printing wants a space.
- **`ﬁ`** is U+FB01, one character that draws the letters f and i
  joined. Text taken out of a PDF often has it.
- **`e` and an accent** are two characters that draw the one letter
  é: a plain e, and then U+0301, which puts an accent on the letter
  before it.
- **`８０`** are the digits 8 and 0 as wide as a Japanese character,
  U+FF18 and U+FF10. Unicode calls these two and `ﬁ` **compatibility
  characters**: other forms of characters it already has, kept so that
  text from older systems can be converted to Unicode and back.

The lower panel is what the server read. It made a normalized copy of
your text, called a **view**, and found the words there. The figure
plays the changes one kind at a time. The view is 201 bytes long, 16
fewer than you sent, and this is where they went:

| what you sent | times | what the view holds | bytes fewer |
|---|---:|---|---:|
| a soft hyphen, 2 bytes | 3 | nothing | 6 |
| a no-break space, 2 bytes | 4 | a space, 1 byte | 4 |
| `ﬁ`, 3 bytes | 1 | `fi`, 2 bytes | 1 |
| `e` and its accent, 3 bytes | 1 | `é`, 2 bytes | 1 |
| `８０`, 6 bytes | 1 | `80`, 2 bytes | 4 |
| | 10 | | 16 |

This matters because a program compares words byte by byte. With its
two soft hyphens, the first word of this text is 16 bytes long and is
not equal to `Passepartout`, so a search for the name would not find
it. In the view it is the same 12 bytes as the `Passepartout` at the
end of the second line.

## A view is a copy

The server did not change your text, and it never does. It made a
second text from yours and kept both. Your text as you sent it is
view 0. Each normalization step makes a new view from the one before
it, and with every view the server keeps the list of **edits** that
made it:

```rust source=analysis/core/src/text.rs item=Edit
/// One changed stretch: `parent` bytes became `child` bytes. Outside the
/// edits the two texts are byte for byte the same.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Edit {
    pub parent: Span,
    pub child: Span,
}
```

A **span** says where something is in a text: its first byte, and the
byte after its last. So `5..7` is two bytes, and `5..5` is the empty
place before byte 5. Both numbers are **offsets**: an offset counts
the bytes from the start of the text. In an edit, `parent` is a span
of the text before and `child` is a span of the view. The first table
under the figure lists the edits for this text, with each character's
number. In short:

| # | bytes sent | bytes in the view | what happened |
|---:|---|---|---|
| 1 | 5..7 | 5..5 | a soft hyphen was deleted |
| 2 | 10..12 | 8..8 | a soft hyphen was deleted |
| 3 | 47..49 | 43..44 | a no-break space became a space |
| 4 | 54..57 | 49..51 | `ﬁ` became `fi` |
| 5 | 74..76 | 68..68 | a soft hyphen was deleted |
| 6 | 85..87 | 77..78 | a no-break space became a space |
| 7 | 126..128 | 117..118 | a no-break space became a space |
| 8 | 129..131 | 119..120 | a no-break space became a space |
| 9 | 138..141 | 127..129 | `e` and its accent became `é` |
| 10 | 178..184 | 166..168 | `８０` became `80` |

Everything between two rows of this table is the same in both texts,
byte for byte. That is all the server needs to map an offset in one
text to the other.

## Map a word back to your text

The server found the word `filled` at bytes 49 to 55 of the view.
Point at it in the lower panel. A band joins it to the same word in
the text you sent, at bytes 54 to 61, and the card under the panels
shows both, one character to a cell.

Two things happened to the numbers on the way.

**The word moved.** Every edit before it that changed a length pushed
it along. Two soft hyphens were deleted before `filled`, 4 bytes, and
one no-break space of 2 bytes became a space of 1. So the word starts
5 bytes later in the text you sent: 49 and 5 make 54.

**The word grew.** It has an edit inside it. The three bytes of `ﬁ`
became the two bytes of `fi`, so the word is 6 bytes long in the view
and 7 in the text you sent.

What if an offset falls in the middle of an edit? In the view, the
letter `i` of `filled` starts at byte 50, between the two bytes that
`ﬁ` became. There is no such offset in the text you sent. The library
has one rule for it:

```rust source=analysis/core/src/text.rs item=Side
/// Which side of a span an offset is: a start widens to the start of an
/// edit it falls inside, an end to the edit's end, so a mapped span always
/// covers everything the original covered.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Side {
    Start,
    End,
}
```

So a span never loses a byte when it is mapped back. Ask where the
`i` is, and the answer is the whole `ﬁ`.

Now the two names. `Passepartout` at the start is bytes 0 to 12 of
the view and bytes 0 to 16 of the text you sent: twelve letters and
two soft hyphens of 2 bytes each. `Passepartout` in the second line
is bytes 134 to 146 of the view and bytes 146 to 158 of the text you
sent. It has no edit inside it, so it is 12 bytes in both, and the
nine edits before it moved it by 12.

You don't have to do this arithmetic. A request says which view it
wants its answer on. Ask for view 0, and every span comes back in the
offsets of the text you sent. This block asked for the last view and
the edits instead, and the page mapped each word back itself, so that
you can see both ends. The server does the same mapping when it
answers on view 0.

This is what lets you highlight a word in the original document, to
the byte, although the server read a normalized copy of it.

## Two steps, three views

Under the box, set **Capital letters** to **Fold to lower case** and
click **Run**.

Two normalization steps ran this time: `turbo:normalize` as before,
and then `turbo:normalize:case-fold`, which makes capital letters
small. The answer has three views: your text, the normalized copy, and
that copy in lower case. The figure counts 15 changes, the ten from
before and five capitals: `P`, `M`, `F`, `L` and `P`.

The words now read `passepartout`, `mr`, `fogg`. Point at the first.
It is bytes 0 to 12 of the last view, and still bytes 0 to 16 of the
text you sent. Its span was mapped back through both lists of edits,
one view at a time, and it ends up in the same place.

## Choose the normalization steps

A normalization step is one line of a request. These six cover
everything this lesson showed:

| step | what it does |
|---|---|
| `turbo:normalize:invisible` | Deletes 26 characters that draw nothing, the soft hyphen among them. |
| `turbo:normalize:nfc` | Joins a letter and its accent into one character. A reader sees no difference. |
| `turbo:normalize:nfkc` | Does the same, and also replaces compatibility characters with plain ones: `ﬁ` with `fi`, `８０` with `80`, a no-break space with a space. |
| `turbo:normalize:whitespace` | Makes every run of spaces one plain space and removes the spaces at the two ends. A single line break counts as a space, and a blank line becomes one line break. |
| `turbo:normalize:case-fold` | Makes capital letters small. It splits `ﬁ` into `fi` too. |
| `turbo:normalize` | The first, the third and the fourth of these, in that order, as one step that makes one view. One thing differs: a line break stays a line break. |

NFC and NFKC are defined by the Unicode standard, and you'll meet both
names in other text tools. The page and the terminal program say that
the view was made by `turbo:normalize:chain`. That is the full name of
`turbo:normalize`, and the server answers with it whichever of the two
you asked for.

The server normalizes only when you ask it to. Its ready-made
pipelines, such as `default-v1`, read your text exactly as you sent it.
To normalize, name the steps yourself, as this block does: expand
**Show the call** to see them, with the step that finds the words last.
[Text normalizers](../../docs/normalizers.md) describes what each one
does in detail.

Set **Capital letters** back to **Keep them** before you go on: the
rest of this lesson reads the view with its capitals.

Show people the text they sent, not the view. Normalization can change
what a text says: put `The Mongolia made 9½ knots.` in the box and
click **Run**. The view reads `91⁄2`, because the plain form of `½` is
`1⁄2`, and a person reads that as ninety-one halves. Use the view to
find and compare words, and the spans you mapped back to show them.

## Count in the unit your program uses

Every number so far was a count of bytes: the bytes of UTF-8, the
encoding the server keeps text in. Your program may not count that
way. A string in Java or JavaScript counts UTF-16 units, and a string
in Python counts code points. For plain English text all three counts
are the same, so code that mixes them up works fine until the first
`£` arrives. Click **Run**.

```turbo run offsets
offsets: utf16
text: Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。
caption: One line of text, one code point to a cell, counted in UTF-8 bytes, UTF-16 units and code points, with the words the server found.
image: figures/offsets-ladder.webp
```

Each cell shows one **code point**, a number in Unicode's list of
characters. A letter you see can take more than one cell. Write
`é` as `e` followed by a combining acute accent and it takes two.

Under each cell are the bytes the code point takes in UTF-8, the
units it takes in UTF-16, and one dot for the code point itself.
A cursor walks along the line with three counters. They agree for
the first ten characters and then run apart:

| character | UTF-8 bytes | UTF-16 units | code points |
|---|---:|---:|---:|
| `F`, and every other character of `Fogg paid` | 1 | 1 | 1 |
| `£` | 2 | 1 | 1 |
| `🐘` | 4 | 2 | 1 |
| `フ`, and every other Japanese character here | 3 | 1 | 1 |

Under the cells are the 14 words the server found. The Japanese ones
are short, most of them one character:
[Tokens, sentences and subwords](../text/tokens-sentences-subwords.md#optional-another-model-another-vocabulary)
says why. The table under the figure has the span of each in all three
units:

| word | UTF-8 bytes | UTF-16 units | code points |
|---|---|---|---|
| Fogg | 0..4 | 0..4 | 0..4 |
| paid | 5..9 | 5..9 | 5..9 |
| 2,000 | 12..17 | 11..16 | 11..16 |
| for | 18..21 | 17..20 | 17..20 |
| Kiouni | 22..28 | 21..27 | 21..27 |
| 🐘 | 29..33 | 28..30 | 28..29 |
| フォッグ | 35..47 | 32..36 | 31..35 |
| 氏 | 47..50 | 36..37 | 35..36 |
| は | 50..53 | 37..38 | 36..37 |
| 象 | 53..56 | 38..39 | 37..38 |
| を | 56..59 | 39..40 | 38..39 |
| 買 | 59..62 | 40..41 | 39..40 |
| っ | 62..65 | 41..42 | 40..41 |
| た | 65..68 | 42..43 | 41..42 |

`Fogg` and `paid` have the same offsets in all three. `£` puts the
byte count one ahead of the other two. `🐘` puts it two further ahead
of the UTF-16 count, and puts the UTF-16 count one ahead of the code
points. From `フォッグ` on, every character puts the bytes two further
ahead again.

The server counted in UTF-16 units, because this block asked it to.
The other two columns are the page's own count of the same words.
Choose another unit under **Count in** and run it again. The words
don't move. Only the column the server filled changes.

Use the wrong unit and nothing fails. You get the wrong text. In
JavaScript, `text.slice(32, 36)` is `フォッグ`, as the UTF-16 column
says. Take the byte column by mistake, and `text.slice(35, 47)` is
`グ氏は象を買った。`.

So ask for the unit your language counts in:

| a string in | counts | ask for |
|---|---|---|
| Rust, Go, C | UTF-8 bytes | `OFFSET_MODE_UTF8`, which is also what you get when you ask for nothing |
| Java, Kotlin, JavaScript, TypeScript, C# | UTF-16 units | `OFFSET_MODE_UTF16` |
| Python | code points | `OFFSET_MODE_CODE_POINT` |

The unit is a field of the request, as the view is: expand **Show
the call** and find the row `typed_result`, which reads
`{offsets: OFFSET_MODE_UTF16}` when you count in UTF-16 units. Two
things are not listed there, because a request gets them when it
names nothing: UTF-8 bytes, and view 0, which this block asks for.
This is the unit's definition:

```proto source=server/proto/turbo_typed_annotations.proto item=OffsetMode
// The unit every span offset in a message is counted in. UTF-8 bytes
// are the internal offsets; UTF-16 code units are Java's string
// indices; code points count Unicode scalar values. Conversion uses
// the view text's checkpoint table and refuses offsets that are out
// of bounds, inverted, or inside a code point or UTF-16 surrogate
// pair, with TURBO_E_INVALID_ARGUMENT: nothing is snapped or cut.
enum OffsetMode
{
  OFFSET_MODE_UTF8 = 0;
  OFFSET_MODE_UTF16 = 1;
  OFFSET_MODE_CODE_POINT = 2;
}
```

The last sentence of that comment is about an offset that falls inside
a character, such as between the two UTF-16 units of `🐘`. The server
refuses it. It never moves an offset to the nearest character for you.

One thing stays in bytes whatever you ask for: the edits between
views. Only the spans of an answer are counted in your unit.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example views -- \
    --text 'Passe\u{AD}par\u{AD}tout packed the carpet bag, and Mr.\u{A0}Fogg \u{FB01}lled it with bank\u{AD}notes.' \
    --text '\u{AB}\u{A0}Le tour du monde en quatre-vingts jours\u{A0}!\u{A0}\u{BB} s\u{2019}e\u{301}cria Passepartout.' \
    --text 'フォッグ氏は８０日間で世界を一周した。'
```

The [views program](../examples/views.rs) makes the call the page
makes, and maps each word back with the library's own code. It
prints characters by their numbers, so nothing in its output is
invisible:

```text
217 bytes sent, a view of 201 bytes made by turbo:normalize:chain

10 changes
     sent       view  was            now
     5..7       5..5  U+00AD         nothing
   10..12       8..8  U+00AD         nothing
   47..49     43..44  U+00A0         U+0020
   54..57     49..51  U+FB01         U+0066 U+0069
   74..76     68..68  U+00AD         nothing
   85..87     77..78  U+00A0         U+0020
 126..128   117..118  U+00A0         U+0020
 129..131   119..120  U+00A0         U+0020
 138..141   127..129  U+0065 U+0301  U+00E9
 178..184   166..168  U+FF18 U+FF10  U+0038 U+0030

36 words, 5 of them written differently in the text sent
     sent       view  word
    0..16      0..12  Passepartout
   54..61     49..55  filled
   70..81     64..73  banknotes
 134..145   123..133  s’écria
 178..184   166..168  80
```

Add `--fold yes` for the second run, or name steps of your own with
`--step`, one for each, in order.

```sh
cargo run -p turbo-manual-examples --example offsets -- \
    --offsets utf16 \
    --text 'Fogg paid £2,000 for Kiouni 🐘. フォッグ氏は象を買った。'
```

The [offsets program](../examples/offsets.rs) asks three times, once
in each unit, so all three columns are the server's own. The star
marks the unit you asked for:

```text
14 words in 71 bytes, 44 UTF-16 units, 43 code points

   bytes  UTF-16 *  code points  word
    0..4      0..4         0..4  Fogg
    5..9      5..9         5..9  paid
  12..17    11..16       11..16  2,000
  18..21    17..20       17..20  for
  22..28    21..27       21..27  Kiouni
  29..33    28..30       28..29  🐘
  35..47    32..36       31..35  フォッグ
  47..50    36..37       35..36  氏
  50..53    37..38       36..37  は
  53..56    38..39       37..38  象
  56..59    39..40       38..39  を
  59..62    40..41       39..40  買
  62..65    41..42       40..41  っ
  65..68    42..43       41..42  た
```

## Where to go next

- [Normalization in depth](../text/normalization.md) puts a telegram
  through four normalization steps, one at a time, and shows what each
  of them does for a search.
- Copy a paragraph from a web page or a PDF of your own into the
  first box and click **Run**. Count the characters you could not see.
- Type a line of plain English into the first box. The view is the
  text itself, and every word is at the same bytes in both.
- In the second box, put `é` once as one character and once as
  `e\u{301}`. The two look the same. Compare their three counts.
- These six steps do not join a word that was hyphenated at the end
  of a line, such as `bank-` and `notes` on two lines. The library has
  a normalizer for it,
  [dehyphenation](../../docs/normalizers.md#dehyphenation), and the
  server does not offer it as a step.
- [Integrating turboembed](../../docs/integration.md#offsets) has the
  three units in one paragraph, for when you write a client.
- [The analysis result layer over gRPC](../../docs/grpc-analysis.md#fragment-outcomes)
  says what a span reports when it was widened as it was mapped back.
- [Document analysis](../../docs/analysis.md#document-views-and-alignments-analysiscoresrcdocmodrs)
  describes views and edits in the Rust library.
