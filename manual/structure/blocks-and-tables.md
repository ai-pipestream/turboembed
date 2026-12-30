---
title: Document structure
summary: A line like "two shirts" says little by itself. Let the server turn a page into a tree of headings, lists and tables, and use the tree to help a search find that line.
time: 15 min
---

# Document structure

`two shirts` is a line on the page below. Whose shirts are they, and
what are they for? The line doesn't say, but the page does: the line is
part of the item `Mr. Fogg's carpet bag`, and that is under the heading
`The luggage`. Click **Run** to see how a program can find that out.

The first block needs no model. For the search, load `potion-base-8M`.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one.

```turbo run blocks
sample: around_the_world.md
save: fogg.graph
caption: A page with headings, a table and a list comes apart into 56 blocks, and the ones that the line "two shirts" is part of are lit, from the whole page down to the line.
image: figures/structure-blocks.webp
```

The page comes apart into **blocks**. A block is a part of the page that
is one thing: a heading, a paragraph, a list, a row of a table. Each
block is a card in the picture, and a block that is inside another one
is drawn in front of it. Use **Back** and **Step** to go through the
picture at your own pace, and rotate it with the slider or by dragging
it. Point at a card, or tap it, and the line under the picture says what
it is part of. The table under that line has all 56 blocks.

## A page is a tree

The page sums up Jules Verne's *Around the World in Eighty Days*, in
words written for this lesson. It is in Markdown, like most README
files. A `#` starts a heading, a `-` starts an item of a list, and a
`|` separates two cells of a table. The server works on a text in steps,
and a request says which ones to run. The step `turbo-structure:blocks`
reads these marks, and its answer is the list of blocks.

One kind of block has no mark of its own in the file: the **section**.
In the file, `## The luggage` is a line with other lines after it. The
step puts a section around the heading and everything under it, up to
the next heading of the same level or a higher one. (`##` is level 2,
and `#`, level 1, is higher.) Without sections, nothing would connect
`two shirts` with `The luggage`.

A list has items in it, a table has rows, and a row has cells. Of any
two blocks, either one is inside the other or they share nothing. That
makes the blocks a tree. The **parent** of a block is the smallest block
around it. On this page every block has one except block 0, the section
of the first heading, which is the whole page. It is the root of the
tree. A page with two `#` headings, or with text before its first
heading, has several blocks without a parent.

## What the server sends back

The answer is a list with one entry for each block, in the order of the
text. The server calls such a list a **layer**, and this one is named
`turbo:structure`. It calls an entry an **annotation**: a note about one
part of the text. An annotation has these fields:

```proto source=server/proto/turbo_typed_annotations.proto item=StructureAnnotation
message StructureAnnotation
{
  string kind = 1;
  optional uint32 parent_index = 2;
  uint32 depth = 3;
}
```

This is what they say about `two shirts`, which is block 49. The first
block is number 0.

| Field | Value | What it says |
|---|---|---|
| `kind` | `paragraph` | what the block is |
| `parent_index` | 48 | the number of its parent; not set for a block that is in no other |
| `depth` | 0 | for a heading or a section, its level. For a list or a list item, how many lists deep it is, and for a quote, how many quotes deep. For everything else, 0. |

With the annotation comes the block's place in the text: it starts at
byte 550 and ends before byte 560. These are bytes, and `£` takes two of
them. A Python program would ask the server for code points, and gets
549 and 559. [Views and offsets](../start/views-and-offsets.md) explains
the units.

`parent_index` is all a program needs to find out what a block is part
of. It goes from parent to parent until there is none:

```rust source=manual/examples/blocks.rs item=path
/// The numbers of the blocks around block `at`, the outermost first, and
/// `at` itself last: the path to it from the whole page.
pub fn path(blocks: &[Block], at: usize) -> Vec<usize> {
    let mut path = vec![at];
    let mut block = &blocks[at];
    while let Some(parent) = block.parent {
        path.push(parent);
        block = &blocks[parent];
    }
    path.reverse();
    path
}
```

For block 49 the path is 0, 42, 44, 45, 47, 48, 49: the section of the
page's title, the section `The luggage`, the list, the item with the
carpet bag, the list in that item, the item with the shirts and the
paragraph in it. At the end of the picture, these seven cards have a
thick outline.

The places are exact, so a program can cut a block out of the text and
use it as it is. Block 33 is the number of days from Yokohama to San
Francisco, and its text is `22`, without the bars and the spaces around
it. A list item keeps its dash, and the paragraph in the item starts
after it. The line of dashes in the table belongs to the table, but to
none of its rows.

There are 16 kinds of block, and this page has eight of them. Quotes,
code, HTML and footnotes are four more, and a list with blank lines
between its items, or inside one of them, is a `loose_list`. The other
three are `caption`, `page_header` and `page_footer`. They are for
documents that another program has read, such as PDFs, and this step
never returns them.

## Help a search find the line

Say you are building a search, or a chatbot that looks things up before
it answers. The usual way is to split your pages into passages, also
called chunks, and make an embedding of each one. When a question comes
in, you make an embedding of that too, and the search returns the
passages with the highest cosine to it.
([Embeddings and similarity](../vectors/embeddings-and-similarity.md)
explains both words.)

Take every paragraph of the page as a passage, and every row of its
table below the header: 14 passages. Then ask what is in Fogg's carpet
bag. Click **Run**.

```turbo run context
graph: fogg.graph
model: potion-base-8M
query: What is in Fogg's carpet bag?
caption: The passages of the page ranked against a question: with its headings and its list item in front, the line "two shirts" goes from 12th place to 2nd.
image: figures/structure-context.webp
```

A cosine needs two vectors with a direction. Try `😶` as the question.
This model gives it a vector of zeros, so the block tells you why
it can't rank the passages. Click **The lesson's own** above the
question and run the second block again.

The page lists four things that are in the bag, each on a line of its
own. When every passage is embedded by itself, those four lines come
last, from 11th to 14th place. You can't blame the model, because the
words `two shirts` have nothing to do with a bag, or with Fogg.

The tree has what is missing. In the second ranking every passage has
its **context** in front of it: the headings of the sections it is in,
and the first paragraph of every list item or quote it is in. The model
now gets this for `two shirts`:

`Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts`

The `>` separates the parts. You could try a line break or a
colon too. That may change the scores. The [context program](../examples/context.rs) puts these texts
together in its function `passages`. (People who build search call such
a context a contextual chunk header.)

These are the first five passages of the second ranking, each with its
place and its cosine in both:

| Passage | By itself | In context |
|---|---|---|
| `Mr. Fogg's carpet bag` | 1st, 0.923 | 1st, 0.732 |
| `two shirts` | 12th, 0.023 | 2nd, 0.677 |
| `three pairs of stockings` | 11th, 0.032 | 3rd, 0.645 |
| `the same for Passepartout` | 14th, -0.051 | 4th, 0.580 |
| `£20,000 in banknotes` | 13th, -0.011 | 5th, 0.532 |

A search that returns the first five passages now has the whole answer.
Before, it had the bag and nothing that is in it.

A row of the table also gets the names of its columns.
`| Yokohama | San Francisco | 22 |` is sent as `From: Yokohama, To: San
Francisco, Days: 22`, after the two headings. From the row alone, nobody
could say what the 22 is.

In a search of your own, keep both texts. Make the embedding of the one
with the context. In the results, show the passage with its headings
over it, because `two shirts` by itself tells a reader as little as it
told the model. A chatbot needs them for the same reason.

## When context helps, and what it costs

Context makes a passage easier to find by what it is about, and harder
to find by what it says itself. Type `What clothes do I need for a trip
around the world?` into the second block and click **Run**. By itself,
`two shirts` comes first, with a cosine of 0.262. In context its cosine
goes up to 0.388, and still it only comes 3rd. The rows of the table are
about nothing but the trip, and now that each of them says so, two of
them come first.

- **It can help a short line**, as it did for the shirts. A paragraph
  may already say what it is about, and adding context can move it
  down.
- **Only the part that has to do with the question helps.** For the
  question about the bag, that is `Mr. Fogg's carpet bag`. The title of
  the page says nothing about a bag. Delete the first line of the page,
  `# Around the World in Eighty Days`, and run both blocks again with
  the first question: `two shirts` goes from 0.677 up to 0.787. If all
  your pages have the same words in the title, leave them out.
- **It takes room when you add it.** That takes more time, and a model
  reads only a limited number of tokens. `potion-base-8M` takes 512, and
  the server drops the rest without an error. With the context in front,
  it's the end of the passage that is lost.

Try it on your own pages, with questions whose answers you know, before
you decide.

This lesson is a page too. Go back to the first block, click **Use this
lesson’s Markdown** and run it. Find `A page is a tree` in the table. What
kind of block is the example with the Run button? Click **The lesson's
own** and run the first block again to get Fogg's page back.

## The page was read only once

The server's answer also comes as a **document graph**, one file that has
the text and its blocks. The first block kept it under the name
`fogg.graph`. The second block sends the 3,260 bytes of the graph to
`InspectDocumentWindow`. That call runs no analysis step. To get the
vectors the block then sends the question and both versions of each
passage to `ModelInfer`. That's 29 texts for this page. The count of
inference calls depends on how many the model takes at a time.

It returns the text in short segments, each with the blocks around it,
the outermost first. For the segment `two shirts` they are Section 0,
Section 42, List 44, ListItem 45, List 47, ListItem 48 and Paragraph 49.
That is the path from above, so a program that has the graph doesn't
need to work it out. (This call writes a kind as `ListItem`, where the
annotation has `list_item`.)

For a long document it returns one window of the text at a time, 16,000
bytes unless you ask for another size.
[The document graph](../graph/document-graph.md) has more about graphs.

## What this step doesn't do

- It reads Markdown. For a PDF you need a program that turns it into
  Markdown first. If that program knows the headings and the tables, it
  can also send them to the server with the text:
  [Seeding structure from a parser](../../docs/grpc-analysis.md#seeding-structure-from-a-parser).
- It doesn't mark the header row of a table. In Markdown that is always
  the first row, and the second block counts on it.
- It keeps a link definition, such as `[regex]: https://docs.rs/regex`,
  as a paragraph. A README can have many of them, and the second block
  ranks them as passages.
- It reads a line like `Stake: £20,000` as a paragraph, not as a key and
  its value.

The TurboEmbed library can find header cells and key/value pairs
([Source-coordinate tables and key/value fields](../../docs/tables.md)
describes how), but the server has no step for either.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [blocks program](../examples/blocks.rs) prints all
56 blocks and writes the graph to a file:

```sh
cargo run -p turbo-manual-examples --example blocks -- \
    --sample around_the_world.md --save fogg.graph
```

The last section looks like this. The first number is the block, then
come its bytes, its kind and its text:

```text
 42    506..645    section
 43    506..520      heading  ## The luggage
 44    522..645      list
 45    522..645        list_item
 46    524..545          paragraph  Mr. Fogg's carpet bag
 47    548..645          list
 48    548..560            list_item
 49    550..560              paragraph  two shirts
 50    563..589            list_item
 51    565..589              paragraph  three pairs of stockings
 52    592..619            list_item
 53    594..619              paragraph  the same for Passepartout
 54    622..645            list_item
 55    624..645              paragraph  £20,000 in banknotes
```

The [context program](../examples/context.rs) reads the file and ranks
the passages twice:

```sh
cargo run -p turbo-manual-examples --example context -- \
    --graph fogg.graph --model potion-base-8M \
    --query "What is in Fogg's carpet bag?"
```

```text
What is in Fogg's carpet bag?
14 passages, embedded by potion-base-8M

place  by itself  place  in context  passage
    1      0.923      1       0.732  Mr. Fogg's carpet bag
   12      0.023      2       0.677  two shirts
   11      0.032      3       0.645  three pairs of stockings
   14     -0.051      4       0.580  the same for Passepartout
   13     -0.011      5       0.532  £20,000 in banknotes
    2      0.384      6       0.304  Phileas Fogg bet £20,000 that he can do it.
    3      0.128      7       0.027  | Yokohama | San Francisco | 22 |
    4      0.127      8       0.027  | Hong Kong | Yokohama | 6 |
    5      0.113      9       0.013  | Bombay | Calcutta | 3 |
    8      0.081     10      -0.015  | Suez | Bombay | 13 |
    7      0.081     11      -0.022  | San Francisco | New York | 7 |
    6      0.091     12      -0.022  | New York | London | 9 |
    9      0.079     13      -0.025  | London | Suez | 7 |
   10      0.042     14      -0.038  | Calcutta | Hong Kong | 13 |
```

After the table it prints the first three texts with their context, as
they were sent.

To read a page of your own, give the blocks program its text. This
lesson is a Markdown page too:

```sh
cargo run -p turbo-manual-examples --example blocks -- \
    --text "$(cat manual/structure/blocks-and-tables.md)" --save lesson.graph
```

## Where to go next

- Change `## The luggage` to `### The luggage` and run both blocks.
  Level 3 is lower than level 2, so the luggage becomes a part of `The
  route`, and `two shirts` gets that heading in front of it as well. Its
  cosine goes down to 0.639, and it still comes 2nd.
- Paste the README of one of your projects into the first box, run both
  blocks, and ask it something. The picture has room for 40 lines, so
  of a long page it shows only the start. The ranking has every passage.
- [Chunking as an exact optimization](../chunking/exact-cuts.md) uses
  the same blocks for another job. It splits a long page into chunks,
  and the blocks tell it where a split does the least harm.

The reference pages say more:

- [Markdown structure conformance](../../docs/structure-conformance.md)
  compares this step with the CommonMark standard. The blocks agree in
  577 of its 652 examples. In 74 of the other 75 the difference is a
  link definition, which this step keeps as a paragraph.
- [Structure across normalization](../../docs/structure-projection.md)
  shows how to keep the blocks when you normalize the text.
- [Document inspection](../../docs/grpc-inspect.md#inspectdocumentwindow)
  has every option of `InspectDocumentWindow`.
