---
title: Stemming, lemmas and stopwords
summary: Make a search for "travels" find "travelled" too.
time: 15 min
---

# Stemming, lemmas and stopwords

[Start a workbench](../start/first-call.md#start-a-local-workbench)
and click **Run**. Only the last example needs a model.

```turbo run stems
text: Phileas Fogg bet that he could travel around the world in eighty days. No traveller had ever travelled so fast. In London people were betting on him, and every day the papers counted the days of his journey.
query: travels
language: en
caption: The words of a text lose their endings and are filed under their stems, and a search for "travels" finds travel, traveller and travelled.
image: figures/stems-travels.webp
```

Before stemming, a search for *travels* finds nothing.
The text says *travel*, *traveller* and *travelled*. How did the
search find all three?

Use **Back** and **Step** to go through the picture at your own pace.
The cards at the end are a small search index. Each card has a stem at
the top, which is what the rules leave of a word, and below it the words
of the text with that stem. Point at a word to see its stem and what else
is on its card.

The first frame compares whole words. It ignores capital letters
and, in some languages, accents. Try *cafe* against *café* with
**French** selected. Even before stemming, the two match. If you
enter several words, the picture counts every occurrence of any of
them, in any order. At this point even words like *the* count.

## What a stemmer does

A **stemmer** cuts the endings off words, and what is left is the
**stem**. *Travel*, *traveller* and *travelled* all have the stem
`travel`. An index that files words under their stems has the three of
them in one place, so one lookup finds them all. Such a list, from each
word to the places that have it, is called an **inverted index**.

This kind of stemmer has no dictionary and no model. It is a list of
rules, such as "cut off *ing*" or "turn a *y* at the end into an *i*",
which it applies one after another. That makes it fast, and it can handle
words nobody told it about. It also means that a stem need not be a word.
Look at the cards: *eighty* is filed under `eighti`, *every* under
`everi`, and *Phileas* has lost the end of his name.

That does no harm, because nobody gets to see the stems. It only
matters that the search goes through the same rules as the text. A
search for *eighty* becomes `eighti` too, and the two meet on the same
card. If the text is stemmed and the search isn't, you look for `eighty`
among the cards and there is none.

The rules used here come from [Snowball](https://snowballstem.org), a
collection of stemmers for many languages that Martin Porter began. He
had published the best-known English stemmer back in 1980. PostgreSQL
comes with the Snowball stemmers too, and so does Lucene, the library
that Elasticsearch is built on.

## Every language has its own endings

The text above retells Jules Verne's *Around the World in Eighty Days*.
Verne wrote in French, and these are four of his own sentences about
travelling, from chapters 1, 11, 30 and 37 of
[the original](https://www.gutenberg.org/ebooks/800). The search is for
*voyages*, "journeys":

```turbo run stems
text: Avait-il voyagé ? Il ne voyageait pas, il décrivait une circonférence. Trois voyageurs, Passepartout compris, avaient disparu. Il avait accompli en quatre-vingts jours ce voyage autour du monde !
query: voyages
language: fr
caption: A French search for "voyages" finds voyagé, voyageait and voyage under the stem voyag, and voyageurs has a stem of its own.
image: figures/stems-french.webp
```

In our translation:

> Had he travelled? He was not travelling, he was tracing a circle.
> Three travellers, Passepartout among them, had disappeared. He had
> completed this journey around the world in eighty days!

*Voyagé*, *voyageait* and *voyage* are filed under `voyag`. *Voyageurs*,
the travellers, are not: the French rules stop at `voyageur`. The
English rules did cut *traveller* down to `travel`. Whether a search for
a journey should find the traveller as well is something the authors of
the rules decided, language by language.

Now set **Language** to **English** and click **Run**. The English rules
know nothing about *-ait*, so *voyageait* keeps its ending, and the
search finds two words instead of three. None of the French words is on
the English list of stopwords either, so *il* and *ne* get cards as well.
A search system for several languages has to know the language of every
text before it picks the rules. The search index in this server doesn't:
it uses the English rules for every text.

French has few forms of a noun, and Finnish has many. Where English says
*in the train*, *out of the train* and *by train*, Finnish changes the
end of the word: *junassa*, *junasta*, *junalla*. Here are 15 forms of
*juna*, "train":

```turbo run stems
text: juna junan junaa junassa junasta junaan junalla junalta junat
text: junien junia junissa junista juniin junilla
query: juna
language: fi
caption: Fifteen forms of the Finnish word juna end up on two cards, nine under juna and six under jun.
image: figures/stems-finnish.webp
```

Compared as whole words, *juna* matches 1 of the 15. By its stem it
matches 9. The other six are plurals in which the *a* of *juna* gives way
to an *i*. The rules cut the *i* off as well, and `jun` is all that is
left.

The server has stemmers for 20 languages. The **Language** box offers the
ten that also have a list of stopwords.

## Stopwords

In the first text, 17 of the 38 words turned pale. *The*, *he*, *in* and
*of* are **stopwords**: words so common that almost every text has them.
A search for *the* would find everything, so finding *the* tells you
nothing. The server has a list of them for each of 11 languages. It
marks the stopwords in a text and leaves it to you what to do with them.

For a long time search engines threw them away. That made an index
smaller, and disks were expensive. But some searches are made of nothing
else:

```turbo run stems
text: To be, or not to be, that is the question.
query: to be or not to be
language: en
caption: Nine of the ten words in Hamlet's line are stopwords, and without them a search for "to be or not to be" has nothing to look for.
image: figures/stems-hamlet.webp
```

Without its stopwords, one of the best-known lines in English is one word
long: *question*. A search for the band The Who comes up empty in the
same way, and *flights to London* means the same as *flights from
London*.

Many search engines keep them today. MySQL, the English setting of
PostgreSQL and the English analyzers of Lucene and Elasticsearch still
drop them unless you tell them not to, so look up what yours does. The
search index in this server keeps them and relies on the score instead.
BM25, the usual way to score a word match, gives a word less weight the
more texts have it. A word that is in every text adds almost nothing, and
nobody has to write a list.

The list is still handy when you count words. The most frequent word of
nearly any English text is *the*. For a word cloud or a list of
keywords, take the stopwords out first.

## Where stemming goes wrong

A stemmer looks at the letters and knows nothing about what a word
means. It can go wrong in two directions, and both have a name:

| | Words | Stems | What a search does |
|---|---|---|---|
| **Overstemming**: it cuts too much | *import*, *important* | `import` | a search for *import* finds everything that is *important* |
| | *author*, *authority* | `author` | a search for an *author* finds the *authorities* |
| **Understemming**: it cuts too little | *Europe*, *European* | `europ`, `european` | a search for one misses the other |
| | *absorb*, *absorption* | `absorb`, `absorpt` | the same |

You can try these in the first example. Put `Tea is an import, and tea
is important.` in the text box and search for *import*.

Short words that are written together with the next one can get in the
way too. The French rules take the article off, so *l'éléphant*
and *éléphant* both get the stem `eleph`. The Italian rules do the same
for *l'elefante* and *elefante*. Their stem is `elef`. The Portuguese
rules leave them on: *d'água*, "of water", gets the stem `d'agu` and
*água* gets `agu`, so one doesn't find the other.

No rule about endings helps with irregular words. *Went*, *gone* and *go*
have three stems, and *mouse* and *mice* have two. For those a program
has to know the language.

## Lemmas

A **lemma** is the form of a word that you would look up in a
dictionary: *go* for *went*, *mouse* for *mice*. For those two a list of
word forms is enough, and many programs that find lemmas are no more than
that. *Left* is harder, because the answer is in the sentence. In "he
left the train" it is a form of *leave*, and in "his left hand" it is a
word of its own.

For that you need a model. The one here is
`turbo-en-ewt-syntax-modernbert-base-1`, and it reads English. You can
install it in [Loading models](../start/loading-models.md), under
**Lemmas**. It is 618.5 MiB, and you agree to its licence first. Until it
is loaded, the block below stays off.

```turbo run lemmas
text: He left London at night. In his left hand he held a bag of money. He went by train, he has gone by ship, and now he goes by elephant.
caption: Each word of a text between its stem and its lemma: left has one stem and two lemmas, and went, gone and goes have three stems and one lemma.
image: figures/lemmas-left.webp
```

The words that are not stopwords stand in the middle, with their stems
on the left and their lemmas on the right. The small letters after each
word are its part of speech, the way a dictionary shortens it: *v.* for
a verb, *n.* for a noun, and *name* for a proper noun. Follow the lines:

- **One stem, two lemmas.** The text has *left* twice, and the stemmer
  sees the same four letters both times. The model reads the sentences,
  so it can call the first *left* a verb with the lemma *leave* and the
  second an adjective with the lemma *left*.
- **Three stems, one lemma.** *Went*, *gone* and *goes* all have the
  lemma *go*, so in an index of lemmas a search for *go* finds the three
  of them.
- **A lemma is meant to be a word.** *Held* becomes *hold*, and *money*
  stays *money*, so you can show lemmas to people. The stem `monei` would
  only puzzle them.

The model doesn't have a dictionary either. It learned 1,064 edits from
sentences that people had marked up, and for every word it picks one of
them: replace *went* with *go*, cut off *ed*, or put *ave* where *ft* is.
That last one makes *leave* of *left*. Some words it never gets right,
because the edit they need isn't among the 1,064. None of them makes
*flee* of *fled*, so in `They fled the city.` the model cuts off only the
*d*, and the lemma is `fle`. And sometimes it has the right edit and
picks another. In `She was running home.` it makes *run* of *running*,
and in `Running is fun.` it makes `runne`. It reads the punctuation as
well: take the full stop off `She was running home.`, and you get
`runne` there too.

The English Web Treebank is a collection of web texts in which people
marked every word with its part of speech and its lemma. On its test set
the model gets 95.6% right, punctuation marks included. A simple rule
that never looks at the sentence gets 95.0%: give every word the edit it
had most often in the training data, and leave a word you have never seen
as it is.

A separate training run on the same texts gives a closer look at
words missing from the training data. In that run the model was
better on those words: it gets three out of four of them right, and the simple rule fewer
than two out of three. On all the others the rule is slightly ahead, so
some programs look a word up in a list first and ask a model only when it
isn't there.

## Which one should you use?

| | Stemmer | Lemma model |
|---|---|---|
| What it needs | a list of rules | a model, here 618.5 MiB |
| What it reads | one word at a time | whole sentences |
| Languages | 20 in this server | depends on the model, here English |
| Time for the text about the elephant, on a desktop processor without a graphics card | about 20 microseconds | about 28 milliseconds |
| What you get | a stem, which may not be a word | the form a dictionary lists, most of the time |
| Good for | search | word counts, word lists, anything people will read |

The times under the pictures are longer, because they include the way to
the server and back.

For a search box, start with the stemmer. Lemmas work for search as well,
but people often type only a word or two, and the model has no sentence
to read there. Send it *went* by itself and you get *went* back. Send it
*running shoes* and you get `runne` and `shoes`.

Whatever you pick, use it on both sides. If the index holds stems and
you look up lemmas, a search for *cities* becomes `city`, while the text
that says *cities* is filed under `citi`. The same goes for the version
of the rules. The stems in the last picture come from Porter's rules of 1980,
which make `monei` of *money*. The English rules in the first one are his
later ones, and they leave *money* alone. The rules still change, too:
here *universe* and *university* share the stem `univers`, but in
Snowball 3.0 and later they don't. When you update a stemmer, index your
texts again.

There is also a third way.
[Embeddings and similarity](../vectors/embeddings-and-similarity.md)
compares texts by their meaning, so *journey* can match *voyage* without
sharing a stem. You need a model for the texts and for the searches, and
the score can't tell you which word matched. Many systems use both, which
is called **hybrid search**.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [stems program](../examples/stems.rs) makes the same
two calls as the first example and prints the cards:

```sh
cargo run -p turbo-manual-examples --example stems -- \
    --text 'Phileas Fogg bet that he could travel around the world in eighty days. No traveller had ever travelled so fast. In London people were betting on him, and every day the papers counted the days of his journey.' \
    --query travels --language en
```

```text
38 words: 17 stopwords, and 21 others with 16 stems

search for "travels"
  before stemming: nothing
  by its stem: travel, traveller, travelled

stem     words
travel   travel, traveller, travelled
day      days ×2, day
bet      bet, betting
philea   Phileas
fogg     Fogg
around   around
world    world
eighti   eighty
ever     ever
fast     fast
london   London
peopl    people
everi    every
paper    papers
count    counted
journey  journey
```

The text and the search both go through this function, with the same
language, so they get the same rules. It asks for two forms of every
word: `folded` is the word in lower case, for some languages without its
accents, and `stem` is its stem.

```rust source=manual/examples/stems.rs item=words
pub async fn words(server: &str, text: &str, language: &str) -> Result<Vec<Word>, Box<dyn std::error::Error>> {
    let field = |field: &str, form: QueryTermFormProto| QueryFieldProfileProto {
        field: field.into(),
        language: language.into(),
        term_form: form as i32,
        ..Default::default()
    };
    let request = AnalyzeQueryRequest {
        query: text.into(),
        field_profiles: vec![
            field("folded", QueryTermFormProto::QueryTermFormFolded),
            field("stem", QueryTermFormProto::QueryTermFormStem),
        ],
        ..Default::default()
    };
    let mut client = AnalysisServiceClient::connect(server.to_owned()).await?;
    Ok(read(&client.analyze_query(request).await?.into_inner())?)
}
```

The [lemmas program](../examples/lemmas.rs) does the same for the last
example:

```sh
cargo run -p turbo-manual-examples --example lemmas -- \
    --text 'He left London at night. In his left hand he held a bag of money. He went by train, he has gone by ship, and now he goes by elephant.'
```

```text
30 words: 15 stopwords, and 15 others with 14 stems and 13 lemmas

word      tag    stem    lemma
left      VERB   left    leave
London    PROPN  London  London
night     NOUN   night   night
left      ADJ    left    left
hand      NOUN   hand    hand
held      VERB   held    hold
bag       NOUN   bag     bag
money     NOUN   monei   money
went      VERB   went    go
train     NOUN   train   train
gone      VERB   gone    go
ship      NOUN   ship    ship
now       ADV    now     now
goes      VERB   goe     go
elephant  NOUN   eleph   elephant

the stem left has 2 lemmas: leave, left
the lemma go has 3 stems: went, gone, goe
```

The tags in capitals come from
[Universal Dependencies](https://universaldependencies.org), a project
that marks up texts in many languages with one set of tags: `PROPN` is a
proper noun, `ADJ` an adjective, `ADV` an adverb.

## Where to go next

Before you go, try the last example with these texts:

- `They were better players and they played better.` The first *better*
  is an adjective with the lemma *good*, and the second an adverb with
  the lemma *well*. The model often gets the adverb wrong: try `The team
  played better than ever.`
- `He found that the city was founded by sailors.` Both verbs have the
  stem `found`, but their lemmas are *find* and *found*.
- `The cat caught the mice.` The model leaves *mice* as it is. Now try
  `I saw three mice in the kitchen.`, and it makes *mouse* of it. It
  knows the edit, but doesn't always pick it.
- `He left London.` This is the first sentence of the example, without
  *at night*, and now the model gets it wrong. It still sees that *left*
  is a verb, but the lemma it gives is *left*, not *leave*.

Then put a paragraph of your own in the first example, up to 600
characters, and search it for a word that stands there in another form.

[Normalization in depth](normalization.md) is about what happens to a
word before a stemmer sees it: accents, capitals and characters that
only look alike. [Numbers, dates, money and quantities](../values/numbers-dates-money.md)
is about the parts of a text where no stem helps.

For the details, the [analysis service](../../docs/grpc-analysis.md)
describes `AnalyzeQuery` and the steps that `AnalyzeDocumentProgressive`
runs. The catalog has one lemma model so far, the English one.
