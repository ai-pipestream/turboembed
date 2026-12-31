---
title: Loading models
summary: Install four models from the server's catalog, read what each licence asks of you, and see what each model finds in the same three sentences.
time: 15 min, plus the downloads
---

# Loading models

What can the server find before you download a single model? Click
**Run**. To install models, [start a server with a catalog](#start-a-server-with-a-catalog).

```turbo run models
text: Phileas Fogg left London on 2 October 1872 with his servant Passepartout. He had bet £20,000 that he would be back in eighty days. In Bombay they boarded the train for Calcutta, and Fix, the detective, was still waiting for a warrant.
question: How much money did he bet?
model: minishlab-potion-base-8m=potion-base-8M embeddings Turns text into vectors, so that the server can tell which sentence a question is closest to.
model: turbo-en-masc-pos-modernbert-base-2 pos Tags every word with its part of speech: noun, verb, preposition and so on.
model: turbo-en-ewt-deps-modernbert-base-lora16-1 dependencies Finds, for every word, the word it depends on and how.
model: turbo-en-ewt-syntax-modernbert-base-1 lemmas Gives every word its lemma, the form you would look up in a dictionary.
image: figures/models-cards.webp
caption: The sample with its places, dates and money marked, a card with what the server finds with no model, and one card for each of the four models.
```

## Before any download

The three sentences at the top are the sample. They retell a little of
Jules Verne's *Around the World in Eighty Days*, and every card on this
page runs on them.

The first card, **Built into the server**, is filled in already. The
server found all of this with no model:

| Row | Found in the sample | How |
|---|---|---|
| Sentences | 3 | rules for where a sentence ends |
| Places | London, Bombay, Calcutta | a list of 7,342 cities |
| Dates | 2 October 1872 (1872-10-02), in eighty days (no day of the calendar) | rules |
| Money | £20,000 (20,000 GBP) | rules |

Finding the names, dates and amounts in a text is called named entity
recognition, or NER. Here the server does it with a list and some
rules. The list of cities is a gazetteer, the usual word for a list of
place names. It comes from Natural Earth, a map dataset in the public
domain, and it is compiled into the server, so there is nothing to
download and nothing to agree to. The rules read "2 October 1872" as
the date 1872-10-02 and "£20,000" as 20,000 pounds sterling, which
banks write GBP. They take "in eighty days" as a date too, with no day
of the calendar, because the sentence does not say which day the count
starts on. "Numbers, dates, money and quantities" is the lesson about
these rules.

A list finds only what is on it. India is not a city, so this one would
miss it, and it has no people at all: Phileas Fogg and Passepartout are
not in the table. Finding them takes a model, such as GLiNER. The
server can run GLiNER, and the catalog has it, but only as its authors
publish it. It has to be converted before a server can load it, so it
has no card on this page.
[Native GLiNER span extraction](../../docs/gliner.md) has the steps.

You can package a model by hand. The server can also fetch one from a
**catalog**, a list of models with their sizes and licences. If you see a
notice about buttons you can't use,
[start a server with a catalog](#start-a-server-with-a-catalog) and click
**Run** again.

Under that card are four more, one for each model:

| Card | Model | Size | Its own licence | Asks you to agree to |
|---|---|---|---|---|
| Embeddings | `minishlab-potion-base-8m` | 29.5 MiB | MIT | nothing |
| Part of speech | `turbo-en-masc-pos-modernbert-base-2` | 586.2 MiB | Apache-2.0 | nothing |
| Dependencies | `turbo-en-ewt-deps-modernbert-base-lora16-1` | 574.0 MiB | Apache-2.0 | CC BY-SA 4.0 |
| Lemmas | `turbo-en-ewt-syntax-modernbert-base-1` | 618.5 MiB | Apache-2.0 | CC BY-SA 4.0 |

The catalog has 54 entries, and these four are 1.77 GiB together. A MiB
is 1,048,576 bytes, a little more than a million, and a GiB is 1,024
MiB.

## Install the first model

If you started the server with `--learn`, the **Embeddings** card
already reads **Loaded**. Read on to see what it did, and do your first
install with **Part of speech**.

Otherwise click **Install** on the **Embeddings** card. It is the smallest, and
it asks nothing of you. The card draws one bar for each of the model's
four files. A bar fills when its file has arrived, and all four get a
tick once the server has checked them. The server then loads the model,
and the page asks it one question about the sample: **How much money
did he bet?** The model turns the question and each of the three
sentences into a vector of 256 numbers, and the card shows how close
the question's vector is to each sentence's:

| Sentence | Cosine similarity to the question |
|---|---|
| 1 | 0.128 |
| 2 | 0.675 |
| 3 | 0.058 |

Sentence 2 is the one about the bet, and it scores highest.
"Embeddings and similarity" is the lesson about what these scores are.

The card now reads **Loaded**, and the line above the cards, which
starts with **Serving now**, names the model: `potion-base-8M`, the
name the other lessons call it by. It answers calls from this moment.

## The other three

They work the same way and take longer. Each is close to 600 MiB,
because most of each one is the neural network it is built on,
ModernBERT-base. The server reports a file only when all of it has
arrived, so the bar of a large file stays striped until then, close to a
minute at 100 Mbit/s, and the card counts the seconds while you wait.
The server installs one model at a time: if you click a second card
while the first is busy, it reads **Waiting** and takes its turn.

The first call to a model that was just loaded takes longer than the
ones after it: about two seconds for each of these three on the machine
this page was written on, where a later call takes a tenth of a second.
The card reads **Trying it on the sample** while that first call runs.

**Part of speech.** Click **Install**. When the card reads **Loaded**
it shows the first sentence with a tag under every word:

| Word | Tag | Meaning |
|---|---|---|
| Phileas, Fogg, London, October, Passepartout | NNP | proper noun |
| left | VBD | verb, past tense |
| on, with | IN | preposition |
| 2, 1872 | CD | number |
| his | PRP$ | possessive pronoun |
| servant | NN | noun |

The tags are those of the Penn Treebank, the set most English taggers
use. All twelve are right. Open **Every word** on the card for the
other two sentences, and you will find two tags that are not: *eighty*
is tagged NN, a noun, where CD is right, and *boarded* is tagged JJ, an
adjective, where it is a verb. That is 40 right out of 42. The catalog
lists this model's accuracy on its own test set as 0.9617, which is 96
words in 100. A model's output is a good guess, and it pays to know how
good.

**Dependencies.** This card asks for something first, and the next
section is about what. Once it is loaded, it shows the first sentence
as a tree:

```text
left                root
├─ Phileas          nsubj
│  └─ Fogg          flat
├─ London           obj
├─ 2                obl
│  ├─ on            case
│  ├─ October       nmod:unmarked
│  └─ 1872          nmod:unmarked
└─ servant          obl
   ├─ with          case
   ├─ his           nmod:poss
   └─ Passepartout  appos
```

Every word but one depends on another word, and the label beside it
says how. The one that depends on nothing is the root, here the verb
*left*. The card has the meaning of each label under the tree:

| Label | Meaning |
|---|---|
| `root` | the word the whole sentence hangs from |
| `nsubj` | the subject |
| `flat` | part of the same name |
| `obj` | the object |
| `obl` | a further detail, such as when, where, how, why or with whom |
| `case` | the preposition of its phrase |
| `nmod:unmarked` | a further detail about a noun, with no preposition |
| `nmod:poss` | says whose it is |
| `appos` | another name for the same thing |

Read the tree from the top. Who left? Phileas. Left what? London. When?
On 2 October 1872. A tree like this is what lets a program pull "who
did what, and when" out of a sentence. The labels are those of
Universal Dependencies, the scheme most parsers use today.

**Lemmas.** A lemma is the form of a word that a dictionary lists.
Seven of the sample's 42 words are not in that form, and the card lists
them:

| Word | Lemma |
|---|---|
| left | leave |
| had | have |
| 20,000 | 20000 |
| days | day |
| boarded | board |
| was | be |
| waiting | wait |

A search for *leave* that should also find *left* needs this. Words
that differ from their lemma only by a capital letter, such as *He* and
*In*, are left out of the list. **Every word** has all 42.

## The licences, in plain words

TurboEmbed's own code is under the Apache 2.0 licence. You can use it,
change it and build it into your own product, at work too, as long as
you keep the licence and its notices with it and say what you changed.

A model is not code. It was trained on text that somebody collected,
and the model and that text can each come with terms of their own. The
catalog lists all of them and files a model under the strictest: a
model is as restricted as the most restricted thing that went into it.
The **Dependencies** card shows how that goes. The model's weights are
published under Apache 2.0. It learned from the English Web Treebank,
which is under CC BY-SA 4.0, so the catalog asks you to agree to
CC BY-SA 4.0 before it fetches the model.

The catalog has three kinds of model.

- **Nothing to agree to.** MIT, Apache 2.0, CC BY and licences like
  them. Use the model for anything, at work too. If you pass it on,
  keep its licence with it and say where it came from: the card has
  that under **Where it comes from**. The first two model cards here
  are of this kind.
- **Share alike.** CC BY-SA. Use the model for anything, at work too.
  If you pass on the model, or something you built from it, that goes
  out under the same licence, names its source and says what you
  changed. The last two cards here are of this kind.
- **Local only.** The catalog puts two kinds of material here. Some
  publishers have their own terms, which you read and accept for that
  source. Other entries have a non-commercial licence. In both cases
  the server fetches the files from the publisher after you agree.
  TurboEmbed keeps them on your machine and does not ship models you
  train on them. Read the terms on the card before you agree.
  None of the four here is of this kind. The catalog has 11 of them.

These are our short summaries of the licences, written so that you know
what you are agreeing to, and each card says so. The licence's own text
is what counts. If a term matters for your work, read it.

Now the **Dependencies** card. Click **Read the terms**. The card
opens three lines under **What to know**, then the text of
CC BY-SA 4.0 in a box that scrolls, with a link to the same text at
Creative Commons. Under the box, one sentence says what your click
records and under which name. Click **I agree: install**, or **Not
now** to close it again with nothing recorded.

You agree once for each licence. The **Lemmas** card is under the same
licence, so once you have agreed on one of the two cards, the other
says when you agreed and has a plain **Install** button.

## What a click does

Under the cards is **What the page sent**. Open it. It is a table of
the calls behind the cards, with what the server answered to each. It
starts with the four that **Run** made: one read the catalog, one read
what you have agreed to so far, one asked which models the server
serves now, and one ran the sample through the steps that need no
model. None of them changes anything on the server. Each card then adds
its own calls.

**`RecordLicenceAcceptance`** is sent only when you click **I agree**.
It names the licence and the card. The server adds who you are and the
time, and writes one entry into the file `acceptances.json` in its
catalog folder: the user, the licence, the address of its terms, the
time and the card. Your agreement stays in that file and is sent to
nobody. The download that follows is an ordinary request to the
project's releases on GitHub.

**`InstallModel`** fetches the files. The server first checks that you
have agreed to whatever the model asks, and that the files fit on the
disk with 64 MiB to spare. Then it reports each step as it happens. A
step is one of these:

```proto source=server/proto/turbo_training.proto item=InstallStage
enum InstallStage {
  INSTALL_STAGE_UNSPECIFIED = 0;
  // The licence and disk checks passed and the install holds the slot;
  // bytes is what the files still to fetch take on disk.
  INSTALL_STAGE_ADMITTED = 1;
  // A file is requested; bytes is its size on the wire.
  INSTALL_STAGE_DOWNLOADING = 2;
  // A file's bytes arrived, not yet checked; bytes is what arrived.
  INSTALL_STAGE_DOWNLOADED = 3;
  // Every file is in the cache and verified; bytes is their total.
  INSTALL_STAGE_VERIFIED = 4;
}
```

For the **Embeddings** card that was eleven messages. One said the
install was admitted, with 30,981,519 bytes to fetch. Each of the four
files then got two, one when it was requested and one when it had
arrived:

| File | Bytes |
|---|---|
| `manifest.json` | 14,737 |
| `reference/reference.safetensors` | 46,356 |
| `tokenizer.json` | 683,666 |
| `weights/model.safetensors` | 30,236,760 |

One more said that all 30,981,519 bytes were verified, and the last
message named the folder the model is in. Verified means three checks
on every file: its size, its SHA-256 and its SHA-512, each against what
the catalog lists. A file is written under its name only when it
passes all three. One that fails is not kept, and the install stops
and says which check it was.

**`LoadBundle`** opens the model in the running server. The page sends
the folder that the install reported and the name to serve the model
under. It asks for the fastest device the server has, and for the CPU
when the server lists no other, or when the faster one turns the model
down. The server answers with what the model can do and the device it
runs on, and the card names the device. The server checks the licence
once more at this step, so a model under share-alike terms loads only
for a user who agreed to them.

The last call of a card is the one that tries the model on the sample.
For **Embeddings** it is `ModelInfer`, with the question and the three
sentences. For the other three it is `AnalyzeDocumentProgressive`, the
call most lessons use, with the model's name and the one step that the
card shows.

Installed and loaded are two different things. The files stay in the
catalog folder. What is loaded lasts until the server stops. (With
`--learn` that folder is a new temporary one at each start. Add
`--catalog-dir zoo` to the command to keep what you install.)
After a restart a card reads **Installed** and its button reads
**Load**: one click, and nothing is fetched again. The table then shows
one more call, `ListInstalledModels`, which asks the server where the
model's folder is.

## Start a server with a catalog

A server started with `--learn` can do all this already. Use the command
below if you want a server of your own that keeps its models. Seeing
the cards alone is not enough. A server can show its catalog with the
**Install** button switched off.

You need a checkout of the TurboEmbed repository, Rust with Cargo and
an internet connection. If you started a server for "Your first call",
stop it with Ctrl+C in its terminal before you use the same ports.

From the repository root:

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --zoo --admin --catalog-dir zoo \
    --workbench-listen 127.0.0.1:8080 --workbench-user "$USER" \
    --workbench-allow /turbo.training.v1.TurboCatalogService/RecordLicenceAcceptance \
    --workbench-allow /turbo.training.v1.TurboCatalogService/InstallModel \
    --workbench-allow /turbo.result.v1.AnalysisService/LoadBundle
```

Wait for `turbo-kserve: ready`, open `http://127.0.0.1:8080`, choose
**Learn**, then **Loading models**. The command is long because
a page that can put files on your disk is switched off until you say
so:

| Part | What it does |
|---|---|
| `--listen 127.0.0.1:8081` | Where the server answers calls, as in "Your first call" |
| `--workbench-listen 127.0.0.1:8080` | Where the server serves these pages |
| `--catalog-dir zoo` | The folder the catalog keeps models and your agreements in. It is made if it is not there |
| `--zoo` | Lets the server start with no model, and lets it record an agreement and install a model |
| `--admin` | Lets a caller load a model into the running server |
| `--workbench-user "$USER"` | The name your agreements are recorded under. Any name will do |
| `--workbench-allow ...` | The three calls on this page that change the server. The page forwards these and no other call that changes it |

Both addresses start with `127.0.0.1`, so only programs on your own
machine reach the server. Keep it that way while `--admin` is on.

If you add the `--model` line from "Your first call" to this command,
the **Embeddings** card reads **Loaded** from the start. The model you
packaged by hand already serves under the name `potion-base-8M`, so
there is nothing to install for it.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. This one reads the catalog, runs the sample and
changes nothing:

```sh
cargo run -p turbo-manual-examples --example models -- \
    --text 'Phileas Fogg left London on 2 October 1872 with his servant Passepartout. He had bet £20,000 that he would be back in eighty days. In Bombay they boarded the train for Calcutta, and Fix, the detective, was still waiting for a warrant.' \
    --question 'How much money did he bet?' \
    --model 'minishlab-potion-base-8m=potion-base-8M embeddings' \
    --model 'turbo-en-masc-pos-modernbert-base-2 pos' \
    --model 'turbo-en-ewt-deps-modernbert-base-lora16-1 dependencies' \
    --model 'turbo-en-ewt-syntax-modernbert-base-1 lemmas'
```

On a server that was just started with the command above, it prints:

```text
The catalog has 54 entries. 4 of them are named here: 1.77 GiB, none installed.

model                                            size  files  its own licence  asks you to agree to  installed  loaded
minishlab-potion-base-8m                     29.5 MiB      4  MIT              nothing               no         no
turbo-en-masc-pos-modernbert-base-2         586.2 MiB      4  Apache-2.0       nothing               no         no
turbo-en-ewt-deps-modernbert-base-lora16-1  574.0 MiB      4  Apache-2.0       CC-BY-SA-4.0          no         no
turbo-en-ewt-syntax-modernbert-base-1       618.5 MiB      4  Apache-2.0       CC-BY-SA-4.0          no         no

With no model, the server finds in the sample:

sentences  3
places     London, Bombay, Calcutta
dates      2 October 1872 (1872-10-02), in eighty days (no day of the calendar)
money      £20,000 (20,000 GBP)
```

Once all four models are loaded, the last two columns read `yes` in
every row, and the program also prints what each model finds in the
sample: the three scores, the tags of the first sentence, its tree and
the seven lemmas.

The catalog has a command of its own, `turbo-zoo`, for the steps that
change something. Give it the server's catalog folder and both see the
same models and the same agreements:

```sh
TURBO_ZOO_HOME=zoo cargo run --release -p turbo-zoo -- accept CC-BY-SA-4.0
```

`CC-BY-SA-4.0` is the short name the catalog has for CC BY-SA 4.0. The
command prints where the licence's text is and records nothing. The
same command with `--yes` at the end, once you have read the text,
records your agreement. Then `fetch` installs:

```sh
TURBO_ZOO_HOME=zoo cargo run --release -p turbo-zoo -- fetch turbo-en-ewt-deps-modernbert-base-lora16-1
```

## Where to go next

- Stop the server, start it with the same command and click **Run**
  here. Every card you installed reads **Installed**, with a **Load**
  button. One click on each brings it back, and nothing is fetched
  again.
- Take your agreement back. In a terminal at the repository root, run
  `TURBO_ZOO_HOME=zoo cargo run --release -p turbo-zoo -- revoke CC-BY-SA-4.0`.
  The two models' files stay where they are, and a server that has
  them loaded keeps them until it stops. After that they load again
  only once you agree again: click **Run** here and the
  **Dependencies** card asks.
- Change the question. Type **Who was waiting in India?** into the
  box above the sample and click **Run**. The scores are now 0.076,
  0.053 and 0.444. Sentence 3 wins, the one with Bombay and Calcutta,
  and the word India is in none of the three.
- Change the sample. It is a box too, so every card can run on a
  sentence of your own.
- See everything the catalog has. Open the workbench's **Models** tab
  and click **Read the catalog**. It lists all 54 entries, with a box
  to filter them by name, purpose, kind, language or licence. Most of
  them are not models that this page could load with a click: they
  are published as their authors' files, and a server loads a model
  only once it is packaged as a bundle, the way "Your first call"
  packaged one.
- [What every licence class means, and which licences are in it](../../docs/zoo.md).
- [The catalog's calls](../../docs/grpc-catalog.md).
- [Where each model and dataset comes from](../../docs/licences.md).
