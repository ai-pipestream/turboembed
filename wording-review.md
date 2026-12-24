# Wording review of the lessons

This review covers every `.md` file in a subfolder of `manual/`, on
`claude/lessons` at `74791e8aaf4e3d3e105d94d325e3d17e336d1cec`. No lesson
was edited. Each item gives the lesson, the current sentence, a suggested
sentence, and a short reason.

The rules used here are the "Writing rules" in `docs/manual.md`, plus
these: a sentence should read like a person wrote it; use industry terms
and never made-up vocabulary, above all near the top of a lesson; do not
put several new terms into one sentence, above all near the end of a
lesson; never use the word "caveats"; never use comparisons to feet or
ankles.

No lesson uses "caveats", and none compares anything to ankles. One
sentence uses "foot" for the bottom of a block.

Lessons with no suggestion: `manual/text/normalization.md`.

## Your first call

Lesson: `manual/start/first-call.md`

Current: Let's see how closely an embedding model connects those two ideas.

Suggested: Let's see how closely a model that turns sentences into numbers connects those two ideas.

Reason: "Embedding model" is used in the second sentence, before the next paragraph says what an embedding is. The writing rules say to explain a term before you use it, and to say what an embedding is before the lesson shows a vector.

Current: An **embedding** is a list of numbers, also called a **vector**, that represents a piece of text.

Suggested: An **embedding** is a list of numbers that represents a piece of text. That list is also called a **vector**.

Reason: Two new terms share the opening definition. The writing rules ask for the embedding first, and a vector only after that.

Current: If you already have a workbench with an embedding model loaded, all you need is a browser.

Suggested: If you already have the workbench open, the page in the browser where these lessons run, and an embedding model loaded, all you need is that browser.

Reason: "Workbench" is the first product word a new reader meets, and this lesson never says what it is.

Current: Models that read the whole sentence, such as transformer models, can tell them apart.

Suggested: Models that read the whole sentence at once, and keep the order of the words, can tell them apart.

Reason: "Transformer" is a new term with no plain meaning beside it, in the first lesson.

Current: Port 8081 accepts gRPC calls from programs.

Suggested: Port 8081 accepts calls from programs, over a protocol called gRPC.

Reason: gRPC appears here with no gloss. The next section uses the name again and still does not say what it is.

Current: The two long strings are the original sentences encoded in base64, the way protobuf represents bytes in the JSON input to `grpcurl`.

Suggested: The two long strings are the original sentences, written in base64 so that the JSON you pass to `grpcurl` can carry bytes.

Reason: One sentence introduces base64, protobuf, JSON and `grpcurl` together. Protobuf is not explained anywhere in the lesson.

## Loading models

Lesson: `manual/start/loading-models.md`

Current: The sample with its places, dates and money marked, a card with what the server finds with no model, and one card for each of the four models. Each says what the model does, how big it is and what its licence asks, and has one button. Once a model is loaded, its card shows what it finds in the sample.

Suggested: The sample with its places, dates and money marked, then one card for the server with no model and one card for each of the four models, each card saying what that model finds once it is loaded.

Reason: The writing rules ask for one sentence in a caption. This caption is three.

Current: Each is close to 600 MiB, because most of each one is the network it is built on, ModernBERT-base.

Suggested: Each is close to 600 MiB, because most of each one is the neural network it is built on, ModernBERT-base.

Reason: "Network" on its own reads as a computer network. "Neural network" is the industry term, and this is the first time the lesson needs it.

Current: These are our short readings, written so that you know what you are agreeing to, and each card says so.

Suggested: These are our short summaries of the licences, written so that you know what you are agreeing to, and each card says so.

Reason: "Readings" is not the usual word for a short account of a licence. A reader can take it to mean the licence text itself, which the next sentence then contrasts.

## Views and offsets

Lesson: `manual/start/views-and-offsets.md`

Current: Its ready-made pipelines, such as `default-v1`, read your text exactly as you sent it.

Suggested: Its ready-made lists of steps, such as `default-v1`, read your text exactly as you sent it.

Reason: "Pipeline" is used here before any lesson says what it is. The document graph lesson later calls the same thing a profile.

Current: A string in Java or JavaScript counts UTF-16 units, and a string in Python counts code points.

Suggested: A string in Java or JavaScript counts UTF-16 units, and a string in Python counts characters, which Unicode calls code points.

Reason: "Code points" is used in this sentence and defined only after the figure. The writing rules say to explain a term before you use it.

## Tokens, sentences and subwords

Lesson: `manual/text/tokens-sentences-subwords.md`

Current: The model that turns it into a vector counts 51 subwords, because it reads neither sentences nor words.

Suggested: The model that turns it into a vector counts 51 pieces, some of them whole words and some of them parts of words, because it reads neither sentences nor words.

Reason: "Subwords" is the new term of this lesson, and the opening uses it before the later section says what a subword is.

Current: people: a search result shows a sentence, and a chunk ends at one

Suggested: people: a search result shows a sentence, and a passage kept for search ends at one

Reason: "Chunk" belongs to a later lesson. A reader of this table has not been told what a chunk is.

Current: That is how **WordPiece** writes them, the kind of tokenizer this model shares with BERT.

Suggested: That is how **WordPiece** writes them, the kind of tokenizer this model uses. BERT, a widely used language model, writes them the same way.

Reason: WordPiece is named and BERT is left unexplained in the same sentence. A reader who has never used TurboEmbed may know neither name.

Current: Two Japanese sentences split into 24 words and into the 27 subwords of a model that learned Japanese. Choose the other model and 7 of the words have no subword under them.

Suggested: Two Japanese sentences split into 24 words and into the 27 subwords of a model that learned Japanese, and into the split from the other model, where 7 of the words have no subword under them.

Reason: The caption is two sentences. The writing rules ask for one.

## Numbers, dates, money and quantities

Lesson: `manual/values/numbers-dates-money.md`

Current: A notice of four lines. Every number, amount of money, quantity, date and time in it is marked, and its value stands beside it.

Suggested: A notice of four lines, with every number, amount of money, quantity, date and time marked and its value beside it.

Reason: The caption is two sentences. The writing rules ask for one.

Current: Each row is a **mention**, which is the word NLP uses for a stretch of text that names something.

Suggested: Each row is a **mention**, the usual word in language processing for a stretch of text that names something.

Reason: "NLP" is an abbreviation the lesson never expands. The later sentences that say "NLP papers" and "NLP tools" have the same gap.

Current: NLP papers call it the document creation time.

Suggested: Papers on language processing call it the document creation time.

Reason: Same unexplained abbreviation, after "document date" has already been said in plain words.

Current: The `timex` is the value in **TIMEX3**, a notation that many NLP tools share.

Suggested: The `timex` is the value in **TIMEX3**, a notation that many tools for dates and times share.

Reason: TIMEX3 is named and glossed. "NLP" in the same sentence is a second unexplained term.

## Embeddings and similarity

Lesson: `manual/vectors/embeddings-and-similarity.md`

Current: The cosine between every pair of five sentences. Read the first row to compare the first sentence with the other four.

Suggested: The cosine between every pair of five sentences, with the first row comparing the first sentence with the other four.

Reason: The caption is two sentences. The writing rules ask for one.

## Centroids

Lesson: `manual/vectors/centroids.md`

Current: That is called **clustering**, each group is a **cluster**, and k is the number of clusters, which you choose.

Suggested: That is called **clustering**. Each group is a **cluster**, and k is the number of clusters, which you choose.

Reason: Clustering, cluster and k arrive in one sentence, just after K-means. The next sentences can carry the rest.

Current: The library refuses that case with `embedding centroid has zero norm and cannot be L2-normalized`.

Suggested: The library refuses that case with `embedding centroid has zero norm and cannot be L2-normalized`, which means the average has length 0 and cannot be scaled to length 1.

Reason: The quoted message uses "norm" and "L2", and the lesson never says what those words mean. The sentence before it already says the length is 0.

Current: Each cosine is divided by a number called the **temperature**, the constant e is raised to that power, and each result is divided by the sum of all three.

Suggested: Each cosine is divided by a number called the **temperature**, then e, a constant of about 2.718, is raised to that power, and each result is divided by the sum of all three.

Reason: "The constant e" is used as if the reader already knows it. The worked example that follows uses the number without ever naming what e is.

## Chunking as an exact optimization

Lesson: `manual/chunking/exact-cuts.md`

Current: Chunking as an exact optimization

Suggested: Chunking by the lowest cost

Reason: The title is the first line of the lesson, and "exact optimization" is not a phrase the lesson explains. The body later says what "exact" means, and never says what "optimization" means. The summary already states the idea in plain words.

Current: Seventeen sentences with the cost of every boundary between them, and two ways to split them into chunks of at most 64 tokens. Greedy chunking costs 4510 and optimal chunking 3106.

Suggested: Seventeen sentences with the cost of every boundary between them, and two ways to split them into chunks of at most 64 tokens, where greedy chunking costs 4510 and the lowest-cost split costs 3106.

Reason: The caption is two sentences. "Optimal" and "greedy" are also used here before the numbered steps say what those two ways do.

## The document graph

Lesson: `manual/graph/document-graph.md`

Current: Get everything the server found in a document as one object, see its layers stacked over the text, save it to a file, load it again and export it to CoNLL-U, CSV and other formats.

Suggested: Get everything the server found in a document as one object, see its layers stacked over the text, save it to a file, load it again and export it to the formats other tools read.

Reason: CoNLL-U is in the summary, at the top of the lesson, and the lesson explains it only in the formats section near the end.

Current: In a real pipeline you want all of it together.

Suggested: In a real program that analyzes documents, you want all of it together.

Reason: "Pipeline" appears in the opening paragraph. The next section uses it again and only then says that TurboEmbed calls a ready-made pipeline a profile.

Current: The table at the foot of the block then lists the four chunks, and its column **details** has the tokens of each.

Suggested: The table at the bottom of the block then lists the four chunks, and its column **details** has the tokens of each.

Reason: "Foot" is a comparison to a foot. The review rules say never to use comparisons to feet or ankles.

Current: The answer of the first block carried the graph twice: once as protobuf messages, which is what the picture drew, and once as one run of bytes in the graph's own format.

Suggested: The answer of the first block carried the graph twice: once as the structured messages the picture drew, and once as one run of bytes in the graph's own format.

Reason: "Protobuf" is used with no plain meaning. Earlier lessons mention it only in passing, next to `grpcurl`.

Current: Serialization is deterministic, so the same document always becomes the same bytes.

Suggested: The server always writes the same document as the same bytes.

Reason: "Serialization" and "deterministic" are two new terms in one sentence. The clause after "so" already says the fact in plain words.

Current: taggers and parsers are trained on CoNLL-U, the annotation tool brat has its standoff format, and a spreadsheet reads CSV.

Suggested: taggers and parsers are trained on CoNLL-U, a table with one word on each line. The annotation tool brat keeps its marks in a separate file, and a spreadsheet reads CSV.

Reason: CoNLL-U, brat, standoff and CSV land in one sentence. The table below explains each format, but this sentence is where a reader first meets four names at once.

## Streaming analysis

Lesson: `manual/document/streaming.md`

Current: It takes nine steps to analyze a whole book, and the first of them has finished long before the last.

Suggested: It takes nine steps to analyze a whole book, as [The document graph](../graph/document-graph.md) shows, and the first of them has finished long before the last.

Reason: The opening counts nine steps and does not say what a step is. A reader who starts here has no picture of those nine steps until the table further down.

Current: Each message is an **event**, and the picture has one row for each:

Suggested: Each message is an **event**, a report that something in the analysis has happened, and the picture has one row for each:

Reason: "Event" is bolded as a new term and then used as the name of the rows. The sentence never says what the word means beyond "message".
