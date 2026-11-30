//! MASC, the Manually Annotated Sub-Corpus of the Open American National
//! Corpus: OpenNLP's `opennlp.tools.formats.masc` readers.
//!
//! A MASC document is a text file and stand-off annotation files in GrAF
//! XML, tied together by a header (`.hdr`) that names each file by an
//! `f.id`: `f.text` (the text), `f.seg` (quarks, the smallest regions of
//! text), `f.s` (sentence regions), `f.penn` (Penn tokens: nodes linked to
//! quarks, with `msd` tags and `base` forms) and `f.ne` (named entities:
//! nodes with labels and edges to Penn tokens). Every offset is in UTF-16
//! units of the text, as Java's `String` counts them.
//!
//! [`MascCorpus`] reads a corpus directory (`MascDocumentStream`),
//! [`MascDocument::parse`] one document (`MascDocument.parseDocument`), and
//! [`samples`] has the part-of-speech, token, sentence and name sample
//! streams. Their samples' tokens are fields of the document's text, so
//! they map back to its bytes.
//!
//! The header also names the noun and verb chunks, `f.nc` and `f.vc`,
//! which OpenNLP does not read. [`MascCorpus::read_with_chunks`] reads
//! them too, [`MascDocument::add_chunks`] places each chunk in its
//! sentence as places of the sentence's Penn tokens, and
//! [`MascChunkReader`] makes a chunk sample of each sentence (`B-NP`,
//! `I-NP`, `B-VP`, `I-VP` and `O`), skipping a sentence with chunks that
//! chunk tags cannot express ([`ChunkSkip`]). This part is the port's own,
//! so there are no goldens for it; what MASC 3.0.0's chunk layers hold,
//! and so what the reader skips, is in turbo-train-recipes' README.
//!
//! The header also names the logical markup, `f.logical`.
//! [`MascCorpus::read_with_logical`] reads it,
//! [`MascDocument::add_logical`] resolves its regions, nodes and
//! annotations by id and keeps each labelled stretch in UTF-16 units
//! ([`MascLogical`]), and [`MascDocument::structure`] converts the
//! document (`cesDoc`), heading (`head`) and paragraph (`p`) blocks
//! into a `Structure` layer over the source text, ready for the
//! structure projector when the text is normalized.
//!
//! MASC is licensed CC BY 3.0 US. The test corpora here hold no MASC
//! text: they are written for the tests in its layout, and one is the
//! corpus OpenNLP's own MASC tests read (Apache License 2.0).
//!
//! # What OpenNLP does here
//!
//! These are reproduced; the tests compare every reader with the `masc`
//! goldens the JVM wrote, corrected where the port differs (below). They
//! read MASC as OpenNLP 3 reads it, so several are OpenNLP bugs that
//! shape the samples it trains on:
//!
//! - A name's end moves to one past a token only when that token is past
//!   the end found so far, which is already one past a token, so what a
//!   name keeps depends on the order the named entity file lists its
//!   tokens (`MascSentence.java:217`). Listed last to first, the first
//!   token visited sets the end and the name is whole. Listed first to
//!   last, every second token fails to move the end: a name of an even
//!   number of tokens loses its last token (the tokens 3 and 4 end at 4)
//!   and one of an odd number is whole (3, 4 and 5 end at 6). At a
//!   sentence's start the parity flips, since the token 0 does not move
//!   the end from 0: the tokens 0 and 1 end at 2, and 0, 1 and 2 end at
//!   2. A name of the first token alone is empty (`[0..0)`) in any order.
//!   MASC 3.0.0 lists 8,770 of its 9,068 entities of several tokens last
//!   to first (6,818 of an even number of tokens, 1,952 of an odd one),
//!   98 first to last (all of an even number) and 200 in another order,
//!   so this costs few of its names.
//! - The removal of overlapping names walks a left and a right name and
//!   removes the shorter of two that overlap (the right on a tie), so
//!   overlapping names can survive, such as two over the same tokens after
//!   a shorter name that crosses both, and make `NameSample` throw. Names
//!   that start at the same token are ordered by the iteration order of a
//!   `HashMap` of entity ids.
//! - The token stream's flag for a sentence found is set once per read:
//!   after a sentence without tokens, the read skips every sentence to the
//!   end of the corpus.
//! - A sentence region is dropped unless it ends before the next starts,
//!   so a region that touches the next one (`5 9`, `9 15`) is dropped.
//! - A Penn token takes the quarks of its link even when they lie outside
//!   the sentence, so a token can appear in two sentences and its sample
//!   can start before the sentence's first token
//!   ([`MascError::NegativeTokenStart`]). A quark in several tokens lists
//!   them in reverse of the token map's iteration order.
//! - A token without an `msd` feature has a null tag, which fails its
//!   part-of-speech sample.
//! - The sentence stream joins sentences with a space and documents with
//!   a line feed after that space, and removes only the last character,
//!   so a sample that starts in a new document starts with a line feed.
//!   After its last sample it throws `NullPointerException` unless that
//!   sample was full.
//! - `reset` on the part-of-speech, token and name streams goes back to
//!   the first document whether it has what they read or not.
//! - A document without a segmentation or sentence file fails with
//!   `IOException: Stream closed`, and no sentence regions, no quarks, or a
//!   region after the last quark throw `IndexOutOfBoundsException`, which
//!   ends the whole corpus rather than skipping the document.
//! - The text is decoded as JDK 21's UTF-8 decoder decodes it, which
//!   replaces some malformed sequences with fewer U+FFFD than
//!   `String::from_utf8_lossy` (an encoded surrogate is one), so the
//!   offsets after them are the ones the annotation was written against.
//! - Element names are matched as written (SAX's `qName`), the
//!   segmentation and sentence `region` and the header's elements with
//!   `equalsIgnoreCase` (which takes `regıon` with a dotless i), the Penn
//!   and named entity elements exactly.
//!
//! Where this port differs, deliberately:
//!
//! - An anchor is an optional sign and ASCII digits. OpenNLP also reads
//!   the decimal digits of other scripts, which no corpus writes.
//! - The documents of a directory are read in the order of their names,
//!   not the file system's.
//! - The removal of overlapping names never compares a name with itself,
//!   finds a shorter name inside a longer one that starts at the same
//!   token, and keeps every name it does not remove (#1496). OpenNLP's
//!   walk, once its left index catches up with the right, finds that a
//!   name contains itself and removes it, misses a shorter name listed
//!   before a longer one of the same start, and once it has removed
//!   anything drops the last name too, so a sentence of two or more names
//!   mostly kept one or none. The `masc` goldens' name layers are
//!   corrected to match (analysis/goldens-tool/README.md).
//! - Each sentence also keeps its complete named entities as the named
//!   entity file gives them ([`MascSentence::entities`]): the tokens each
//!   links to and the span from the first to one past the last, with no
//!   overlap removed. An entity split across sentences is not clipped into
//!   fragments. OpenNLP computes no such thing; [`MascNameReader`] reads
//!   OpenNLP's names, and a trainer that wants the corpus's names builds
//!   its samples from the entities. [`MascSentence::entity_pieces`] also keeps
//!   incomplete pieces with the original entity ID and a `continues` marker
//!   on every incomplete piece. Their offsets remain those of the source tokens.
//! - Each document also keeps the entities of the file that have no
//!   complete sentence sample, with why
//!   ([`MascDocument::unplaced_entities`]): none of their tokens is in a
//!   region of the sentence file (MASC marks no sentence over most of a
//!   movie script's speaker labels), their tokens are in regions the reader
//!   drops as OpenNLP does (a region that does not end before the next
//!   starts), or the entity crosses kept sentences.
//! - The token reader can skip a sentence without a sample alone
//!   ([`EmptySentence::Skipped`]) rather than end the corpus there; the
//!   default is OpenNLP's.
//! - A directory reached again inside itself through a symbolic link is
//!   refused ([`MascError::DirectoryCycle`]).
//! - An offset inside a surrogate pair is refused
//!   ([`MascError::SplitsSurrogatePair`]); Java cuts the pair in two.
//! - The message of the `IOException` for a Penn token whose quark is not
//!   in the segmentation leaves out the stack trace Java appends to it.
//! - Annotation files are decoded as UTF-8, US-ASCII or ISO-8859-1, as
//!   `turbo_maxent::xml::decode` does; Xerces also reads UTF-16 and other
//!   encodings. A namespace prefix with no declaration is not refused.

mod chunks;
mod corpus;
mod document;
mod error;
mod logical;
pub mod samples;
pub(crate) mod text;

pub use chunks::{ChunkSkip, MascChunk, MascChunkFiles, MascChunkKind, MascChunkRead, MascChunkReader};
pub use corpus::{
    ChunkFiles, MascCorpus, SkippedDocument, read_document, read_document_with, read_document_with_logical,
};
pub use document::{
    MascDocument, MascEntity, MascEntityPiece, MascFiles, MascName, MascSentence, MascToken, MascUnplacedEntity,
    MascWarning, Quark, Unplaced,
};
pub use error::{AnnotationFile, MascError, MascStream};
pub use logical::MascLogical;
pub use samples::{
    EmptySentence, MascNameReader, MascPosReader, MascSample, MascSentenceReader, MascSentenceSample, MascTokenReader,
};
