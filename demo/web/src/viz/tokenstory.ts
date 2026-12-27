// The frames of the `run tokens` figure: one text split three ways, into
// sentences, words and the subwords a model reads (`pieces` in this
// file), each row drawn in on its own frame, then a frame for each thing worth a second look. Also the
// reading of one word, its close-up and the rows of the two tables. A
// frame is data; learn/tokenrows.ts draws it. Spans are UTF-8 bytes of
// the text; cells are its characters (code points).

import { counts, spanDecoder, type Counts } from "./units.js";

export interface Span {
  start: number;
  end: number;
}

/** A word: its span, the sentence the server puts it in (from 0), and its text. */
export interface Word {
  span: Span;
  sentence?: number;
}

/** A subword: its span, its id in the model's vocabulary, and the word the server gives it to (from 0). */
export interface Piece {
  span: Span;
  id: number;
  word?: number;
}

/** What the server answered, in the terms of the lesson. */
export interface TokenDoc {
  text: string;
  model: string;
  sentences: Span[];
  words: Word[];
  pieces: Piece[];
}

export type RowKey = "sentences" | "words" | "pieces";
export const ROWS: readonly RowKey[] = ["sentences", "words", "pieces"];

export type FrameKind = "text" | "sentences" | "stops" | "words" | "joins" | "pieces" | "spelled" | "between" | "long" | "unread" | "end";

export interface TokenFrame {
  kind: FrameKind;
  says: string;
  /** The rows shown. */
  rows: RowKey[];
  /** The row being cut in on this frame, or null. */
  cutting: RowKey | null;
  /** The word in focus, or null. */
  focus: number | null;
  /** Cells with a ring round them, and whether the rings are faint (after the frame that rings them). */
  rings: number[];
  faint: boolean;
  /** Pieces this frame points at. */
  marked: number[];
}

/** The characters that can end a sentence, and those that may stand between one and the sentence's end. */
export const MARKS = new Set([".", "!", "?", "\u2026", "\u3002", "\uff01", "\uff1f"]);
export const CLOSERS = new Set(['"', "'", "\u201d", "\u2019", ")", "]", "\u00bb"]);

const enc = new TextEncoder();
const space = (ch: string): boolean => /\s/u.test(ch);
const plural = (k: number, one: string, many: string): string => `${k} ${k === 1 ? one : many}`;
/** The marks around a run of the reader's own text in what the figure says: the page sets each such run apart for right-to-left text. */
export const ISOLATE = { open: "\u2068", close: "\u2069" };
/** A run of the reader's text, set apart. */
export const own = (t: string): string => `${ISOLATE.open}${t}${ISOLATE.close}`;
const q = (t: string): string => `"${own(t)}"`;

/** A sentence of the figure without the marks that set the reader's text apart: what the reader sees. */
export function plain(said: string): string {
  return said.replace(/[\u2068\u2069]/gu, "");
}

/** `"a", "b" and "c"`: a list as a sentence names it. */
export function joined(items: readonly string[]): string {
  if (items.length <= 1) return items[0] ?? "";
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** A list of names, the first three and `and N more` when there are more than `most`. */
function listed(items: readonly string[], most: number, keep: number): string {
  if (items.length <= most) return joined(items);
  return `${items.slice(0, keep).join(", ")} and ${items.length - keep} more`;
}

/** Cells `[from, to)` of a span of bytes: from the cell it starts in to the cell it ends in. */
export function cellsOf(c: Counts, s: Span): [number, number] {
  const b = c.utf8;
  let from = 0;
  while (from + 1 < b.length && b[from + 1] <= s.start) from++;
  let to = from;
  while (to < b.length - 1 && b[to] < s.end) to++;
  return [Math.min(from, c.chars.length), Math.max(to, from)];
}

const overlap = (a: Span, b: Span): boolean => a.start < b.end && b.start < a.end;

/** What the frames, the reading line and the tables are worked out from. */
export interface Facts {
  c: Counts;
  bytes: Uint8Array;
  /** The text under a span. */
  textOf(s: Span): string;
  sentenceCells: [number, number][];
  wordCells: [number, number][];
  pieceCells: [number, number][];
  /** For each piece, the words it lies in (by overlap); for each word, the pieces that lie in it. */
  wordsOfPiece: number[][];
  piecesOfWord: number[][];
  /** Pieces in no word, and words with no piece. */
  loose: number[];
  unread: number[];
  /** Words that are exactly one piece. */
  single: number[];
  /** Each piece's lane in the pieces row: the first in which it overlaps no piece before it. */
  lanes: number[];
}

/** The first lane in which each span overlaps no span before it in that lane. */
export function lanesOf(spans: readonly [number, number][]): number[] {
  const ends: number[] = [];
  return spans.map(([from, to]) => {
    let lane = ends.findIndex((e) => e <= from);
    if (lane < 0) lane = ends.length;
    ends[lane] = to;
    return lane;
  });
}

export function factsOf(doc: TokenDoc): Facts {
  const c = counts(doc.text);
  const bytes = enc.encode(doc.text);
  const wordsOfPiece = doc.pieces.map((p) => doc.words.flatMap((w, k) => (overlap(p.span, w.span) ? [k] : [])));
  const piecesOfWord = doc.words.map((w) => doc.pieces.flatMap((p, k) => (overlap(p.span, w.span) ? [k] : [])));
  const pieceCells = doc.pieces.map((p) => cellsOf(c, p.span));
  return {
    c,
    bytes,
    textOf: (s) => spanDecoder.decode(bytes.subarray(s.start, s.end)),
    sentenceCells: doc.sentences.map((s) => cellsOf(c, s)),
    wordCells: doc.words.map((w) => cellsOf(c, w.span)),
    pieceCells,
    wordsOfPiece,
    piecesOfWord,
    loose: wordsOfPiece.flatMap((ws, k) => (ws.length ? [] : [k])),
    unread: piecesOfWord.flatMap((ps, k) => (ps.length ? [] : [k])),
    single: doc.words.flatMap((w, k) => (doc.pieces.filter((p) => p.span.start === w.span.start && p.span.end === w.span.end).length === 1 ? [k] : [])),
    lanes: lanesOf(pieceCells),
  };
}

/** The marks of the text that can end a sentence, by cell, and whether each ends one. */
export function marksOf(doc: TokenDoc, f: Facts): { cell: number; ends: boolean; name: string | null }[] {
  const chars = f.c.chars;
  const ends = f.sentenceCells.map((s) => s[1]);
  const out: { cell: number; ends: boolean; name: string | null }[] = [];
  chars.forEach((ch, i) => {
    if (!MARKS.has(ch)) return;
    const closes = ends.some((e) => {
      if (e <= i) return false;
      for (let j = i + 1; j < e; j++) if (!CLOSERS.has(chars[j])) return false;
      return true;
    });
    let from = i;
    while (from > 0 && !space(chars[from - 1]) && !MARKS.has(chars[from - 1])) from--;
    const run = chars.slice(from, i).join("");
    out.push({ cell: i, ends: closes, name: run && i - from <= 12 ? run : null });
  });
  return out;
}

/** How many characters of the text some word covers. */
function covered(f: Facts): boolean[] {
  const on = new Array<boolean>(f.c.chars.length).fill(false);
  for (const [a, b] of f.wordCells) for (let i = a; i < b; i++) on[i] = true;
  return on;
}

const isPunct = (ch: string): boolean => /[\p{P}\p{S}]/u.test(ch);

function wordsSays(doc: TokenDoc, f: Facts): string {
  const n = doc.words.length;
  const total = f.c.chars.length;
  const on = covered(f);
  const k = on.filter(Boolean).length;
  const head = `Words: ${n}.`;
  if (k === total) return `${head} ${n === 1 ? "It covers" : "Together they cover"} every character of the text.`;
  const left = f.c.chars.filter((_, i) => !on[i]);
  const spaces = left.some(space);
  const punctLeft = left.filter(isPunct).length;
  const punctIn = f.c.chars.filter((ch, i) => on[i] && isPunct(ch)).length;
  const others = left.some((ch) => !space(ch) && !isPunct(ch));
  const share = punctIn === 0 ? "" : punctLeft > punctIn ? "most " : "some ";
  let tail = "";
  if (!others && spaces && punctLeft) tail = `: spaces and ${share}punctuation are left out`;
  else if (!others && spaces) tail = ": the spaces are left out";
  else if (!others && punctLeft) tail = `: ${share}punctuation is left out`;
  return `${head} ${n === 1 ? "It covers" : "They cover"} ${k} of the ${total} characters${tail}.`;
}

/** The sentences of frame `joins`, and the word it looks at. */
function joinsOf(doc: TokenDoc, f: Facts): { says: string; focus: number } | null {
  const chars = f.c.chars;
  const parts: string[] = [];
  let focus: number | null = null;
  // The first run of characters with no white space that holds two or more words.
  let i = 0;
  while (i < chars.length) {
    if (space(chars[i])) {
      i++;
      continue;
    }
    let j = i;
    while (j < chars.length && !space(chars[j])) j++;
    const inside = f.wordCells.flatMap(([a, b], k) => (a >= i && b <= j ? [k] : []));
    if (inside.length >= 2) {
      const whole = chars.slice(0, i).every(space) && chars.slice(j).every(space);
      if (inside.length <= 4) parts.push(`${q(chars.slice(i, j).join(""))} has no space in it and is ${inside.length} words.`);
      else if (whole) parts.push(`The text puts no space between its words, and the server still finds ${inside.length}.`);
      else parts.push(`${q(chars.slice(i, j).join(""))} has no space in it, and the server still finds ${inside.length} words in it.`);
      focus = inside[0];
      break;
    }
    i = j;
  }
  // The first word that holds a character that is not a letter, a digit or a combining mark.
  for (let k = 0; k < doc.words.length; k++) {
    const [a, b] = f.wordCells[k];
    const odd = chars.slice(a, b).find((ch) => !/[\p{L}\p{N}\p{M}]/u.test(ch));
    if (odd === undefined) continue;
    const what = odd === "," ? "a comma" : odd === "." ? "a full stop" : odd === "'" || odd === "\u2019" ? "an apostrophe" : `the character ${q(odd)}`;
    parts.push(`${q(chars.slice(a, b).join(""))} has ${what} in it and is 1 word.`);
    focus ??= k;
    break;
  }
  return parts.length && focus !== null ? { says: parts.join(" "), focus } : null;
}

/** Where a piece lies against the word it is under: before or after it, and whether that is in the next word. */
function overhang(doc: TokenDoc, f: Facts, w: number, p: number): { before: string | null; after: string | null } {
  const ws = doc.words[w].span;
  const ps = doc.pieces[p].span;
  const others = f.wordsOfPiece[p];
  return {
    before: ps.start < ws.start ? (others.includes(w - 1) ? "starts in the word before it" : "starts before it") : null,
    after: ps.end > ws.end ? (others.includes(w + 1) ? "runs on into the word after it" : "runs on past it") : null,
  };
}

/** A word's pieces as the reading line names them: `"Pass" 2419`. */
const named = (doc: TokenDoc, f: Facts, p: number): string => `${q(f.textOf(doc.pieces[p].span))} ${doc.pieces[p].id}`;

/** The pieces in no word that the server lists with word `w`. */
export function listedWith(doc: TokenDoc, f: Facts, w: number): number[] {
  return f.loose.filter((p) => doc.pieces[p].word === w);
}

/**
 * The reading line for word `k`: where it is, and from the frame
 * `pieces` on (`pieces` true) what the model reads of it.
 */
export function wordReads(doc: TokenDoc, k: number, pieces: boolean, f: Facts = factsOf(doc)): string {
  const w = doc.words[k];
  const text = f.textOf(w.span);
  const sentence = w.sentence ?? doc.sentences.findIndex((s) => overlap(s, w.span));
  const inSentence = sentence !== undefined && sentence >= 0 ? `, in sentence ${sentence + 1}` : "";
  const where = `${q(text)} is word ${k + 1} of ${doc.words.length}${inSentence}, at bytes ${w.span.start} to ${w.span.end}.`;
  if (!pieces) return where;
  const ps = f.piecesOfWord[k];
  const out = [where];
  if (!ps.length) out.push("No subword covers it.");
  else {
    const spans = ps.map((p) => doc.pieces[p].span);
    const exact = ps.length === 1 && spans[0].start === w.span.start && spans[0].end === w.span.end;
    // Whether the pieces together cover every byte of the word.
    let reach = w.span.start;
    for (const s of [...spans].sort((a, b) => a.start - b.start)) if (s.start <= reach) reach = Math.max(reach, s.end);
    const cover = reach >= w.span.end;
    const hangs = ps.map((p) => ({ p, ...overhang(doc, f, k, p) })).filter((h) => h.before || h.after);
    const how = (h: { before: string | null; after: string | null }): string => [h.before, h.after].filter(Boolean).join(" and ");
    if (exact) out.push(`It is 1 subword, ${named(doc, f, ps[0])}.`);
    else if (ps.length === 1 && cover) out.push(`The subword ${named(doc, f, ps[0])} covers it, and ${how(hangs[0])}.`);
    else {
      const list = joined(ps.map((p) => named(doc, f, p)));
      if (!cover) out.push(`${ps.length === 1 ? "A subword covers" : "Subwords cover"} only part of it: ${list}.`);
      else if (hangs.length) out.push(`${ps.length} subwords cover it: ${list}.`);
      else out.push(`It is ${ps.length} subwords: ${list}.`);
      for (const h of hangs) out.push(`${q(f.textOf(doc.pieces[h.p].span))} ${how(h)}.`);
    }
  }
  const extra = listedWith(doc, f, k);
  if (extra.length) {
    const after = extra.every((p) => doc.pieces[p].span.start >= w.span.end);
    const before = extra.every((p) => doc.pieces[p].span.end <= w.span.start);
    const side = after ? "after it" : before ? "before it" : "by it";
    const texts = joined(extra.map((p) => q(f.textOf(doc.pieces[p].span))));
    const ids = joined(extra.map((p) => String(doc.pieces[p].id)));
    out.push(extra.length === 1 ? `The ${texts} ${side} is subword ${ids}, which the server lists with this word.` : `The ${texts} ${side} are subwords ${ids}, which the server lists with this word.`);
  }
  return out.join(" ");
}

/** One tile of the close-up of a word. */
export interface Tile {
  text: string;
  /** The piece's id, or null for the tile of a word with no piece. */
  id: number | null;
  piece: number | null;
  /** In no word, listed with this one by the server. */
  listed: boolean;
  note: string | null;
}

/** The close-up of word `k`: its pieces in the order they lie, then the pieces in no word the server lists with it. */
export function closeUp(doc: TokenDoc, k: number, f: Facts = factsOf(doc)): Tile[] {
  const ps = f.piecesOfWord[k];
  const w = doc.words[k].span;
  if (!ps.length) return [{ text: f.textOf(w), id: null, piece: null, listed: false, note: "no subword" }];
  const tiles: Tile[] = ps.map((p) => {
    const s = doc.pieces[p].span;
    const note = [s.start < w.start ? "starts before this word" : null, s.end > w.end ? "runs on past this word" : null].filter(Boolean).join(", ");
    return { text: f.textOf(s), id: doc.pieces[p].id, piece: p, listed: false, note: note || null };
  });
  for (const p of listedWith(doc, f, k)) tiles.push({ text: f.textOf(doc.pieces[p].span), id: doc.pieces[p].id, piece: p, listed: true, note: null });
  return tiles;
}

/** The word with the most pieces lying in it, the first on a tie, or null. */
export function mostPieces(f: Facts): number | null {
  let best: number | null = null;
  f.piecesOfWord.forEach((ps, k) => {
    if (ps.length && (best === null || ps.length > f.piecesOfWord[best].length)) best = k;
  });
  return best;
}

/** The note line above the picture. */
export function noteOf(doc: TokenDoc): string {
  const b = enc.encode(doc.text).length;
  return `The server answered: ${plural(doc.sentences.length, "sentence", "sentences")}, ${plural(doc.words.length, "word", "words")} and ${plural(doc.pieces.length, "subword", "subwords")} in ${plural(b, "byte", "bytes")}. The subwords are those of ${doc.model}.`;
}

/** The frames of one answer. */
export function story(doc: TokenDoc, f: Facts = factsOf(doc)): TokenFrame[] {
  const out: TokenFrame[] = [];
  const nW = doc.words.length;
  const nP = doc.pieces.length;
  const total = f.c.chars.length;
  let rows: RowKey[] = [];
  let rings: number[] = [];
  const push = (kind: FrameKind, says: string, more: Partial<TokenFrame> = {}): void => {
    const cutting = more.cutting ?? null;
    if (cutting) rows = [...rows, cutting];
    out.push({ kind, says, rows, cutting, focus: null, rings, faint: kind !== "stops", marked: [], ...more });
  };

  push("text", `This is the text you sent: ${plural(total, "character", "characters")}. The server split it three ways.`);

  // Sentences, and the marks that end them or not.
  const marks = marksOf(doc, f);
  const ending = marks.filter((m) => m.ends).length;
  const head = `Sentences: ${doc.sentences.length}.`;
  let said: string;
  if (!marks.length) said = `${head} The text has no full stop, question mark or exclamation mark.`;
  else if (marks.length === 1) said = `${head} The text has 1 punctuation mark that can end a sentence, and it ${ending ? "does" : "does not"}.`;
  else {
    const tail = ending === marks.length ? "and each of them does" : ending === 0 ? "and none of them does" : ending === 1 ? "and 1 of them does" : `and ${ending} of them do`;
    said = `${head} The text has ${marks.length} punctuation marks that can end a sentence, ${tail}.`;
  }
  push("sentences", said, { cutting: "sentences" });
  const idle = marks.filter((m) => !m.ends);
  if (idle.length) {
    rings = idle.map((m) => m.cell);
    const names = idle.flatMap((m) => (m.name ? [q(m.name)] : []));
    const some = names.length < idle.length;
    let says: string;
    if (marks.length === 1) says = names.length ? `The one after ${names[0]} ends no sentence.` : "It ends no sentence.";
    else {
      const count = idle.length === 1 ? "1 of them ends no sentence" : `${idle.length} of them end no sentence`;
      const which = names.length === 1 ? `the one after ${names[0]}` : `the ones after ${listed(names, 4, 3)}`;
      says = names.length ? `${count}: ${some ? "among them " : ""}${which}.` : `${count}.`;
    }
    push("stops", says);
  }

  // Words.
  push("words", nW ? wordsSays(doc, f) : "The server found no word in this text.", { cutting: "words" });
  const joins = nW ? joinsOf(doc, f) : null;
  if (joins) push("joins", joins.says, { focus: joins.focus });

  // Pieces.
  push("pieces", `Subwords: ${nP}, from the tokenizer of ${doc.model}. A model reads neither sentences nor words. It reads the subwords in its own vocabulary.`, { cutting: "pieces" });
  let spelled: number | null = null;
  if (nW && nP) {
    const most = mostPieces(f);
    const single = f.single.length;
    const ofAll = nW === 1 ? null : single === 0 ? null : single === 1 ? `1 of the ${nW} words is 1 subword.` : `${single} of the ${nW} words are 1 subword each.`;
    if (most !== null && f.piecesOfWord[most].length > 1) {
      spelled = most;
      const ps = f.piecesOfWord[most].map((p) => q(f.textOf(doc.pieces[p].span)));
      const list = ps.length <= 6 ? joined(ps) : `${ps.slice(0, 5).join(", ")} and ${ps.length - 5} more`;
      const rest = ofAll ?? (nW === 1 ? "" : "No word is exactly 1 subword.");
      push("spelled", `${q(f.textOf(doc.words[most].span))} is 1 word and ${ps.length} subwords: ${list}.${rest ? ` ${rest}` : ""}`, { focus: most });
    } else {
      spelled = most;
      const tail = nW === 1 ? (single ? "the one word is 1 subword." : "the one word is not exactly 1 subword.") : single === 0 ? `none of the ${nW} words is exactly 1 subword.` : single === nW ? `each of the ${nW} words is 1 subword.` : single === 1 ? `1 of the ${nW} words is 1 subword.` : `${single} of the ${nW} words are 1 subword each.`;
      push("spelled", `No word here is split into more than one subword: ${tail}`, { focus: most });
    }
  }
  if (nW && f.loose.length) {
    const p = f.loose[0];
    const piece = doc.pieces[p];
    const text = q(f.textOf(piece.span));
    const w = piece.word;
    let which: string;
    if (w !== undefined && w < nW) {
      const side = piece.span.start >= doc.words[w].span.end ? "after" : "before";
      which = `the ${text} ${side} ${q(f.textOf(doc.words[w].span))}`;
    } else which = piece.span.start === 0 ? `${text} at the start of the text` : `${text} at bytes ${piece.span.start} to ${piece.span.end}`;
    const says = f.loose.length === 1 ? `1 subword is in no word, ${which}.` : `${f.loose.length} subwords are in no word, the first of them ${which}.`;
    push("between", `${says} The model reads punctuation too.`, { focus: w !== undefined && w < nW ? w : null, marked: f.loose });
  }
  const long = f.wordsOfPiece.findIndex((ws) => ws.length >= 2);
  if (nW && long >= 0) {
    const ws = f.wordsOfPiece[long];
    const names = listed(ws.map((k) => q(f.textOf(doc.words[k].span))), 4, 3);
    push("long", `A subword can be longer than a word: ${q(f.textOf(doc.pieces[long].span))} covers the ${ws.length} words ${names}.`, { focus: ws[0], marked: [long] });
  }
  if (nW && f.unread.length) {
    const first = f.unread[0];
    const name = q(f.textOf(doc.words[first].span));
    const says = f.unread.length === 1 ? `There is 1 word that no subword covers, ${name}. It never reaches the model.` : `There are ${f.unread.length} words that no subword covers, starting with ${name}. They never reach the model.`;
    push("unread", says, { focus: first });
  }
  push("end", `One text, split three ways: ${plural(doc.sentences.length, "sentence", "sentences")}, ${plural(nW, "word", "words")} and ${plural(nP, "subword", "subwords")}. A token the model drops can still count toward its limit.`, { focus: spelled });
  return out;
}

/** The rows of the table of sentences: number, bytes, words and pieces (by overlap), and a last row for the whole text. */
export function sentenceTable(doc: TokenDoc): string[][] {
  const rows = doc.sentences.map((s, i) => [String(i + 1), `${s.start}..${s.end}`, String(doc.words.filter((w) => overlap(w.span, s)).length), String(doc.pieces.filter((p) => overlap(p.span, s)).length)]);
  rows.push(["all", String(enc.encode(doc.text).length), String(doc.words.length), String(doc.pieces.length)]);
  return rows;
}

/**
 * The rows of the table of words: number, sentence, bytes, text and its
 * subwords (`subwordsOf`). `none` is a word no subword touches. The
 * reader's text is set apart (`plain` takes the marks off): the
 * terminal program prints the same cells.
 */
export function wordTable(doc: TokenDoc, f: Facts = factsOf(doc)): string[][] {
  return doc.words.map((w, k) => [String(k + 1), w.sentence === undefined ? "-" : String(w.sentence + 1), `${w.span.start}..${w.span.end}`, own(f.textOf(w.span)), subwordsOf(doc, k, f).join(", ") || "none"]);
}

/**
 * The subwords of word `k`, each with its id, as its row lists them:
 * any that reaches into the word but is listed with another one, in
 * round brackets, then those the server lists with it (by `tokenIndex`).
 */
export function subwordsOf(doc: TokenDoc, k: number, f: Facts = factsOf(doc)): string[] {
  const into = f.piecesOfWord[k].filter((p) => doc.pieces[p].word !== k).map((p) => `(${own(f.textOf(doc.pieces[p].span))} ${doc.pieces[p].id})`);
  const listed = doc.pieces.flatMap((p) => (p.word === k ? [`${own(f.textOf(p.span))} ${p.id}`] : []));
  return [...into, ...listed];
}

/** The reading line's word on a piece the picture draws in two parts, one at the end of a line and one at the start of the next. */
export function wrapReads(doc: TokenDoc, f: Facts, word: number, wrapped: ReadonlySet<number>): string {
  const ps = f.piecesOfWord[word].filter((p) => wrapped.has(p));
  return ps.map((p) => `The two parts of ${q(f.textOf(doc.pieces[p].span))} at the end of one line and the start of the next are one subword.`).join(" ");
}

/** At most this many characters are drawn. */
export const PICTURE_MOST = 1200;

/**
 * How many characters of the text the picture draws: all of them, or
 * the first `most`, ending at the end of a word when one ends in the
 * last 60, and never between a character and a mark that sits on it.
 */
export function pictureCells(f: Facts, most = PICTURE_MOST): number {
  const total = f.c.chars.length;
  if (total <= most) return total;
  const ends = f.wordCells.map((w) => w[1]).filter((e) => e <= most && e >= most - 60);
  if (ends.length) return Math.max(...ends);
  let k = most;
  while (k > 1 && cellWidth(f.c.chars[k]) === 0 && f.c.chars[k] !== "\n") k--;
  return k;
}

/**
 * How many cells a character takes in the picture: a full-width
 * character (East Asian Wide or Fullwidth: kana, kanji, full-width
 * punctuation, Hangul, emoji) two, a combining mark none (it is drawn
 * on the character before it), a line break none, and anything else one.
 */
export function cellWidth(ch: string): number {
  if (ch === "\n" || /\p{M}/u.test(ch)) return 0;
  const cp = ch.codePointAt(0) as number;
  const wide =
    (cp >= 0x1100 && cp <= 0x115f) ||
    (cp >= 0x2e80 && cp <= 0x303e) ||
    (cp >= 0x3041 && cp <= 0x33ff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0xa000 && cp <= 0xa4cf) ||
    (cp >= 0xac00 && cp <= 0xd7a3) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0xfe30 && cp <= 0xfe4f) ||
    (cp >= 0xff00 && cp <= 0xff60) ||
    (cp >= 0xffe0 && cp <= 0xffe6) ||
    (cp >= 0x1f300 && cp <= 0x1f64f) ||
    (cp >= 0x1f900 && cp <= 0x1f9ff) ||
    (cp >= 0x20000 && cp <= 0x3fffd);
  return wide ? 2 : 1;
}

/** Where each character starts, in cells from the start of the text, with the end of the text as a last entry. */
export function columnsOf(chars: readonly string[]): number[] {
  const out = [0];
  for (const ch of chars) out.push(out[out.length - 1] + cellWidth(ch));
  return out;
}

/**
 * The characters in lines of at most `perLine` cells, as ranges of
 * characters `[from, to)`: as viz/ladder.ts's `lines`, but measured in
 * cells, so a full-width character counts twice. `breaks` says where a
 * line must or may start; a run with no such place is cut where the line
 * is full, and a line always holds at least one character.
 */
export function linesByCells(cols: readonly number[], breaks: readonly ("must" | "may" | null)[], perLine: number): [number, number][] {
  const n = cols.length - 1;
  const per = Math.max(2, Math.floor(perLine));
  const out: [number, number][] = [];
  let from = 0;
  while (from < n) {
    let to = -1;
    let full = from + 1;
    for (let i = from + 1; i <= n && cols[i] - cols[from] <= per; i++) {
      full = i;
      if (breaks[i] === "must") {
        to = i;
        break;
      }
      if (i === n || breaks[i] === "may") to = i;
    }
    if (to < 0) to = full;
    out.push([from, to]);
    from = to;
  }
  return out;
}
