// The frames of `run views`: the text as it was sent, its changes named
// and labelled, the normalized copy the server read, the changes played
// one kind at a time, the words found, and one word mapped back to its
// place in the text that was sent. A frame is data: which
// parts show, which kinds have turned, what has the focus, and one
// sentence. No page here: it is tested under Node.

import { spanDecoder } from "./units.js";
import type { ViewDoc, Word } from "../learn/viewdoc.js";
import { FOLD } from "../learn/viewdoc.js";
import { combining, escaped, labelled, labelOf } from "./charnames.js";
import { hidden, kindOf, kindSays, pieces, sentName, viewName, type Kind } from "./changes.js";
import type { Span } from "./views.js";

/** What has the focus: a word by its index in `doc.words`, or a change by its index in `doc.marks`. */
export type Focus = { word: number } | { mark: number };

/** One change between the two texts: where it is, what it holds on each side, and its kind. */
export interface Change {
  /** Its index in `doc.marks`. */
  at: number;
  upper: Span;
  lower: Span;
  sent: string;
  view: string;
  kind: Kind;
  /** The normalization step that made it, by its place in `doc.steps` (0 for the first): the first of the views that made it. */
  step: number;
}

/** One picture of the figure. */
export interface ViewFrame {
  /** Whether the upper panel draws its labels and tints. */
  labels: boolean;
  /** Whether the lower panel, the view, shows. */
  lower: boolean;
  /** The kinds whose changes the lower panel shows as the view holds them. */
  turned: Kind[];
  /** The kind that turns in this frame, which glows as it does; null for none. */
  turning: Kind | null;
  /** Whether the words of the view are underlined. */
  words: boolean;
  focus: Focus | null;
  /** What the zoom card shows on this frame: the focus, or else an example of what the sentence says; `sent` draws the text as sent alone. */
  card: { focus: Focus | null; part: "sent" | "both" };
  says: string;
}

const enc = new TextEncoder();
const slice = (bytes: Uint8Array, s: Span): string => spanDecoder.decode(bytes.subarray(s.start, s.end));
const bytesOf = (text: string): number => enc.encode(text).length;
const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`;

/** The changes of a document, in text order, each with its kind. */
export function changesOf(doc: ViewDoc): Change[] {
  const [up, low] = [enc.encode(doc.source), enc.encode(doc.text)];
  const folds = new Set(doc.steps.filter((s) => s.annotator === FOLD).map((s) => s.view));
  const out: Change[] = [];
  doc.marks.forEach((m, at) => {
    if (m.kind === "equal") return;
    const [sent, view] = [slice(up, m.upper), slice(low, m.lower)];
    const step = Math.max(0, doc.steps.findIndex((s) => m.by.includes(s.view)));
    out.push({ at, upper: m.upper, lower: m.lower, sent, view, kind: kindOf(sent, view, m.by.some((v) => folds.has(v))), step });
  });
  return out;
}

/**
 * The kinds present, in the order of the steps that made them: the
 * kinds of the first step in the order each first appears in the text,
 * then those of the next step. A kind two steps made stands with the
 * first.
 */
export function kindsOf(changes: Change[]): Kind[] {
  const out: Kind[] = [];
  const steps = [...new Set(changes.map((c) => c.step))].sort((a, b) => a - b);
  for (const step of steps) for (const c of changes) if (c.step === step && !out.includes(c.kind)) out.push(c.kind);
  return out;
}

/** The step a kind's changes came from first. */
const stepOf = (kind: Kind, changes: Change[]): number => Math.min(...changes.filter((c) => c.kind === kind).map((c) => c.step));

const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];
const ordinal = (k: number): string => ORDINALS[k] ?? `number ${k + 1}`;

/** What a kind's sentence adds when a later step made it: which step, and from which copy. */
export function madeLater(doc: ViewDoc, step: number, total: number): string {
  if (step <= 0) return "";
  const name = doc.steps[step]?.annotator || doc.steps[step]?.instance || "";
  const from = step === 1 ? "the normalized copy" : `the copy the ${ordinal(step - 1)} step made`;
  return ` The ${ordinal(step)} step${name ? `, ${name},` : ""} made ${total === 1 ? "it" : "them"} from ${from}.`;
}

/** `bytes 0 to 16`. */
export function bytesWords(s: Span): string {
  return `bytes ${s.start} to ${s.end}`;
}

/** What the place of a focused word reads. */
export function wordReads(w: Word): string {
  const head = `"${w.text}": ${bytesWords(w.lower)} of the view, ${bytesWords(w.upper)} of the text you sent`;
  return w.sent === w.text ? `${head}.` : `${head}, where it is written "${escaped(w.sent)}".`;
}

/** What the place of a focused change reads. */
export function changeReads(c: Change): string {
  const subject = sentName(c.sent);
  const head = `${subject.charAt(0).toUpperCase()}${subject.slice(1)} at ${bytesWords(c.upper)} of the text you sent`;
  if (c.sent === "") return `Nothing stood at byte ${c.upper.start} of the text you sent, and ${viewName(c.view)} stands at ${bytesWords(c.lower)} of the view.`;
  if (c.view === "") return `${head} was deleted: nothing stands at byte ${c.lower.start} of the view.`;
  return `${head} became ${viewName(c.view)} at ${bytesWords(c.lower)} of the view.`;
}

/** The first word written differently in the view, and the word to set beside it, if any. */
function pair(doc: ViewDoc): { first: number; other: number } | null {
  const first = doc.words.findIndex((w) => w.sent !== w.text);
  if (first < 0) return null;
  const f = doc.words[first];
  const other = doc.words.findIndex((w, k) => k !== first && w.text === f.text && w.sent !== f.sent);
  return { first, other };
}

/** The frames of `run views` for one answer. */
export function story(doc: ViewDoc): ViewFrame[] {
  const changes = changesOf(doc);
  const kinds = kindsOf(changes);
  const [sent, view] = [bytesOf(doc.source), bytesOf(doc.text)];
  const lines = doc.source.split("\n").length;
  const frames: ViewFrame[] = [];
  // The card's example: the first word written differently, else the first word, else nothing.
  const differs = doc.words.findIndex((w) => w.sent !== w.text);
  const example: Focus | null = differs >= 0 ? { word: differs } : doc.words.length ? { word: 0 } : null;
  const base: ViewFrame = { labels: false, lower: false, turned: [], turning: null, words: false, focus: null, card: { focus: null, part: "both" }, says: "" };
  const add = (f: Partial<ViewFrame>): void => {
    const last = frames[frames.length - 1] ?? base;
    const next = { ...last, turning: null, focus: null, ...f };
    // A frame with a focus shows it on the card; one before the view is shown, the example's text as sent alone.
    if (!f.card) next.card = next.focus ? { focus: next.focus, part: "both" } : { focus: example, part: next.lower ? "both" : "sent" };
    frames.push(next);
  };

  add({ says: `This is the text as it was sent: ${plural(lines, "line", "lines")}, ${plural(sent, "byte", "bytes")}.` });
  if (!changes.length) {
    add({ lower: true, says: "The server's view of this text is the text itself: nothing in it needed normalizing." });
  } else {
    const seem = changes.length === 1 ? "1 place in it is not what it seems." : `${changes.length} places in it are not what they seem.`;
    const labelled = changes.some((c) => hidden(c.sent));
    add({ labels: true, says: labelled ? `${seem} A character that a reader cannot see is drawn as a small label.` : seem });
    const diff = view - sent;
    const by = diff === 0 ? "the same length" : diff < 0 ? `${-diff} fewer` : `${diff} more`;
    add({ lower: true, says: `The server did not read this text. It read a normalized copy, called a view, of ${plural(view, "byte", "bytes")}: ${by}. Here is what changed, one kind at a time.` });
    const turned: Kind[] = [];
    for (const kind of kinds) {
      turned.push(kind);
      const these = changes.filter((c) => c.kind === kind);
      add({ turned: [...turned], turning: kind, card: { focus: { mark: these[0].at }, part: "both" }, says: kindSays(kind, these) + madeLater(doc, stepOf(kind, changes), these.length) });
    }
  }
  if (!doc.words.length) {
    add({ words: true, says: "The server found no word in the view." });
    return frames;
  }
  add({ words: true, says: `The server found ${plural(doc.words.length, "word", "words")} in the view.` });
  const p = pair(doc);
  if (changes.length && p) {
    const f = doc.words[p.first];
    add({ focus: { word: p.first }, says: `"${f.text}" is ${bytesWords(f.lower)} of the view. Mapped back through the changes, it is ${bytesWords(f.upper)} of the text you sent, where it is written "${escaped(f.sent)}".` });
    if (p.other >= 0) {
      const o = doc.words[p.other];
      const plainly = o.sent === o.text;
      const firstHidden = changes.filter((c) => c.lower.start >= f.lower.start && c.lower.end <= f.lower.end).every((c) => c.kind === "invisible");
      const written = plainly ? (firstHidden ? "written without the hidden characters" : "written as it is in the view") : `written "${escaped(o.sent)}"`;
      add({ focus: { word: p.other }, says: `"${o.text}" is also at ${bytesWords(o.lower)} of the view, which is ${bytesWords(o.upper)} of the text you sent, ${written}. In the view the two are the same word.` });
    }
  } else if (changes.length) {
    const moved = doc.words.findIndex((w) => w.upper.start !== w.lower.start || w.upper.end !== w.lower.end);
    if (moved < 0) add({ says: "Every word is at the same bytes in both." });
    else {
      const w = doc.words[moved];
      add({ focus: { word: moved }, says: `Every word is written in the view as it was sent, and only its offsets change: "${w.text}" is ${bytesWords(w.lower)} of the view and ${bytesWords(w.upper)} of the text you sent.` });
    }
  }
  add({ says: "Each word of the view is joined to its place in the text you sent." });
  return frames;
}

/** Which face a change shows in a panel on a frame: as sent, with its labels, or as the view holds it. */
export type Face = "plain" | "shown" | "view";

export function faceOf(side: "upper" | "lower", kind: Kind, frame: ViewFrame): Face {
  if (side === "upper") return frame.labels ? "shown" : "plain";
  return frame.turned.includes(kind) ? "view" : "shown";
}

/**
 * A text as a face draws it, in characters: a character nobody can see
 * as its label, a combining mark on its dotted circle; a line break, in
 * the view (`dots` false), as a space, and with the labels (`dots`
 * true) as its label. The page draws the same, so this is what a panel
 * reads aloud and copies.
 */
export function labelText(text: string, dots: boolean): string {
  let out = "";
  for (const ch of text) {
    if (ch === "\n" && !dots) out += " ";
    else if (labelled(ch)) out += labelOf(ch);
    else if (combining(ch)) out += `\u25cc${ch}`;
    else out += ch;
  }
  return out;
}

/** What a face of a change holds, as text. */
export function faceText(c: Change, face: Face): string {
  if (face === "plain") return c.sent.replace(/\n/g, " ");
  return face === "shown" ? labelText(c.sent, true) : labelText(c.view, false);
}

/** The text a panel holds on a frame: what a screen reader reads in it, and what is copied from it. */
export function panelText(doc: ViewDoc, changes: Change[], frame: ViewFrame, side: "upper" | "lower"): string {
  const [up, low] = [enc.encode(doc.source), enc.encode(doc.text)];
  const byAt = new Map(changes.map((c) => [c.at, c]));
  let out = "";
  for (const p of pieces(doc.marks, doc.words.map((w) => w.lower))) {
    const c = p.mark === null ? undefined : byAt.get(p.mark);
    if (c) out += faceText(c, faceOf(side, c.kind, frame));
    else out += side === "upper" ? slice(up, p.upper) : slice(low, p.lower);
  }
  return out;
}

/** What the keys walk, in text order: every word, and every change that lies in no word. */
export function walk(doc: ViewDoc): Focus[] {
  const out: Focus[] = [];
  let last: number | null = null;
  for (const p of pieces(doc.marks, doc.words.map((w) => w.lower))) {
    if (p.word !== null) {
      if (p.word !== last) out.push({ word: p.word });
      last = p.word;
    } else {
      last = null;
      if (p.mark !== null) out.push({ mark: p.mark });
    }
  }
  return out;
}

/** The lower panel's title on a frame: nothing made yet, a copy becoming the view, or the view with its length. */
export function lowerTitle(frame: ViewFrame, kinds: readonly Kind[]): { title: string; count: boolean } {
  if (!frame.lower) return { title: "The view: not made yet", count: false };
  if (kinds.every((k) => frame.turned.includes(k))) return { title: "The view the server read", count: true };
  return { title: "Normalizing the text", count: false };
}
