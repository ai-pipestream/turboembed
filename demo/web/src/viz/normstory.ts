// What `run normalize` shows: a text and the queries of a search, both
// through the same chain of normalization steps. Each step makes a view
// from the one before it, and a query is found in a view when its bytes
// are there. The frames go from the text as sent, view by view, to the
// last one, and then back to the text as sent with every query that was
// found mapped back to its place there. The sentences, the reading lines
// and both tables are here too. No page: it is tested under Node.

import { spanDecoder } from "./units.js";
import { codePoint, combining, escaped, labelled, named, article, nameOf } from "./charnames.js";
import { list, sentName, some } from "./changes.js";
import { charsOf, facesOf, rowsOf } from "./normtext.js";
import { code, say, type Code, type Sentence } from "./sentence.js";
import { own } from "./tokenstory.js";
import { mapSpan, type Edit, type Span, type View } from "./views.js";

/** One view of the text: view 0 is the text as sent, and a step made each of the others from the one before it. */
export interface NormView {
  /** The step by its id, `turbo:normalize:nfkc`; "" for the text as sent. */
  step: string;
  text: string;
  bytes: number;
  /** The edits the step made, in the bytes of the view before and of this one. */
  edits: Edit[];
}

/** One query, and where each view has it. */
export interface NormQuery {
  /** The query as the reader wrote it. */
  typed: string;
  /** What is looked for in each view: the query after the same steps, or as typed. */
  texts: string[];
  /** Every place each view has it, in the view's bytes. */
  hits: Span[][];
  /** Where the last view's places are in the text as sent. */
  sent: Span[];
}

export interface NormDoc {
  views: NormView[];
  queries: NormQuery[];
  /** Whether the queries went through the steps. */
  same: boolean;
}

/** What the figure needs to know of one normalized text: its views, in order. */
export interface Normalized {
  /** The steps by their ids, as they were asked for. */
  steps: string[];
  /** The text of every view, the text as sent first. */
  texts: string[];
  /** The edits of every view but the first. */
  edits: Edit[][];
}

const enc = new TextEncoder();
const bytesOf = (text: string): number => enc.encode(text).length;
export const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`;

/** Every place `text` has `query`, in bytes, left to right, none over another. An empty query has none. */
export function hitsOf(text: string, query: string): Span[] {
  const out: Span[] = [];
  if (!query) return out;
  const size = bytesOf(query);
  let [from, bytes] = [0, 0];
  for (let at = text.indexOf(query); at >= 0; at = text.indexOf(query, from)) {
    const start = bytes + bytesOf(text.slice(from, at));
    out.push({ start, end: start + size });
    [from, bytes] = [at + query.length, start + size];
  }
  return out;
}

/** The chain of views as `mapSpan` walks it. */
export function chainOf(views: readonly NormView[]): View[] {
  return views.map((v, k) => ({ view: k, parent: k === 0 ? undefined : k - 1, instance: "", len: v.bytes, edits: v.edits }));
}

/**
 * The document of the figure. `queries` are the queries as typed, each
 * with the texts of its own views when it went through the steps too.
 */
export function normDoc(text: Normalized, queries: readonly { typed: string; texts?: string[] }[]): NormDoc {
  const views = text.texts.map((t, k): NormView => ({ step: k === 0 ? "" : text.steps[k - 1], text: t, bytes: bytesOf(t), edits: k === 0 ? [] : text.edits[k - 1] }));
  const chain = chainOf(views);
  const last = views.length - 1;
  return {
    views,
    queries: queries.map((q) => {
      const texts = q.texts ?? views.map(() => q.typed);
      const hits = views.map((v, k) => hitsOf(v.text, texts[k]));
      return { typed: q.typed, texts, hits, sent: hits[last].map((s) => mapSpan(chain, last, 0, s)) };
    }),
    same: queries.some((q) => q.texts !== undefined),
  };
}

/** A step's short name, the last part of its id: `nfkc`. The text as sent is `as sent`. */
export function shortName(step: string): string {
  return step === "" ? "as sent" : (step.split(":").pop() ?? step);
}

const stepCode = (v: NormView): Code => code(shortName(v.step));

/** Whether the picture draws a text in another way with labels than without: then a frame of its own shows the labels. */
export function hides(text: string): boolean {
  return facesOf(rowsOf([{ text, edits: [] }]), 0, true).some((f) => f.look !== "plain" && f.look !== "none");
}

/** The queries, by index, that view `k` has. */
export function foundIn(doc: NormDoc, k: number): number[] {
  return doc.queries.flatMap((q, i) => (q.hits[k].length ? [i] : []));
}

/** One picture of the figure. */
export interface NormFrame {
  /** The view it draws. */
  view: number;
  /** Whether the characters nobody can see are drawn as labels. */
  labels: boolean;
  /** Whether it draws the last view's finds, mapped back to the text as sent. */
  back: boolean;
  says: Sentence;
}

/** Scripts written from right to left. */
const BACKWARD = /[\p{Script=Hebrew}\p{Script=Arabic}\p{Script=Syriac}\p{Script=Thaana}\p{Script=Nko}]/u;

/** A text of the reader's in a sentence. One written from right to left is set apart, or it would turn the words around it. */
export const aside = (text: string): string => (BACKWARD.test(text) ? own(text) : text);

/** A query as a reader can tell it from another: what nobody can see, and an accent apart from its letter, as the escape for it. */
export function legible(query: string): string {
  const chars = charsOf(query);
  return chars.map((ch, i) => {
    // HTML collapses runs of spaces and line breaks. Keep single spaces inside a phrase.
    const space = ch === " " && (i === 0 || i === chars.length - 1 || chars[i - 1] === " " || chars[i + 1] === " ");
    if (space || ch === "\n" || ch === "\\") return `\\u{${ch.codePointAt(0)!.toString(16).toUpperCase()}}`;
    // A joiner can share a grapheme with the preceding letter. Show it in the query label too.
    if (/\p{Cf}/u.test(ch)) return ch.replace(/\p{Cf}/gu, escaped);
    return labelled(ch) || combining(ch) ? escaped(ch) : ch;
  }).join("");
}

const inQuotes = (query: string): string => `"${aside(legible(query))}"`;
/** Queries in quotes: up to three, or two and how many others. */
const quoted = (queries: string[]): string => some(queries.map(inQuotes), (k) => `${k} others`);

/** What a step changed about which queries are found: the ones it brought, the ones it lost, and how many are found now. */
function foundSays(doc: NormDoc, k: number): string {
  const [before, now] = [foundIn(doc, k - 1), foundIn(doc, k)];
  const names = (which: number[]): string => quoted(which.map((i) => doc.queries[i].typed));
  const came = now.filter((i) => !before.includes(i));
  const gone = before.filter((i) => !now.includes(i));
  const are = (which: number[]): string => (which.length === 1 ? "is" : "are");
  const total = `${now.length} of ${doc.queries.length}`;
  if (!came.length && !gone.length) {
    if (doc.queries.length === 1) return now.length ? "The query is still found." : "The query still isn't found.";
    return `The queries found are the same as before: ${total}.`;
  }
  if (!gone.length) return `Now ${names(came)} ${are(came)} found. That makes ${total}.`;
  if (!came.length) return `But ${names(gone)} ${are(gone)} no longer found. That leaves ${total}.`;
  return `Now ${names(came)} ${are(came)} found, but ${names(gone)} ${are(gone)} no longer found. That makes ${total}.`;
}

/** How many queries are found, up to the verb: `The query isn't`, `Both queries are`, `None of the 6 queries is`, `All 6 queries are`. */
function foundOf(found: number, n: number): string {
  if (n === 1) return found ? "The query is" : "The query isn't";
  if (found === 0) return n === 2 ? "Neither query is" : `None of the ${n} queries is`;
  return found === n ? (n === 2 ? "Both queries are" : `All ${n} queries are`) : `${found} of the ${n} queries ${found === 1 ? "is" : "are"}`;
}

/** The frames, from the text as sent to the last view and back. */
export function story(doc: NormDoc): NormFrame[] {
  const [source, n] = [doc.views[0], doc.queries.length];
  const at0 = foundIn(doc, 0).length;
  const count = `${foundOf(at0, n)} found in it.`;
  // The characters stand in the order of the bytes, which is not how a screen shows a text written from right to left.
  const how = BACKWARD.test(source.text) ? "one character after another in the order of its bytes" : "as a screen shows it";
  const frames: NormFrame[] = [{ view: 0, labels: false, back: false, says: [`This is the text you sent, ${how}. ${count}`] }];
  if (hides(source.text)) {
    const edits = editRows(doc);
    const marked = edits.filter((e) => !onlyCase(e)).length;
    const boxes = marked ? ` The dotted ${marked === 1 ? "box marks" : "boxes mark"} what the steps will change${marked < edits.length ? ", apart from capital letters" : ""}.` : "";
    frames.push({ view: 0, labels: true, back: false, says: [`These are the same ${plural(source.bytes, "byte", "bytes")}, with labels for the hidden characters.${boxes}`] });
  }
  doc.views.slice(1).forEach((v, k) => {
    const did = v.edits.length ? `made ${plural(v.edits.length, "edit", "edits")}` : "found nothing to change";
    frames.push({ view: k + 1, labels: true, back: false, says: say`The step ${stepCode(v)} ${did}. ${foundSays(doc, k + 1)}` });
  });
  const back = doc.queries.filter((q) => q.sent.length).length;
  const which = back === n ? (n === 1 ? "the query" : n === 2 ? "both queries" : `all ${n} queries`) : back === 1 ? "the query that was found" : `the ${back} queries that were found`;
  if (back && doc.views.length > 1) frames.push({ view: 0, labels: true, back: true, says: [`This is the text as you sent it, with ${which} mapped back to ${back === 1 ? "its place" : "their places"} in it.`] });
  return frames;
}

/** Where a query stands in a frame: found or not, and after which step it was found or lost. */
export interface Standing {
  found: boolean;
  /** `found after nfkc`, `lost after case-fold`, `not found`, or its bytes in the text as sent on the last frame. */
  says: string;
}

const span = (s: Span): string => `${s.start}..${s.end}`;

/** How each query stands in `frame`. */
export function standings(doc: NormDoc, frame: NormFrame): Standing[] {
  return doc.queries.map((q) => {
    if (frame.back && q.sent.length) return { found: true, says: `bytes ${span(q.sent[0])}${q.sent.length > 1 ? ` and ${q.sent.length - 1} more` : ""}` };
    // A query with no place to map back is as it was in the last view.
    const view = frame.back ? doc.views.length - 1 : frame.view;
    if (q.hits[view].length) {
      let since = view;
      while (since > 0 && q.hits[since - 1].length) since -= 1;
      return { found: true, says: since === 0 ? "found as sent" : `found after ${shortName(doc.views[since].step)}` };
    }
    for (let k = view; k > 0; k--) if (q.hits[k - 1].length) return { found: false, says: `lost after ${shortName(doc.views[k].step)}` };
    return { found: false, says: "not found" };
  });
}

/** One edit as the table and the reading line have it. */
export interface EditRow {
  /** The view its step made, and its place among that view's edits. */
  view: number;
  index: number;
  name: string;
  before: Span;
  was: string;
  after: Span;
  became: string;
  /** Where it is in the text as sent, and what stands there: more than `was` when a step before this one deleted something. */
  sent: Span;
  had: string;
}

/** Every edit of every step, in the order they ran. */
export function editRows(doc: NormDoc): EditRow[] {
  const chain = chainOf(doc.views);
  const texts = doc.views.map((v) => enc.encode(v.text));
  const textAt = (view: number, s: Span): string => spanDecoder.decode(texts[view].subarray(s.start, s.end));
  return doc.views.slice(1).flatMap((v, k) =>
    v.edits.map((e, index) => {
      const sent = mapSpan(chain, k, 0, e.parent);
      return { view: k + 1, index, name: shortName(v.step), before: e.parent, was: textAt(k, e.parent), after: e.child, became: textAt(k + 1, e.child), sent, had: textAt(0, sent) };
    }),
  );
}

/** Whether an edit only makes capital letters small: a capital hides nothing. */
export const onlyCase = (e: EditRow): boolean => e.was.length === e.became.length && e.was.toLowerCase() === e.became.toLowerCase();

/** Where an edit stands in view `view`: what it became there, or in a view before its step what it was. */
export function editIn(doc: NormDoc, e: EditRow, view: number): Span {
  const chain = chainOf(doc.views);
  return view >= e.view ? mapSpan(chain, e.view, view, e.after) : mapSpan(chain, e.view - 1, view, e.before);
}

/** Characters by their names, a run of the same one said once with how many: `2 spaces`, `a line break (U+000A)`. */
function byName(chars: readonly string[]): string[] {
  const groups: { ch: string; n: number }[] = [];
  for (const ch of chars) {
    const last = groups[groups.length - 1];
    if (last?.ch === ch) last.n += 1;
    else groups.push({ ch, n: 1 });
  }
  const one = (ch: string): string => {
    const name = nameOf(ch);
    if (ch === " ") return "a space";
    return name ? `${article(name)} ${named(ch)}` : `the character ${codePoint(ch)}`;
  };
  return groups.map(({ ch, n }) => (n === 1 ? one(ch) : ch === " " ? `${n} spaces` : `${n} ${named(ch, true)}`));
}

const shown = (ch: string): boolean => ch !== " " && !labelled(ch) && !combining(ch);

/**
 * What a sentence says a text is, one thing or several: characters
 * nobody can see by their names, a letter and the accents after it each
 * for itself, and any other text in quotes.
 */
function things(text: string): string[] {
  const chars = [...text];
  if (chars.every((ch) => ch === " " || labelled(ch))) return byName(chars);
  const accents = chars.findIndex(combining);
  if (accents > 0 && chars.slice(0, accents).every(shown) && chars.slice(accents).every(combining)) return [sentName(chars.slice(0, accents).join("")), ...byName(chars.slice(accents))];
  return [sentName(text)];
}

/** A text as a sentence says it: `"fi"`, `"e" and a combining acute accent (U+0301)`, `2 spaces`. */
export const said = (text: string): string => list(things(text));

const bytesSaid = (s: Span): string => (s.end > s.start ? `bytes ${s.start} to ${s.end}` : `byte ${s.start}`);

/** Whether `said` counts several things in a text: `2 spaces`, or a letter and its accent. */
const many = (text: string): boolean => things(text).length > 1 || /^[0-9]/.test(said(text));

/**
 * The reading line of one edit while view `now` is drawn. On the text as
 * sent it says what is there and what the step will do to it. On any
 * other view it says what the step does, and where that is in the view
 * and in the text as sent.
 */
export function editReads(doc: NormDoc, e: EditRow, now: number): Sentence {
  const step = code(e.name);
  if (now === 0 && e.had !== "") {
    const there = `At ${bytesSaid(e.sent)}, the text you sent has ${said(e.had)}`;
    // A step before this one has a part in it too.
    if (e.had !== e.was) return [`${there}. The steps ${e.became === "" ? "delete all of it" : `make ${said(e.became)} of ${many(e.had) ? "them" : "it"}`}.`];
    const it = many(e.had) ? "them" : "it";
    return e.became === "" ? say`${there}, and ${step} deletes ${it}.` : say`${there}, and ${step} changes ${it} to ${said(e.became)}.`;
  }
  const done = now >= e.view;
  const does = e.became === "" ? say`${step} ${done ? "deleted" : "deletes"} ${said(e.was)}.` : e.was === "" ? say`${step} ${done ? "added" : "adds"} ${said(e.became)}.` : say`${step} ${done ? "changed" : "changes"} ${said(e.was)} to ${said(e.became)}.`;
  const several = many(done && e.became !== "" ? e.became : e.was);
  if (done && e.became === "") return say`${does} ${several ? "They were" : "It was"} at ${bytesSaid(e.sent)} of the text you sent.`;
  return say`${does} ${several ? "They are" : "It is"} at ${bytesSaid(editIn(doc, e, now))} of this view, and ${several ? "were" : "was"} at ${bytesSaid(e.sent)} of the text you sent.`;
}

/** The reading line of one query on `frame`, or with `hit` of that one of the places the frame has it. A place the frame does not have is read as the query. */
export function queryReads(doc: NormDoc, i: number, frame: NormFrame, hit?: number): Sentence {
  const q = doc.queries[i];
  const last = doc.views.length - 1;
  const k = frame.back ? last : frame.view;
  const name = q.texts[k] === q.typed ? inQuotes(q.typed) : `${inQuotes(q.typed)}, normalized to ${inQuotes(q.texts[k])},`;
  const hits = q.hits[k];
  if (!hits.length) {
    const next = q.hits.findIndex((h, at) => at > k && h.length > 0);
    let lost = k;
    while (lost > 0 && !q.hits[lost - 1].length) lost -= 1;
    const when = next > 0 ? say` It is found after ${stepCode(doc.views[next])}.` : lost > 0 ? say` It was lost after ${stepCode(doc.views[lost])}.` : "";
    return say`${name} isn't found in ${frame.back ? "the last view" : k === 0 ? "the text you sent" : "this view"}.${when}`;
  }
  const n = hits.length;
  const one = hit !== undefined && hits[hit] !== undefined;
  const at = one ? hit : 0;
  const more = n === 1 ? "" : one ? `, place ${at + 1} of ${n}` : `, and in ${n - 1} more ${n === 2 ? "place" : "places"}`;
  if (k === 0) return say`${name} is found at ${bytesSaid(hits[at])} of the text you sent${more}.`;
  const sent = frame.back ? q.sent[at] : mapSpan(chainOf(doc.views), k, 0, hits[at]);
  if (frame.back) return say`${name} is ${bytesSaid(hits[at])} of the last view and maps back to ${bytesSaid(sent)} of the text you sent${more}.`;
  return say`${name} is found at ${bytesSaid(hits[at])} of this view${more}. In the text you sent, ${n > 1 && !one ? "the first one is at" : "that is"} ${bytesSaid(sent)}.`;
}

/** What a cell of the queries table shows: the first place of the query, and how many more there are. */
export function hitCell(hits: readonly Span[]): string {
  if (!hits.length) return "";
  return hits.length === 1 ? span(hits[0]) : `${span(hits[0])} +${hits.length - 1}`;
}

/** The line above the figure. */
export function summaryLine(doc: NormDoc): string {
  const last = doc.views.length - 1;
  const edits = doc.views.reduce((n, v) => n + v.edits.length, 0);
  const found = foundIn(doc, last).length;
  return `The server answered: ${plural(doc.views[0].bytes, "byte", "bytes")} sent, ${plural(last, "view", "views")} made with ${plural(edits, "edit", "edits")}. ${foundOf(found, doc.queries.length)} found in the last view.`;
}

/** The caption of the queries table. */
export function queriesCaption(doc: NormDoc): string {
  const how = doc.same ? "The queries went through the same steps as the text." : "The queries were looked for as you typed them.";
  // A cell has the first place of its query, and how many more there are.
  const more = doc.queries.flatMap((q) => q.hits).find((h) => h.length > 1)?.length ?? 0;
  const means = more ? ` "+${more - 1}" means ${more - 1} more ${more === 2 ? "place" : "places"}.` : "";
  return `Where each query is in each view, in bytes. ${how}${means}`;
}

/** The caption of the edits table. */
export function editsCaption(doc: NormDoc): string {
  const made = doc.views.slice(1);
  const total = made.reduce((n, v) => n + v.edits.length, 0);
  if (!total) return made.length === 1 ? "The step made no edit." : "None of the steps made an edit.";
  if (made.length === 1) return `${plural(total, "edit", "edits")} by ${shortName(made[0].step)}. The places are in bytes.`;
  return `${plural(total, "edit", "edits")}: ${list(made.map((v) => `${v.edits.length} by ${shortName(v.step)}`))}. The places are in bytes.`;
}
