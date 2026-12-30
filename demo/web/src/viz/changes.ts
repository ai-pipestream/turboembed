// The changes between the text a reader sent and the view the server
// read, named: what kind each is (a character nobody sees deleted, a
// space made plain, a letter and its accent made one, a compatibility
// character made plain, a capital made small, or anything else), the sentence
// that tells a kind's changes, what a table says happened to one, and
// the two texts cut into pieces wherever a word or a change starts or
// ends, so both can be drawn from one list and lit in both places.
// No page here: it is tested under Node.

import type { Mark, Span } from "./views.js";
import { article, codePoint, combining, escaped, invisible, named, nameOf, white } from "./charnames.js";

/** The kinds of change, in the order a change is tested against them. */
export const KINDS = ["invisible", "space", "composed", "compatible", "case", "other"] as const;
export type Kind = (typeof KINDS)[number];

/** A kind's hue in the page's palette (`--hue-N`). */
export function hueOf(kind: Kind): number {
  return KINDS.indexOf(kind);
}

const chars = (s: string): string[] => [...s];

/**
 * The kind of one change, from its text as sent and in the view, and
 * whether a case-folding step is among the views that made it. A
 * change made by two steps is judged by its two ends, and takes the
 * first kind that fits them.
 */
export function kindOf(sent: string, view: string, folded: boolean): Kind {
  if (view === "" && sent !== "" && chars(sent).every(invisible)) return "invisible";
  const both = sent + view;
  if (both !== "" && chars(both).every(white)) return "space";
  if (sent.normalize("NFC") === view) return "composed";
  if (sent.normalize("NFKC") === view) return "compatible";
  if (folded && sent.toLowerCase() === view.toLowerCase()) return "case";
  return "other";
}

/** One change as the sentences read it: its text as sent and in the view. */
export interface Said {
  sent: string;
  view: string;
}

/** `a`, `a and b`, `a, b and c`. */
export function list(items: string[]): string {
  if (items.length <= 1) return items.join("");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** Up to three things named; with more, two of them and how many others. */
export function some(items: string[], others: (k: number) => string): string {
  if (items.length <= 3) return list(items);
  return list([...items.slice(0, 2), others(items.length - 2)]);
}

/** The distinct values of `key` over `xs`, in the order they first appear, each with how many times. */
function groups<T>(xs: T[], key: (x: T) => string): { key: string; first: T; n: number }[] {
  const out = new Map<string, { key: string; first: T; n: number }>();
  for (const x of xs) {
    const k = key(x);
    const g = out.get(k);
    if (g) g.n += 1;
    else out.set(k, { key: k, first: x, n: 1 });
  }
  return [...out.values()];
}

const plural = (n: number, one: string, many: string): string => `${n} ${n === 1 ? one : many}`;
const quoted = (s: string): string => `"${escaped(s)}"`;

/** A stretch of white space as a sentence names it: `no-break space (U+00A0)`, `run of 2 spaces`. */
function whiteName(sent: string, many: boolean): string {
  const cs = chars(sent);
  if (cs.length === 1) return named(cs[0], many);
  const name = nameOf(cs[0]);
  if (name && cs.every((c) => c === cs[0])) return `${many ? "runs" : "run"} of ${cs.length} ${name}s`;
  return `${many ? "runs" : "run"} of white space`;
}

/** The sentence a story frame says for the changes of one kind (`changes` all of that kind, at least one). */
export function kindSays(kind: Kind, changes: Said[]): string {
  const total = changes.length;
  if (kind === "invisible") {
    const all = changes.flatMap((c) => chars(c.sent));
    const gs = groups(all, (c) => c);
    const were = all.length === 1 ? "was" : "were";
    if (gs.length > 3) {
      const others = gs.length - 2;
      return `${all.length} characters a reader never sees were deleted: ${list([named(gs[0].key, true), named(gs[1].key, true), plural(others, "other kind", "other kinds")])}.`;
    }
    return `${list(gs.map((g) => `${g.n} ${named(g.key, g.n > 1)}`))}, which a reader never sees, ${were} deleted.`;
  }
  if (kind === "space") {
    const gs = groups(changes, (c) => c.sent);
    const views = new Set(changes.map((c) => c.view));
    const verb =
      views.size === 1 && views.has(" ")
        ? total === 1
          ? "became an ordinary space"
          : "became ordinary spaces"
        : views.size === 1 && views.has("")
          ? total === 1
            ? "was deleted"
            : "were deleted"
          : "became plain white space";
    if (gs.length > 3) {
      return `${plural(total, "stretch", "stretches")} of white space ${verb}: ${list([whiteName(gs[0].key, true), whiteName(gs[1].key, true), plural(gs.length - 2, "other kind", "other kinds")])}.`;
    }
    return `${list(gs.map((g) => `${g.n} ${whiteName(g.key, g.n > 1)}`))} ${verb}.`;
  }
  if (kind === "composed") {
    const two = changes.every((c) => chars(c.sent).length === 2);
    const how = two ? "two characters, a letter and its accent," : "a letter and separate accents,";
    const head = total === 1 ? `1 letter that was sent as ${how} became one` : `${total} letters that were sent as ${how} became one each`;
    const gs = groups(changes, (c) => c.view).map((g) => g.key);
    return `${head}: ${some(gs.map(sentName), (k) => plural(k, "other", "others"))}.`;
  }
  if (kind === "compatible") {
    const gs = groups(changes, (c) => `${c.sent}\u0000${c.view}`).map((g) => `${sentName(g.first.sent)} with ${viewName(g.first.view)}`);
    // The characters with a plain form of their own; a change may also hold an accent or a letter that has none.
    const count = changes.flatMap((c) => chars(c.sent)).filter((c) => c.normalize("NFKC") !== c).length;
    const one = total === 1 && chars(changes[0].view).length === 1;
    return `${plural(count, "compatibility character was", "compatibility characters were")} replaced with ${one ? "a plain character" : "plain characters"}: ${some(gs, (k) => plural(k, "other", "others"))}.`;
  }
  if (kind === "case") {
    return total === 1 ? "1 capital letter became a small letter." : `${total} capital letters became small letters.`;
  }
  const gs = groups(changes, (c) => `${c.sent}\u0000${c.view}`).map((g) => `${g.first.sent === "" ? "nothing" : sentName(g.first.sent)} to ${g.first.view === "" ? "nothing" : viewName(g.first.view)}`);
  return `${plural(total, "other change", "other changes")}: ${some(gs, (k) => plural(k, "other", "others"))}.`;
}

/** What a table says happened to one change, in a few words: `deleted`, `became a space`, `became fi`. */
export function happened(kind: Kind, sent: string, view: string): string {
  const [n, m] = [chars(sent).length, chars(view).length];
  if (view === "") return "deleted";
  if (sent === "") return `${quoted(view)} was added`;
  if (kind === "space") {
    if (chars(sent).every((c) => c === " ") && view === " ") return `${n} spaces became 1`;
    if (view === " ") return n === 1 ? "became a space" : `${n} characters became a space`;
    return `became ${quoted(view)}`;
  }
  if (kind === "composed") return `${n} characters became ${m}`;
  if (kind === "compatible" || kind === "case") return `became ${view}`;
  return `became ${quoted(view)}`;
}

/** Whether every character of a text is a printable ASCII one, which no reader takes for another. */
const plainAscii = (text: string): boolean => /^[\x21-\x7e]+$/.test(text);

/** One change as a sentence names its text as sent: `a soft hyphen (U+00AD)`, `"ﬁ" (U+FB01)`. */
export function sentName(text: string): string {
  const cs = chars(text);
  if (cs.length === 1) {
    const name = nameOf(cs[0]);
    if (name) return `${article(name)} ${named(cs[0])}`;
  }
  if (plainAscii(text)) return quoted(text);
  return `${quoted(text)} (${cs.map(codePoint).join(" ")})`;
}

/** What a change became, as a sentence names it: `a space`, `"fi"`, and a text that could pass for another with its code points: `"é" (U+00E9)`. */
export function viewName(text: string): string {
  if (text === " ") return "a space";
  return sentName(text);
}

/** Whether a text has a character a reader could not see or tell from another without a label. */
export function hidden(text: string): boolean {
  return chars(text).some((c) => invisible(c) || (white(c) && c !== " " && c !== "\n") || combining(c));
}

/** One piece of the two texts: the same stretch in both, a change or a part of an unchanged stretch, and the word it is in. */
export interface Piece {
  /** Its bytes in the text as sent. */
  upper: Span;
  /** Its bytes in the view. */
  lower: Span;
  /** The index in `marks` of the change it is, or null for an unchanged stretch. */
  mark: number | null;
  /** The word it is in, by index, or null. */
  word: number | null;
}

/**
 * The two texts cut wherever a word or a change starts or ends.
 * `marks` cover both texts end to end (`views.marks`); `words` are the
 * words' spans in the view, in text order. A change is one piece, in
 * the first word its bytes in the view overlap (a deletion: the word it
 * stands strictly inside). An unchanged stretch is cut at every word
 * edge inside it. The pieces cover both texts end to end.
 */
export function pieces(marks: readonly Mark[], words: readonly Span[]): Piece[] {
  const out: Piece[] = [];
  let w = 0;
  // The first word that could hold bytes from `x` on: words ending at or before `x` are behind.
  const skip = (x: number): void => {
    while (w < words.length && words[w].end <= x) w++;
  };
  marks.forEach((m, k) => {
    if (m.kind !== "equal") {
      skip(m.lower.start);
      let word: number | null = null;
      for (let j = w; j < words.length && words[j].start <= m.lower.end; j++) {
        const s = words[j];
        const empty = m.lower.start === m.lower.end;
        const inside = empty ? s.start < m.lower.start && m.lower.start < s.end : s.start < m.lower.end && m.lower.start < s.end;
        if (inside) {
          word = j;
          break;
        }
      }
      out.push({ upper: m.upper, lower: m.lower, mark: k, word });
      return;
    }
    const shift = m.upper.start - m.lower.start;
    let at = m.lower.start;
    while (at < m.lower.end) {
      skip(at);
      const s = words[w];
      let end: number;
      let word: number | null = null;
      if (s && s.start <= at) {
        end = Math.min(s.end, m.lower.end);
        word = w;
      } else {
        end = Math.min(s ? s.start : m.lower.end, m.lower.end);
      }
      out.push({ upper: { start: at + shift, end: end + shift }, lower: { start: at, end }, mark: null, word });
      at = end;
    }
  });
  return out;
}
