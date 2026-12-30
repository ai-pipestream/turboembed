// Who did what, read from dependency trees: a verb with its subject and
// its object is one row of a table, a subject-verb-object triple. A verb
// that is joined to another one shares its subject, and in a passive
// sentence the subject is the one it was done to. Here are the rows, and
// the frames that `run triples` fills its table in. No DOM here.

import { childBy, dependents, subtree, textOf, type DepWord, type Parse } from "./deptree.js";
import { code, count, listed, quoted, say, type Sentence } from "./sentence.js";

/** How a verb comes by its subject and its object: by arcs of its own, with the subject of the verb it is joined to, or in the passive. */
export type How = "own" | "shared" | "passive";

export interface Triple {
  /** The number of its sentence, from 0. */
  sentence: number;
  how: How;
  verb: number;
  /** The words that the two phrases hang from. */
  who: number;
  what: number;
}

/** The verbs of a text with both a subject and an object, in the order of the text. */
export function triplesOf(parses: readonly Parse[]): Triple[] {
  return parses.flatMap(({ words }, sentence) =>
    words.flatMap((w, verb): Triple[] => {
      const found = (how: How, who: number | null, what: number | null): Triple[] => (who === null || what === null ? [] : [{ sentence, how, verb, who, what }]);
      const [subject, object] = [childBy(words, verb, "nsubj"), childBy(words, verb, "obj")];
      const [passive, agent] = [childBy(words, verb, "nsubj:pass"), childBy(words, verb, "obl:agent")];
      if (passive !== null && agent !== null) return found("passive", agent, passive);
      if (passive !== null || subject !== null) return found("own", subject, object);
      return w.relation === "conj" && w.head !== null ? found("shared", childBy(words, w.head, "nsubj", "nsubj:pass"), object) : [];
    }),
  );
}

/** The words of the phrase that hangs from `at`, without the preposition it opens with: "the police" of "by the police". */
export function phraseAt(words: readonly DepWord[], at: number): number[] {
  const opens = new Set(dependents(words)[at].filter((i) => words[i].relation === "case" && i < at));
  return subtree(words, at).filter((i) => !opens.has(i));
}

/** A row in words. */
export interface Row {
  who: string;
  verb: string;
  what: string;
}

export function rowOf(parses: readonly Parse[], t: Triple): Row {
  const parse = parses[t.sentence];
  const phrase = (at: number): string => textOf(parse, phraseAt(parse.words, at));
  return { who: phrase(t.who), verb: parse.words[t.verb].written, what: phrase(t.what) };
}

/** The arcs that the two phrases of a row hang on. */
export function arcsOf(parses: readonly Parse[], t: Triple): { who: string; what: string } {
  const { words } = parses[t.sentence];
  return { who: words[t.who].relation, what: words[t.what].relation };
}

/** What a frame has more than the one before it. */
export type Stage = "text" | "verbs" | How | "ask";

export interface Frame {
  stage: Stage;
  says: Sentence;
  /** The rows that the frame is about. */
  rows: readonly number[];
}

/** Words that stand for a name. "He" in two rows can be two men. */
const PRONOUNS = new Set("i you he she it we they who whom which what that this these those one him her us them me".split(" "));

/** The word under “who” that has the most rows, two at least, with its rows. No pronoun is asked for. */
function busiest(parses: readonly Parse[], triples: readonly Triple[]): { name: string; rows: number[] } | null {
  const rows = new Map<string, number[]>();
  triples.forEach((t, k) => {
    const name = parses[t.sentence].words[t.who].written;
    const key = name.toLowerCase();
    if (PRONOUNS.has(key)) return;
    rows.set(key, [...(rows.get(key) ?? []), k]);
  });
  const [most] = [...rows.values()].sort((a, b) => b.length - a.length);
  if (!most || most.length < 2) return null;
  const t = triples[most[0]];
  return { name: parses[t.sentence].words[t.who].written, rows: most };
}

/** The frames for a text with at least one row. */
export function story(parses: readonly Parse[], triples: readonly Triple[]): Frame[] {
  const all = triples.map((_, k) => k);
  const of = (how: How): number[] => all.filter((k) => triples[k].how === how);
  const row = (k: number): Row => rowOf(parses, triples[k]);
  const frames: Frame[] = [
    { stage: "text", rows: [], says: say`The text has ${count(parses.length, "sentence")}, and the parser has a tree for ${parses.length === 1 ? "it" : "each"}. Which verbs say who did what?` },
    { stage: "verbs", rows: all, says: triples.length === 1 ? say`There is one, and it gets a row.` : say`There are ${triples.length} of them, and each gets a row.` },
  ];
  const own = of("own");
  if (own.length) frames.push({ stage: "own", rows: own, says: say`The subject hangs on the arc ${code("nsubj")} and goes under “who”. The object hangs on ${code("obj")} and goes under “what”.` });
  const shared = of("shared");
  if (shared.length) {
    const t = triples[shared[0]];
    const { words } = parses[t.sentence];
    const other = quoted(words[words[t.verb].head as number].written);
    frames.push({ stage: "shared", rows: shared, says: say`${quoted(words[t.verb].written)} has no subject of its own. The arc ${code("conj")} joins it to ${other}, so its row gets the subject of ${other}.` });
  }
  const passive = of("passive");
  if (passive.length) {
    const { who, verb, what } = row(passive[0]);
    frames.push({ stage: "passive", rows: passive, says: say`${quoted(verb)} is passive, so its two phrases change places. ${quoted(what)}, on the arc ${code("nsubj:pass")}, goes under “what”, and ${quoted(who)}, on ${code("obl:agent")}, goes under “who”.` });
  }
  const most = busiest(parses, triples);
  if (most) {
    const did = most.rows.map((k) => `${row(k).verb} ${row(k).what}`);
    const some = did.length > 4 ? [...did.slice(0, 3), `${did.length - 3} more`] : did;
    frames.push({ stage: "ask", rows: most.rows, says: say`Now the text can be searched like a table. ${quoted(most.name)} is under “who” in ${count(most.rows.length, "row")}: ${listed(some)}.` });
  }
  return frames;
}

/** What the reading line says of row `k`. */
export function reads(parses: readonly Parse[], t: Triple): Sentence {
  const { who, verb, what } = rowOf(parses, t);
  const arcs = arcsOf(parses, t);
  const { words } = parses[t.sentence];
  if (t.how === "own") return say`Sentence ${t.sentence + 1}. The row comes from two arcs of ${quoted(verb)}: ${code(arcs.who)} goes to ${quoted(who)}, and ${code(arcs.what)} to ${quoted(what)}.`;
  if (t.how === "passive") return say`Sentence ${t.sentence + 1}. ${quoted(verb)} is passive: ${code(arcs.what)} goes to ${quoted(what)}, the one it was done to, and ${code(arcs.who)} to ${quoted(who)}, after “by”.`;
  return say`Sentence ${t.sentence + 1}. ${quoted(verb)} is joined to ${quoted(words[words[t.verb].head as number].written)} and shares its subject, ${quoted(who)}. Its own arc ${code(arcs.what)} goes to ${quoted(what)}.`;
}

/** A row of the table under the picture: the number of the sentence, then each phrase with its arc. */
export const HEADINGS: readonly string[] = ["sentence", "who", "arc of who", "did", "what", "arc of what"];

export function cells(parses: readonly Parse[], t: Triple): string[] {
  const { who, verb, what } = rowOf(parses, t);
  const arcs = arcsOf(parses, t);
  return [String(t.sentence + 1), who, t.how === "shared" ? `${arcs.who}, shared` : arcs.who, verb, what, arcs.what];
}
