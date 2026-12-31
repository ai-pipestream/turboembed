// What `run relations` tells: the names of a text one under another, an
// arrow at a time between them, two mentions of one name that become one
// row, and the walk from arrow to arrow that no sentence has.
// learn/arrowladder.ts draws it.

import { gather, type Mention, type Relation } from "./entities.js";
import { count, listed, quoted, say, type Sentence } from "./sentence.js";

export interface RelationDoc {
  mentions: readonly Mention[];
  /** The number of the sentence of each mention, from 0. */
  sentences: readonly number[];
  arrows: readonly Relation[];
}

/** Above this many arrows the figure shows them all in one frame. */
const ONE_BY_ONE = 4;

export interface LadderFrame {
  says: Sentence;
  /** How many arrows are drawn, which one is new, and whether equal names share a row. */
  arrows: number;
  now: number | null;
  joined: boolean;
  /** The arrows of the walk that the frame tells. */
  walk: readonly number[];
}

/** The mention whose row each mention has once equal names are one. */
export function homes(doc: RelationDoc): number[] {
  const { entities, of } = gather([...doc.mentions]);
  return of.map((e, i) => (e < 0 ? i : entities[e].mentions[0]));
}

/** Two arrows, the second from where the first one ends, that no sentence has together: their indices, or null. */
export function walk(doc: RelationDoc): [number, number] | null {
  const home = homes(doc);
  for (const [i, a] of doc.arrows.entries()) {
    for (const [j, b] of doc.arrows.entries()) {
      if (i !== j && home[a.object] === home[b.subject] && home[a.subject] !== home[b.object] && a.object !== b.subject) return [i, j];
    }
  }
  return null;
}

/** The names no arrow starts or ends at, each once. */
export function apart(doc: RelationDoc): string[] {
  const home = homes(doc);
  const used = new Set(doc.arrows.flatMap((a) => [home[a.subject], home[a.object]]));
  return [...new Set(home)].filter((h) => !used.has(h)).map((h) => doc.mentions[h].text);
}

export const numbered = (doc: RelationDoc, i: number): string => `[${i}] ${doc.mentions[i].text}`;
export const scored = (r: Relation): string => (r.score === undefined ? "no score" : r.score.toFixed(3));

export function relationStory(doc: RelationDoc): LadderFrame[] {
  const { mentions, arrows } = doc;
  const home = homes(doc);
  const twice = mentions.flatMap((_, i) => (home[i] === i && home.filter((h) => h === i).length > 1 ? [home.flatMap((h, k) => (h === i ? [k] : []))] : []));
  const frames: LadderFrame[] = [
    { says: mentions.length ? say`The first model finds ${count(mentions.length, "name")} and says what each one is. It knows nothing yet of who did what.` : say`The first model finds no names here, so there is nothing to join.`, arrows: 0, now: null, joined: false, walk: [] },
  ];
  if (mentions.length && !arrows.length) frames.push({ says: say`The second model tries your labels on every two names of a sentence, and none of them scores 0.5.`, arrows: 0, now: null, joined: false, walk: [] });
  if (arrows.length > ONE_BY_ONE) frames.push({ says: say`The second model tries your labels on every two names of a sentence and draws ${arrows.length} arrows.`, arrows: arrows.length, now: null, joined: false, walk: [] });
  else
    arrows.forEach((a, k) => {
      const lead = k === 0 ? "The second model tries your labels on every two names of a sentence. " : "";
      frames.push({ says: say`${lead}${numbered(doc, a.subject)}, ${a.kind}, ${numbered(doc, a.object)}. It scores ${scored(a)}.`, arrows: k + 1, now: k, joined: false, walk: [] });
    });
  if (twice.length && arrows.length) frames.push({ says: say`${listed(twice.map((t) => `${listed(t.map((i) => `[${i}]`))} are both ${quoted(mentions[t[0]].text)}`))}. The page takes equal names for one thing and gives them one row. Nobody checked that they are.`, arrows: arrows.length, now: null, joined: true, walk: [] });
  const way = walk(doc);
  if (way) {
    const [a, b] = way.map((i) => arrows[i]);
    const rest = apart(doc);
    frames.push({ says: say`Now you can walk: ${mentions[a.subject].text}, ${a.kind}, ${mentions[a.object].text}, ${b.kind}, ${mentions[b.object].text}. No sentence says that in one go.${rest.length ? ` ${listed(rest.map(quoted))} ${rest.length === 1 ? "has" : "have"} no arrow at all.` : ""}`, arrows: arrows.length, now: null, joined: true, walk: way });
  }
  return frames;
}

/** What the reading line says of an arrow. */
export const arrowReads = (doc: RelationDoc, i: number): Sentence => {
  const a = doc.arrows[i];
  return say`${numbered(doc, a.subject)}, ${a.kind}, ${numbered(doc, a.object)}. Score ${scored(a)}, both in sentence ${doc.sentences[a.subject] + 1}.`;
};
export const arrowRows = (doc: RelationDoc): string[][] => doc.arrows.map((a) => [numbered(doc, a.subject), a.kind, numbered(doc, a.object), scored(a)]);
