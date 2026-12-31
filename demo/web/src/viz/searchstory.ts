// What `run search` tells: a search for the words of a query, a search
// for the same words side by side, and what a document has once the two
// scores are added. Every number is one the server sent back with its
// answer; learn/ranklist.ts draws the list.

import { firsts, orderOf, shareOf, type RankFrame, type Words } from "./rankrow.js";
import { listed, quoted, say, type Sentence } from "./sentence.js";

export interface Hit {
  id: string;
  text: string;
  /** The text with what each search found marked, from the places the server gives. */
  found: { words: readonly Words[]; phrase: readonly Words[] };
  /** What the words and the phrase each gave to the score. */
  words: number;
  phrase: number;
  score: number;
}

export interface SearchDoc {
  /** The words that were searched for, in order. */
  terms: readonly string[];
  /** Whether the two lists are joined by the places of a document in them. */
  ranks: boolean;
  hits: readonly Hit[];
  /** How many documents the index has. */
  documents: number;
}

/** What reciprocal rank adds to every place. */
export const RRF = 60;

const f5 = (v: number): string => v.toFixed(5);

/** The place in one list of a document that got `part` from it. */
export const placeIn = (part: number): number => Math.round(1 / part - RRF);

const names = (hits: readonly Hit[]): string => listed(hits.map((h) => h.id));

export function searchStory(doc: SearchDoc): RankFrame[] {
  const { hits, terms, ranks } = doc;
  const [words, totals] = [hits.map((h) => h.words), hits.map((h) => h.score)];
  const with2 = hits.filter((h) => h.phrase > 0);
  const [before, after] = [firsts(words), firsts(totals)];
  const place = (part: number): string => (part > 0 ? `place ${placeIn(part)}, so 1 / (${RRF} + ${placeIn(part)}) = ${f5(part)}` : "not in this list");
  const missing = doc.documents - hits.length;
  const gone = missing > 0 ? say` ${missing === 1 ? "One document matches" : `${missing} documents match`} nothing and ${missing === 1 ? "is" : "are"} left out.` : say``;
  const [one, two] = ranks
    ? [
        say`The first search looks for ${listed(terms)}, anywhere in a document. Forget its scores and keep the places: first place is worth 1 / ${RRF + 1}, second 1 / ${RRF + 2}, and so on.${gone}`,
        with2.length ? say`The second search wants ${quoted(terms.join(" "))}, side by side and in that order. ${names(with2)} ${with2.length === 1 ? "is" : "are"} in that list too, and ${with2.length === 1 ? "gets" : "get"} a second share.` : say`The second search wants ${quoted(terms.join(" "))}, side by side and in that order. No document has it, so nobody gets a second share.`,
      ]
    : [
        say`The first search looks for ${listed(terms)}, anywhere in a document. ${names(before.map((i) => hits[i]))} ${before.length === 1 ? "comes" : "come"} first with ${f5(words[before[0]])}.${gone}`,
        with2.length ? say`The second search wants ${quoted(terms.join(" "))}, side by side and in that order. Only ${names(with2)} ${with2.length === 1 ? "has" : "have"} it, and ${with2.length === 1 ? "gets" : "get"} ${listed(with2.map((h) => f5(h.phrase)))} more.` : say`The second search wants ${quoted(terms.join(" "))}, side by side and in that order. No document has it, so no score changes.`,
      ];
  const passed = before.length === 1 && after.length === 1 && before[0] !== after[0];
  const three = passed
    ? say`Add the two and sort again. ${hits[after[0]].id} passes ${hits[before[0]].id}, ${f5(totals[after[0]])} to ${f5(totals[before[0]])}.`
    : say`Add the two and sort again. ${names(after.map((i) => hits[i]))} ${after.length === 1 ? "is" : "are"} first with ${f5(totals[after[0]])}.`;
  const peak = Math.max(...totals);
  const row = (i: number, frame: number, at: number | null) => {
    const h = hits[i];
    const seen = frame === 0 ? h.words : h.score;
    const parts = ranks ? [`words: ${place(h.words)}`, ...(frame > 0 ? [`phrase: ${place(h.phrase)}`] : [])] : [`words ${f5(h.words)}`, ...(frame > 0 ? [`phrase ${f5(h.phrase)}`] : [])];
    return {
      key: i,
      place: at === null ? "" : String(at),
      tag: h.id,
      words: frame === 1 ? h.found.phrase : h.found.words,
      note: parts.join(ranks ? "; " : " + "),
      bar: [{ share: shareOf(h.words, peak), hue: 0 }, { share: frame > 0 ? shareOf(h.phrase, peak) : 0, hue: 5 }],
      score: f5(seen),
      told: passed && (i === after[0] || i === before[0]),
    };
  };
  const placed = (scores: readonly number[], i: number): number => 1 + scores.filter((s) => s > scores[i]).length;
  return [
    { says: one, rows: orderOf(words).map((i) => row(i, 0, placed(words, i))) },
    // The scores have changed and the rows are not sorted again yet, so none has a place: the next frame moves them.
    { says: two, rows: orderOf(words).map((i) => row(i, 1, null)) },
    { says: three, rows: orderOf(totals).map((i) => row(i, 2, placed(totals, i))) },
  ];
}

export function searchReads(doc: SearchDoc, i: number): Sentence {
  const h = doc.hits[i];
  const share = (part: number): string => (doc.ranks && part > 0 ? `${f5(part)} for place ${placeIn(part)}` : f5(part));
  return say`${h.id}, ${quoted(h.text)}: ${share(h.words)} from the words and ${share(h.phrase)} from the phrase. Together ${f5(h.score)}.`;
}

export const searchRows = (doc: SearchDoc): { key: number; cells: string[] }[] => doc.hits.map((h, i) => ({ key: i, cells: [h.id, h.text, f5(h.words), f5(h.phrase), f5(h.score)] }));
