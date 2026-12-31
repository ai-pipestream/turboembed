// What `run salience` tells. With `keywords`: the phrases YAKE kept, in
// the order of the text and then by score. With `sparse`: the terms a
// model gave weight to, first those of the text, then those it added, and
// what a search for another word finds. learn/ranklist.ts draws them.

import { fixed, orderOf, placesOf, shareOf, type RankFrame, type RankRow } from "./rankrow.js";
import { count, listed, quoted, say, type Sentence } from "./sentence.js";

export interface Place {
  start: number;
  end: number;
}

export interface Phrase {
  text: string;
  score: number;
  place: Place;
}

/** How many rows the list of the sparse terms has. */
export const TERMS = 10;

/** Once, twice, 3 times. */
const times = (n: number): string => (n === 1 ? "once" : n === 2 ? "twice" : `${n} times`);

const f4 = (v: number): string => fixed(v, 4);

/** Every phrase whose score is `score`. */
const at = (phrases: readonly Phrase[], score: number): string => listed([...new Set(phrases.filter((p) => p.score === score).map((p) => quoted(p.text)))]);

export function phraseStory(phrases: readonly Phrase[]): RankFrame[] {
  const scores = phrases.map((p) => p.score);
  const [places, top, low] = [placesOf(scores), Math.max(...scores), Math.min(...scores)];
  const twice = phrases.find((p, i) => phrases.findIndex((q) => q.text === p.text) < i);
  const row = (i: number, ranked: boolean): RankRow => ({ key: i, place: ranked ? String(places[i]) : "", words: [{ text: phrases[i].text }], note: "", bar: [{ share: shareOf(scores[i], 1), hue: 0 }], score: f4(scores[i]) });
  return [
    { says: say`YAKE kept ${count(phrases.length, "phrase")}, in the order of the text.${twice ? ` ${quoted(twice.text)} is there more than once, with one score.` : ""}`, rows: phrases.map((_, i) => row(i, false)) },
    { says: say`Now by score. ${at(phrases, top)} comes first with ${f4(top)}${low < top ? `, and ${at(phrases, low)} last with ${f4(low)}` : ""}.`, rows: orderOf(scores).map((i) => row(i, true)) },
  ];
}
export const phraseReads = (phrases: readonly Phrase[], i: number): Sentence => say`${quoted(phrases[i].text)} has a score of ${f4(phrases[i].score)} and comes in place ${placesOf(phrases.map((p) => p.score))[i]}.`;
export const phraseRows = (phrases: readonly Phrase[]): { key: number; cells: string[] }[] => phrases.map((p, i) => ({ key: i, cells: [p.text, f4(p.score)] }));

export interface Term {
  id: number;
  /** The weight in the passage. */
  weight: number;
  places: readonly Place[];
  /** The term as the passage or a guess spells it, or nothing when no one has named it. */
  name: string;
}

export interface SparseDoc {
  /** Every term of the passage, from the heaviest down. */
  terms: readonly Term[];
  /** The words that were guessed, each with its number in the model's vocabulary, or null when it is not one piece there. */
  guesses: readonly { word: string; id: number | null }[];
  /** The search, and the weight the model gave to each of its terms. */
  query: string;
  asked: ReadonlyMap<number, number>;
}

/** What a term is called: its spelling, or its number. */
export const nameOf = (t: Term): string => t.name || `number ${t.id}`;

const added = (t: Term): boolean => !t.places.length;

/** The terms that the search and the passage share, with what each gives to the score. */
export const shared = (doc: SparseDoc): { term: Term; asked: number; part: number }[] =>
  doc.terms
    .flatMap((term) => {
      const asked = doc.asked.get(term.id);
      return asked === undefined ? [] : [{ term, asked, part: asked * term.weight }];
    })
    .sort((a, b) => b.part - a.part || a.term.id - b.term.id);

/** The guesses that are among the added terms. */
export const right = (doc: SparseDoc): Term[] => {
  const extra = new Map(doc.terms.filter(added).map((t) => [t.id, t]));
  return [...new Set(doc.guesses.map((g) => g.id))].flatMap((id) => (id !== null && extra.has(id) ? [extra.get(id)!] : [])).sort((a, b) => b.weight - a.weight);
};

export function sparseStory(doc: SparseDoc): RankFrame[] {
  const own = doc.terms.filter((t) => !added(t));
  const extra = doc.terms.length - own.length;
  const peak = doc.terms[0]?.weight ?? 0;
  const hits = (t: Term): string => (added(t) ? "added by the model" : count(t.places.length, "place"));
  const rows = (terms: readonly Term[]): RankRow[] => terms.slice(0, TERMS).map((t, i) => ({ key: t.id, place: String(i + 1), words: [{ text: nameOf(t) }], note: hits(t), bar: [{ share: shareOf(t.weight, peak), hue: added(t) ? 5 : 0 }], score: f4(t.weight), told: added(t) && t.name !== "" }));
  // Of two terms, the one that comes up less often can have the greater weight.
  const often = own.reduce<Term | null>((most, t) => (!most || t.places.length > most.places.length ? t : most), null);
  const rare = often && own.find((t) => t.places.length < often.places.length && t.weight > often.weight);
  const one = say`${count(own.length, "piece")} of the passage got a weight.${often && rare ? ` ${quoted(nameOf(often))} is there ${times(often.places.length)} and still has one weight, ${f4(often.weight)}. ${quoted(nameOf(rare))} is there ${times(rare.places.length)}, with ${f4(rare.weight)}.` : ""}`;
  const found = right(doc);
  const guessed = !doc.guesses.length ? "" : found.length ? ` Of ${count(doc.guesses.length, "guess", "guesses")}, ${found.length} ${found.length === 1 ? "is" : "are"} right: ${listed(found.length > 5 ? [...found.slice(0, 4).map(nameOf), `${found.length - 4} more`] : found.map(nameOf))}.` : " None of the guesses is among them.";
  const two = say`The model also gave weight to ${extra} terms that the passage doesn't contain. The reply has only their numbers.${guessed}`;
  const frames: RankFrame[] = [
    { says: one, rows: rows(own) },
    { says: two, rows: rows(doc.terms) },
  ];
  if (!doc.query) return frames;
  const both = shared(doc);
  const total = both.reduce((sum, b) => sum + b.part, 0);
  const only = both.every((b) => added(b.term));
  const three = both.length
    ? say`Search for ${quoted(doc.query)}. The model weighs the search too. Multiply the two weights of every term both sides have, and add up: ${f4(total)}.${only ? ` ${both.length === 1 ? "That term is" : "All of them are"} not in the passage, so a search for exact words would come back empty.` : ` ${quoted(nameOf(both[0].term))} gives the most.`}`
    : say`Search for ${quoted(doc.query)}. The search and the passage share no term, so the score is 0 and the passage isn't found.`;
  const most = both[0]?.part ?? 0;
  frames.push({ says: three, rows: both.slice(0, TERMS).map(({ term, asked, part }, i) => ({ key: term.id, place: String(i + 1), words: [{ text: nameOf(term) }], note: `${f4(term.weight)} × ${f4(asked)}, ${hits(term)}`, bar: [{ share: shareOf(part, most), hue: added(term) ? 5 : 0 }], score: f4(part), told: added(term) })) });
  return frames;
}

export function termReads(doc: SparseDoc, id: number): Sentence {
  const t = doc.terms.find((x) => x.id === id)!;
  const where = added(t) ? "It is not in the passage: the model added it." : `It is in the passage in ${count(t.places.length, "place")}.`;
  const asked = doc.asked.get(id);
  return say`${t.name ? `${quoted(t.name)}, number ${id}` : `Number ${id}, which nobody has named yet`}: weight ${f4(t.weight)}. ${where}${asked === undefined ? "" : ` In the search it has ${f4(asked)}.`}`;
}

/** The table: the heaviest terms, and the ones the search shares. */
export const termRows = (doc: SparseDoc): { key: number; cells: string[] }[] => {
  const some = new Set([...doc.terms.slice(0, TERMS + 2), ...right(doc), ...shared(doc).slice(0, TERMS).map((s) => s.term)]);
  return doc.terms.filter((t) => some.has(t)).map((t) => ({ key: t.id, cells: [t.name || "not named", String(t.id), f4(t.weight), added(t) ? "added" : String(t.places.length)] }));
};
