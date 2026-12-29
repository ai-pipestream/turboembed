// The frames of `run stems`, and what its picture, its reading line and
// its table say: the words of a text, the ones that are stopwords, the
// stem of each of the others, and what a search for a word finds with
// stems and without. No DOM here.

import { count, listed, quoted, say, type Sentence } from "./sentence.js";

/** A word of a text as the server read it. */
export interface Word {
  /** Where it is in the text, in UTF-16 units. */
  start: number;
  end: number;
  /** As it is written; in lower case and as the language's rules want its accents; and its stem. */
  written: string;
  folded: string;
  stem: string;
  /** Whether it is on the language's list of stopwords. */
  stop: boolean;
}

/** A text and a search, both read in one language. */
export interface StemDoc {
  /** The language's name, such as "English". */
  language: string;
  text: string;
  words: readonly Word[];
  query: string;
  asked: readonly Word[];
}

/** Letters of a word on its way to its stem or its lemma: they stay, they go, or they come in. */
export interface Part {
  kind: "keep" | "cut" | "add";
  text: string;
}

/**
 * What makes `to` of `from`: the letters both begin with stay, and after
 * them the ones both have in the same order, when those are half of what
 * is left of `to` or more. With fewer the rest is replaced as a whole.
 */
export function partsOf(from: string, to: string): Part[] {
  const [a, b] = [[...from], [...to]];
  let same = 0;
  while (same < a.length && same < b.length && a[same] === b[same]) same++;
  const [x, y] = [a.slice(same), b.slice(same)];
  // shared[i][j] is how many letters x from i on and y from j on have in the same order.
  const shared = Array.from({ length: x.length + 1 }, () => new Array<number>(y.length + 1).fill(0));
  for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--) shared[i][j] = x[i] === y[j] ? shared[i + 1][j + 1] + 1 : Math.max(shared[i + 1][j], shared[i][j + 1]);
  const parts: Part[] = [];
  const put = (kind: Part["kind"], text: string): void => {
    const last = parts[parts.length - 1];
    if (last?.kind === kind) last.text += text;
    else if (text) parts.push({ kind, text });
  };
  put("keep", a.slice(0, same).join(""));
  if (2 * shared[0][0] < y.length) {
    put("cut", x.join(""));
    put("add", y.join(""));
    return parts;
  }
  for (let [i, j] = [0, 0]; i < x.length || j < y.length; ) {
    if (i < x.length && x[i] === y[j]) (put("keep", x[i]), i++, j++);
    else if (i < x.length && (j === y.length || shared[i + 1][j] >= shared[i][j + 1])) put("cut", x[i++]);
    else put("add", y[j++]);
  }
  return parts;
}

/** How many letters go from `from` on its way to `to`. */
const lost = (from: string, to: string): number => partsOf(from, to).reduce((n, p) => n + (p.kind === "cut" ? [...p.text].length : 0), 0);

/** A stem and the words of the text that have it, by their number in the text. */
export interface Group {
  stem: string;
  words: number[];
}

/** The stems of the words that are not stopwords: the ones with the most words first, and those with as many in the order of the text. */
export function groupsOf(words: readonly Word[]): Group[] {
  const groups = new Map<string, Group>();
  words.forEach((w, i) => {
    if (w.stop) return;
    const group = groups.get(w.stem);
    if (group) group.words.push(i);
    else groups.set(w.stem, { stem: w.stem, words: [i] });
  });
  return [...groups.values()].sort((a, b) => b.words.length - a.words.length || a.words[0] - b.words[0]);
}

/** The words of the text that a search finds: those that are one of its words, and those with the stem of one that is not a stopword. */
export interface Found {
  plain: number[];
  stems: number[];
}

export function foundIn(doc: StemDoc): Found {
  const whole = new Set(doc.asked.map((w) => w.folded));
  const stems = new Set(doc.asked.filter((w) => !w.stop).map((w) => w.stem));
  const all = doc.words.map((_, i) => i);
  return { plain: all.filter((i) => whole.has(doc.words[i].folded)), stems: all.filter((i) => !doc.words[i].stop && stems.has(doc.words[i].stem)) };
}

/** What a frame shows of the way from the text to the cards. */
export type Stage = "text" | "stopwords" | "words" | "cut" | "cards" | "search";

export interface Frame {
  stage: Stage;
  says: Sentence;
}

/** Whether two words of a text are written the same, whatever their capitals. */
export const sameWord = (a: Word, b: Word): boolean => a.written.toLowerCase() === b.written.toLowerCase();

/** The different words among `at` as the text writes them, in small letters where it does so once, each with how often it is there; the most frequent first when `often`. */
export function tally(words: readonly Word[], at: readonly number[], often = false): { word: string; times: number }[] {
  const seen = new Map<string, { word: string; times: number }>();
  for (const i of at) {
    const { written } = words[i];
    const small = written.toLowerCase();
    const before = seen.get(small);
    if (!before) seen.set(small, { word: written, times: 1 });
    else {
      before.times++;
      if (written === small) before.word = written;
    }
  }
  const out = [...seen.values()];
  return often ? out.sort((a, b) => b.times - a.times) : out;
}

/** The word whose cut shows best what a stemmer does: the longest cut among the stems with the most words. */
function example(doc: StemDoc, groups: readonly Group[]): Word | null {
  for (const group of groups) {
    const cut = group.words.map((i) => doc.words[i]).filter((w) => w.folded !== w.stem);
    if (cut.length) return cut.reduce((a, b) => (lost(b.folded, b.stem) > lost(a.folded, a.stem) ? b : a));
  }
  return null;
}

/** The frames: the plain search, the four steps from the text to the cards, and the search again. */
export function story(doc: StemDoc): Frame[] {
  const { words } = doc;
  const stops = words.flatMap((w, i) => (w.stop ? [i] : []));
  const rest = words.length - stops.length;
  const groups = groupsOf(words);
  const found = foundIn(doc);
  const changed = words.filter((w) => !w.stop && w.folded !== w.stem).length;
  const shown = example(doc, groups);
  const frames: Frame[] = [
    { stage: "text", says: say`The text has ${count(words.length, "word")}. A search for ${quoted(doc.query)} as it is written finds ${found.plain.length ? `${found.plain.length} of them` : "none of them"}.` },
    { stage: "stopwords", says: stopsSay(doc, stops) },
  ];
  if (rest) {
    frames.push(
      { stage: "words", says: restSays(doc) },
      { stage: "cut", says: shown ? say`The ${doc.language} stemmer cuts endings off. ${changed === 1 ? `It changes only ${quoted(shown.written)}, to ${quoted(shown.stem)}.` : `It changes ${changed} of the ${rest}: ${quoted(shown.written)}, for one, becomes ${quoted(shown.stem)}.`}` : say`The ${doc.language} stemmer finds no ending to cut off.` },
      { stage: "cards", says: say`Words with the same stem go on the same card: ${count(rest, "word")}, ${count(groups.length, "card")}.` },
    );
  }
  frames.push({ stage: "search", says: searchSays(doc, found) });
  return frames;
}

/** What the second frame says: how many of the words are stopwords, and which ones most often. */
function stopsSay(doc: StemDoc, stops: readonly number[]): Sentence {
  if (!stops.length) return say`None of the words is on the list of ${doc.language} stopwords.`;
  if (stops.length === 1) return say`1 word is a stopword, ${quoted(doc.words[stops[0]].written)}. It is in nearly every text, so finding it says little.`;
  const all = tally(doc.words, stops, true).map((t) => quoted(t.word));
  return say`${stops.length} words are stopwords${all.length > 3 ? ", such as" : ":"} ${listed(all.slice(0, 3))}. They are in nearly every text, so finding one says little.`;
}

/** What the third frame says: how many words are left, and what is done to them before the rules. That is lower case in every language. Some lose their accents too, and others have a spelling for them. */
function restSays(doc: StemDoc): Sentence {
  const rest = doc.words.filter((w) => !w.stop);
  const small = (w: Word): string => w.written.toLowerCase();
  const bare = (w: Word): boolean => w.folded !== small(w) && w.folded === small(w).normalize("NFD").replace(/\p{M}/gu, "");
  const [n, all] = [rest.length, rest.length === doc.words.length];
  const left = n === 1 ? (all ? "The word goes" : "One word is left, and it goes") : all ? `${n === 2 ? "Both" : `All ${n}`} words go` : `The other ${n} words go`;
  const plain = rest.find(bare);
  if (plain) return say`${left} on in lower case and without accents: ${quoted(small(plain))} becomes ${quoted(plain.folded)}.`;
  const other = rest.find((w) => w.folded !== small(w));
  return other ? say`${left} on in lower case, and ${quoted(small(other))} becomes ${quoted(other.folded)}.` : say`${left} on in lower case.`;
}

/** What the last frame says: which stems the search looks for, and what it finds. */
function searchSays(doc: StemDoc, found: Found): Sentence {
  const looked = [...new Set(doc.asked.filter((w) => !w.stop).map((w) => w.stem))];
  const all = doc.asked.length;
  if (!all) return say`The search has no word in it, so it finds nothing.`;
  if (!looked.length) return say`${all === 1 ? "The search is a stopword" : `${all === 2 ? "Both" : `All ${all}`} words of the search are stopwords`}. With stopwords left out, there is nothing to look for, and the search finds nothing.`;
  const stems = listed(looked.map(quoted));
  const takes = say`The search takes the same steps and ${doc.asked.every((w) => !w.stop && w.stem === w.written) ? "stays" : "becomes"} ${stems}.`;
  if (!found.stems.length) return say`${takes} No card has ${looked.length === 1 ? "that stem" : "one of these stems"}, so it finds nothing.`;
  const same = tally(doc.words, found.stems);
  if (same.length === 1 && same[0].times > 1) return say`${takes} Now it finds ${quoted(same[0].word)} ${often(same[0].times)}.`;
  return say`${takes} Now it finds ${count(found.stems.length, "word")}: ${withTimes(same)}.`;
}

/** "once", "twice", "20 times". */
const often = (n: number): string => (n === 1 ? "once" : n === 2 ? "twice" : `${n} times`);
/** Different words, each with how often it is there: "days (2 times) and day". */
const withTimes = (all: readonly { word: string; times: number }[]): string => listed(all.map((t) => (t.times > 1 ? `${t.word} (${t.times} times)` : t.word)));

/** What the reading line says of word `i` of the text. */
export function wordReads(doc: StemDoc, i: number): Sentence {
  const w = doc.words[i];
  if (w.stop) {
    return say`${quoted(w.written)} is on the list of ${doc.language} stopwords. The text has it ${often(doc.words.filter((o) => sameWord(o, w)).length)}.`;
  }
  return stemReads(doc, w.stem, w);
}

/** What the reading line says of a stem, or of the word `of` that has it. */
export function stemReads(doc: StemDoc, stem: string, of?: Word): Sentence {
  const at = doc.words.flatMap((w, i) => (!w.stop && w.stem === stem ? [i] : []));
  const all = withTimes(tally(doc.words, at));
  const found = at.length === 1 ? say`1 word of the text has it: ${all}.` : say`${at.length} words of the text have it: ${all}.`;
  if (!of) return say`The stem ${quoted(stem)}. ${found}`;
  const plain = doc.words.filter((w) => w.folded === of.folded).length;
  return say`${quoted(of.written)} has the stem ${quoted(stem)}. ${found}${at.length > plain ? ` A search for the word as it is written finds ${plain}.` : ""}`;
}

/** A row of the table: a stem, its words with how often each is in the text, and how many words that makes. */
export interface Row {
  stem: string;
  words: string;
  count: number;
}

const times = (all: readonly { word: string; times: number }[]): string => all.map((t) => (t.times > 1 ? `${t.word} ×${t.times}` : t.word)).join(", ");

export function rows(doc: StemDoc): Row[] {
  return groupsOf(doc.words).map((g) => ({ stem: g.stem, words: times(tally(doc.words, g.words)), count: g.words.length }));
}

/** The table's last row: the stopwords, the most frequent first. */
export function stopRow(doc: StemDoc): Row {
  const at = doc.words.flatMap((w, i) => (w.stop ? [i] : []));
  return { stem: "stopwords", words: times(tally(doc.words, at, true)), count: at.length };
}
