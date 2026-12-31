// What `run answers` tells: passages as they were sent, the order a
// reranker gives them, and what a second model points to inside each: a
// span of its words, or nothing. learn/ranklist.ts draws the list.

import { firsts, orderOf, shareOf, type RankFrame, type Words } from "./rankrow.js";
import { listed, quoted, say, type Sentence } from "./sentence.js";

export interface Answered {
  /** The passage's id and its place among those sent, from 0. */
  id: string;
  input: number;
  text: string;
  score: number;
  /** The span in code points, or null when the model abstained. */
  span: { start: number; end: number } | null;
}

const f5 = (v: number): string => v.toFixed(5);
const spanOf = (a: Answered): string => (a.span ? [...a.text].slice(a.span.start, a.span.end).join("") : "");

/** The text with the span marked. */
export function spanned(a: Answered): Words[] {
  if (!a.span) return [{ text: a.text }];
  const chars = [...a.text];
  const part = (from: number, to?: number): string => chars.slice(from, to).join("");
  return [{ text: part(0, a.span.start) }, { text: spanOf(a), mark: true }, { text: part(a.span.end) }].filter((w) => w.text);
}

/** `items` in the order of the reranker. */
export function answerStory(items: readonly Answered[]): RankFrame[] {
  const scores = items.map((a) => a.score);
  const order = orderOf(scores);
  const sent = items.map((_, i) => i).sort((a, b) => items[a].input - items[b].input);
  const tops = firsts(scores);
  const [found, silent] = [order.filter((i) => items[i].span), order.filter((i) => !items[i].span)];
  const ids = (at: readonly number[]): string => listed(at.map((i) => items[i].id));
  const was = sent.indexOf(tops[0]) + 1;
  const one = say`These are the passages in the order you sent them. No model has read them yet.`;
  const two = say`The first model, the reranker, reads the question together with each passage and gives every pair a score. ${ids(tops)} ${tops.length > 1 ? "tie for first" : was === 1 ? "stays first" : `goes from place ${was} to first`} with ${f5(scores[tops[0]])}.`;
  const points = found.length ? say`In ${listed(found.map((i) => `${items[i].id} it points to ${quoted(spanOf(items[i]))}`))}.` : say`It finds no answer in any of them.`;
  const quiet = found.length && silent.length ? say` In ${ids(silent)} it points to nothing: it abstains.${scores[silent[0]] >= 0.5 ? ` ${items[silent[0]].id} still has its score of ${f5(scores[silent[0]])}.` : ""}` : say``;
  const three = say`The second model reads the same passages and looks for words that answer the question. ${points}${quiet}`;
  const row = (i: number, frame: number, place: string) => ({
    key: i,
    place,
    tag: items[i].id,
    words: frame === 2 ? spanned(items[i]) : [{ text: items[i].text }],
    note: frame < 2 ? "" : items[i].span ? `answer: ${spanOf(items[i])}` : "no answer in this passage",
    bar: [{ share: frame ? shareOf(scores[i], 1) : 0, hue: 0 }],
    score: frame ? f5(scores[i]) : "",
    told: frame === 2 && items[i].span !== null,
  });
  const place = (i: number): string => String(1 + scores.filter((s) => s > scores[i]).length);
  return [
    { says: one, rows: sent.map((i) => row(i, 0, "")) },
    { says: two, rows: order.map((i) => row(i, 1, place(i))) },
    { says: three, rows: order.map((i) => row(i, 2, place(i))) },
  ];
}

export function answerReads(items: readonly Answered[], i: number, frame: number): Sentence {
  const a = items[i];
  if (frame === 0) return say`${a.id}: ${quoted(a.text)} It has no score yet.`;
  const score = say`${a.id} has a score of ${f5(a.score)}.`;
  if (frame === 1) return score;
  return a.span ? say`${score} The answer model points to ${quoted(spanOf(a))}, characters ${a.span.start} to ${a.span.end}.` : say`${score} The answer model abstains: it found no words here that answer the question.`;
}

export const answerRows = (items: readonly Answered[]): { key: number; cells: string[] }[] =>
  items.map((a, i) => ({ key: i, cells: [a.id, a.text, a.span ? spanOf(a) : "abstained", a.span ? `${a.span.start}..${a.span.end}` : "", f5(a.score)] }));
