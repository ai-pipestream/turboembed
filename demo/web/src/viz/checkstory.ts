// What `run checks` says and plays: the numbers of a text that have a
// check digit, how each one is made ready for its sum, the hand of a dial
// that every digit moves on, and what the server reports. The frames say
// how far each number is; learn/checkdial.ts draws them.

import { DNI_LETTERS, type Check, type Kind, type Other } from "./checkdigits.js";
import { some, words } from "./piinames.js";
import { code, count, listed, quoted, say, type Sentence } from "./sentence.js";

/**
 * How far a number is. `ready` is the first change to it: the digits of a
 * card number that count double, or the first four characters of an IBAN
 * that go to its end. `counted` is the second: a double with two digits
 * is added up again, or the letters of an IBAN become numbers. Then the
 * hand turns, and then the server has its say.
 */
export type Stage = "written" | "ready" | "counted" | "turned" | "told";

export interface Frame {
  /** How far each number is, in the order of the text. */
  stages: Stage[];
  /** The numbers that this frame is about. */
  on: number[];
  says: Sentence;
}

/** What each kind is called, alone and with a count. */
const NAMES: Record<Kind, readonly [one: string, many: string]> = {
  card: ["card number", "card numbers"],
  iban: ["IBAN", "IBANs"],
  "es-dni": ["DNI", "DNIs"],
};
const KINDS: readonly Kind[] = ["card", "iban", "es-dni"];
const withArticle = (kind: Kind): string => `${kind === "iban" ? "an" : "a"} ${NAMES[kind][0]}`;

const digitsOf = (c: Check): number => c.marks.length;
const unique = <T>(all: readonly T[]): T[] => [...new Set(all)];
const first = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** What the digits of a card number that count double become, each of them once: "4 becomes 8". */
const doubles = (cards: readonly Check[], some: (twice: number) => boolean): string[] => {
  const all = cards.flatMap((c) => c.marks.flatMap((m) => (m.twice !== undefined && m.twice > 0 && some(m.twice) ? [[m.written, m.twice] as const] : [])));
  return unique(all.map(([digit, twice]) => `${digit} becomes ${twice}`));
};

function opening(checks: readonly Check[]): Sentence {
  const kinds = unique(checks.map((c) => c.kind));
  if (kinds.length > 1 || kinds[0] !== "card") {
    const parts = kinds.map((kind, i) => {
      const n = checks.filter((c) => c.kind === kind).length;
      const like = n === 1 ? `like ${withArticle(kind)}` : `like ${NAMES[kind][1]}`;
      if (i) return `${words(n)} ${like}`;
      return `${first(words(n))} ${n === 1 ? "number in the text looks" : "numbers in the text look"} ${like}`;
    });
    return [`${parts.join(", ").replace(/, (?=[^,]*$)/, ", and ")}.`];
  }
  const [lengths, starts] = [unique(checks.map(digitsOf)), unique(checks.map((c) => c.marks[0].written))];
  const alike = lengths.length === 1 && starts.length === 1;
  if (checks.length === 1) return [`One number in the text looks like a card number: it has ${lengths[0]} digits and starts with ${starts[0]}.`];
  const about = alike ? `${checks.length === 2 ? "both" : "all"} have ${lengths[0]} digits and start with ${starts[0]}` : "they have 13 to 19 digits, as card numbers do";
  return [`${first(words(checks.length))} numbers in the text look like card numbers: ${about}.`];
}

/** What the sums of the card numbers say. */
function cardsEnd(cards: readonly Check[]): string {
  const sums = (passes: boolean): string[] => unique(cards.filter((c) => c.passes === passes).map((c) => String(c.result)));
  const [good, bad] = [sums(true), sums(false)];
  const isOne = (all: readonly string[]): string => (all.length === 1 ? "is a multiple of 10" : "are multiples of 10");
  if (!bad.length) return `${listed(good)} ${isOne(good)}.`;
  const not = bad.length === 1 ? "is not" : "are not";
  return good.length ? `${listed(good)} ${isOne(good)}, and ${listed(bad)} ${not}.` : `${listed(bad)} ${bad.length === 1 ? "is not a multiple of 10" : "are not multiples of 10"}.`;
}

const ORDINALS = ["first", "second", "third"];

/** What the divisions of the IBANs leave, and what they have to. */
function ibansEnd(ibans: readonly Check[]): string {
  const n = ibans.length;
  if (ibans.every((c) => c.passes)) return `An IBAN has to leave 1, and ${n === 1 ? "this one does" : n === 2 ? "both do" : `all ${words(n)} do`}.`;
  if (n === 1) return `An IBAN has to leave 1, and this one leaves ${ibans[0].ends}.`;
  const each = ibans.map((c, i) => `${i ? "the" : "The"} ${ORDINALS[i] ?? `${i + 1}th`} ${c.passes ? "does" : `leaves ${c.ends}`}`);
  return `An IBAN has to leave 1. ${listed(each)}.`;
}

/** The letter that a DNI has to end in, and the one it does. */
function dniEnds(c: Check, alone: boolean): string {
  const [own, right] = [c.marks[8].written, DNI_LETTERS[c.ends]];
  return `${alone ? "The DNI" : c.written} has to end in ${right}, ${c.passes ? "and it does" : `but it ends in ${own}`}.`;
}

/** How something else that the server reports lies on a number: on all of it, around it, or on a part of it. A plus sign before it makes no difference. */
const lies = (c: Check, o: Other): "whole" | "around" | "part" => (o.written.replace(/^\W+|\W+$/g, "") === c.written ? "whole" : o.start <= c.start && o.end >= c.end ? "around" : "part");

/** What the picture says under a number: what the server reports it as. */
export function toldOf(c: Check): Sentence {
  const [other] = c.others;
  if (c.found) return say`reported as ${code(c.kind)}${other ? say` and ${code(other.kind)}` : ""}`;
  if (!other) return ["not reported"];
  return { whole: say`reported as ${code(other.kind)}`, around: say`inside a reported ${code(other.kind)}`, part: say`a part is reported as ${code(other.kind)}` }[lies(c, other)];
}

/** What the server reports: the numbers that are what they look like, by kind, and what else it finds in them. */
function reported(checks: readonly Check[]): string {
  const parts = KINDS.flatMap((kind) => {
    const n = checks.filter((c) => c.kind === kind && c.found).length;
    return n === 0 ? [] : [n === 1 ? `${kind === "card" ? "one" : withArticle(kind).split(" ")[0]} ${NAMES[kind][0]}` : `${words(n)} ${NAMES[kind][1]}`];
  });
  const others = checks.flatMap((c) => c.others.map((o) => `${quoted(o.written)} as ${some(o.kind, 1)}${c.found ? " too" : ""}`));
  const none = unique(checks.map((c) => `no ${NAMES[c.kind][0]}`));
  const says = parts.length
    ? `The server reports ${listed(parts)}${others.length ? `, and it reports ${listed(others)}` : ""}.`
    : others.length
      ? `The server reports ${listed(none)}, but it reports ${listed(others)}.`
      : checks.length === 1
        ? "The server doesn't report this number."
        : `The server reports ${checks.length === 2 ? "neither number" : "none of these numbers"}.`;
  // What passes and is not reported needs a reason. For an IBAN there are two, and the rest is told in general.
  const passed = checks.filter((c) => c.passes && !c.found);
  if (!passed.length) return says;
  return `${says} ${passed.every((c) => c.kind === "iban") ? "For an IBAN it also looks at the country and the length." : "A right sum alone is no proof."}`;
}

/** The frames of one kind, from the numbers as written to the end of the hand's way. */
function part(kind: Kind, its: readonly Check[]): { stage: Stage; says: Sentence }[] {
  if (kind === "card") {
    // Three examples are enough. One of them has two digits when the next frame adds those up.
    const [short, long] = [doubles(its, (t) => t < 10), doubles(its, (t) => t > 9)];
    const all = [...short.slice(0, long.length ? 2 : 3), ...long].slice(0, 3);
    const again = its.flatMap((c) => c.marks).find((m) => (m.twice ?? 0) > 9);
    const sums = its.map((c) => String(c.result));
    return [
      { stage: "ready", says: [`From the right, every second digit counts double${all.length ? `: ${listed(all)}` : ""}.`] },
      ...(again ? [{ stage: "counted" as const, says: [`A double with two digits is added up again: ${again.twice} becomes 1 + ${(again.twice ?? 10) - 10} = ${again.counts}.`] }] : []),
      { stage: "turned", says: [`Now add up the row. Each digit moves the hand on by its value, and after 9 comes 0 again. ${its.length === 1 ? `The sum is ${sums[0]}` : `The sums are ${listed(sums)}`}.`] },
    ];
  }
  if (kind === "iban") {
    const n = its.length;
    const [sizes, ends] = [unique(its.map((c) => String(c.steps.length))), unique(its.map((c) => String(c.ends)))];
    const makes = n === 1 ? `one number with ${sizes[0]} digits` : `${words(n)} numbers with ${sizes.length === 1 ? `${sizes[0]} digits each` : `${listed(its.map((c) => String(c.steps.length)))} digits`}`;
    const left = n > 1 && ends.length === 1 ? `${ends[0]} for ${n === 2 ? "both" : `all ${words(n)}`}` : listed(its.map((c) => String(c.ends)));
    return [
      { stage: "ready", says: ["In an IBAN, the first four characters go to the end."] },
      { stage: "counted", says: [`Then ${n === 1 ? "its" : "the"} letters become numbers: A is 10, B is 11, and so on up to Z, which is 35. That makes ${makes}.`] },
      { stage: "turned", says: [`Divide ${n === 1 ? "it" : "them"} by 97, digit by digit, as in long division. The hand shows what is left each time. At the end that is ${left}.`] },
    ];
  }
  return [{ stage: "turned", says: its.length === 1 ? [`Divide the 8 digits of the DNI by 23. That leaves ${its[0].ends}, and at ${its[0].ends} the dial has the letter ${DNI_LETTERS[its[0].ends]}.`] : [`Divide the 8 digits of each DNI by 23. The hand stops at the letters ${listed(its.map((c) => DNI_LETTERS[c.ends]))}.`] }];
}

/** The frames: the numbers as they are written, each kind's sum in turn, and what the server reports. */
export function story(checks: readonly Check[]): Frame[] {
  const all = checks.map((_, i) => i);
  let stages: Stage[] = checks.map(() => "written");
  const frames: Frame[] = [{ stages, on: all, says: opening(checks) }];
  for (const kind of unique(checks.map((c) => c.kind))) {
    const on = all.filter((i) => checks[i].kind === kind);
    for (const { stage, says } of part(kind, on.map((i) => checks[i]))) {
      stages = stages.map((s, i) => (on.includes(i) ? stage : s));
      frames.push({ stages, on, says });
    }
  }
  const [cards, ibans, dnis] = KINDS.map((kind) => checks.filter((c) => c.kind === kind));
  const ends = [...(cards.length ? [cardsEnd(cards)] : []), ...(ibans.length ? [ibansEnd(ibans)] : []), ...dnis.map((c) => dniEnds(c, dnis.length === 1))];
  frames.push({ stages: checks.map(() => "told"), on: all, says: [[...ends, reported(checks)].join(" ")] });
  return frames;
}

/** What the reading line says of mark `at` of a number. */
export function markReads(c: Check, at: number): Sentence {
  const { written, counts, twice } = c.marks[at];
  const its = c.steps.filter((s) => s.mark === at);
  const after = its.length ? its[its.length - 1].value : 0;
  if (c.kind === "card") {
    const right = c.marks.length - at;
    if (right === 1) return say`${quoted(written)} is the check digit. It takes the sum from ${after - Number(counts)} to ${after}.`;
    const adds = twice === undefined ? `adds ${counts}` : twice > 9 ? `counts double, ${twice}, which is 1 + ${twice - 10} = ${counts}` : `counts double, ${twice}`;
    return say`${quoted(written)} is digit ${right} from the right and ${adds}. The sum so far is ${after}.`;
  }
  if (c.kind === "iban") return say`${quoted(written)}${/\d/.test(written) ? "" : ` stands for ${counts}`}: after it, ${after} is left.`;
  if (at < 8) return say`${quoted(written)}: after it, ${after} is left.`;
  return say`${quoted(written)} is the letter at ${c.wants} on the dial, and ${c.ends} is what the division leaves.`;
}

/** What the reading line says of a number as a whole. */
export function checkReads(c: Check): Sentence {
  const sum = c.kind === "card" ? `the sum is ${c.result}` : `divided by ${c.around} it leaves ${c.ends}`;
  const [other] = c.others;
  if (c.found) return say`${quoted(c.written)}: ${sum}. The server reports it as ${code(c.kind)}${other ? say` and as ${code(other.kind)}` : ""}.`;
  if (!other) return say`${quoted(c.written)}: ${sum}. The server doesn't report it.`;
  if (lies(c, other) === "whole") return say`${quoted(c.written)}: ${sum}. The server reports it as ${code(other.kind)}.`;
  return say`${quoted(c.written)}: ${sum}. The server reports ${quoted(other.written)} as ${code(other.kind)}.`;
}

export const HEADINGS = ["number", "calculation", "result", "has to be", "server"] as const;

/** The table's row for a number. */
export function row(c: Check): string[] {
  const read = c.order.map((i) => c.marks[i].counts);
  const others = c.others.map((o) => (lies(c, o) === "whole" ? o.kind : `${o.kind}: ${o.written}`));
  const server = [...(c.found ? [c.kind] : []), ...others].join(", ") || "nothing";
  if (c.kind === "card") return [c.written, read.join(" + "), String(c.result), "a multiple of 10", server];
  if (c.kind === "iban") return [c.written, `${read.join("")} divided by 97`, `${c.ends} left`, "1 left", server];
  return [c.written, `${read.join("")} divided by 23`, `${c.ends} left`, `${c.wants} left, for the letter ${c.marks[8].written}`, server];
}

/** The dial's marks: a name at each place that has one. A dial of 97 names only every tenth place. */
export function dialNames(c: Check): { at: number; name: string }[] {
  if (c.kind === "es-dni") return [...DNI_LETTERS].map((name, at) => ({ at, name }));
  if (c.kind === "card") return Array.from({ length: 10 }, (_, at) => ({ at, name: String(at) }));
  return [1, 10, 20, 30, 40, 50, 60, 70, 80, 90].map((at) => ({ at, name: String(at) }));
}

/** What a reader can point at: a digit or a letter of a number, or the number as a whole. */
export interface Focus {
  num: number;
  mark: number | null;
}

/** Where the hand is once mark `at` of a number is counted, and what the middle of the dial says there. */
export function handAt(c: Check, at: number): { turned: number; value: number } {
  const its = c.steps.filter((s) => s.mark === at);
  const { turned, value } = its[its.length - 1] ?? c.steps[c.steps.length - 1];
  return { turned, value };
}

/**
 * Where `key` takes the reader from `from`: to the digit before or after
 * it, in the order they are counted, or to the number above or below.
 * Null lets go; undefined is a key that the picture does not take.
 */
export function keyFrom(checks: readonly Check[], from: Focus | null, key: string): Focus | null | undefined {
  if (key === "Escape") return from ? null : undefined;
  const all = checks.flatMap((c, num) => c.order.map((mark): Focus => ({ num, mark })));
  if (!all.length) return undefined;
  const place = from ? all.findIndex((f) => f.num === from.num && (from.mark === null || f.mark === from.mark)) : -1;
  const to = (i: number): Focus => all[Math.min(all.length - 1, Math.max(0, i))];
  switch (key) {
    case "ArrowRight":
      // From a number as a whole, to its first digit.
      return to(from?.mark === null ? place : place + 1);
    case "ArrowLeft":
      return to(place - 1);
    case "ArrowDown":
    case "ArrowUp": {
      if (!from) return all[0];
      const num = Math.min(checks.length - 1, Math.max(0, from.num + (key === "ArrowDown" ? 1 : -1)));
      const along = place - all.findIndex((f) => f.num === from.num);
      return { num, mark: checks[num].order[Math.min(along, checks[num].order.length - 1)] };
    }
    case "Home":
      return all[0];
    case "End":
      return all[all.length - 1];
    default:
      return undefined;
  }
}

/** The most characters of the words before a number that the picture has room for. */
const BEFORE = 34;

/** What the sentence says before the number at `start`, cut at a word where it is long. What is before `from` belongs to another number. */
export function before(text: string, start: number, from = 0): string {
  const its = (text.slice(from, start).split(/[.!?]\s|\n/).pop() ?? "").trim();
  if (its.length <= BEFORE) return its;
  const end = its.slice(its.length - BEFORE);
  return `… ${end.slice(end.indexOf(" ") + 1)}`;
}

/** What the block says of a text that has no such number. */
export const NONE = "No number in the text looks like a card number, an IBAN or a Spanish DNI, so there is nothing to add up.";

/** `3 numbers`, for a text that has more than the picture draws. */
export const tooMany = (n: number, most: number): string => `the text has ${count(n, "number")} to check, and this block draws at most ${most}`;
