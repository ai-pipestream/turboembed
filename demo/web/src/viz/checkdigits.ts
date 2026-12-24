// The arithmetic behind a check digit, apart from any picture: what the
// digits of a card number add up to (Luhn), and what is left of an IBAN
// divided by 97 and of a Spanish DNI divided by 23. The server does the
// same sums (analysis/pii/src/checksum/) and answers with what passed;
// here every step of them is kept, to be shown. Offsets count UTF-16
// units.

/** The identifiers whose check is drawn, by the names the server has for them. */
export type Kind = "card" | "iban" | "es-dni";

/** Something that the server reports in a text, by the server's name for its kind. */
export interface Hit {
  kind: string;
  start: number;
  end: number;
}

/** A number of a text with the form of an identifier. */
export interface Num extends Hit {
  kind: Kind;
}

/** One digit or letter of a number. */
export interface Mark {
  written: string;
  /** Which of the groups that it is written in has it. */
  group: number;
  /** What it counts as: the digit, its double, a letter's number. Empty for the letter of a DNI, which only is compared. */
  counts: string;
  /** Twice the digit, for one that counts double. */
  twice?: number;
}

/** One digit on its way into the sum or the division. */
export interface Step {
  /** The mark that the digit belongs to, by its place as written. A letter that counts as two digits has two steps. */
  mark: number;
  /** The sum, or what is left of the division, after this digit. */
  value: number;
  /** How far the hand of the dial has gone since the start, in marks of the dial. It never goes back. */
  turned: number;
}

/** A number with its check done. */
export interface Check extends Num {
  /** The number as the text has it. */
  written: string;
  marks: Mark[];
  /** The marks in the order they are read in: the first four of an IBAN come last. */
  order: number[];
  steps: Step[];
  /** The dial goes round after this many marks. */
  around: 10 | 97 | 23;
  /** The sum of a card number; what is left of the others. */
  result: number;
  /** Where the hand ends, and where it ends for a right number. */
  ends: number;
  wants: number;
  passes: boolean;
  /** Whether the server reports it as what it looks like. */
  found: boolean;
  /** What else the server reports here. For a number that it found, that is a second kind at the same place: the IMEI of a phone can pass as a card number. For any other, it is all that overlaps the number: a phone number in an IBAN with a mistake, or the web address around a card number. */
  others: Other[];
}

/** Something else that the server reports where a number is, with its words. */
export interface Other extends Hit {
  written: string;
}

/** The letter of a DNI by what is left when its number is divided by 23. No DNI ends in any other. */
export const DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE";

const alone = (text: string, start: number, end: number): boolean => !/[\p{L}\p{N}]$/u.test(text.slice(0, start)) && !/^[\p{L}\p{N}]/u.test(text.slice(end));

/** The end of the longest run of groups from `start` that has `least` to `most` digits and no letter or digit after it, or null. A single space or hyphen may stand between two groups. */
function cardEnd(text: string, start: number, least: number, most: number): number | null {
  let [digits, end, best] = [0, start, null as number | null];
  for (const [group] of text.slice(start).matchAll(/[ -]?\d+/gy)) {
    digits += group.replace(/\D/g, "").length;
    end += group.length;
    if (digits > most) break;
    if (digits >= least && alone(text, start, end)) best = end;
  }
  return best;
}

/** The numbers of a text with the form of a card number, an IBAN or a DNI, whether their check passes or not, in text order. */
export function formsIn(text: string): Num[] {
  const out: Num[] = [];
  const add = (kind: Kind, start: number, end: number): void => {
    if (alone(text, start, end) && !out.some((o) => start < o.end && o.start < end)) out.push({ kind, start, end });
  };
  // Two letters and two digits, then groups of four and a last one of up to four, or all in one.
  for (const m of text.matchAll(/[A-Z]{2}\d{2}(?:[A-Z\d]{11,30}|(?: [A-Z\d]{4}){2,7}(?: [A-Z\d]{1,3}(?![A-Z\d]))?)/g)) add("iban", m.index, m.index + m[0].length);
  for (const m of text.matchAll(/\d{8}-?[TRWAGMYFPDXBNJZSQVHLCKE]/g)) add("es-dni", m.index, m.index + m[0].length);
  // 13 to 19 digits that start as the cards of a network do, and not in the middle of a number such as 3.14.
  for (const m of text.matchAll(/(?<!\d|\d[.,])(?:[2-6]|81)/g)) {
    const end = cardEnd(text, m.index, 13, 19);
    if (end !== null) add("card", m.index, end);
  }
  return out.sort((a, b) => a.start - b.start);
}

/** The digits and letters of a number, with the group that each is in. */
function marksOf(kind: Kind, written: string): Mark[] {
  // The first four characters of an IBAN move, so they are a group of their own, however it is written.
  const parts = (kind === "iban" ? [written.slice(0, 4), written.slice(4)] : [written]).flatMap((part) => part.split(/[ -]/)).filter((part) => part !== "");
  // A long part without spaces is read in fours, as a number with spaces is.
  const groups = parts.flatMap((part) => (part.length > 6 && kind !== "es-dni" ? (part.match(/.{1,4}/g) ?? []) : [part]));
  return groups.flatMap((part, group) => [...part].map((c): Mark => ({ written: c, group, counts: c })));
}

/** Luhn's sum: from the right every second digit counts double, and a double with two digits as the sum of the two. */
function luhn(marks: Mark[]): Pick<Check, "marks" | "steps" | "result"> {
  let sum = 0;
  const read = marks.map((m, i): Mark => {
    if ((marks.length - i) % 2) return m;
    const twice = Number(m.written) * 2;
    return { ...m, twice, counts: String(twice > 9 ? twice - 9 : twice) };
  });
  const steps = read.map((m, i): Step => ({ mark: i, value: (sum += Number(m.counts)), turned: sum }));
  return { marks: read, steps, result: sum };
}

/** A long division by `by` of the digits that `order` reads: what is left after each. */
function divided(marks: Mark[], order: number[], by: number): Step[] {
  let [left, turned] = [0, 0];
  return order.flatMap((mark) =>
    [...marks[mark].counts].map((digit): Step => {
      const next = (left * 10 + Number(digit)) % by;
      turned += (next - left + by) % by;
      left = next;
      return { mark, value: left, turned };
    }),
  );
}

/** Does the check of one number, and takes from the server whether it reports it and what else it reports there. */
export function check(text: string, num: Num, found: boolean, hits: readonly Hit[] = []): Check {
  const written = text.slice(num.start, num.end);
  const marks = marksOf(num.kind, written);
  const others = hits.map((h) => ({ ...h, written: text.slice(h.start, h.end) }));
  const inOrder = marks.map((_, i) => i);
  if (num.kind === "card") {
    const sum = luhn(marks);
    const ends = sum.result % 10;
    return { ...num, written, ...sum, order: inOrder, around: 10, ends, wants: 0, passes: ends === 0, found, others };
  }
  if (num.kind === "iban") {
    // A counts as 10, B as 11, and so on to Z, 35.
    const read = marks.map((m): Mark => ({ ...m, counts: String(Number.parseInt(m.written, 36)) }));
    const order = [...inOrder.slice(4), ...inOrder.slice(0, 4)];
    const steps = divided(read, order, 97);
    const ends = steps[steps.length - 1].value;
    return { ...num, written, marks: read, order, steps, around: 97, result: ends, ends, wants: 1, passes: ends === 1, found, others };
  }
  const read = marks.map((m, i): Mark => (i < 8 ? m : { ...m, counts: "" }));
  const steps = divided(read, inOrder.slice(0, 8), 23);
  const ends = steps[steps.length - 1].value;
  const wants = DNI_LETTERS.indexOf(marks[8].written);
  return { ...num, written, marks: read, order: inOrder, steps, around: 23, result: ends, ends, wants, passes: ends === wants, found, others };
}

const KINDS: readonly string[] = ["card", "iban", "es-dni"] satisfies Kind[];
const isNum = (h: Hit): h is Num => KINDS.includes(h.kind);
const meet = (a: Hit, b: Hit): boolean => a.start < b.end && b.start < a.end;
const same = (a: Hit, b: Hit): boolean => a.start === b.start && a.end === b.end;

/** Every number of `text` whose check can be drawn, in text order: those the server reports among its `hits`, and those that only have the form. */
export function checksIn(text: string, hits: readonly Hit[]): Check[] {
  const found = hits.filter(isNum);
  const forms = formsIn(text).filter((n) => !found.some((f) => meet(n, f)));
  const besides = (n: Num, near: typeof meet): Hit[] => hits.filter((h) => !isNum(h) && near(n, h));
  return [...found.map((n) => check(text, n, true, besides(n, same))), ...forms.map((n) => check(text, n, false, besides(n, meet)))].sort((a, b) => a.start - b.start);
}
