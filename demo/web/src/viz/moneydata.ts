// What the server says of the money in a text, as the picture and the
// tables of `run money` read it. learn/moneydoc.ts makes it from the
// answers. Offsets count UTF-16 units.

import { isDollar } from "./dollars.js";

export interface Span {
  start: number;
  end: number;
}

/**
 * What decided the currency of an amount: "written" in the amount, "given"
 * as the home country in the request, or taken from the "document". "sign"
 * is the reading of the step that looks at the sign alone.
 */
export type Source = "sign" | "written" | "given" | "document" | "undecided";

/**
 * Why an amount stays undecided: the names of `CurrencyUndecided` in the
 * answer (server/proto/turbo_typed_annotations.proto). viz/moneywhy.ts
 * says each of them in words.
 */
export type Why = "WORDS" | "SAID_TWICE" | "AGENCY" | "FOREIGN_DATELINE" | "HOME_COUNTRY" | "NONE_WRITTEN" | "WRITTEN_DISAGREE" | "ONLY_US_DOLLARS" | "BARE_FIRST" | "OTHER_COUNTRY" | "PLACES" | "LEAST_SOURCE";

export interface Amount extends Span {
  /** The currency that the sign alone is read as. */
  sign: string;
  /** The currency that the run gives the amount. Empty for an undecided one, so that nothing can show it in US dollars. */
  currency: string;
  source: Source;
  confidence: number;
  /** Known currency, below the evidence requested for conversion. */
  excluded?: boolean;
  /** For an undecided one, and for `OTHER_COUNTRY` the code of that country. */
  why?: Why;
  other?: string;
  /** What it is in the currency that the run asks for, at the rate of `day`. */
  converted?: { value: string; rate: string; day: string };
}

/** A name in the text that counts for a country. */
export interface Name extends Span {
  country: string;
}

/** How many names of a country the server counts in the text, in how many sentences, and how many signs of it that can mean something else. */
export interface Counted {
  country: string;
  sure: number;
  sentences: number;
  doubtful: number;
}

/** What a conversion did: the date it is at and where that is from, and how many amounts went which way. */
export interface Rates {
  target: string;
  from: "publication" | "document" | "none";
  date: string;
  converted: number;
  withoutRate: number;
  leftOut: number;
  withoutDate: number;
}

/** What a run asks for: the sign alone, the currency by the evidence of the text, or that and a conversion. */
export type Step = "sign" | "document" | "converted";

export interface MoneyDoc {
  text: string;
  step: Step;
  amounts: Amount[];
  /** The names in the order of the text, and the countries they count for, the most named first. */
  names: Name[];
  countries: Counted[];
  /** Whether the text has the credit of an international news agency, and where, when the page finds it. */
  agency: boolean;
  agencyAt?: Span;
  /** The home country that the request gives; empty for none. */
  home: string;
  rates?: Rates;
  /** The date in the text that the rates are of. */
  dateAt?: Span;
  /** Whether the lesson has told how the currencies of this text are decided, so that a conversion does not tell it again. */
  told?: boolean;
}

/** The words of the text at a place, on one line. */
export const cut = (text: string, s: Span): string => text.slice(s.start, s.end).replace(/\s+/g, " ");

/** The words of an amount, as the text has them. */
export const wordsAt = (doc: MoneyDoc, i: number): string => cut(doc.text, doc.amounts[i]);

/** The sign that an amount shares with other currencies, when it has one and no letter before it; empty for one that says whose money it is. */
export function bareSign(words: string): string {
  const [, before, sign] = /(^|.)([$£¥])/u.exec(words) ?? [];
  if (sign) return /\p{L}/u.test(before) ? "" : sign;
  return /\bdollars?$/i.test(words) ? "$" : /\bpounds?$/i.test(words) ? "£" : "";
}

/** The amounts whose currency the text does not write with them, by their place in `amounts`. The step that reads signs does not say which those are, so their words do. */
export const bareOnes = (doc: MoneyDoc): number[] => doc.amounts.flatMap((a, i) => ((a.source === "sign" ? bareSign(wordsAt(doc, i)) !== "" : a.source !== "written") ? [i] : []));

/** The amounts that say which dollar they mean. */
export const writtenDollars = (doc: MoneyDoc): number[] => doc.amounts.flatMap((a, i) => (a.source === "written" && isDollar(a.currency) ? [i] : []));

export const undecided = (doc: MoneyDoc): number[] => doc.amounts.flatMap((a, i) => (a.source === "undecided" ? [i] : []));

/** What the server counts for `country`: nothing for one that the text does not name. */
export const countedOf = (doc: MoneyDoc, country: string): Counted => doc.countries.find((c) => c.country === country) ?? { country, sure: 0, sentences: 0, doubtful: 0 };
