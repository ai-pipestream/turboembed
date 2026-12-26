// The currencies and countries that `run money` writes about: their
// names, and which countries have the sign `$` for their own money. Those
// are the ones of the library's table (analysis/numeric/src/region/table.rs,
// and OTHER_SIGNS in source.rs beside it), which a test holds this list to.

import { MONTHS } from "./calendarstory.js";
import { grouped } from "./modelfinds.js";

/** The countries that write `$` for their money, by the code of that money. */
export const DOLLARS: Readonly<Record<string, readonly string[]>> = {
  ARS: ["AR"],
  AUD: ["AU", "CC", "CX", "KI", "NF", "NR", "TV"],
  BBD: ["BB"],
  BMD: ["BM"],
  BND: ["BN"],
  BSD: ["BS"],
  BZD: ["BZ"],
  CAD: ["CA"],
  CLP: ["CL"],
  COP: ["CO"],
  CUP: ["CU"],
  FJD: ["FJ"],
  GYD: ["GY"],
  HKD: ["HK"],
  JMD: ["JM"],
  KYD: ["KY"],
  LRD: ["LR"],
  MXN: ["MX"],
  NAD: ["NA"],
  NZD: ["CK", "NU", "NZ", "PN", "TK"],
  SBD: ["SB"],
  SGD: ["SG"],
  SRD: ["SR"],
  TTD: ["TT"],
  TWD: ["TW"],
  USD: ["AS", "BQ", "EC", "FM", "GU", "HT", "IO", "MH", "MP", "PA", "PR", "PW", "SV", "TC", "TL", "UM", "US", "VG", "VI"],
  UYU: ["UY"],
  XCD: ["AG", "AI", "DM", "GD", "KN", "LC", "MS", "VC"],
};

/** The pesos among them. A text in English writes `$` for a dollar, so beside a dollar they do not count. */
const PESOS: readonly string[] = ["ARS", "CLP", "COP", "CUP", "MXN", "UYU"];

/** The six countries whose dollars the picture always has. */
export const SIX: readonly string[] = ["US", "AU", "CA", "NZ", "SG", "HK"];

/** The money that `country` writes with `$`; undefined for a country with another sign. */
export const dollarOf = (country: string): string | undefined => Object.keys(DOLLARS).find((code) => DOLLARS[code].includes(country));

/** Whether `currency` has the sign `$`. */
export const isDollar = (currency: string): boolean => currency in DOLLARS;

/** The country that a currency is named after, whose code its own starts with. */
export const homeOf = (currency: string): string => currency.slice(0, 2);

/** Whether a text with amounts in the dollars `own` can mean the money of `country` with a bare `$`. */
export function isRival(own: string, country: string): boolean {
  const other = dollarOf(country);
  return other !== undefined && other !== own && (!PESOS.includes(other) || PESOS.includes(own));
}

/** The letters that a text writes before the `$` of a currency, as the library reads them (DOLLAR_PREFIXES in analysis/numeric/src/money/tables.rs). */
const LETTERS: Readonly<Record<string, string>> = { AUD: "A", CAD: "C", HKD: "HK", MXN: "MX", NZD: "NZ", SGD: "S", TWD: "NT", USD: "US" };

/** `A` for the Australian dollar; the country's code for a dollar without letters of its own. */
export const lettersOf = (currency: string): string => LETTERS[currency] ?? homeOf(currency);

/** A currency in words: one of it, and any other number. */
const CURRENCIES: Readonly<Record<string, readonly [one: string, many: string]>> = {
  AUD: ["Australian dollar", "Australian dollars"],
  CAD: ["Canadian dollar", "Canadian dollars"],
  EUR: ["euro", "euros"],
  GBP: ["pound sterling", "pounds sterling"],
  HKD: ["Hong Kong dollar", "Hong Kong dollars"],
  JPY: ["Japanese yen", "Japanese yen"],
  KRW: ["Korean won", "Korean won"],
  NZD: ["New Zealand dollar", "New Zealand dollars"],
  SGD: ["Singapore dollar", "Singapore dollars"],
  USD: ["US dollar", "US dollars"],
};

/** `US dollar`, and `US dollars`; the code for a currency with no name here. */
export const currencyOne = (code: string): string => CURRENCIES[code]?.[0] ?? code;
export const currencyMany = (code: string): string => CURRENCIES[code]?.[1] ?? code;

/** The countries that a sentence names with an article, and the one that the browser's own list names at more length. */
const WITH_THE: readonly string[] = ["AE", "BS", "DO", "GB", "GM", "MV", "NL", "PH", "SB", "US"];
const SHORT: Readonly<Record<string, string>> = { HK: "Hong Kong" };
const names = new Intl.DisplayNames(["en"], { type: "region" });

/** A country as a label has it: `United States`. */
export function countryLabel(code: string): string {
  // The browser's list refuses anything but two letters.
  return SHORT[code] ?? (/^[A-Z]{2}$/.test(code) ? names.of(code) : undefined) ?? code;
}

/** A country as a sentence has it: `the United States`. */
export const countryName = (code: string): string => `${WITH_THE.includes(code) ? "the " : ""}${countryLabel(code)}`;

/** A rate as the page writes it: four decimals, two from 10 up, and three digits of a very small one. */
export function rateShown(rate: string): string {
  const n = Number(rate);
  if (n === 1) return "1";
  if (n >= 10) return grouped(n.toFixed(2));
  return n >= 0.001 ? n.toFixed(4) : String(Number(n.toPrecision(3)));
}

/** `27 January 2011`, of `2011-01-27`; with `short`, `27 JAN 2011`. */
export function dayShown(iso: string, short = false): string {
  const [year, month, day] = iso.split("-").map(Number);
  const name = MONTHS[month - 1];
  return `${day} ${short ? name.slice(0, 3).toUpperCase() : name} ${year}`;
}
