// Why an amount stays undecided, in words: a sentence for each reason that
// an answer can have (docs/money.md, "The currency of a bare sign").

import { countryName, dollarOf, homeOf, isPeso } from "./dollars.js";
import { bareSign, countedOf, cut, undecided, wordsAt, writtenDollars, type MoneyDoc, type Why } from "./moneydata.js";

/** In how many sentences the text has to name the country of the dollar that it writes, at the least. */
const LEAST_SENTENCES = 2;

/** The undecided amounts, those with the same reason together. */
export function byReason(doc: MoneyDoc): number[][] {
  const all = new Map<string, number[]>();
  for (const i of undecided(doc)) {
    const { why = "", other = "" } = doc.amounts[i];
    const key = `${why} ${other}`;
    all.set(key, [...(all.get(key) ?? []), i]);
  }
  return [...all.values()];
}

/** How the names in the text fall short of the dollar that it writes. */
function tooSeldom(doc: MoneyDoc): string {
  const unsaid = "the countries that the text names do not show whose dollars it means";
  const [first] = writtenDollars(doc);
  const own = first === undefined ? "" : homeOf(doc.amounts[first].currency);
  // Some dollars are those of several countries, and their code is of none.
  if (!dollarOf(own)) return unsaid;
  const { sure, sentences } = countedOf(doc, own);
  if (!sure) return `the text does not name ${countryName(own)}`;
  if (sentences < LEAST_SENTENCES) return `the text names ${countryName(own)} ${sure === 1 ? "only once" : "in one sentence only"}`;
  const other = doc.countries.find((c) => c.country !== own && c.sure >= sure);
  return other ? `the text names ${countryName(other.country)} ${other.sure > sure ? "more often than" : "as often as"} ${countryName(own)}` : unsaid;
}

/** `, because the text also names the United States, …`: the end of a sentence about undecided amounts with one reason; empty when the answer gives none. */
export function because(doc: MoneyDoc, [i]: readonly number[]): string {
  const { why, other = "" } = doc.amounts[i];
  if (!why) return "";
  const dollars = bareSign(wordsAt(doc, i)) === "$";
  const [first, second] = writtenDollars(doc).filter((k, n, all) => !n || doc.amounts[k].currency !== doc.amounts[all[0]].currency).map((k) => wordsAt(doc, k));
  const says: Record<Why, () => string> = {
    WORDS: () => "the words beside the number do not make clear which currency it is",
    // The server can take another price in brackets for the same amount: A$50 ($20 for children).
    SAID_TWICE: () => "the text seems to give one amount in two currencies and names only one of them",
    AGENCY: () => `${doc.agencyAt ? `agencies such as ${cut(doc.text, doc.agencyAt)}` : "international news agencies"} may use $ for US dollars even in a story about another country`,
    FOREIGN_DATELINE: () => "the text starts with a city and its country, as papers do in stories for readers abroad",
    HOME_COUNTRY: () => `the money of ${countryName(doc.home)} has another sign`,
    NONE_WRITTEN: () => (dollars ? "no dollar amount in the text says whose dollars it means" : "no amount with this sign says which currency it means"),
    // One of them can be an amount that is not sure itself: $5 million US players.
    WRITTEN_DISAGREE: () => `other amounts in the text point to different ${dollars ? "dollars" : "currencies with this sign"}${second ? `, such as ${first} and ${second}` : ""}`,
    ONLY_US_DOLLARS: () => `the text marks its US dollars${first ? `, as in ${first}` : ""}, so a bare $ can be another dollar`,
    BARE_FIRST: () => (dollars ? "the first dollar amount in the text does not say whose dollars it means" : "the first amount with this sign does not say which currency it means"),
    OTHER_COUNTRY: () => `the text also ${countedOf(doc, other).sure ? "names" : "has a sign of"} ${countryName(other)}, which has ${!dollars ? "money with the same sign" : `a ${isPeso(dollarOf(other) ?? "") ? "peso" : "dollar"} of its own`}`,
    PLACES: () => tooSeldom(doc),
    LEAST_SOURCE: () => "the request takes only strong evidence, and the server did not look at the rest",
  };
  return `, because ${says[why]()}`;
}
