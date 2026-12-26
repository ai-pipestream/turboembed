// Why an amount stays undecided, in words. The page has a place for the
// reason of each (`why` in moneydata.ts), and one that the answer does not
// show is not guessed: the amount is then undecided, and no more is said.

import { countryName, homeOf, isRival } from "./dollars.js";
import { cut, sureOf, writtenDollars, type Counted, type MoneyDoc, type Why } from "./moneydata.js";

/** How often the text has to name the country of the dollar that it writes (docs/money.md, "The currency of a bare sign"). */
export const LEAST_NAMES = 2;

/** The country of the dollar that the text writes with an amount; empty when it writes none, or two. */
function countryWritten(doc: MoneyDoc): string {
  const all = new Set(writtenDollars(doc).map((i) => homeOf(doc.amounts[i].currency)));
  return all.size === 1 ? [...all][0] : "";
}

/** Another country in the text that a bare `$` can mean, the one with the most names first. */
function otherCountry(doc: MoneyDoc): Counted | undefined {
  const [first] = writtenDollars(doc);
  const own = first === undefined ? "" : doc.amounts[first].currency;
  return doc.countries.find((c) => c.country !== homeOf(own) && isRival(own, c.country));
}

/** The reason that an answer shows for its undecided amounts with a bare `$`, where it shows one. */
export function whyOf(doc: MoneyDoc): Why | undefined {
  if (doc.home) return "home";
  if (doc.agency) return "agency";
  if (!writtenDollars(doc).length) return "unwritten";
  if (otherCountry(doc)) return "other";
  const own = countryWritten(doc);
  return own && sureOf(doc, own) < LEAST_NAMES ? "names" : undefined;
}

/** `, because the text also names the United States, …`: the end of a sentence about the undecided amount `i`; empty when the reason is not known. */
export function because(doc: MoneyDoc, i: number): string {
  const { why } = doc.amounts[i];
  if (!why) return "";
  const other = otherCountry(doc);
  const own = countryWritten(doc);
  const says: Record<Why, () => string> = {
    home: () => `the money of ${countryName(doc.home)} has another sign`,
    agency: () => `${doc.agencyAt ? `agencies such as ${cut(doc.text, doc.agencyAt)}` : "international news agencies"} write $ for US dollars in stories from every country`,
    unwritten: () => "no amount in the text says whose dollars it means",
    other: () => (other ? `the text also ${other.sure ? "names" : "has a sign of"} ${countryName(other.country)}, which has a dollar of its own` : "the text also has a sign of another country with a dollar"),
    names: () => (own && sureOf(doc, own) ? `the text names ${countryName(own)} in one place only` : "the text does not name the country of the dollars that it writes"),
  };
  return `, because ${says[why]()}`;
}
