// What `run money` asks of the server and reads from its answers: the
// amounts of money in a text with the currency of each, the names that
// decide it, and the amounts in another currency.

import { create } from "@bufbuild/protobuf";
import { Code, ConnectError } from "@connectrpc/connect";
import { AnalyzePipelineRequestSchema, type AnalyzePipelineRequest } from "../gen/turbo_analysis_pb.js";
import { CurrencySource, CurrencyUndecided, LayerErrorKind, OffsetMode, type MoneyAnnotation, type TypedAnnotation, type TypedDocumentResult } from "../gen/turbo_typed_annotations_pb.js";
import type { Amount, Counted, MoneyDoc, Name, Rates, Source, Span, Step } from "../viz/moneydata.js";
import { annotationsOf, spanOf } from "./analysis.js";

/** The steps of the block. They are rules, and need no model. */
export const STEPS: Record<Step, string> = { sign: "turbo-numeric:money", document: "turbo-numeric:document-money", converted: "turbo-numeric:converted-money" };

/** What a run asks for, by the settings of its block. */
export interface Ask {
  step: Step;
  rule?: "document" | "given" | "written";
  /** The currency to convert into, for a step that converts. */
  target: string;
  /** The home country, and the day of publication, as 2026-12-24; empty when they are not given. */
  home: string;
  published: string;
}

/** The request that finds the money in `text`, by the sign alone or as `ask` says. */
export function moneyRequest(text: string, { step, target, home, published, rule }: Ask): AnalyzePipelineRequest {
  const leastSource = rule === "written" ? CurrencySource.WRITTEN : rule === "given" ? CurrencySource.GIVEN : CurrencySource.UNSPECIFIED;
  return create(AnalyzePipelineRequestSchema, {
    docId: "lesson",
    text,
    // The server adds the steps that this one reads from.
    steps: [STEPS[step]],
    typedResult: { view: 0, offsets: OffsetMode.UTF16 },
    ...(step === "converted" ? { moneyConversion: { leastSource, targetCurrency: target, roundToMinorUnit: true, publicationDate: published } } : {}),
    ...(home ? { moneyCurrency: { homeCountry: home } } : {}),
  });
}

/** Refuses the answer of a server without rates. It has the amounts, and says of the converted ones why there are none. */
export function withRates(typed: TypedDocumentResult): void {
  if (!typed.layers.some((l) => l.error?.kind === LayerErrorKind.UNCONFIGURED)) return;
  throw new ConnectError("this server has no exchange rates. Start it with --exchange-rates and a file of rates, as this lesson shows, and run this again", Code.FailedPrecondition);
}

/** The amounts of one instance of the money layer, each with its place. */
function moneyOf(typed: TypedDocumentResult, instance: string): (Span & { money: MoneyAnnotation })[] {
  const layer = typed.layers.find((l) => l.id === "turbo:money" && l.instance === instance);
  if (!layer) throw new Error(`the answer has no turbo:money layer${instance ? ` with the name ${instance}` : ""}`);
  return layer.annotations.flatMap((a) => (a.value.case === "money" ? [{ ...spanOf(a), money: a.value.value }] : []));
}

const SOURCES: Partial<Record<CurrencySource, Source>> = {
  [CurrencySource.WRITTEN]: "written",
  [CurrencySource.GIVEN]: "given",
  [CurrencySource.DOCUMENT]: "document",
  [CurrencySource.DEFAULT]: "undecided",
};

/** Why the server leaves an amount undecided. One of a newer server, which this page has no words for, is none. */
function whyOf({ undecided, undecidedCountry }: MoneyAnnotation): Pick<Amount, "why" | "other"> {
  if (!undecided || !(undecided in CurrencyUndecided)) return {};
  const why = CurrencyUndecided[undecided] as Exclude<keyof typeof CurrencyUndecided, "UNSPECIFIED">;
  return { why, ...(undecidedCountry ? { other: undecidedCountry } : {}) };
}

/** The amounts of a text: by the sign alone in `plain`, and with their evidence and what they come to in `full`, for a run that asks for it. */
function amountsOf(plain: TypedDocumentResult, full: TypedDocumentResult | undefined, step: Step): Amount[] {
  const signs = moneyOf(plain, "");
  if (!full) return signs.map(({ start, end, money }) => ({ start, end, sign: money.currency, currency: money.currency, source: "sign", confidence: 1 }));
  const converted = step === "converted" ? moneyOf(full, "converted") : [];
  return moneyOf(full, "").map(({ start, end, money }) => {
    const source = SOURCES[money.currencySource ?? CurrencySource.UNSPECIFIED];
    if (!source) throw new Error("the answer has a currency from evidence that the request did not ask for");
    const to = converted.find((c) => c.start === start)?.money;
    return {
      start,
      end,
      sign: signs.find((s) => s.start === start)?.money.currency ?? money.currency,
      // The server puts the US dollar where it does not know the currency of a $. Here that is no currency at all.
      currency: source === "undecided" ? "" : money.currency,
      source,
      confidence: money.currencyConfidence ?? 0,
      ...whyOf(money),
      ...(to ? { converted: { value: to.plainAmount, rate: to.rate ?? "1", day: to.rateDate ?? "" } } : {}),
    };
  });
}

/** The countries that the text names, the most named first, and whether it has the credit of an international news agency. */
function evidenceOf(typed: TypedDocumentResult): { countries: Counted[]; agency: boolean } {
  const [a] = annotationsOf(typed, "turbo:country-evidence");
  if (a?.value.case !== "countryEvidence") throw new Error("the answer does not say which countries the text names");
  const { names, internationalAgency } = a.value.value;
  const countries = names.map(({ countryCode, sure, sentences, doubtful }) => ({ country: countryCode, sure, sentences, doubtful }));
  return { countries: countries.sort((x, y) => y.sure - x.sure || y.doubtful - x.doubtful), agency: internationalAgency };
}

/** The country of a name: its own for a country, a region or a people, and that of the place on it for a city. */
function countryOf(a: TypedAnnotation, places: readonly TypedAnnotation[]): string {
  if (a.value.case !== "entity") return "";
  if (a.value.value.countryCode) return a.value.value.countryCode;
  const place = places.find((p) => spanOf(p).start === spanOf(a).start && spanOf(p).end === spanOf(a).end);
  return place?.value.case === "place" ? place.value.value.countryCode : "";
}

/** From this score on a place counts (docs/money.md). The word for a people counts whatever its score. */
export const SURE = 0.8;
/** What stands behind a name that is a part of the name of a currency, as in `Canadian dollars`. It does not count (docs/money.md). */
const OF_MONEY = /^[\s\u00a0-]*(?:cents?|currency|dollars?|pesos?|pounds?|rupees?|yen|yuan)\b/i;

/**
 * Where the text names each country. The answer counts the names and does
 * not say which they are, so these are the surest of each country, and
 * never more than it counts.
 */
function namesOf(typed: TypedDocumentResult, text: string, countries: readonly Counted[]): Name[] {
  const places = annotationsOf(typed, "turbo:locations");
  const all: (Name & { p: number })[] = [];
  for (const a of annotationsOf(typed, "turbo:entities")) {
    const [country, { start, end }, p = 0] = [countryOf(a, places), spanOf(a), a.probability];
    const people = a.value.case === "entity" && a.value.value.kind === "nationality";
    // The same words can be there twice, as the name of a city and of a region.
    if (country && (people || p >= SURE) && !(start < (all[all.length - 1]?.end ?? 0)) && !OF_MONEY.test(text.slice(end))) all.push({ start, end, country, p });
  }
  const its = countries.flatMap(({ country, sure }) => all.filter((n) => n.country === country).sort((x, y) => y.p - x.p).slice(0, sure));
  return its.sort((x, y) => x.start - y.start).map(({ start, end, country }) => ({ start, end, country }));
}

const FROM: readonly Rates["from"][] = ["publication", "document", "none"];

function ratesOf(typed: TypedDocumentResult): Rates {
  const [a] = annotationsOf(typed, "turbo:money-rates");
  if (a?.value.case !== "moneyRates") throw new Error("the answer does not say what it converted");
  const { targetCurrency, dateSource, date, converted, withoutRate, leftOut, withoutDate } = a.value.value;
  const from = FROM.find((f) => f === dateSource);
  if (!from) throw new Error(`the date of the rates is from ${dateSource}, which the request does not give`);
  return { target: targetCurrency, from, date: date ?? "", converted, withoutRate, leftOut, withoutDate };
}

/** The news agencies that write for papers of all countries, as a dateline has them: `(Reuters) -`. The answer says that the text has the credit of one, and not where. */
const AGENCY = /[([](?:[^()[\]]*[,/] ?)?(AFP|AP|Agence France-Presse|(?:The )?Associated Press|Bloomberg|Dow Jones|Reuters)\b[^()[\]]*[)\]]/di;

/** The place of the agency in a text that has its credit in brackets. */
function agencyIn(text: string): Span | undefined {
  const [start, end] = AGENCY.exec(text)?.indices?.[1] ?? [];
  return start === undefined || end === undefined ? undefined : { start, end };
}

/** One run's answers: `plain` reads the signs alone, and `full` is what a run with more to it adds. */
export function docOf(ask: Ask, text: string, plain: TypedDocumentResult, full?: TypedDocumentResult): MoneyDoc {
  const { step, home } = ask;
  const base = { text, step, home, amounts: amountsOf(plain, full, step) };
  if (step === "converted" && ask.rule && ask.rule !== "document") {
    for (const a of base.amounts) {
      if (a.source === "document" || (ask.rule === "written" && a.source === "given")) {
        if (a.converted) throw new Error("The server converted an amount below the requested evidence level.");
        a.excluded = true;
      }
    }
  }
  if (!full) return { ...base, names: [], countries: [], agency: false };
  // With a home country the names decide no currency, and the server does not look for them.
  const { countries, agency } = home ? { countries: [], agency: false } : evidenceOf(full);
  const agencyAt = agency ? agencyIn(text) : undefined;
  const rates = step === "converted" ? ratesOf(full) : undefined;
  const [date] = rates?.from === "document" ? annotationsOf(full, "turbo:document-date") : [];
  return {
    ...base,
    names: home ? [] : namesOf(full, text, countries),
    countries,
    agency,
    ...(agencyAt ? { agencyAt } : {}),
    ...(rates ? { rates } : {}),
    ...(date ? { dateAt: spanOf(date) } : {}),
  };
}
