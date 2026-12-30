// What `run money` says and plays: the amounts of money in a text, the
// currency that the server gives each of them and why, and what they are
// in the reader's own currency. The frames are data; learn/moneypicture.ts
// draws them.

import { countryLabel, countryName, currencyMany, currencyOne, dayShown, dollarOf, DOLLARS, homeOf, rateShown, SIX } from "./dollars.js";
import { bareOnes, bareSign, countedOf, cut, undecided, wordsAt, writtenDollars, type Amount, type Counted, type MoneyDoc, type Rates } from "./moneydata.js";
import { because, byReason } from "./moneywhy.js";
import { grouped } from "./modelfinds.js";
import { words } from "./piinames.js";
import { count, listed, plain, quoted, type Sentence } from "./sentence.js";

/**
 * What a frame shows, each with all that is before it: the text alone,
 * its amounts, the currency of each by its sign alone, the other countries
 * with that sign, the countries that the text names, the home country that
 * the request gives, the amounts that say whose dollars they mean, the
 * currencies decided, the rate, and the amounts converted.
 */
export const STAGES = ["text", "found", "signs", "others", "names", "home", "written", "decided", "rate", "converted"] as const;
export type Stage = (typeof STAGES)[number];

export interface Frame {
  stage: Stage;
  says: Sentence;
}

/** How many currencies have the sign `$` in the library's table. */
export const SAME_SIGN = Object.keys(DOLLARS).length;

export const upper = (sentence: string): string => sentence.charAt(0).toUpperCase() + sentence.slice(1);
const times = (n: number, noun: string): string => (n === 1 ? `one ${noun}` : `${words(n)} ${noun}s`);
/** How often a text names a country: `once`, `twice in one sentence` or `six times in four sentences`. */
const often = ({ sure, sentences }: Counted): string => (sure === 1 ? "once" : `${sure === 2 ? "twice" : `${words(sure)} times`} in ${times(sentences, "sentence")}`);
const areIn = (n: number): string => (n === 1 ? "is in" : "are in");
const once = <T>(items: readonly T[]): T[] => [...new Set(items)];

/** The most amounts that a sentence names one by one. */
const MOST_NAMED = 2;

/** `all nine amounts`, or `five of the nine amounts`. */
const share = ({ amounts }: MoneyDoc, which: readonly number[]): string => (which.length === amounts.length ? `all ${words(which.length)} amounts` : `${words(which.length)} of the ${words(amounts.length)} amounts`);

/** `$5`, `$5 and $20`, `the eight amounts with a bare $`, `three amounts with a bare $` when there are more, or their share of all when not every one is bare. */
function amountsOf(doc: MoneyDoc, which: readonly number[]): string {
  if (which.length <= MOST_NAMED) return listed(which.map((i) => wordsAt(doc, i)));
  const signs = once(which.map((i) => bareSign(wordsAt(doc, i))));
  if (!signs.every(Boolean)) return share(doc, which);
  const more = bareOnes(doc).some((i) => !which.includes(i) && signs.includes(bareSign(wordsAt(doc, i))));
  return `${more ? "" : "the "}${words(which.length)} amounts with a bare ${listed(signs)}`;
}

/** The currencies of `which` in words, by what `of` reads of each: `US dollars and pounds sterling`. */
const currencies = (doc: MoneyDoc, which: readonly number[], of: (a: Amount) => string): string => listed(once(which.map((i) => of(doc.amounts[i]))).map(currencyMany));

/** The frames of a step that reads the sign and asks nothing else. */
function bySign(doc: MoneyDoc): Frame[] {
  const all = doc.amounts.map((_, i) => i);
  const bare = bareOnes(doc);
  const own = all.filter((i) => !bare.includes(i));
  const says = own.length ? `${upper(amountsOf(doc, own))} ${areIn(own.length)} ${currencies(doc, own, (a) => a.sign)}` : "";
  const takes = bare.length ? `${amountsOf(doc, bare)} ${areIn(bare.length)} ${currencies(doc, bare, (a) => a.sign)}` : "";
  const frames: Frame[] = [
    { stage: "found", says: [`It finds ${times(all.length, "amount")} of money.`] },
    { stage: "signs", says: [`It reads each amount by its sign. ${own.length && bare.length ? `${says}, and ${takes}` : own.length ? says : upper(takes)}.`] },
  ];
  if (bare.some((i) => bareSign(wordsAt(doc, i)) === "$")) frames.push({ stage: "others", says: [`But the server knows ${SAME_SIGN} currencies with the sign $. ${listed(SIX.slice(1, 4).map(countryLabel))} write their own dollars with it, and so do many other countries.`] });
  return frames;
}

/** `six times in four sentences, with words such as “Queensland” and “Australians”`: how often the text names a country, and by which words. */
function namesOf(doc: MoneyDoc, counted: Counted): string {
  const its = once(doc.names.filter((n) => n.country === counted.country).map((n) => cut(doc.text, n)));
  if (counted.sure === 1) return `once${its.length === 1 ? `, with ${quoted(its[0])}` : ""}`;
  if (its.length === 2) return `${often(counted)}, with ${quoted(its[0])} and ${quoted(its[1])}`;
  const others = its.filter((name) => name !== countryLabel(counted.country));
  return `${often(counted)}${others.length > 1 ? `, with words such as ${quoted(others[0])} and ${quoted(others[1])}` : ""}`;
}

/** The most countries that a sentence names one by one. */
const MOST_COUNTRIES = 3;

/** Which countries the text names, and how often. */
function countriesSay(doc: MoneyDoc): string {
  const named = doc.countries.filter((c) => c.sure > 0);
  // A sign-off can show an agency that the text does not name.
  const agency = !doc.agency ? "" : doc.agencyAt ? ` It says that it comes from ${quoted(cut(doc.text, doc.agencyAt))}, an international news agency.` : " The server takes it for a story of an international news agency.";
  if (!named.length) return `The text names no country.${agency}`;
  if (named.length === 1) return `The text names ${countryName(named[0].country)} ${namesOf(doc, named[0])}. It names no other country.${agency}`;
  const shown = named.slice(0, MOST_COUNTRIES);
  const each = shown.map((c) => `${countryName(c.country)} ${often(c)}`);
  const more = named.length - shown.length;
  return `The text names ${listed([...each, ...(more ? [times(more, "more country").replace("countrys", "countries")] : [])])}.${agency}`;
}

/** The frames in which the evidence decides the currencies. */
function byEvidence(doc: MoneyDoc): Frame[] {
  const { amounts, home } = doc;
  const bare = bareOnes(doc);
  const written = writtenDollars(doc);
  if (!bare.length) return [{ stage: "decided", says: [`${amounts.length === 1 ? `${wordsAt(doc, 0)} says its currency itself` : "Every amount says its currency itself"}, so there is nothing to decide.`] }];
  const alone = bare.length <= MOST_NAMED ? amountsOf(doc, bare) : share(doc, bare);
  const question = home ? "" : " What else does the text say?";
  const frames: Frame[] = [{ stage: "signs", says: [`By the sign alone, ${alone} ${areIn(bare.length)} ${currencies(doc, bare, (a) => a.sign)}.${question}`] }];
  if (home) frames.push({ stage: "home", says: [`The request gives ${countryName(home)} as the home country.`] });
  else {
    frames.push({ stage: "names", says: [countriesSay(doc)] });
    if (written.length) frames.push({ stage: "written", says: [`${upper(times(written.length, "amount"))} ${written.length === 1 ? "says whose dollars it means" : "say whose dollars they mean"}: ${listed(once(written.map((i) => wordsAt(doc, i))).slice(0, MOST_COUNTRIES))}.`] });
  }
  frames.push({ stage: "decided", says: [decided(doc)] });
  return frames;
}

/** What becomes of the amounts with a bare sign. */
function decided(doc: MoneyDoc): string {
  const { amounts } = doc;
  const bare = bareOnes(doc);
  const of = (source: Amount["source"]): number[] => bare.filter((i) => amounts[i].source === source);
  const [given, carried] = [of("given"), of("document")];
  const says: string[] = [];
  if (given.length) says.push(`So ${amountsOf(doc, given)} ${areIn(given.length)} ${currencies(doc, given, (a) => a.currency)}.`);
  if (carried.length) says.push(`The names and ${wordsAt(doc, writtenDollars(doc)[0])} agree, so ${amountsOf(doc, carried)} ${areIn(carried.length)} ${currencies(doc, carried, (a) => a.currency)} too.`);
  for (const open of byReason(doc)) says.push(`${upper(amountsOf(doc, open))} ${open.length === 1 ? "stays" : "stay"} undecided${because(doc, open)}.`);
  return says.join(" ");
}

/** One line for a text whose currencies the lesson has explained before. */
function told(doc: MoneyDoc): Frame {
  const all = doc.amounts.map((_, i) => i);
  const own = writtenDollars(doc)[0];
  return { stage: "decided", says: [`${all.length === 2 ? "Both" : `All ${words(all.length)}`} amounts are in ${currencies(doc, all, (a) => a.currency)}: ${wordsAt(doc, own)} says so, and the names in the text agree.`] };
}

/** What one unit of a currency was worth. */
export interface RateOf {
  source: string;
  rate: string;
  day: string;
}

/** The rates of a run, one for each currency that becomes another, in the order of the text. */
export const ratesOf = ({ amounts, rates }: MoneyDoc): RateOf[] =>
  amounts.flatMap((a, i) => (a.converted && a.currency !== rates?.target && amounts.findIndex((b) => b.converted && b.currency === a.currency) === i ? [{ source: a.currency, rate: a.converted.rate, day: a.converted.day }] : []));

/** What a conversion says of the amounts that it leaves as they are, beside others that it converts: a sentence for those with no known currency, and one for those without a rate. */
function leaves(doc: MoneyDoc): string {
  const says = (which: readonly number[], one: string, many: string): string => (which.length ? ` ${upper(amountsOf(doc, which))} ${which.length === 1 ? `is not converted, because ${one}` : `are not converted, because ${many}`}.` : "");
  const without = doc.amounts.flatMap((a, i) => (a.source !== "undecided" && !a.excluded && !a.converted ? [i] : []));
  const excluded = doc.amounts.flatMap((a, i) => a.excluded ? [i] : []);
  return says(excluded, "its evidence falls below the chosen level", "their evidence falls below the chosen level") + says(undecided(doc), "its currency is not known", "their currencies are not known") + says(without, "the server has no rate for it on that day", "the server has no rate for them on that day");
}

/**
 * Why a conversion converts nothing. An undecided amount is left out with
 * any date and any rate, so its currency is named before the date when no
 * amount has one, and by itself when others do.
 */
function convertsNothing(doc: MoneyDoc, { from, target }: Rates, date: string): string {
  const { amounts } = doc;
  const open = undecided(doc);
  if (open.length === amounts.length) {
    const unknown = `${open.length === 1 ? `The currency of ${wordsAt(doc, 0)} is not known` : "No amount has a known currency"}, so there is nothing to convert.`;
    return from === "none" ? `${unknown} The text has no date either, and the request gives none.` : `${date} ${unknown}`;
  }
  const eligible = amounts.filter((a) => !a.excluded && a.currency);
  if (!eligible.length) return "Nothing meets the chosen evidence level." + leaves(doc);
  if (amounts.some((a) => a.excluded)) {
    return from === "none" ? "The amounts that meet the chosen evidence level have no date." : date + leaves(doc);
  }
  const known = listed(once([...amounts.flatMap((a) => a.currency || []), target]).map(currencyMany));
  const why = from === "none" ? "The text has no date and the request gives none, so the server converts nothing. Today's rate would be wrong for an old text." : `${date} For ${known} the server has no rate of that day or of the seven days before it, so it converts nothing.`;
  return open.length ? `${why} ${upper(amountsOf(doc, open))} ${open.length === 1 ? "is left out in any case, because its currency is" : "are left out in any case, because their currencies are"} not known.` : why;
}

/** The frames of a conversion. */
function converting(doc: MoneyDoc): Frame[] {
  const { rates, amounts } = doc;
  if (!rates) throw new Error("the run converts, and its answer has no rates");
  const target = currencyMany(rates.target);
  const date = rates.from === "none" ? "" : `${rates.from === "document" ? "The first full date in the text is" : "The request gives the date of publication,"} ${dayShown(rates.date)}.`;
  const done = amounts.flatMap((a, i) => (a.converted ? [i] : []));
  if (!done.length) return [{ stage: "rate", says: [convertsNothing(doc, rates, date)] }];
  const its = ratesOf(doc);
  if (!its.length) return [{ stage: "converted", says: [`${date} ${upper(amountsOf(doc, done))} ${areIn(done.length)} ${target} already, so ${done.length === 1 ? "it stays as it is" : "they stay as they are"}.${leaves(doc)}`] }];
  // The last day with a rate can be some days before the date, over a weekend.
  const when = its[0].day === rates.date ? "On that day" : `The last rate before it is of ${dayShown(its[0].day)}, when`;
  const each = its.map((r) => `one ${currencyOne(r.source)} was ${rateShown(r.rate)} ${target}`);
  const first = amounts.findIndex((a) => a.converted && a.currency !== rates.target);
  return [
    { stage: "rate", says: [`${date} ${when} ${listed(each)}.`] },
    { stage: "converted", says: [`At that rate ${wordsAt(doc, first)} comes to ${grouped(amounts[first].converted!.value)} ${target}.${leaves(doc)}`] },
  ];
}

/** The frames of a run. */
export function story(doc: MoneyDoc): Frame[] {
  const reads: Frame = { stage: "text", says: [`The server reads a text of ${count(doc.text.split(/\s+/).filter(Boolean).length, "word")}.`] };
  if (!doc.amounts.length) return [reads, { stage: "found", says: ["It finds no amount of money."] }];
  if (doc.step === "sign") return [reads, ...bySign(doc)];
  const evidence = doc.told && !doc.home && !undecided(doc).length && writtenDollars(doc).length ? [told(doc)] : byEvidence(doc);
  return doc.step === "converted" ? [...evidence, ...converting(doc)] : evidence;
}

/** What the reading line says of the amount `i`. */
function amountReads(doc: MoneyDoc, i: number): string {
  const a = doc.amounts[i];
  const its = wordsAt(doc, i);
  const sign = bareSign(its);
  const is = `${its} is in ${currencyMany(a.currency)}`;
  const by: Record<Amount["source"], () => string> = {
    sign: () => (sign ? `${its} has a bare ${sign}, which this step always reads as ${currencyMany(a.currency)}.` : `${is}, by its sign.`),
    written: () => `${is}: the amount says so itself.`,
    given: () => `${is}, because the request gives ${countryName(doc.home)} as the home country.`,
    document: () => {
      const [own] = writtenDollars(doc);
      const country = homeOf(doc.amounts[own].currency);
      return `${is}, as ${wordsAt(doc, own)} is, because the text names ${countryName(country)} ${often(countedOf(doc, country))} and no other country with a dollar.`;
    },
    undecided: () => `${its} is undecided${because(doc, [i])}.`,
  };
  return `${by[a.source]()}${becomes(doc, a)}`;
}

/** What a conversion made of an amount. */
function becomes({ rates }: MoneyDoc, a: Amount): string {
  if (!rates) return "";
  if (a.converted) return a.currency === rates.target ? "" : ` At ${rateShown(a.converted.rate)} it comes to ${grouped(a.converted.value)} ${currencyMany(rates.target)}.`;
  if (a.excluded) return " It falls below the chosen evidence level, so it is not converted.";
  if (a.source === "undecided") return " So it is not converted.";
  return rates.from === "none" ? " Without a date it is not converted." : " The server has no rate for it on that day.";
}

/** What a reader can point at: an amount, in the text or on the board, a name, the date, the agency, a country's coin, or a rate. */
export type Focus = { amount: number } | { name: number } | { date: 0 } | { agency: 0 } | { coin: number } | { rate: number };

/** The coins of the picture: those of the six countries, and of up to `MOST_MORE` others, first one that keeps an amount undecided and then those that the text names. */
const MOST_MORE = 2;
export function coinsOf(doc: MoneyDoc): string[] {
  const named = [...doc.amounts.flatMap((a) => a.other ?? []), ...doc.countries.filter((c) => c.sure > 0).map((c) => c.country)];
  const more = doc.step === "sign" || doc.home ? [doc.home].filter(Boolean) : once(named);
  return [...SIX, ...more.filter((c) => !SIX.includes(c)).slice(0, MOST_MORE)];
}

/** What the reading line says of a country's coin. */
function coinReads(doc: MoneyDoc, country: string): string {
  const own = dollarOf(country);
  const money = own ? `The $ of ${countryName(country)} is the ${currencyOne(own)}.` : `${upper(countryName(country))} has money with another sign.`;
  if (doc.step === "sign") return `${money}${own === "USD" ? " This step reads every bare $ as one." : ""}`;
  if (doc.home) return `${money}${doc.home === country ? " It is the home country that the request gives." : ""}`;
  const counted = countedOf(doc, country);
  const written = writtenDollars(doc).filter((i) => doc.amounts[i].currency === own);
  const open = undecided(doc).filter((i) => doc.amounts[i].other === country);
  const so = open.length ? `, so ${amountsOf(doc, open)} ${open.length === 1 ? "stays" : "stay"} undecided` : "";
  return `${money} The text ${counted.sure ? `names the country ${often(counted)}` : counted.doubtful ? "has a sign of the country" : "does not name the country"}${written.length ? `, and writes ${wordsAt(doc, written[0])}` : ""}${so}.`;
}

export function reads(doc: MoneyDoc, at: Focus): Sentence {
  if ("amount" in at) return [amountReads(doc, at.amount)];
  if ("name" in at) {
    const { country, ...span } = doc.names[at.name];
    const counted = countedOf(doc, country);
    return [`${quoted(cut(doc.text, span))} counts for ${countryName(country)}, which the text names ${counted.sure === 1 ? "only here" : often(counted)}.`];
  }
  if ("coin" in at) return [coinReads(doc, coinsOf(doc)[at.coin])];
  if ("agency" in at) return [`${quoted(cut(doc.text, doc.agencyAt!))} is an international news agency. It may use $ for US dollars even in a story about another country.`];
  if ("date" in at) return [`${quoted(cut(doc.text, doc.dateAt!))} is the first full date in the text. The server starts looking for a rate on that day.`];
  const { source, rate, day } = ratesOf(doc)[at.rate];
  const target = doc.rates!.target;
  return [`The exact rate of ${dayShown(day)} is ${rate} ${currencyMany(target)} for one ${currencyOne(source)}. The picture rounds it to ${rateShown(rate)}.`];
}

/** Everything that the reading line can say of a text, the longest first. */
export function readings(doc: MoneyDoc): Sentence[] {
  const all = marksOf(doc).concat(coinsOf(doc).map((_, coin) => ({ coin })), ratesOf(doc).map((_, rate) => ({ rate })));
  return all.map((at) => reads(doc, at)).sort((a, b) => plain(b).length - plain(a).length);
}

/** Where a mark of the text stands. */
export function spanAt(doc: MoneyDoc, at: Focus): { start: number; end: number } | undefined {
  if ("amount" in at) return doc.amounts[at.amount];
  if ("name" in at) return doc.names[at.name];
  return "date" in at ? doc.dateAt : "agency" in at ? doc.agencyAt : undefined;
}

/** What is marked in the text, in its order. */
export function marksOf(doc: MoneyDoc): Focus[] {
  const all: Focus[] = [...doc.amounts.map((_, amount) => ({ amount })), ...doc.names.map((_, name) => ({ name })), ...(doc.dateAt ? [{ date: 0 as const }] : []), ...(doc.agencyAt ? [{ agency: 0 as const }] : [])];
  return all.sort((a, b) => spanAt(doc, a)!.start - spanAt(doc, b)!.start);
}

/** Whether two focuses are on the same part: each has one key, which is its kind. */
export const same = (a: Focus | null, b: Focus | null): boolean => Object.entries(a ?? {}).join() === Object.entries(b ?? {}).join();

/**
 * Where `key` takes the reader from `from`: Left and Right walk the marks
 * of the text, Up and Down the coins, then the rates and the rows of the
 * board. Null lets go; undefined is a key that the picture does not take.
 */
export function keyFrom(doc: MoneyDoc, from: Focus | null, key: string): Focus | null | undefined {
  if (key === "Escape") return from === null ? undefined : null;
  const marks = marksOf(doc);
  const down: Focus[] = [...coinsOf(doc).map((_, coin) => ({ coin })), ...ratesOf(doc).map((_, rate) => ({ rate })), ...doc.amounts.map((_, amount) => ({ amount }))];
  const along = (all: readonly Focus[], step: number): Focus | undefined => all[Math.min(all.length - 1, Math.max(0, all.findIndex((f) => same(f, from)) + step))];
  switch (key) {
    case "ArrowRight":
      return along(marks, 1);
    case "ArrowLeft":
      return along(marks, -1);
    case "ArrowDown":
      return along(down, 1);
    case "ArrowUp":
      return along(down, -1);
    case "Home":
      return marks[0];
    case "End":
      return marks[marks.length - 1];
    default:
      return undefined;
  }
}

const BY: Record<Amount["source"], string> = { sign: "the sign", written: "the amount", given: "the home country", document: "the document", undecided: "nothing" };

export const headings = ({ step, rates }: MoneyDoc): string[] => ["amount", "currency", ...(rates ? [`in ${rates.target}`] : []), "decided by", ...(step === "sign" ? [] : ["confidence"])];

/** The table's row for the amount `i`. */
export function cells(doc: MoneyDoc, i: number): string[] {
  const a = doc.amounts[i];
  return [wordsAt(doc, i), a.currency || "undecided", ...(doc.rates ? [a.converted ? grouped(a.converted.value) : "not converted"] : []), BY[a.source], ...(doc.step === "sign" ? [] : [String(a.confidence)])];
}

/** What a conversion says that it did: its four counts add up to the amounts. */
export const counts = ({ converted, leftOut, withoutDate, withoutRate }: Rates): string => `converted ${converted}, left out ${leftOut}, without a date ${withoutDate}, without a rate ${withoutRate}`;

/** The answer's reason for some of the undecided amounts, by its name. */
function reason(doc: MoneyDoc, open: readonly number[]): string {
  const { why, other } = doc.amounts[open[0]];
  return `The answer's reason for ${amountsOf(doc, open)}: ${why}${other ? `, with the country ${other}` : ""}.`;
}

/** The lines under the table: what else the picture has numbers of, and why an amount is undecided, each as the answer has it. */
export function notes(doc: MoneyDoc): string[] {
  const named = doc.countries.filter((c) => c.sure > 0).map(({ country, sure, sentences }) => `${countryLabel(country)} ${sure} in ${count(sentences, "sentence")}`);
  const { rates } = doc;
  return [
    ...(doc.amounts.some((a) => a.excluded) ? [`Below the chosen evidence level: ${amountsOf(doc, doc.amounts.flatMap((a, i) => a.excluded ? [i] : []))}.`] : []),
    ...(named.length ? [`How often the text names a country: ${named.join(", ")}.`] : []),
    ...byReason(doc).filter(([i]) => doc.amounts[i].why).map((open) => reason(doc, open)),
    ...(rates ? [...ratesOf(doc).map(({ source, rate, day }) => `Rate of ${dayShown(day)}: 1 ${source} = ${rate} ${rates.target}.`), `The answer's counts: ${counts(rates)}.`] : []),
  ];
}
