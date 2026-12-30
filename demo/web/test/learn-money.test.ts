// The calls behind `run money`, against a made-up server: what is sent,
// how the amounts, the names, the evidence and the rates are read from an
// answer, and what the block refuses or says instead of a picture.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { create } from "@bufbuild/protobuf";
import { AnalyzeProgressiveEventSchema, type AnalyzePipelineRequest, type AnalyzeProgressiveEvent } from "../src/gen/turbo_analysis_pb.js";
import { CurrencySource, CurrencyUndecided, LayerErrorKind, OffsetMode, TypedDocumentResultSchema } from "../src/gen/turbo_typed_annotations_pb.js";
import type { Context } from "../src/learn/contract.js";
import { docOf, moneyRequest, STEPS, SURE, type Ask } from "../src/learn/moneydoc.js";
import { askOf, CREDITS, HOMES, money, MOST_AMOUNTS, MOST_CHARS, TARGETS } from "../src/learn/runs/money.js";
import { samples } from "../src/learn/sampletexts.js";
import { DOLLARS } from "../src/viz/dollars.js";
import { cut } from "../src/viz/moneydata.js";
import { settings } from "./bookfixture.js";
import { AGENCY, ARTICLE, at, CAFE, TWO } from "./moneyfixture.js";

const NONE = {} as Context;
const MONEY = new TextDecoder().decode(readFileSync("docs/money.md"));
/** The document with each line break as a space, since a sentence can go over two lines. */
const MONEY_LINE = MONEY.replace(/\s+/g, " ");
const [SIGN, DOCUMENT, CONVERTED] = ["turbo-numeric:money", "turbo-numeric:document-money", "turbo-numeric:converted-money"];
samples.load = async (path: string) => new Response(path === "catalog.json" ? "[]" : ARTICLE);

/** An answer with these layers. */
const typed = (...layers: object[]) => create(TypedDocumentResultSchema, { layers } as never);
/** An annotation on `words` of a text, or on a place of it. */
const on = (text: string, words: string, value: object, more: object = {}) => ({ spans: [at(text, words)], value, ...more });
const amount = (text: string, words: string, currency: string, more: object = {}) => on(text, words, { case: "money", value: { currency, ...more } });
const layer = (id: string, annotations: object[], instance = "") => ({ id, instance, annotations });
const event = (result: ReturnType<typeof typed>) => create(AnalyzeProgressiveEventSchema, { event: { case: "complete", value: { typed: result } } } as never) as AnalyzeProgressiveEvent;

/** A context whose server answers every request with `answer`, and keeps the requests. */
function answering(answer: (request: AnalyzePipelineRequest) => ReturnType<typeof typed> = () => typed()): { ctx: Context; asked: AnalyzePipelineRequest[] } {
  const asked: AnalyzePipelineRequest[] = [];
  const { signal } = new AbortController();
  const analysis = {
    async *analyzeDocumentProgressive(request: AnalyzePipelineRequest, options: { signal: AbortSignal }) {
      assert.equal(options.signal, signal, "a run that is stopped stops every call");
      asked.push(request);
      yield event(answer(request));
    },
  };
  return { ctx: { signal, clients: { analysis } } as unknown as Context, asked };
}

const requestOf = (values: Record<string, string[]>, ctx = NONE) => money.request(settings(values), ctx) as AnalyzePipelineRequest;

test("the first step is one call, and asks for nothing else", async () => {
  const { ctx, asked } = answering();
  await money.ready!(settings({ sample: ["flood_levy.txt"] }), ctx);
  const request = requestOf({ sample: ["flood_levy.txt"], step: [SIGN] }, ctx);
  assert.deepEqual([request.text, request.steps, request.model], [ARTICLE, [SIGN], ""]);
  assert.deepEqual([request.typedResult?.view, request.typedResult?.offsets], [0, OffsetMode.UTF16]);
  assert.deepEqual([request.moneyConversion, request.moneyCurrency], [undefined, undefined]);
  await money.call(request, ctx);
  assert.deepEqual(asked, [request]);
  assert.deepEqual([(money.calls as (r: AnalyzePipelineRequest) => number)(request), money.method.name, money.off(settings({}), NONE)], [1, "AnalyzeDocumentProgressive", ""]);
  // A block without a step has the first one, and its own text.
  assert.deepEqual([requestOf({ text: ["It costs $5.", "Or $6."] })].map((r) => [r.text, r.steps]), [["It costs $5.\nOr $6.", [SIGN]]]);
});

test("the other steps make a call for the signs too, and send the text in both", async () => {
  const { ctx, asked } = answering();
  const values = { text: [TWO], step: [CONVERTED], "target-currency": ["KRW"], "home-country": ["CA"], "publication-date": [" 2026-12-24 "] };
  const request = requestOf(values, ctx);
  await money.call(request, ctx);
  assert.deepEqual(asked.map((r) => [r.text, r.steps]), [[TWO, [SIGN]], [TWO, [CONVERTED]]]);
  assert.deepEqual([asked[0].moneyConversion, asked[0].moneyCurrency], [undefined, undefined], "the signs alone know no home country");
  const { moneyConversion: conversion, moneyCurrency: currency } = asked[1];
  assert.deepEqual([conversion?.targetCurrency, conversion?.publicationDate, conversion?.roundToMinorUnit, conversion?.dateForUndated, currency?.homeCountry], ["KRW", "2026-12-24", true, "", "CA"]);
  assert.equal((money.calls as (r: AnalyzePipelineRequest) => number)(request), 2);
  // Another currency is a new run on the text, never on a graph that has the amounts of the one before.
  await money.call(requestOf({ ...values, "target-currency": ["USD"] }, ctx), ctx);
  assert.deepEqual(asked.slice(2).map((r) => [r.text, r.initialGraph.length]), [[TWO, 0], [TWO, 0]]);
  // Without a home country and a date the request has neither.
  const plain = requestOf({ text: [CAFE], step: [CONVERTED], "home-country": ["none"] });
  assert.deepEqual([plain.moneyCurrency, plain.moneyConversion?.targetCurrency, plain.moneyConversion?.publicationDate], [undefined, "USD", ""]);
  const document = requestOf({ text: [CAFE], step: [DOCUMENT] });
  assert.deepEqual([document.steps, document.moneyConversion], [[DOCUMENT], undefined]);
});

test("the reader picks what the step takes, and a wrong setting is named", () => {
  const picks = (values: Record<string, string[]>) => money.picks!(settings(values), NONE);
  const keys = (values: Record<string, string[]>) => picks(values).map((p) => p.key);
  assert.deepEqual(keys({ sample: ["flood_levy.txt"], step: [SIGN] }), []);
  assert.deepEqual(keys({ sample: ["flood_levy.txt"], step: [DOCUMENT] }), []);
  assert.deepEqual(keys({ sample: ["flood_levy.txt"], step: [CONVERTED] }), ["target-currency", "publication-date", "convert-from"]);
  assert.deepEqual(keys({ text: ["a"], step: [CONVERTED], "home-country": ["none"] }), ["text", "target-currency", "publication-date", "home-country", "convert-from"]);
  const [, target, date, home] = picks({ text: ["a"], step: [CONVERTED], "target-currency": ["KRW"], "home-country": ["US"], "publication-date": ["2026-12-24"] });
  if (target.kind !== "choice" || date.kind !== "line" || home.kind !== "choice") throw new Error("two menus and a line");
  assert.deepEqual([target.now, target.options.map((o) => o.value)], ["KRW", [...TARGETS]]);
  assert.deepEqual(target.options.slice(0, 4).map((o) => o.label), ["US dollars (USD)", "Korean won (KRW)", "Euros (EUR)", "Pounds sterling (GBP)"]);
  assert.deepEqual([date.value, date.optional], ["2026-12-24", true]);
  assert.deepEqual([home.now, home.options.map((o) => o.value)], ["US", [...HOMES]]);
  assert.deepEqual(home.options.map((o) => o.label), ["Not given", "Australia", "Canada", "United Kingdom", "Hong Kong", "New Zealand", "Singapore", "United States"]);
  assert.throws(() => askOf(settings({ step: ["turbo-numeric:numbers"] })), { message: `step is turbo-numeric:numbers, and it must be one of ${SIGN}, ${DOCUMENT}, ${CONVERTED}` });
  assert.throws(() => askOf(settings({ "home-country": ["UK"] })), { message: "home-country is UK, and it must be one of none, AU, CA, GB, HK, NZ, SG, US" });
  assert.throws(() => askOf(settings({ "target-currency": ["XYZ"] })), /^Error: target-currency is XYZ, and it must be one of USD, /);
  // This letter is one character and two units of UTF-16.
  const long = "𝑎".repeat(MOST_CHARS);
  assert.ok(requestOf({ text: [long] }));
  assert.throws(() => requestOf({ text: [`${long}𝑎`] }), { message: "the text has 6001 characters, and this block takes at most 6000" });
});

const ASK: Ask = { step: "converted", target: "USD", home: "", published: "2026-12-24" };
const SIGNS = typed(layer("turbo:money", [amount(TWO, "C$142.10", "CAD"), amount(TWO, "$3.20", "USD")]));

/** The answer to the text about two countries, as the server gives it. */
const full = (...more: object[]) =>
  typed(
    layer("turbo:entities", [on(TWO, "Toronto", { case: "entity", value: { kind: "city" } })], "places"),
    layer("turbo:entities", [
      on(TWO, "Toronto", { case: "entity", value: { kind: "city" } }, { probability: 0.95 }),
      on(TWO, "Canadian", { case: "entity", value: { kind: "nationality", countryCode: "CA" } }, { probability: 0.9 }),
      on(TWO, "New York", { case: "entity", value: { kind: "city" } }, { probability: 0.95 }),
      // A name that the server is not sure of, and one of no country.
      on(TWO, "Orex", { case: "entity", value: { kind: "city" } }, { probability: 0.4 }),
      on(TWO, "Apple", { case: "entity", value: { kind: "organization" } }, { probability: 0.9 }),
    ]),
    layer("turbo:locations", [
      on(TWO, "Toronto", { case: "place", value: { countryCode: "CA" } }),
      on(TWO, "Orex", { case: "place", value: { countryCode: "US" } }),
      on(TWO, "New York", { case: "place", value: { countryCode: "US" } }),
    ]),
    layer("turbo:country-evidence", [on(TWO, TWO, { case: "countryEvidence", value: { internationalAgency: false, names: [{ countryCode: "US", sure: 1, sentences: 1, doubtful: 1 }, { countryCode: "CA", sure: 2, sentences: 2, doubtful: 0 }] } })]),
    layer("turbo:money", [
      amount(TWO, "C$142.10", "CAD", { currencySource: CurrencySource.WRITTEN, currencyConfidence: 1 }),
      amount(TWO, "$3.20", "USD", { currencySource: CurrencySource.DEFAULT, currencyConfidence: 0, undecided: CurrencyUndecided.OTHER_COUNTRY, undecidedCountry: "US" }),
    ]),
    layer("turbo:money", [amount(TWO, "C$142.10", "USD", { sourceCurrency: "CAD", plainAmount: "98.93", rate: "0.6961984116651478", rateDate: "2026-12-24" })], "converted"),
    layer("turbo:money-rates", [on(TWO, TWO, { case: "moneyRates", value: { targetCurrency: "USD", dateSource: "publication", date: "2026-12-24", converted: 1, leftOut: 1 } })]),
    ...more,
  );

test("an answer is read into its amounts, its names, its countries and its rates", () => {
  const doc = docOf(ASK, TWO, SIGNS, full());
  assert.deepEqual(doc.amounts, [
    { ...at(TWO, "C$142.10"), sign: "CAD", currency: "CAD", source: "written", confidence: 1, converted: { value: "98.93", rate: "0.6961984116651478", day: "2026-12-24" } },
    // The server's field has USD here, and the page does not take it over.
    { ...at(TWO, "$3.20"), sign: "USD", currency: "", source: "undecided", confidence: 0, why: "OTHER_COUNTRY", other: "US" },
  ]);
  // As many names of each country as the server counts, the surest ones.
  assert.deepEqual(doc.names.map((n) => [cut(TWO, n), n.country]), [["Toronto", "CA"], ["Canadian", "CA"], ["New York", "US"]]);
  assert.deepEqual(doc.countries, [{ country: "CA", sure: 2, sentences: 2, doubtful: 0 }, { country: "US", sure: 1, sentences: 1, doubtful: 1 }]);
  assert.deepEqual([doc.agency, doc.agencyAt, doc.home, doc.dateAt, doc.told], [false, undefined, "", undefined, undefined]);
  assert.deepEqual(doc.rates, { target: "USD", from: "publication", date: "2026-12-24", converted: 1, withoutRate: 0, leftOut: 1, withoutDate: 0 });
  // The signs alone.
  const plain = docOf({ ...ASK, step: "sign" }, TWO, SIGNS);
  assert.deepEqual(plain.amounts.map((a) => [a.currency, a.source, a.confidence]), [["CAD", "sign", 1], ["USD", "sign", 1]]);
  assert.deepEqual([plain.names, plain.countries, plain.rates], [[], [], undefined]);
});

test("the reasons are those of the documents, and one that the page has no words for is none", () => {
  const why = (undecided?: number, more: object = {}) => {
    const answer = typed(
      layer("turbo:entities", []),
      layer("turbo:locations", []),
      layer("turbo:country-evidence", [on(CAFE, CAFE, { case: "countryEvidence", value: { names: [] } })]),
      layer("turbo:money", [amount(CAFE, "$5", "USD", { currencySource: CurrencySource.DEFAULT, ...(undecided === undefined ? {} : { undecided }), ...more })]),
    );
    const [its] = docOf({ ...ASK, step: "document" }, CAFE, typed(layer("turbo:money", [amount(CAFE, "$5", "USD")])), answer).amounts;
    return [its.why, its.other];
  };
  const names = Object.values(CurrencyUndecided).filter((v): v is number => typeof v === "number");
  const found = names.map((v) => why(v)[0]);
  const table = MONEY.split("| Reason | What is so |")[1].split("\n\n")[0];
  const listed = [...table.matchAll(/^\| `([a-z-]+)` \|/gm)].map((m) => m[1].toUpperCase().replaceAll("-", "_"));
  assert.deepEqual([found[0], found.slice(1)], [undefined, listed]);
  assert.deepEqual([why(), why(99), why(CurrencyUndecided.OTHER_COUNTRY, { undecidedCountry: "NZ" })], [[undefined, undefined], [undefined, undefined], ["OTHER_COUNTRY", "NZ"]]);
});

/** The names of a Canadian text, each a word with its kind and its score; a city has no country of its own, as in a server's answer. */
function namesIn(text: string, names: [words: string, kind: "city" | "region" | "people", score: number][]) {
  let end = 0;
  const all = names.map(([words, kind, probability]) => {
    const start = text.indexOf(words, end);
    end = start + words.length;
    return { kind, probability, spans: [{ start, end }] };
  });
  return [
    layer("turbo:entities", all.map(({ kind, probability, spans }) => ({ spans, probability, value: { case: "entity", value: { kind: kind === "people" ? "nationality" : "location", ...(kind === "city" ? {} : { countryCode: "CA" }) } } }))),
    layer("turbo:locations", all.filter((n) => n.kind === "city").map(({ spans }) => ({ spans, value: { case: "place", value: { countryCode: "CA" } } }))),
  ];
}

test("the marked names are as many as the server counts, the surest ones, and none that is a part of a currency's name", () => {
  const marked = (text: string, sure: number, ...names: Parameters<typeof namesIn>[1]): string[] => {
    const evidence = layer("turbo:country-evidence", [on(text, text, { case: "countryEvidence", value: { names: [{ countryCode: "CA", sure }] } })]);
    const doc = docOf({ ...ASK, step: "document" }, text, typed(layer("turbo:money", [])), typed(...namesIn(text, names), evidence, layer("turbo:money", [])));
    return doc.names.map((n) => `${n.start} ${cut(text, n)}`);
  };
  // Two names can say one place, and both count.
  assert.deepEqual(marked("The Canadian city of Toronto has a tax of C$20.", 2, ["Canadian", "people", 0.63], ["Toronto", "city", 0.94]), ["4 Canadian", "21 Toronto"]);
  assert.deepEqual(marked("Quebec, Alberta and Ottawa pay C$5.", 2, ["Quebec", "region", 0.95], ["Alberta", "region", 0.95], ["Ottawa", "city", 0.8]), ["0 Quebec", "8 Alberta"]);
  // The name of a currency says nothing of where a text is from.
  for (const money of ["dollars", "dollar.", "DOLLARS", "cents", "currency"]) assert.deepEqual(marked(`In Canadian ${money} it is 5, a Canadian says.`, 1, ["Canadian", "people", 0.63], ["Canadian", "people", 0.63]).map((m) => m.replace(/\d+/, "")), [" Canadian"]);
  assert.deepEqual(marked("In Canadian dollars it is 5, a Canadian says.", 1, ["Canadian", "people", 0.63], ["Canadian", "people", 0.63]), ["31 Canadian"]);
  assert.ok(MONEY_LINE.includes("The name of a currency does not count: `1.05 Canadian dollars`"));
  // A word for a people counts, and a place with a low score does not.
  assert.deepEqual(marked("Regina pays C$5, as all Canadians do.", 1, ["Regina", "city", SURE - 0.01], ["Canadians", "people", 0.63]), ["24 Canadians"]);
  assert.ok(MONEY_LINE.includes(`each with a score of ${SURE.toFixed(2)} or more`));
});

test("a city and its country behind it are two names, and the date of the text is where it stands", () => {
  const text = "Ottawa, Canada, January 27, 2011: Canadians pay C$5.";
  const answer = typed(
    ...namesIn(text, [["Ottawa", "city", 0.94], ["Canada", "region", 0.95], ["Canadians", "people", 0.63]]),
    layer("turbo:country-evidence", [on(text, text, { case: "countryEvidence", value: { names: [{ countryCode: "CA", sure: 3, sentences: 2 }] } })]),
    layer("turbo:document-date", [on(text, "January 27, 2011", { case: "documentDate", value: {} })]),
    layer("turbo:money", [amount(text, "C$5", "CAD", { currencySource: CurrencySource.WRITTEN, currencyConfidence: 1 })]),
    layer("turbo:money", [amount(text, "C$5", "USD", { plainAmount: "4.95", rate: "0.99", rateDate: "2011-01-27" })], "converted"),
    layer("turbo:money-rates", [on(text, text, { case: "moneyRates", value: { targetCurrency: "USD", dateSource: "document", date: "2011-01-27", converted: 1 } })]),
  );
  const doc = docOf({ ...ASK, published: "" }, text, typed(layer("turbo:money", [amount(text, "C$5", "CAD")])), answer);
  assert.deepEqual(doc.names.map((n) => cut(text, n)), ["Ottawa", "Canada", "Canadians"]);
  assert.equal(cut(text, doc.dateAt!), "January 27, 2011");
});

test("an agency in brackets is found in the text, by each of its names", () => {
  const evidence = (internationalAgency: boolean) => layer("turbo:country-evidence", [on(AGENCY, "PERTH", { case: "countryEvidence", value: { internationalAgency, names: [] } })]);
  const found = (text: string, agency = true) => {
    const doc = docOf({ ...ASK, step: "document" }, text, typed(layer("turbo:money", [])), typed(evidence(agency), layer("turbo:entities", []), layer("turbo:locations", []), layer("turbo:money", [])));
    return [doc.agency, doc.agencyAt && cut(text, doc.agencyAt)];
  };
  for (const name of ["Reuters", "AP", "AFP", "Bloomberg", "Dow Jones", "Associated Press"]) assert.deepEqual(found(AGENCY.replace("Reuters", name)), [true, name]);
  assert.deepEqual(found("PERTH, Dec 24 (Orex/Reuters) - A story."), [true, "Reuters"]);
  assert.deepEqual(found("PERTH, Dec 24 [Reuters] - A story."), [true, "Reuters"]);
  assert.deepEqual(found("By Jane Doe, Associated Press\nA story."), [true, undefined], "the server says so, and the page does not know where");
  assert.deepEqual(found(AGENCY, false), [false, undefined], "the page does not say so by itself");
});

test("with a home country the names decide nothing, and are not asked for", () => {
  const answer = typed(layer("turbo:money", [amount(CAFE, "$5", "AUD", { currencySource: CurrencySource.GIVEN, currencyConfidence: 0.9 })]));
  const doc = docOf({ step: "document", target: "USD", home: "AU", published: "" }, CAFE, typed(layer("turbo:money", [amount(CAFE, "$5", "USD")])), answer);
  assert.deepEqual(doc.amounts.map((a) => [a.sign, a.currency, a.source]), [["USD", "AUD", "given"]]);
  assert.deepEqual([doc.names, doc.countries, doc.agency, doc.home], [[], [], false, "AU"]);
});

test("a run on a server without rates fails, and the message names the flag", async () => {
  const failed = typed(...full().layers.map((l) => (l.instance === "converted" ? { ...l, annotations: [], error: { kind: LayerErrorKind.UNCONFIGURED } } : l)));
  const { ctx } = answering((request) => (request.steps[0] === SIGN ? SIGNS : failed));
  await assert.rejects(Promise.resolve(money.call(requestOf({ text: [TWO], step: [CONVERTED] }, ctx), ctx)), /^ConnectError: \[failed_precondition\] this server has no exchange rates\. Start it with --exchange-rates /);
});

test("an answer that does not fit is an error", () => {
  const unset = full();
  assert.throws(() => docOf(ASK, TWO, typed()), { message: "the answer has no turbo:money layer" });
  const guess = typed(...unset.layers.map((l) => (l.id === "turbo:money" && !l.instance ? layer("turbo:money", [amount(TWO, "$3.20", "CAD", { currencySource: CurrencySource.VOTE })]) : l)));
  assert.throws(() => docOf(ASK, TWO, SIGNS, guess), { message: "the answer has a currency from evidence that the request did not ask for" });
  assert.throws(() => docOf(ASK, TWO, SIGNS, typed(...unset.layers.filter((l) => l.id !== "turbo:country-evidence"))), { message: "the answer has no turbo:country-evidence layer" });
  assert.throws(() => docOf(ASK, TWO, SIGNS, typed(...unset.layers.filter((l) => l.id !== "turbo:money-rates"))), { message: "the answer has no turbo:money-rates layer" });
});

test("a text with more amounts than the picture draws is refused in words", async () => {
  const text = Array.from({ length: MOST_AMOUNTS + 1 }, (_, i) => `$${i + 100}`).join(" ");
  const { ctx } = answering(() => typed(layer("turbo:money", text.split(" ").map((words) => amount(text, words, "USD")))));
  const request = requestOf({ text: [text] }, ctx);
  const answer = (await money.call(request, ctx)) as AnalyzeProgressiveEvent;
  assert.throws(() => money.draw({} as HTMLElement, answer, request, ctx), { message: "the server finds 17 amounts, and this block draws at most 16" });
});

test("the request, the currencies and the credit are those of the lesson's files", () => {
  assert.deepEqual(STEPS, { sign: SIGN, document: DOCUMENT, converted: CONVERTED });
  assert.equal(moneyRequest("a", ASK).docId, "lesson");
  const read = (path: string): string => new TextDecoder().decode(readFileSync(path));
  // The euro is worth 1 in a file of the ECB, and has no column.
  const [heads] = read("examples/manual/ecb-rates.csv").split("\n");
  assert.deepEqual([...TARGETS].sort(), [...heads.split(",").slice(1), "EUR"].sort());
  assert.deepEqual(HOMES.filter((home) => home !== "none" && !Object.values(DOLLARS).flat().includes(home)), ["GB"], "every other home has a dollar of its own");
  // The page names the title, the source, the date and the licence as the licence record does, and the lesson links both.
  const record = read("docs/licences.md").split("\n").find((row) => row.includes("flood_levy.txt")) ?? "";
  const [, title, article] = /^\| Wikinews, \["([^"]+)"\]\(([^)]+)\), 27 January 2011 \|/.exec(record) ?? [];
  const [, licence, terms] = /\| \[(CC [^\]]+)\]\(([^)]+)\), as the page states/.exec(record) ?? [];
  assert.equal(CREDITS["flood_levy.txt"], `“${title}”, Wikinews, 27 January 2011, ${licence}`);
  assert.ok(read("manual/values/currencies.md").replace(/\s+/g, " ").includes(`[${title}](${article}) from Wikinews, 27 January 2011, under the [${licence}](${terms}) licence.`));
});

test("a browser region suggests a supported destination and never supplies a source", async () => {
  const { suggestion } = await import("../src/learn/destination.js");
  for (const locale of ["", "en", "en-001", "fr-CH", "fr-BE-invalid!", "zh-Hant"]) assert.equal(suggestion(locale, null, TARGETS), "");
  assert.equal(suggestion("fr-CA", null, TARGETS), "browser suggests CAD");
  assert.equal(suggestion("en-GB", "EUR", TARGETS), "previous choice EUR");
  assert.equal(suggestion("ko-KR", "XYZ", TARGETS), "browser suggests KRW");
  assert.equal(suggestion("de-DE", null, ["USD"]), "");
  const req = requestOf({ step: [CONVERTED], text: [AGENCY], "convert-from": ["given"], "target-currency": ["CAD"] });
  assert.equal(req.moneyConversion?.leastSource, CurrencySource.GIVEN);
  assert.equal(req.moneyCurrency, undefined);
});
