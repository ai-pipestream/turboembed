// What `run money` says (viz/moneystory.ts, viz/moneywhy.ts) of the
// lesson's texts and of others that a reader may type. An amount whose
// currency is not known is never said to be in US dollars.

import assert from "node:assert/strict";
import { test } from "node:test";
import { bareOnes, bareSign, undecided, wordsAt, type Amount, type Counted, type MoneyDoc } from "../src/viz/moneydata.js";
import { cells, coinsOf, headings, keyFrom, marksOf, notes, ratesOf, readings, reads, spanAt, story, type Focus } from "../src/viz/moneystory.js";
import { because } from "../src/viz/moneywhy.js";
import { plain } from "../src/viz/sentence.js";
import { agency, agencyFrom, amount, ARTICLE, bySign, byDocument, cafe, cafeAtHome, cafeDated, carried, converted, given, inDollars, inWon, names, open, rates, run, texas, TWO, twoCountries, written } from "./moneyfixture.js";

const says = (doc: MoneyDoc): string[] => story(doc).map((f) => plain(f.says));
const stages = (doc: MoneyDoc): string => story(doc).map((f) => f.stage).join(" ");
const read = (doc: MoneyDoc, at: Focus): string => plain(reads(doc, at));

test("the article by its signs alone", () => {
  assert.deepEqual(says(bySign()), [
    "The server reads a text of 368 words.",
    "It finds nine amounts of money.",
    "It reads each amount by its sign. A$50,000 is in Australian dollars, and the eight amounts with a bare $ are in US dollars.",
    "But the server knows 28 currencies with the sign $. Australia, Canada and New Zealand write their own dollars with it, and so do many other countries.",
  ]);
  assert.equal(stages(bySign()), "text found signs others");
});

test("the article with what the rest of it says", () => {
  assert.deepEqual(says(byDocument()), [
    "By the sign alone, eight of the nine amounts are in US dollars. What else does the text say?",
    "The text names Australia six times in four sentences, with words such as “Queensland” and “Australians”. It names no other country.",
    "One amount says whose dollars it means: A$50,000.",
    "The names and A$50,000 agree, so the eight amounts with a bare $ are in Australian dollars too.",
  ]);
  assert.equal(stages(byDocument()), "signs names written decided");
});

test("the article in the reader's own money", () => {
  assert.deepEqual(says(inDollars()), [
    "All nine amounts are in Australian dollars: A$50,000 says so, and the names in the text agree.",
    "The first full date in the text is 27 January 2011. On that day one Australian dollar was 0.9907 US dollars.",
    "At that rate A$50,000 comes to 49,534.13 US dollars.",
  ]);
  assert.deepEqual(says(inWon()).slice(1), ["The first full date in the text is 27 January 2011. On that day one Australian dollar was 1,101.75 Korean won.", "At that rate A$50,000 comes to 55,087,396 Korean won."]);
  // The date that the request gives, and a rate of an earlier day.
  const later = converted("USD", "0.6516573239093346", "2026-12-24", ["32582.87", "32582.87", "32582.87", "65165.73", "65165.73", "39099.44", "0.65", "65165.73", "3.26"], "publication");
  assert.equal(says(later)[1], "The request gives the date of publication, 24 December 2026. On that day one Australian dollar was 0.6517 US dollars.");
  later.rates!.date = "2026-12-26";
  assert.equal(says(later)[1], "The request gives the date of publication, 26 December 2026. The last rate before it is of 24 December 2026, when one Australian dollar was 0.6517 US dollars.");
  // In its own currency nothing changes.
  const same = converted("AUD", "1", "2011-01-27", ["50000.00", "50000.00", "50000.00", "100000.00", "100000.00", "60000.00", "1.00", "100000.00", "5.00"]);
  assert.deepEqual(says(same).slice(1), ["The first full date in the text is 27 January 2011. All nine amounts are in Australian dollars already, so they stay as they are."]);
  assert.deepEqual(ratesOf(same), []);
});

test("two countries with a dollar", () => {
  assert.deepEqual(says(twoCountries()), [
    "By the sign alone, $3.20 is in US dollars. What else does the text say?",
    "The text names Canada twice in two sentences and the United States once.",
    "One amount says whose dollars it means: C$142.10.",
    "$3.20 stays undecided, because the text also names the United States, which has a dollar of its own.",
    "The request gives the date of publication, 24 December 2026. On that day one Canadian dollar was 0.6962 US dollars.",
    "At that rate C$142.10 comes to 98.93 US dollars. $3.20 is not converted, because its currency is not known.",
  ]);
  assert.equal(read(twoCountries(), { amount: 1 }), "$3.20 is undecided, because the text also names the United States, which has a dollar of its own. So it is not converted.");
});

test("a story of a news agency, and the same with a home country", () => {
  assert.deepEqual(says(agency()).slice(1, 4), [
    "The text names Australia twice in two sentences, with “PERTH” and “Australia”. It names no other country. It says that it comes from “Reuters”, an international news agency.",
    "One amount says whose dollars it means: A$14.20.",
    "$118 stays undecided, because agencies such as Reuters may use $ for US dollars even in a story about another country.",
  ]);
  assert.deepEqual(says(agencyFrom("US")).slice(0, 3), ["By the sign alone, $118 is in US dollars.", "The request gives the United States as the home country.", "So $118 is in US dollars."]);
  assert.equal(stages(agencyFrom("US")), "signs home decided rate converted");
  // An agency that the page does not find in the text is still one.
  const unseen = { ...agency(), agencyAt: undefined };
  assert.match(says(unseen)[1], / The server takes it for a story of an international news agency\.$/);
  assert.match(says(unseen)[3], /because international news agencies may use \$ for US dollars/);
});

test("a text that does not say, its home country, and its date", () => {
  assert.deepEqual(says(cafe()), [
    "By the sign alone, $5 is in US dollars. What else does the text say?",
    "The text names Australia once, with “Adelaide”. It names no other country.",
    "$5 stays undecided, because no dollar amount in the text says whose dollars it means.",
    "The currency of $5 is not known, so there is nothing to convert. The text has no date either, and the request gives none.",
  ]);
  assert.deepEqual(says(cafeAtHome()).slice(1), ["The request gives Australia as the home country.", "So $5 is in Australian dollars.", "The text has no date and the request gives none, so the server converts nothing. Today's rate would be wrong for an old text."]);
  assert.equal(says(cafeDated()).pop(), "At that rate $5 comes to 3.26 US dollars.");
});

test("a home country with another sign leaves a bare dollar open, and nothing is converted", () => {
  const doc = run("A flat white for $5.", [open("A flat white for $5.", "$5", "HOME_COUNTRY")], { step: "converted", home: "GB", rates: rates("USD", "publication", "2026-12-24", { leftOut: 1 }) });
  assert.deepEqual(says(doc).slice(1), [
    "The request gives the United Kingdom as the home country.",
    "$5 stays undecided, because the money of the United Kingdom has another sign.",
    "The request gives the date of publication, 24 December 2026. The currency of $5 is not known, so there is nothing to convert.",
  ]);
});

test("beside an amount that is in the target currency already, an undecided one is not said to be in it", () => {
  /** A run in the currency of the amounts that say theirs. */
  const inOwn = (doc: MoneyDoc, target: string, value: string): MoneyDoc => ({ ...doc, rates: { ...doc.rates!, target }, amounts: doc.amounts.map((a) => (a.converted ? { ...a, converted: { ...a.converted, value, rate: "1" } } : a)) });
  for (const [doc, already, other] of [
    [texas(), "US$3.10 is in US dollars", "$4.50"],
    [inOwn(twoCountries(), "CAD", "142.10"), "C$142.10 is in Canadian dollars", "$3.20"],
    [inOwn(agency(), "AUD", "14.20"), "A$14.20 is in Australian dollars", "$118"],
  ] as [MoneyDoc, string, string][]) {
    assert.equal(says(doc).pop(), `The request gives the date of publication, 24 December 2026. ${already} already, so it stays as it is. ${other} is not converted, because its currency is not known.`);
    assert.deepEqual([stages(doc), ratesOf(doc)], ["signs names written decided converted", []]);
    assert.deepEqual(cells(doc, 1).slice(1, 3), ["undecided", "not converted"]);
  }
  assert.equal(says(texas())[3], "$4.50 stays undecided, because the text marks its US dollars, as in US$3.10, so a bare $ can be another dollar.");
});

test("what is not converted has its own reason: the currency before the date, and a rate that the server does not have", () => {
  const text = "One is US$1, one is A$2, one is THB 3, one is $4, and one is $5.";
  const day = "2026-12-24";
  const [american, australian, baht, four, five] = [written(text, "US$1", "USD"), written(text, "A$2", "AUD"), written(text, "THB 3", "THB"), open(text, "$4", "WRITTEN_DISAGREE"), open(text, "$5", "WRITTEN_DISAGREE")];
  const at = (a: Amount, value: string, rate: string): Amount => ({ ...a, converted: { value, rate, day } });
  const last = (amounts: Amount[], from: "publication" | "none", date = day): string => says(run(text, amounts, { step: "converted", rates: rates("USD", from, from === "none" ? "" : date) })).pop()!;
  const given = "The request gives the date of publication, 24 December 2026.";
  assert.equal(last([at(american, "1.00", "1"), baht], "publication"), `${given} US$1 is in US dollars already, so it stays as it is. THB 3 is not converted, because the server has no rate for it on that day.`);
  assert.equal(last([at(american, "1.00", "1"), at(australian, "1.30", "0.65"), baht, four, five], "publication"), "At that rate A$2 comes to 1.30 US dollars. $4 and $5 are not converted, because their currencies are not known. THB 3 is not converted, because the server has no rate for it on that day.");
  const undated = "The text has no date and the request gives none, so the server converts nothing. Today's rate would be wrong for an old text.";
  assert.equal(last([american, australian], "none"), undated);
  assert.equal(last([australian, four], "none"), `${undated} $4 is left out in any case, because its currency is not known.`);
  assert.equal(last([four, five], "none"), "No amount has a known currency, so there is nothing to convert. The text has no date either, and the request gives none.");
  assert.equal(last([four, five], "publication"), `${given} No amount has a known currency, so there is nothing to convert.`);
  const late = "The request gives the date of publication, 1 January 2027.";
  const nothing = "the server has no rate of that day or of the seven days before it, so it converts nothing.";
  assert.equal(last([american], "publication", "2027-01-01"), `${late} For US dollars ${nothing}`);
  assert.equal(last([american, australian, four, five], "publication", "2027-01-01"), `${late} For US dollars and Australian dollars ${nothing} $4 and $5 are left out in any case, because their currencies are not known.`);
});

test("many amounts are named by their sign, or by their share of all when some have letters", () => {
  const text = "One is A$1, one is A$2, one is A$3, one is $4, and one is $5.";
  const [bySigns, all] = [["A$1", "A$2", "A$3", "$4", "$5"], ["1.00", "2.00", "3.00"]];
  const signs = run(text, bySigns.map((words, i) => amount(text, words, i < 3 ? "AUD" : "USD")), { step: "sign" });
  assert.equal(says(signs)[2], "It reads each amount by its sign. Three of the five amounts are in Australian dollars, and $4 and $5 are in US dollars.");
  const its = bySigns.map((words, i): Amount => (i < 3 ? written(text, words, "AUD", { converted: { value: all[i], rate: "1", day: "2026-12-24" } }) : open(text, words, "PLACES")));
  const own = run(text, its, { step: "converted", rates: rates("AUD", "publication", "2026-12-24") });
  assert.match(says(own).pop()!, / Three of the five amounts are in Australian dollars already, so they stay as they are\. \$4 and \$5 are not converted, because their currencies are not known\.$/);
});

test("every reason of the answer is said in words, and a missing one is not made up", () => {
  const text = "One is C$2, one is US$3, one is EC$7, one is £5, one is A$6, and one is $4.";
  const [canadian, american, caribbean, pound] = [written(text, "C$2", "CAD"), written(text, "US$3", "USD"), written(text, "EC$7", "XCD"), "£5"];
  const named = (...all: [country: string, sure: number, sentences?: number][]): Partial<MoneyDoc> => ({ countries: all.map(([country, sure, sentences = sure]): Counted => ({ country, sure, sentences, doubtful: 1 })) });
  const says = (last: Amount, more: Partial<MoneyDoc> = {}, ...others: Amount[]): string => because(run(text, [...others, last], more), [others.length]);
  const its = (why: Amount["why"], other = ""): Amount => open(text, "$4", why, other);
  for (const [said, want] of [
    [says(its("WORDS")), "the words beside the number do not make clear which currency it is"],
    [says(its("SAID_TWICE")), "the text seems to give one amount in two currencies and names only one of them"],
    [says(its("AGENCY")), "international news agencies may use $ for US dollars even in a story about another country"],
    [says(its("FOREIGN_DATELINE")), "the text starts with a city and its country, as papers do in stories for readers abroad"],
    [says(its("HOME_COUNTRY"), { home: "DE" }), "the money of Germany has another sign"],
    [says(its("NONE_WRITTEN")), "no dollar amount in the text says whose dollars it means"],
    [says(open(text, pound, "NONE_WRITTEN")), "no amount with this sign says which currency it means"],
    [says(its("WRITTEN_DISAGREE"), {}, canadian, written(text, "A$6", "AUD"), canadian), "other amounts in the text point to different dollars, such as C$2 and A$6"],
    [says(its("WRITTEN_DISAGREE")), "other amounts in the text point to different dollars"],
    [says(open(text, pound, "WRITTEN_DISAGREE")), "other amounts in the text point to different currencies with this sign"],
    [says(its("ONLY_US_DOLLARS"), {}, american), "the text marks its US dollars, as in US$3, so a bare $ can be another dollar"],
    [says(its("ONLY_US_DOLLARS")), "the text marks its US dollars, so a bare $ can be another dollar"],
    [says(its("BARE_FIRST")), "the first dollar amount in the text does not say whose dollars it means"],
    [says(open(text, pound, "BARE_FIRST")), "the first amount with this sign does not say which currency it means"],
    [says(its("OTHER_COUNTRY", "US"), named(["CA", 2], ["US", 1])), "the text also names the United States, which has a dollar of its own"],
    [says(its("OTHER_COUNTRY", "US"), named(["CA", 2], ["US", 0])), "the text also has a sign of the United States, which has a dollar of its own"],
    [says(its("OTHER_COUNTRY", "CL"), named(["CL", 1])), "the text also names Chile, which has a peso of its own"],
    [says(open(text, pound, "OTHER_COUNTRY", "EG"), named(["EG", 1])), "the text also names Egypt, which has money with the same sign"],
    [says(its("PLACES"), {}, canadian), "the text does not name Canada"],
    [says(its("PLACES"), named(["CA", 1]), canadian), "the text names Canada only once"],
    [says(its("PLACES"), named(["CA", 3, 1]), canadian), "the text names Canada in one sentence only"],
    [says(its("PLACES"), named(["DE", 3], ["CA", 2, 1]), canadian), "the text names Canada in one sentence only"],
    [says(its("PLACES"), named(["CA", 2]), canadian), "the countries that the text names do not show whose dollars it means"],
    [says(its("PLACES"), named(["CA", 2], ["DE", 2]), canadian), "the text names Germany as often as Canada"],
    [says(its("PLACES"), named(["DE", 3], ["CA", 2]), canadian), "the text names Germany more often than Canada"],
    [says(its("PLACES"), named(["AG", 2]), caribbean), "the countries that the text names do not show whose dollars it means"],
    [says(its("PLACES")), "the countries that the text names do not show whose dollars it means"],
    [says(its("LEAST_SOURCE")), "the request takes only strong evidence, and the server did not look at the rest"],
  ]) assert.equal(said, `, because ${want}`);
  const none = run(text, [canadian, its(undefined)]);
  assert.equal(says(its(undefined)), "");
  assert.equal(read(none, { amount: 1 }), "$4 is undecided.");
  assert.deepEqual(notes(none), []);
});

test("undecided amounts with one reason are told together, and those with another by themselves", () => {
  const text = "It costs $1, $2, $3 or $4 pesos, said Canada.";
  const doc = run(text, [...["$1", "$2", "$3"].map((words) => open(text, words, "NONE_WRITTEN")), open(text, "$4", "WORDS")], { countries: [{ country: "CA", sure: 1, sentences: 1, doubtful: 0 }] });
  assert.deepEqual(undecided(doc), [0, 1, 2, 3]);
  assert.equal(says(doc).pop(), "Three amounts with a bare $ stay undecided, because no dollar amount in the text says whose dollars it means. $4 stays undecided, because the words beside the number do not make clear which currency it is.");
  assert.deepEqual(notes(doc), ["How often the text names a country: Canada 1 in 1 sentence.", "The answer's reason for three amounts with a bare $: NONE_WRITTEN.", "The answer's reason for $4: WORDS."]);
});

test("a text without money, and one whose amounts all say their currency", () => {
  const none = run("There is no money here.", [], { step: "converted", rates: rates("USD", "none", "") });
  assert.deepEqual(says(none), ["The server reads a text of 5 words.", "It finds no amount of money."]);
  const euros = "It costs €20, or £17.";
  const both = run(euros, [written(euros, "€20", "EUR"), written(euros, "£17", "GBP")]);
  assert.deepEqual(says(both), ["Every amount says its currency itself, so there is nothing to decide."]);
  const one = run("It costs €20.", [written("It costs €20.", "€20", "EUR")]);
  assert.deepEqual(says(one), ["€20 says its currency itself, so there is nothing to decide."]);
});

test("by the sign alone, a text with other signs", () => {
  const text = "It costs £17, or 20 euros.";
  const doc = run(text, [amount(text, "£17", "GBP"), amount(text, "20 euros", "EUR")], { step: "sign" });
  assert.deepEqual(says(doc).slice(1), ["It finds two amounts of money.", "It reads each amount by its sign. 20 euros is in euros, and £17 is in pounds sterling."]);
});

test("a day for which the server has no rate", () => {
  const doc = byDocument();
  doc.step = "converted";
  doc.rates = rates("USD", "publication", "1990-12-24", { withoutRate: 9 });
  assert.equal(says(doc).pop(), "The request gives the date of publication, 24 December 1990. For Australian dollars and US dollars the server has no rate of that day or of the seven days before it, so it converts nothing.");
  assert.match(read(doc, { amount: 1 }), / The server has no rate for it on that day\.$/);
  assert.equal(cells(doc, 1)[2], "not converted");
});

test("an undecided amount is nowhere in US dollars", () => {
  for (const doc of [twoCountries(), agency(), cafe()]) {
    const i = doc.amounts.findIndex((a) => a.source === "undecided");
    assert.equal(doc.amounts[i].currency, "");
    assert.deepEqual(cells(doc, i).slice(1), ["undecided", "not converted", "nothing", "0"]);
    const its = wordsAt(doc, i);
    const after = says(doc).slice(1).concat(readings(doc).map(plain)).filter((s) => s.includes(its) && !s.includes(` ${its} comes`));
    assert.ok(after.length > 0);
    for (const s of after) assert.ok(!s.includes(`${its} is in`), s);
  }
});

test("what is read of an amount, a name, a coin, the date, the agency and a rate", () => {
  const doc = inDollars();
  assert.equal(read(doc, { amount: 0 }), "A$50,000 is in Australian dollars: the amount says so itself. At 0.9907 it comes to 49,534.13 US dollars.");
  assert.equal(read(doc, { amount: 8 }), "$5 is in Australian dollars, as A$50,000 is, because the text names Australia six times in four sentences and no other country with a dollar. At 0.9907 it comes to 4.95 US dollars.");
  assert.equal(read(doc, { name: 1 }), "“Queensland” counts for Australia, which the text names six times in four sentences.");
  assert.equal(read(doc, { coin: 1 }), "The $ of Australia is the Australian dollar. The text names the country six times in four sentences, and writes A$50,000.");
  assert.equal(read(doc, { coin: 0 }), "The $ of the United States is the US dollar. The text does not name the country.");
  assert.equal(read(doc, { date: 0 }), "“January 27, 2011” is the first full date in the text. The server starts looking for a rate on that day.");
  assert.equal(read(doc, { rate: 0 }), "The exact rate of 27 January 2011 is 0.9906825568797400 US dollars for one Australian dollar. The picture rounds it to 0.9907.");
  assert.equal(read(agency(), { agency: 0 }), "“Reuters” is an international news agency. It may use $ for US dollars even in a story about another country.");
  assert.equal(read(cafe(), { name: 0 }), "“Adelaide” counts for Australia, which the text names only here.");
  assert.equal(read(cafeAtHome(), { amount: 0 }), "$5 is in Australian dollars, because the request gives Australia as the home country. Without a date it is not converted.");
  assert.equal(read(cafeAtHome(), { coin: 1 }), "The $ of Australia is the Australian dollar. It is the home country that the request gives.");
  assert.equal(read(bySign(), { amount: 1 }), "$50,000 has a bare $, which this step always reads as US dollars.");
  assert.equal(read(bySign(), { coin: 0 }), "The $ of the United States is the US dollar. This step reads every bare $ as one.");
  // The longest comes first, so that the line keeps its room.
  const all = readings(doc).map(plain);
  assert.equal(all.length, 9 + 6 + 1 + 6 + 1);
  assert.ok(all.every((s, i) => i === 0 || s.length <= all[i - 1].length));
});

test("the coins are those of six countries, and of others that keep an amount undecided or that the text names", () => {
  const six = ["US", "AU", "CA", "NZ", "SG", "HK"];
  assert.deepEqual([coinsOf(bySign()), coinsOf(byDocument())], [six, six]);
  const doc = run(TWO, twoCountries().amounts, { countries: [{ country: "JP", sure: 3, sentences: 2, doubtful: 0 }, { country: "CA", sure: 2, sentences: 1, doubtful: 0 }, { country: "FR", sure: 1, sentences: 1, doubtful: 0 }, { country: "DE", sure: 1, sentences: 1, doubtful: 0 }, { country: "BB", sure: 0, sentences: 0, doubtful: 2 }] });
  assert.deepEqual(coinsOf(doc), [...six, "JP", "FR"]);
  assert.equal(read(doc, { coin: 6 }), "Japan has money with another sign. The text names the country three times in two sentences.");
  assert.equal(says(doc)[1], "The text names Japan three times in two sentences, Canada twice in one sentence, France once and one more country.");
  assert.deepEqual(coinsOf({ ...cafeAtHome(), home: "GB" }), [...six, "GB"]);
  // The coin of the country that keeps an amount undecided says so, whether the text names it or has only a sign of it.
  assert.equal(read(twoCountries(), { coin: 0 }), "The $ of the United States is the US dollar. The text names the country once, so $3.20 stays undecided.");
  const barbados = run(TWO, [twoCountries().amounts[0], open(TWO, "$3.20", "OTHER_COUNTRY", "BB")], { countries: doc.countries });
  assert.deepEqual(coinsOf(barbados), [...six, "BB", "JP"]);
  assert.equal(read(barbados, { coin: 6 }), "The $ of Barbados is the BBD. The text has a sign of the country, so $3.20 stays undecided.");
  assert.equal(read(barbados, { coin: 0 }), "The $ of the United States is the US dollar. The text does not name the country.");
});

test("the keys walk the marks of the text, and the coins, the rate and the rows", () => {
  const doc = inDollars();
  const marks = marksOf(doc);
  assert.equal(marks.length, 9 + 6 + 1);
  const starts = marks.map((m) => spanAt(doc, m)!.start);
  assert.deepEqual(starts, [...starts].sort((a, b) => a - b));
  assert.deepEqual(marks.slice(0, 4), [{ date: 0 }, { name: 0 }, { name: 1 }, { amount: 0 }]);
  const walk = (from: Focus | null, ...keys: string[]): Focus | null | undefined => keys.reduce<Focus | null | undefined>((at, key) => keyFrom(doc, at ?? null, key), from);
  assert.deepEqual(walk(null, "ArrowRight"), { date: 0 });
  assert.deepEqual(walk({ name: 1 }, "ArrowRight", "ArrowLeft", "ArrowLeft"), { name: 0 });
  assert.deepEqual([walk(null, "End"), walk(null, "Home")], [marks[15], marks[0]]);
  assert.deepEqual(walk({ coin: 5 }, "ArrowDown"), { rate: 0 });
  assert.deepEqual(walk({ rate: 0 }, "ArrowDown"), { amount: 0 });
  assert.deepEqual(walk({ amount: 8 }, "ArrowDown"), { amount: 8 }, "the last row is the end");
  assert.deepEqual(walk({ amount: 0 }, "ArrowUp"), { rate: 0 });
  assert.deepEqual([keyFrom(doc, { coin: 1 }, "Escape"), keyFrom(doc, null, "Escape"), keyFrom(doc, null, "a")], [null, undefined, undefined]);
});

test("the table has every number of the picture", () => {
  const doc = inDollars();
  assert.deepEqual([headings(bySign()), headings(byDocument()), headings(doc)], [["amount", "currency", "decided by"], ["amount", "currency", "decided by", "confidence"], ["amount", "currency", "in USD", "decided by", "confidence"]]);
  assert.deepEqual(cells(bySign(), 1), ["$50,000", "USD", "the sign"]);
  assert.deepEqual(cells(byDocument(), 0), ["A$50,000", "AUD", "the amount", "1"]);
  assert.deepEqual(cells(doc, 3), ["$100,000", "AUD", "99,068.26", "the document", "0.8"]);
  assert.deepEqual(cells(agencyFrom("US"), 1), ["$118", "USD", "118.00", "the home country", "0.9"]);
  assert.deepEqual(notes(bySign()), []);
  assert.deepEqual(notes(byDocument()), ["How often the text names a country: Australia 6 in 4 sentences."]);
  assert.deepEqual(notes(twoCountries()), [
    "How often the text names a country: Canada 2 in 2 sentences, United States 1 in 1 sentence.",
    "The answer's reason for $3.20: OTHER_COUNTRY, with the country US.",
    "Rate of 24 December 2026: 1 CAD = 0.6961984116651478 USD.",
    "The answer's counts: converted 1, left out 1, without a date 0, without a rate 0.",
  ]);
  assert.deepEqual(notes(cafeAtHome()), ["The answer's counts: converted 0, left out 0, without a date 1, without a rate 0."]);
});

test("which signs are bare, by the words of an amount", () => {
  const of = (words: string): string => bareSign(words);
  assert.deepEqual(["$5", "-$5", "(£20", "¥300", "5 dollars", "20 pounds"].map(of), ["$", "$", "£", "¥", "$", "£"]);
  assert.deepEqual(["A$5", "US$ 5", "5 AUD", "€20", "20 euros"].map(of), ["", "", "", "", ""]);
  assert.deepEqual([bareOnes(bySign()).length, bareOnes(byDocument()).length], [8, 8]);
  assert.equal(ARTICLE.split(/\s+/).filter(Boolean).length, 368);
});

test("two amounts are named, and more are counted", () => {
  const text = "One is A$1, one is $2, and one is $3.";
  const its = [written(text, "A$1", "AUD"), carried(text, "$2", "AUD"), carried(text, "$3", "AUD")];
  const more = { names: names(text, ["One", "AU"]), countries: [{ country: "AU", sure: 2, sentences: 2, doubtful: 0 }] };
  assert.equal(says(run(text, its, more)).pop(), "The names and A$1 agree, so $2 and $3 are in Australian dollars too.");
  const home = run(text, [given(text, "$2", "AUD"), given(text, "$3", "AUD")], { home: "AU" });
  assert.equal(says(home).pop(), "So $2 and $3 are in Australian dollars.");
});
