// What a card of `run models` says and offers (viz/modelstory.ts), with
// no page: the settings read, each state with its button, the facts, the
// agreements, when Run is off, the notices, the reading line, the file
// bars and the table of calls. The entries are the real catalog's, and
// what the lesson states of them is read from the lesson.

import { test } from "node:test";
import assert from "node:assert/strict";
import { create } from "@bufbuild/protobuf";
import { DetectedDeviceSchema, DeviceKind } from "../src/gen/turbo_analysis_pb.js";
import { InstallStage, ListLicenceAcceptancesResponseSchema, type CatalogEntry } from "../src/gen/turbo_training_pb.js";
import { BUILT_IN, EVERY_WORD, foundIn } from "../src/viz/modelfinds.js";
import {
  BAR_GLYPH,
  BAR_WORDS,
  CANNOT_LOAD,
  FROM,
  LOG_TITLE,
  NOT_NOW,
  NO_CATALOG,
  NO_USER,
  NO_ZOO,
  SERVING,
  STATE_WORDS,
  TITLES,
  agreeLabel,
  agreementsOf,
  answers,
  asksOf,
  buttonOf,
  deviceAsk,
  deviceOf,
  factsOf,
  failBars,
  fileFact,
  filesLine,
  foldBars,
  lineOf,
  loadedLine,
  loadingLine,
  logSummary,
  mayWork,
  missingOf,
  noticesOf,
  offCalls,
  pathParts,
  readModel,
  readModels,
  recorded,
  retryOnCpu,
  runOff,
  sampleOf,
  says,
  servingLine,
  soFar,
  stateGlyph,
  stateOf,
  timeOf,
  took,
  wholeParts,
  tryingLine,
  without,
  type Agreement,
  type Allowed,
  type Bar,
  type Card,
  type Doing,
} from "../src/viz/modelstory.js";
import { KNOW } from "../src/viz/modelterms.js";
import { LESSON, builtIn, entries, lessonSetting, lessonTable } from "./modelfixture.js";

const MODELS = readModels(lessonSetting("model"));

/** The lesson's four cards as a server with nothing installed has them. */
function cards(): Card[] {
  const all = entries();
  return MODELS.map((model, i) => ({ model, entry: all[i], missing: missingOf(all[i], []), installed: false, doing: { kind: "idle" }, device: null }));
}

const [EMBEDDINGS, POS, DEPENDENCIES, LEMMAS] = [0, 1, 2, 3];
const one = (k: number, over: Partial<Card> = {}): Card => ({ ...cards()[k], ...over });
const doing = (kind: Exclude<Doing["kind"], "failed">): Doing => ({ kind });
const FAILED: Doing = { kind: "failed", fault: { sentence: "It failed.", said: "" } };
const OPEN: Allowed = { user: "reader", admin: true, off: [], live: true };

test("a model line is a catalog id, a name when it has one, a kind and what the model does", () => {
  assert.deepEqual(readModel("minishlab-potion-base-8m=potion-base-8M embeddings Turns text into vectors.", 1), { id: "minishlab-potion-base-8m", name: "potion-base-8M", kind: "embeddings", sentence: "Turns text into vectors." });
  // Without a name the model is served under its id.
  assert.deepEqual(readModel("  a-tagger   pos  Tags   every word. ", 1), { id: "a-tagger", name: "a-tagger", kind: "pos", sentence: "Tags every word." });
  assert.equal(readModel("a= lemmas One.", 1).name, "a");
  // An equals sign in the sentence is part of the sentence.
  assert.equal(readModel("a lemmas x = y.", 1).name, "a");
});

test("a model line that cannot be read says which line it is and why", () => {
  const why = (values: string[], sentence: string): void => assert.throws(() => readModels(values), { message: sentence });
  const good = "a-model pos Tags every word.";
  why([], "This block has no model line. It needs one for each card.");
  why([good, "=name pos Tags."], "Model line 2 has no catalog id. A model line is an id, a kind and a sentence.");
  why([good, "b-model"], "Model line 2, b-model, has no kind. Write embeddings, pos, dependencies or lemmas after the id.");
  why(["b-model Tags every word."], "Model line 1, b-model, has the kind Tags, which this block does not know. A kind is embeddings, pos, dependencies or lemmas.");
  // Words every object has in JavaScript are no kinds.
  why(["b-model toString Tags."], "Model line 1, b-model, has the kind toString, which this block does not know. A kind is embeddings, pos, dependencies or lemmas.");
  why([good, "b-model lemmas"], "Model line 2, b-model, has no sentence after its kind that says what the model does.");
  why([good, "b lemmas One.", "a-model=other lemmas Two."], "Model line 3 names a-model again. Model line 1 has it already: name each model once.");
});

test("the lesson's four model lines make the four cards that its table names", () => {
  const rows = lessonTable("| Card | Model | Size | Its own licence | Asks you to agree to |");
  assert.deepEqual(MODELS.map((m) => [TITLES[m.kind], m.id]), rows.map((r) => [r[0], r[1]]));
  assert.deepEqual(MODELS.map((m) => m.name), ["potion-base-8M", ...MODELS.slice(1).map((m) => m.id)]);
  assert.equal(MODELS[POS].sentence, "Tags every word with its part of speech: noun, verb, preposition and so on.");
});

test("the sample is one text, its lines joined by a space, and a run without one is refused", () => {
  assert.equal(sampleOf(lessonSetting("text")), foundIn(builtIn()).text);
  assert.equal(sampleOf(["", "  One. Two.  "]), "One. Two.");
  assert.throws(() => sampleOf(["", "  "]), { message: "There is no sample. Write a sentence or more in the first box." });
  assert.equal(sampleOf(["One. ", "", " Two."]), "One. Two.");
});

test("every state of a card has its word, and the button the reader needs next", () => {
  const see = (c: Card, served: string[] = []): [string, string, string] => {
    const state = stateOf(c, served);
    const b = buttonOf(c, served, OPEN);
    return [stateGlyph(state), STATE_WORDS[state], b ? `${b.label}: ${b.does}${b.enabled ? "" : ", off"}` : "none"];
  };
  const name = MODELS[POS].name;
  // Not installed: Install when nothing is left to agree to, else the terms first.
  assert.deepEqual(see(one(POS)), ["", "Not installed", "Install: install"]);
  assert.deepEqual(see(one(DEPENDENCIES)), ["", "Not installed", "Read the terms: terms"]);
  assert.deepEqual(see(one(DEPENDENCIES, { missing: [] })), ["", "Not installed", "Install: install"]);
  // At work: no button.
  assert.deepEqual(see(one(POS, { doing: doing("waiting") })), ["", "Waiting", "none"]);
  assert.deepEqual(see(one(POS, { doing: doing("installing") })), ["", "Installing", "none"]);
  assert.deepEqual(see(one(POS, { installed: true, doing: doing("loading") })), ["", "Loading", "none"]);
  assert.deepEqual(see(one(POS, { installed: true, doing: doing("trying") }), [name]), ["", "Trying it on the sample", "none"]);
  assert.deepEqual(see(one(POS, { installed: true }), [name]), ["\u2713", "Loaded", "none"]);
  // Served already, though this catalog did not install it: a model packaged by hand.
  assert.deepEqual(see(one(EMBEDDINGS), ["potion-base-8M"]), ["\u2713", "Loaded", "none"]);
  assert.deepEqual(see(one(POS, { installed: true })), ["", "Installed", "Load: load"]);
  // Installed, and the agreement was taken back since: the terms come before the load.
  assert.deepEqual(see(one(DEPENDENCIES, { installed: true })), ["", "Installed", "Read the terms: terms"]);
  assert.equal(agreeLabel(one(DEPENDENCIES, { installed: true })), "I agree: load");
  assert.equal(agreeLabel(one(DEPENDENCIES)), "I agree: install");
  // A failure leaves the button for what is still to do.
  assert.deepEqual(see(one(POS, { doing: FAILED })), ["\u2715", "Failed", "Try again: install"]);
  assert.deepEqual(see(one(POS, { doing: FAILED, installed: true })), ["\u2715", "Failed", "Try again: load"]);
  assert.deepEqual(see(one(DEPENDENCIES, { doing: FAILED })), ["\u2715", "Failed", "Try again: terms"]);
  assert.equal(stateGlyph("ready"), "\u2713");
});

test("a card whose files are no model, and one the catalog lacks, say so and have no button", () => {
  const files = entries()[POS].files.filter((f) => f.path !== "manifest.json");
  const list = one(POS, { entry: { ...entries()[POS], files } as CatalogEntry });
  assert.equal(buttonOf(list, [], OPEN)?.label, "Install");
  const there = { ...list, installed: true };
  assert.equal(buttonOf(there, [], OPEN), null);
  assert.equal(lineOf(there, []), CANNOT_LOAD);
  const gone = one(POS, { entry: undefined });
  assert.equal(buttonOf(gone, [], OPEN), null);
  assert.equal(lineOf(gone, []), "The catalog has no entry named turbo-en-masc-pos-modernbert-base-2.");
  assert.deepEqual(factsOf(gone, []), ["turbo-en-masc-pos-modernbert-base-2", "not in the catalog"]);
});

test("a button that would record, install or load is off when that call cannot go, and reading the terms never is", () => {
  const on = (c: Card, over: Partial<Allowed>): boolean => {
    const b = buttonOf(c, [], { ...OPEN, ...over });
    assert.ok(b, "the card has its button, on or off");
    return b!.enabled;
  };
  const down: Partial<Allowed>[] = [{ user: "" }, { admin: false }, { live: false }, { off: ["InstallModel"] }, { off: ["LoadBundle"] }];
  for (const over of down) {
    assert.equal(on(one(POS), over), false, Object.keys(over).join());
    assert.equal(on(one(DEPENDENCIES), over), true, "reading the terms sends nothing");
    assert.equal(mayWork(one(DEPENDENCIES), { ...OPEN, ...over }), false, "and agreeing there is off");
  }
  assert.equal(mayWork(one(DEPENDENCIES), { ...OPEN, off: ["RecordLicenceAcceptance"] }), false);
  assert.equal(on(one(POS), { off: ["RecordLicenceAcceptance"] }), true, "nothing to record for this one");
  // What is installed needs no install.
  assert.equal(on(one(POS, { installed: true }), { off: ["InstallModel"] }), true);
  assert.equal(on(one(POS, { installed: true }), { off: ["LoadBundle"] }), false);
});

test("the facts have the lesson's sizes and licences, and say what is asked in three forms", () => {
  const rows = lessonTable("| Card | Model | Size | Its own licence | Asks you to agree to |");
  cards().forEach((c, i) => {
    const [, id, size, licence, asks] = rows[i];
    const want = asks === "nothing" ? "nothing to agree to" : "asks you to agree to CC BY-SA 4.0";
    assert.ok(asks === "nothing" || asks === "CC BY-SA 4.0", asks);
    assert.deepEqual(factsOf(c, []), [id, `${size} in 4 files`, `its own licence: ${licence}`, want]);
  });
  // 23 December 2026, 19:52 in London and 14:52 in New York.
  const at = 1798055520n;
  const agreed = recorded([], entries()[DEPENDENCIES].terms[0], at);
  const c = one(DEPENDENCIES, { missing: missingOf(entries()[DEPENDENCIES], agreed) });
  assert.equal(asksOf(c, agreed, "America/New_York"), "you agreed to CC BY-SA 4.0 on 23 December 2026 at 14:52");
  assert.equal(asksOf(c, agreed, "Europe/London"), "you agreed to CC BY-SA 4.0 on 23 December 2026 at 19:52");
  assert.equal(timeOf(at + 15480n, "Europe/London"), "24 December 2026 at 00:10", "midnight is hour 00");
  // Two licences, both asked for, then both agreed to at two times.
  const nli = entries()[4];
  const asks = (agreements: Agreement[]): string => asksOf(one(POS, { entry: nli, missing: missingOf(nli, agreements) }), agreements, "Europe/London");
  assert.equal(asks([]), "asks you to agree to CC BY-SA 3.0 and CC BY-SA 4.0");
  const first = recorded([], nli.terms[0], at);
  assert.equal(asks(first), "asks you to agree to CC BY-SA 4.0");
  assert.equal(asks(recorded(first, nli.terms[1], at + 60n)), "you agreed to CC BY-SA 3.0 on 23 December 2026 at 19:52 and CC BY-SA 4.0 on 23 December 2026 at 19:53");
  assert.equal(fileFact(612061000n), "583.7 MiB (612,061,000 bytes)");
  assert.equal(fileFact(1n), "1 byte");
  assert.equal(fileFact(512n), "512 bytes");
});

test("one agreement serves every card under the same licence, and one taken back makes them all ask again", () => {
  const terms = entries()[DEPENDENCIES].terms;
  const labels = (agreed: Agreement[]): (string | undefined)[] => cards().map((c) => buttonOf({ ...c, missing: missingOf(c.entry, agreed) }, [], OPEN)?.label);
  const asking = ["Install", "Install", "Read the terms", "Read the terms"];
  assert.deepEqual(labels([]), asking);
  const agreed = recorded([], terms[0], 1798051665n);
  assert.deepEqual(labels(agreed), ["Install", "Install", "Install", "Install"]);
  assert.equal(asksOf(one(LEMMAS, { missing: [] }), agreed, "America/New_York"), "you agreed to CC BY-SA 4.0 on 23 December 2026 at 13:47");
  // Recorded again, the later time stands alone.
  assert.deepEqual(recorded(agreed, terms[0], 1798055520n).map((a) => a.at), [1798055520n]);
  assert.deepEqual(without(agreed, terms), []);
  assert.deepEqual(labels(without(agreed, terms)), asking);
  // The same licence with its text at another address is another agreement.
  const elsewhere = { ...terms[0], text: "https://example.com/other" };
  assert.deepEqual(labels(recorded([], elsewhere, 1n)), asking);
  assert.deepEqual(without(agreed, [elsewhere]), agreed);
});

test("a server that was told no user lists nothing as missing, and the page still says that the cards ask", () => {
  const entry = { ...entries()[DEPENDENCIES], missingTerms: [] };
  const c = one(DEPENDENCIES, { entry, missing: missingOf(entry, []) });
  assert.equal(asksOf(c, []), "asks you to agree to CC BY-SA 4.0");
  const nobody = { ...OPEN, user: "" };
  assert.deepEqual(buttonOf(c, [], nobody), { label: "Read the terms", does: "terms", enabled: true });
  assert.equal(mayWork(c, nobody), false, "the button that records is off");
});

test("what this user agreed to comes from the server's list, a line without terms left out", () => {
  const terms = entries()[DEPENDENCIES].terms[0];
  const r = create(ListLicenceAcceptancesResponseSchema, { user: "reader", admin: true, accepted: [{ terms, acceptedAt: 5n }, { acceptedAt: 6n }] });
  assert.deepEqual(agreementsOf(r).map((a) => [a.terms.licence, a.at]), [["CC-BY-SA-4.0", 5n]]);
  assert.deepEqual(agreementsOf(null), []);
});

test("Run is off while a card is at work or waits, with the reason, and on again when none is", () => {
  const reason = "Run and the two boxes are off while a card is at work.";
  for (const kind of ["waiting", "installing", "loading", "trying"] as const) assert.equal(runOff([one(EMBEDDINGS), one(POS, { doing: doing(kind) })], 0), reason, kind);
  assert.equal(runOff(cards(), 0), "");
  assert.equal(runOff([one(POS, { doing: FAILED })], 0), "", "a failed card is not at work");
  // The tries that follow a run wait in the queue with no card at work between two of them.
  assert.equal(runOff(cards(), 1), reason);
});

test("the notices above the cards: no user, calls not forwarded, a server that will not install", () => {
  const acc = { user: "reader", admin: true };
  assert.deepEqual(noticesOf(acc, []), []);
  assert.deepEqual(noticesOf({ ...acc, user: "" }, []), ['This server was started without --workbench-user, so it cannot record who agrees or installs. The section "Start a server with a catalog" below has the command.']);
  assert.equal(NO_USER, noticesOf({ ...acc, user: "" }, [])[0]);
  assert.deepEqual(noticesOf(acc, ["InstallModel"]), ['This page may not send InstallModel: the server was started without --workbench-allow for it. The section "Start a server with a catalog" below has the command.']);
  assert.deepEqual(noticesOf({ ...acc, user: "" }, ["InstallModel", "LoadBundle"]).length, 2);
  assert.match(noticesOf(acc, ["RecordLicenceAcceptance", "InstallModel", "LoadBundle"])[0], /^This page may not send RecordLicenceAcceptance, InstallModel and LoadBundle: .* for them\. /);
  // Without --zoo nothing else matters: that notice stands alone.
  assert.deepEqual(noticesOf({ user: "", admin: false }, ["InstallModel"]), [NO_ZOO]);
  assert.deepEqual(noticesOf(null, []), []);
  for (const text of [NO_CATALOG, NO_ZOO, NO_USER]) assert.ok(text.includes('"Start a server with a catalog" below'));
  assert.ok(LESSON.includes("\n## Start a server with a catalog\n"), "the section the notices name is in the lesson");
  const paths = { RecordLicenceAcceptance: "/r", InstallModel: "/i", LoadBundle: "/l" };
  assert.deepEqual(offCalls(["/r", "/l", "/x"], paths), ["InstallModel"]);
  assert.deepEqual(offCalls([], paths), ["RecordLicenceAcceptance", "InstallModel", "LoadBundle"]);
  assert.deepEqual(offCalls(null, paths), [], "a bridge that does not say is taken to forward them");
});

test("the line of served models names each, and a loaded card names its device", () => {
  assert.equal(servingLine([]), "Serving now: nothing yet.");
  assert.equal(servingLine(["potion-base-8M", "a-tagger"]), "Serving now: potion-base-8M, a-tagger.");
  const cpu = deviceOf({ kind: DeviceKind.CPU, deviceName: "Some Processor" });
  assert.equal(loadedLine("potion-base-8M", cpu), "Loaded as potion-base-8M on the CPU (Some Processor).");
  assert.equal(loadedLine("m", deviceOf({ kind: DeviceKind.CPU, deviceName: "" })), "Loaded as m on the CPU.");
  assert.equal(loadedLine("m", deviceOf({ kind: DeviceKind.GPU, deviceName: "Some Graphics Card" })), "Loaded as m on Some Graphics Card.");
  assert.equal(loadedLine("m", deviceOf(undefined)), "Loaded as m.");
  const loaded = one(EMBEDDINGS, { device: cpu });
  assert.equal(lineOf(loaded, ["potion-base-8M"]), "Loaded as potion-base-8M on the CPU (Some Processor).");
  assert.equal(lineOf(loaded, []), "", "nothing to say of a card that waits for a click");
  assert.equal(lineOf({ ...loaded, doing: doing("trying") }, ["potion-base-8M"]), "", "its own seconds are there while it works");
});

test("the device: the fastest when the server lists one that is no CPU, and the CPU when it turns the model down", () => {
  const dev = (kind: DeviceKind) => create(DetectedDeviceSchema, { kind });
  assert.equal(deviceAsk([]), "cpu");
  assert.equal(deviceAsk([dev(DeviceKind.CPU)]), "cpu");
  assert.equal(deviceAsk([dev(DeviceKind.CPU), dev(DeviceKind.GPU)]), "select");
  assert.equal(retryOnCpu("TURBO_E_DEVICE_NOT_FOUND: no device runs this bundle"), true);
  assert.equal(retryOnCpu("TURBO_E_OUT_OF_MEMORY: 600 MB"), false);
});

test("seconds are counted in words, and minutes with two figures of seconds", () => {
  assert.deepEqual([0, 999, 1000, 42_900, 59_999, 60_000, 125_000, -5].map(soFar), ["0 s", "0 s", "1 s", "42 s", "59 s", "1 min 00 s", "2 min 05 s", "0 s"]);
  assert.equal(loadingLine(3200), "The server is loading the model: 3 s so far.");
  assert.equal(tryingLine(17_900, true), "The model is running on the sample: 17 s so far. The first call to a model that was just loaded is slow.");
  assert.equal(tryingLine(1200, false), "The model is running on the sample: 1 s so far.");
});

test("an install's messages move the bars, and the line under them counts from the last of them", () => {
  const files = entries()[POS].files;
  let bars: Bar[] = files.map(() => "empty");
  const take = (stage: InstallStage, k = 0): string => {
    bars = foldBars(bars, stage, k);
    return bars.map((b) => BAR_GLYPH[b]).join("");
  };
  assert.equal(filesLine(bars, files, 1500), "Asked the server to install the model 1 s ago.");
  assert.equal(take(InstallStage.ADMITTED), "\u25cb\u25cb\u25cb\u25cb");
  for (let k = 0; k < 3; k++) {
    take(InstallStage.DOWNLOADING, k);
    take(InstallStage.DOWNLOADED, k);
  }
  assert.equal(filesLine(bars, files, 2000), "File 3 of 4, tokenizer.json, has arrived. The server is checking it: 2 s so far.");
  assert.equal(take(InstallStage.DOWNLOADING, 3), "\u25cf\u25cf\u25cf\u2193");
  assert.equal(filesLine(bars, files, 42_300), "File 4 of 4, weights/model.safetensors, 583.7 MiB: requested 42 s ago. The server reports a file when all of it has arrived.");
  // A file the page has no bar for changes nothing.
  assert.equal(take(InstallStage.DOWNLOADING, 9), "\u25cf\u25cf\u25cf\u2193");
  assert.equal(take(InstallStage.DOWNLOADED, 3), "\u25cf\u25cf\u25cf\u25cf");
  assert.equal(take(InstallStage.VERIFIED), "\u2713\u2713\u2713\u2713");
  assert.equal(filesLine(bars, files, 0), "All 4 files are checked.");
  assert.equal(filesLine(["checked"], files.slice(0, 1), 0), "The file is checked.");
});

test("an install that fails marks the file it was at, and one refused before its first file has no bars", () => {
  const show = (bars: Bar[]): string => failBars(bars).map((b) => BAR_WORDS[b]).join(", ");
  assert.equal(show(["arrived", "asked", "empty"]), "arrived, failed, not asked for yet");
  assert.equal(show(["arrived", "arrived", "empty"]), "arrived, failed, not asked for yet", "a file that arrived and failed its check");
  assert.equal(show(["empty", "empty"]), "");
  assert.equal(show(["checked", "checked"]), "checked, checked", "the files are there, and the failure came after them");
});

test("the reading line starts with the card's title, whatever the card does", () => {
  const t = TITLES.pos;
  const lines = [
    says.asking(t, "a-tagger"),
    says.admitted(t, 614722484n, entries()[POS]),
    says.asked(t, 4, 4, "weights/model.safetensors"),
    says.arrived(t, 4, 4, "weights/model.safetensors"),
    says.verified(t, 4, 614722484n),
    says.loading(t, "a-tagger"),
    says.trying(t),
    says.waiting(t),
    says.opened(t),
    says.closed(t),
    says.agreeing(t, "reader", "CC-BY-SA-4.0"),
    says.ended(t, "The model has a tag for each of the 42 words."),
  ];
  assert.deepEqual(lines, [
    "Part of speech: asking the server to install a-tagger.",
    "Part of speech: the server will fetch 586.2 MiB in 4 files.",
    "Part of speech: file 4 of 4, weights/model.safetensors, is on its way.",
    "Part of speech: file 4 of 4, weights/model.safetensors, has arrived.",
    "Part of speech: all 4 files are checked, 586.2 MiB in all.",
    "Part of speech: the server is loading the model as a-tagger.",
    "Part of speech: the model is running on the sample.",
    "Part of speech: this card waits its turn. The page works on one card at a time.",
    "Part of speech: the terms are open. Nothing is sent until you agree.",
    "Part of speech: the terms are closed again, and nothing was recorded.",
    "Part of speech: asking the server to record that reader agrees to CC BY-SA 4.0.",
    "Part of speech: the model has a tag for each of the 42 words.",
  ]);
  assert.equal(says.admitted(t, 0n, entries()[POS]), "Part of speech: nothing to fetch, the files are already there.");
  assert.equal(says.admitted(t, 612061000n, entries()[POS]), "Part of speech: the server will fetch the 583.7 MiB that are not there yet.", "an earlier install left the small files");
  assert.equal(says.verified(t, 1, 512n), "Part of speech: the file is checked, 512 B.");
  // A sentence that opens with a quotation or a number stays as it is.
  assert.equal(says.ended(TITLES.lemmas, "7 of 42 words are not in their dictionary form."), "Lemmas: 7 of 42 words are not in their dictionary form.");
  assert.equal(says.ended(TITLES.embeddings, '"How much?" is closest to sentence 2.'), 'Embeddings: "How much?" is closest to sentence 2.');
});

test("the table of calls says what each answer was, and its summary counts them", () => {
  const terms = entries()[DEPENDENCIES].terms[0];
  const acc = (user: string, n: number) => create(ListLicenceAcceptancesResponseSchema, { user, accepted: Array.from({ length: n }, () => ({ terms, acceptedAt: 1n })) });
  assert.equal(answers.catalog(52), "52 entries");
  assert.equal(answers.catalog(1), "1 entry");
  assert.equal(answers.agreements(acc("reader", 0)), "reader has agreed to nothing yet");
  assert.equal(answers.agreements(acc("reader", 2)), "reader has agreed to CC BY-SA 4.0", "each licence once");
  assert.equal(answers.agreements(acc("", 0)), "no user named");
  assert.deepEqual([0, 1, 4].map(answers.capabilities), ["serving no model", "serving 1 model", "serving 4 models"]);
  assert.equal(answers.sample(foundIn(builtIn())), "3 sentences, 3 places, 2 dates, 1 amount of money");
  assert.equal(answers.recorded("reader"), "recorded for reader");
  assert.equal(answers.installed(11, 30981519n), "11 messages, 30,981,519 bytes verified");
  assert.deepEqual([answers.folder(true), answers.folder(false)], ["found its folder", "has no folder for it"]);
  assert.equal(answers.loaded("m", { cpu: true, name: "Some Processor" }), "serves as m on the CPU");
  assert.equal(answers.loaded("m", { cpu: false, name: "Some Graphics Card" }), "serves as m on Some Graphics Card");
  assert.equal(answers.loaded("m", null), "serves as m");
  assert.equal(answers.vectors(4, 256), "4 vectors of 256 numbers");
  assert.equal(answers.words(42, "pos"), "42 words, each with a tag");
  assert.equal(answers.words(42, "dependencies"), "42 words, each with the word it depends on");
  assert.equal(answers.words(1, "lemmas"), "1 word, each with a lemma");
  assert.deepEqual([0, 1, 4].map(logSummary), ["What the page sent: 0 calls", "What the page sent: 1 call", "What the page sent: 4 calls"]);
  assert.deepEqual([0.2, 12.4, 999.4, 999.6, 17_900, null].map(took), ["1 ms", "12 ms", "999 ms", "1.0 s", "17.9 s", ""]);
});

test("a path and an address are cut after a slash, and nowhere else", () => {
  assert.deepEqual(pathParts("weights/model.safetensors"), ["weights/", "model.safetensors"]);
  assert.deepEqual(pathParts("manifest.json"), ["manifest.json"]);
  assert.deepEqual(pathParts("https://example.com/a/"), ["https://", "example.com/", "a/"]);
  for (const text of ["https://creativecommons.org/licenses/by-sa/4.0/legalcode", "", "/a//b"]) assert.equal(pathParts(text).join(""), text);
});

test("the name of a licence and a number with its unit are kept on one line", () => {
  /** The parts to keep on one line. */
  const kept = (text: string): string[] => wholeParts(text).filter((_, i) => i % 2);
  assert.deepEqual(kept("File 4 of 4, weights/model.safetensors, 559.0 MiB: requested 12 s ago."), ["559.0 MiB", "12 s"]);
  assert.deepEqual(kept("you agreed to CC BY-SA 4.0 on 23 December 2026 at 18:10"), ["CC BY-SA 4.0"]);
  assert.deepEqual(kept("It asks for CC BY-SA 3.0 US and CC BY 4.0."), ["CC BY-SA 3.0 US", "CC BY 4.0"]);
  assert.deepEqual(kept("The rules find 3 sentences in 4 files. 9.5 KiB"), ["9.5 KiB"]);
  for (const text of ["", "0 s", "CC BY 4.0", "no number", "1,024 KiB, 2 s, 3 GiB"]) assert.equal(wholeParts(text).join(""), text);
});

test("a label of the page that the lesson names is written there letter for letter", () => {
  const lesson = LESSON.replace(/\s+/g, " ");
  const install = buttonOf(one(POS), [], OPEN)?.label;
  const load = buttonOf(one(POS, { installed: true }), [], OPEN)?.label;
  const terms = buttonOf(one(DEPENDENCIES), [], OPEN)?.label;
  const states = [STATE_WORDS.waiting, STATE_WORDS.trying, STATE_WORDS.loaded, STATE_WORDS.installed];
  for (const label of [BUILT_IN, TITLES.embeddings, TITLES.dependencies, TITLES.lemmas, `${TITLES.pos}.`, install, load, terms, agreeLabel(one(DEPENDENCIES)), NOT_NOW, ...states, SERVING.replace(":", ""), KNOW, FROM, EVERY_WORD, LOG_TITLE]) assert.ok(lesson.includes(`**${label}**`), `the lesson has no **${label}**`);
});
