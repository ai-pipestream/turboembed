// The tape of `run roundtrip` and the file card of `run export`, from
// the real answers of lesson 10 (manual/graph/document-graph.md): the
// graph the first block keeps for the lesson's text, and the files the
// server made of it.

import { test } from "node:test";
import assert from "node:assert/strict";
import {
  changeOf,
  changeWords,
  compare,
  countLine,
  flipped,
  flipSays,
  lastPart,
  lensAt,
  lensOnChange,
  lensOnPiece,
  messageOf,
  pieceNear,
  pieceReads,
  REACH,
  savedLine,
  segmentReads,
  shortName,
  statusOf,
  story,
  tableRows,
  tapeOf,
  verdict,
  viewsSays,
  whereIs,
} from "../src/viz/tapestory.js";
import { fileNameOf, formatChoices, formatRows, formatsFor, layersIn, linesIn, noteOf, readCsv, readTsv, tableOf, textOf } from "../src/learn/runs/export.js";
import { walkGraph, type Part } from "../src/graphwire.js";
import { CSV, GRAPH, TSV } from "./graphfixture.js";

const tape = tapeOf(GRAPH);
const LAYERS = ["turbo:structure", "turbo:sentences", "turbo:tokens", "turbo:boundaries", "turbo:entities", "turbo:subwords", "turbo:chunks", "turbo:levels", "turbo:embeddings<turbo:chunks>"];
const REFUSED = {
  0: "document graph: malformed document graph: not a document graph (bad magic)",
  4: "document graph: document graph format 2, this build reads 3",
  100: "document graph import: the source bytes are not the source text's UTF-8 and no alignment is given",
};

test("the fixture is the lesson's graph: 11,591 bytes that start TGRF and version 3", () => {
  assert.equal(GRAPH.length, 11591);
  assert.deepEqual([...GRAPH.subarray(0, 16)], [0x54, 0x47, 0x52, 0x46, 0x03, 0x00, 0x7a, 0x01, 0x00, 0x00, 0x23, 0x20, 0x52, 0x6f, 0x75, 0x6e]);
});

/** The first part named `name` under `p`, depth first. */
function partNamed(p: Part, name: string): Part | undefined {
  for (const c of p.parts ?? []) {
    if (c.name === name) return c;
    const found = partNamed(c, name);
    if (found) return found;
  }
  return undefined;
}

// The fixture is the graph of the machine the lesson was written on: its last layer names
// that machine's processor, whose name is 37 bytes long, so the fixture is 11,591 bytes on
// any machine, and so is every number of these tests.
test("the fixture's processor name, in the last layer's header, is 37 bytes long, as the lesson says", () => {
  const layers = partNamed(walkGraph(GRAPH), "layers")?.parts ?? [];
  const last = layers[layers.length - 1];
  assert.equal(partNamed(last, "layer")?.value, "turbo:embeddings<turbo:chunks>");
  const device = partNamed(last, "device");
  assert.ok(device?.value, "the last layer names a device");
  assert.equal(new TextEncoder().encode(device?.value ?? "").length, 37);
  // Its bytes are the name and the four that give its length.
  assert.equal(device?.len, 37 + 4);
  // No other layer names one.
  assert.deepEqual(layers.slice(0, -1).map((l) => partNamed(l, "device")?.value ?? ""), Array(8).fill(""));
});

test("the sixteen parts have the sizes of the graph, each layer its header and its body", () => {
  assert.equal(tape.total, 11591);
  assert.deepEqual(
    tape.segments.map((s) => [s.name, s.at, s.len]),
    [
      ["magic", 0, 4],
      ["format version", 4, 2],
      ["source bytes", 6, 382],
      ["source text", 388, 382],
      ["source alignment", 770, 1],
      ["views", 771, 436],
      ["layer count", 1207, 4],
      ...LAYERS.map((id, i) => [id, [1211, 1566, 1838, 3204, 3449, 3974, 6132, 6577, 7010][i], [355, 272, 1366, 245, 525, 2158, 445, 433, 4581][i]]),
    ],
  );
  const layers = tape.segments.filter((s) => s.layer);
  assert.deepEqual(layers.map((s) => s.layer?.body.len), [192, 109, 1177, 49, 350, 1883, 220, 210, 4218]);
  assert.deepEqual(layers.map((s) => s.layer?.itemBytes), [187, 104, 1172, 44, 345, 1878, 215, 205, 4213]);
  assert.deepEqual(layers.map((s) => s.layer?.header.len), [163, 163, 189, 196, 175, 275, 225, 223, 363]);
  assert.deepEqual(layers.map((s) => s.layer?.items), [9, 8, 71, 8, 9, 87, 4, 7, 4]);
  // Each record is its header, then its body; the four bytes before the first count the layers.
  for (const s of layers) assert.equal(s.layer!.header.len + s.layer!.body.len, s.len);
  assert.deepEqual(tape.layerCount, { at: 1207, len: 4 });
  // The four bytes that count the layers are a part of their own, so the parts add up to the whole
  // and each starts where the one before it ends.
  assert.equal(tape.segments.reduce((n, s) => n + s.len, 0), 11591);
  tape.segments.forEach((s, k) => assert.equal(s.at, k ? tape.segments[k - 1].at + tape.segments[k - 1].len : 0, s.name));
  assert.deepEqual(tape.segments.find((s) => s.name === "layer count"), { name: "layer count", kind: "layer", hue: "soft", label: "", at: 1207, len: 4 });
  assert.deepEqual([tape.views, tape.layers, tape.textBytes], [1, 9, 378]);
  assert.deepEqual(tape.segments.map((s) => s.hue), ["soft", "soft", "3", "3", "3", "4", "soft", "0", "1", "0", "1", "0", "1", "0", "1", "0"]);
  assert.deepEqual(tape.segments.map((s) => s.label), ["TGRF", "version 3", "text", "", "", "views", "", "structure", "sentences", "tokens", "boundaries", "entities", "subwords", "chunks", "levels", "embeddings"]);
  // The walk: six parts, the count of the layers, then each layer's header and body.
  assert.equal(tape.pieces.length, 25);
  assert.deepEqual(tape.pieces.slice(5, 9).map((p) => p.name), ["the views", "the layer count", "the header of turbo:structure", "the body of turbo:structure"]);
  assert.equal(shortName("turbo:embeddings<turbo:chunks>"), "embeddings");
});

test("the table has a row per part, with where it starts, its bytes, its share and the bytes of a layer's annotations", () => {
  const rows = tableRows(tape);
  assert.equal(rows.length, 16);
  assert.deepEqual(rows[0], ["magic", "0", "4", "0.0%", ""]);
  assert.deepEqual(rows[2], ["source bytes", "6", "382", "3.3%", ""]);
  assert.deepEqual(rows[5], ["views", "771", "436", "3.8%", ""]);
  assert.deepEqual(rows[6], ["layer count", "1207", "4", "0.0%", ""]);
  assert.deepEqual(rows[9], ["turbo:tokens", "1838", "1,366", "11.8%", "1,172"]);
  assert.deepEqual(rows[10], ["turbo:boundaries", "3204", "245", "2.1%", "44"]);
  assert.deepEqual(rows[15], ["turbo:embeddings<turbo:chunks>", "7010", "4,581", "39.5%", "4,213"]);
  // The rows' bytes add up to the graph, and the layers' rows to what the frame says of them.
  const bytes = (r: string[]): number => Number(r[2].replaceAll(",", ""));
  assert.equal(rows.reduce((n, r) => n + bytes(r), 0), 11591);
  assert.equal(rows.slice(6).reduce((n, r) => n + bytes(r), 0), 10384);
});

test("the lens at rest shows bytes 0 to 16 and says what they are", () => {
  const l = lensAt(GRAPH, tape, 0);
  assert.equal(l.caption, "Bytes 0 to 16 of 11,591, enlarged.");
  assert.equal(l.cells.map((c) => c.hex).join(" "), "54 47 52 46 03 00 7a 01 00 00 23 20 52 6f 75 6e");
  assert.deepEqual(l.cells.map((c) => c.ch), ["T", "G", "R", "F", "", "", "z", "", "", "", "#", "\u2420", "R", "o", "u", "n"]);
  assert.deepEqual(l.brackets, [
    { from: 0, to: 4, label: "magic" },
    { from: 4, to: 6, label: "version 3" },
    { from: 6, to: 10, label: "a length of 378" },
    { from: 10, to: 16, label: "the text begins" },
  ]);
});

test("pointing at the body of turbo:boundaries moves the lens to its first sixteen bytes and reads it", () => {
  const body = tape.pieces.find((p) => p.name === "the body of turbo:boundaries")!;
  const l = lensOnPiece(GRAPH, tape, body);
  assert.equal(l.caption, "Bytes 3400 to 3416: the body of turbo:boundaries.");
  assert.deepEqual(l.brackets, [
    { from: 0, to: 1, label: "a tag" },
    { from: 1, to: 5, label: "a length of 44" },
    { from: 5, to: 16, label: "annotations" },
  ]);
  assert.equal(pieceReads(tape, body), "The body of turbo:boundaries: bytes 3400 to 3449, 49 bytes, 0.4% of the graph.");
  assert.equal(segmentReads(tape, 6), "The layer count: bytes 1207 to 1211, 4 bytes, 0.0% of the graph.");
  assert.equal(segmentReads(tape, 10), "The layer turbo:boundaries: bytes 3204 to 3449, 245 bytes, 2.1% of the graph.");
  assert.equal(segmentReads(tape, 0), "The magic: bytes 0 to 4, 4 bytes, 0.0% of the graph.");
  // The last bytes are shown from sixteen before the end.
  assert.equal(lensAt(GRAPH, tape, 11590).from, 11575);
});

test("a change at 0, 4, 100 and 9000: the lens on it, what it was and is, and the part it is in", () => {
  const cases: [number, number, string, [string, string]][] = [
    [0, 0, "the magic", ["was 54 T", "now 55 U"]],
    [4, 0, "the format version", ["was 03", "now 02"]],
    [100, 92, "the source bytes", ["was 73 s", "now 72 r"]],
    [9000, 8992, "the body of turbo:embeddings<turbo:chunks>", ["was 88", "now 89"]],
  ];
  for (const [at, from, where, words] of cases) {
    const before = GRAPH.slice();
    const sent = flipped(GRAPH, at);
    assert.equal(sent[at], GRAPH[at] ^ 1);
    assert.deepEqual(GRAPH, before, "the saved graph is not changed");
    const l = lensOnChange(sent, tape, at);
    assert.equal(l.from, from, `lens for ${at}`);
    assert.equal(l.caption, `Bytes ${from} to ${from + 16} of 11,591, enlarged: byte ${at} is outlined.`);
    assert.equal(whereIs(tape, at), where);
    assert.deepEqual(changeWords(GRAPH[at], sent[at]), words, `the words over byte ${at}`);
  }
  assert.equal(whereIs(tape, 1208), "the layer count");
  assert.equal(lensOnChange(flipped(GRAPH, 100), tape, 100).cells.map((c) => c.ch).join(""), "ith\u2420one\u2420rervant\u2420");
});

test("Show the call says which bit of which byte the block flips before it sends", () => {
  assert.equal(flipSays(100, GRAPH[100]), "Before it sends the graph, the block flips the lowest bit of byte 100: 73 s becomes 72 r.");
  assert.equal(flipSays(0, GRAPH[0]), "Before it sends the graph, the block flips the lowest bit of byte 0: 54 T becomes 55 U.");
  assert.equal(flipSays(4, GRAPH[4]), "Before it sends the graph, the block flips the lowest bit of byte 4: 03 becomes 02.");
  assert.equal(flipSays(9000, GRAPH[9000]), "Before it sends the graph, the block flips the lowest bit of byte 9000: 88 becomes 89.");
});

test("a finger's press takes the part under it, or the nearest within 16 px, or none", () => {
  assert.equal(REACH, 16);
  const W = 390;
  const x = (b: number): number => (b / tape.total) * W;
  const at = (name: string): number => tape.pieces.findIndex((p) => p.name === name);
  // Under the press: the body of the vectors, the widest piece.
  const body = at("the body of turbo:embeddings<turbo:chunks>");
  const p = tape.pieces[body];
  assert.equal(pieceNear(tape, W, (x(p.at) + x(p.at + p.len)) / 2), body);
  // The magic is 4 bytes, under one pixel at 390 px: a press 10 px to its left on the page still takes the first piece, and one past the strip's end the last.
  assert.equal(pieceNear(tape, W, -10), 0);
  assert.equal(pieceNear(tape, W, W + 16), tape.pieces.length - 1);
  // Further than 16 px from every piece: none.
  assert.equal(pieceNear(tape, W, -16.5), null);
  assert.equal(pieceNear(tape, W, W + 17), null);
  // A shorter reach is kept to.
  assert.equal(pieceNear(tape, W, -5, 4), null);
});

test("Change byte takes a whole number from 0 to the graph's length minus 1, and nothing else", () => {
  assert.equal(changeOf(undefined, 11591), null);
  assert.equal(changeOf("  ", 11591), null);
  assert.equal(changeOf("0", 11591), 0);
  assert.equal(changeOf(" 9000 ", 11591), 9000);
  assert.equal(changeOf("11590", 11591), 11590);
  for (const bad of ["x", "-1", "11591", "99999", "1.5", "1e3", "0x10", "١٠٠"]) assert.throws(() => changeOf(bad, 11591), { message: "Change byte must be a whole number from 0 to 11590." });
});

test("with no change, the nine frames say what the design says", () => {
  const s = story(GRAPH, { change: null, refused: null, back: GRAPH.slice() });
  assert.deepEqual(
    s.frames.map((f) => [f.id, f.says]),
    [
      ["bytes", "The graph as bytes: 11,591 of them, drawn to scale."],
      ["head", "It starts with the letters TGRF and the version of the format, 3."],
      ["source", "Then the text as it was sent, 378 bytes. A graph always carries its text."],
      ["views", "Then the views: 1, the text as sent."],
      ["layers", "The other 10,384 bytes are the 9 layers. Each has a header that says who wrote it, and a body with its annotations, drawn darker."],
      ["largest", "The largest is turbo:embeddings<turbo:chunks>: 4,581 bytes for 4 annotations."],
      ["sent", "The block sent all 11,591 bytes to the server."],
      ["back", "The server read them, built the document again and wrote it out: 11,591 bytes came back."],
      ["same", "Compared one by one, every byte is the same as the byte that was sent."],
    ],
  );
  // Each frame lights what it names, and the lens follows: the source frame shows where the text can be read.
  assert.deepEqual(s.frames[1].lit, [0, 1]);
  assert.deepEqual(s.frames[2].lit, [2, 3, 4]);
  assert.deepEqual(s.frames[3].lit, [5]);
  // The layers frame lights the count and every header and body: the 10,384 bytes it names.
  assert.deepEqual(s.frames[4].lit, Array.from({ length: 19 }, (_, i) => 6 + i));
  assert.equal(s.frames[4].lit.reduce((n, i) => n + s.tape.pieces[i].len, 0), 10384);
  assert.deepEqual(s.frames[5].lit, [23, 24]);
  assert.deepEqual(s.frames.map((f) => f.lens), [0, 0, 6, 771, 1207, 7010, 0, 0, 0]);
  assert.deepEqual(s.frames.map((f) => f.back), [false, false, false, false, false, false, false, true, true]);
  assert.equal(s.frames[8].compared, true);
  assert.equal(s.savedLine, "");
  assert.equal(statusOf(s), "11,591 bytes sent, 11,591 came back: every byte is the same.");
});

test("a refused change ends on the server's reason, and draws no second strip", () => {
  const says: Record<number, [string, string]> = {
    0: ["The block flipped one bit of byte 0, in the magic, and sent all 11,591 bytes.", "The server refused the graph and sent nothing back: not a document graph (bad magic)."],
    4: ["The block flipped one bit of byte 4, in the format version, and sent all 11,591 bytes.", "The server refused the graph and sent nothing back: document graph format 2, this build reads 3."],
    100: ["The block flipped one bit of byte 100, in the source bytes, and sent all 11,591 bytes.", "The server refused the graph and sent nothing back: the source bytes are not the source text's UTF-8 and no alignment is given."],
  };
  for (const [at, message] of Object.entries(REFUSED)) {
    const raw = `TURBO_E_INVALID_ARGUMENT: ${message}`;
    assert.equal(messageOf(raw), message);
    const s = story(GRAPH, { change: Number(at), refused: messageOf(raw), back: null });
    assert.equal(s.frames.length, 8);
    assert.deepEqual(s.frames.slice(6).map((f) => f.says), says[Number(at)]);
    assert.equal(s.frames[7].change, true);
    assert.equal(s.comparison, null);
    assert.equal(statusOf(s), "The server refused the graph.");
  }
  assert.equal(lastPart("a: b: c (d)"), "c (d)");
  assert.equal(lastPart("no colon"), "no colon");
});

test("an accepted change is still in the bytes that came back", () => {
  const sent = flipped(GRAPH, 9000);
  const s = story(GRAPH, { change: 9000, refused: null, back: sent.slice() });
  assert.equal(s.frames[6].says, "The block flipped one bit of byte 9000, in the body of turbo:embeddings<turbo:chunks>, and sent all 11,591 bytes.");
  assert.equal(s.frames[8].says, "Compared one by one, every byte is the same as the byte that was sent. Your change is still in them.");
  assert.equal(s.savedLine, "1 byte differs from the graph the first block saved: byte 9000.");
  assert.deepEqual(s.frames.map((f) => f.lens).slice(6), [8992, 8992, 8992]);
  assert.equal(statusOf(s), "11,591 bytes sent, 11,591 came back: every byte is the same.");
});

test("the views sentence for one view and for three", () => {
  assert.equal(viewsSays(1), "Then the views: 1, the text as sent.");
  assert.equal(viewsSays(3), "Then the 3 views: the text as sent and 2 normalized copies of it.");
  assert.equal(viewsSays(2), "Then the 2 views: the text as sent and 1 normalized copy of it.");
});

test("the comparison: all the same, or stopped at the first byte that differs", () => {
  const same = compare(GRAPH, GRAPH.slice());
  assert.deepEqual(same, { total: 11591, compared: 11591, differs: null });
  assert.equal(countLine(same), "11,591 of 11,591 bytes compared");
  assert.equal(countLine(same, 4000), "4,000 of 11,591 bytes compared");
  assert.equal(verdict(same), "the same, byte for byte");
  const other = compare(GRAPH, flipped(GRAPH, 3300));
  assert.deepEqual(other, { total: 11591, compared: 3301, differs: 3300 });
  assert.equal(verdict(other), "byte 3300 differs");
  assert.deepEqual(compare(GRAPH, GRAPH.subarray(0, 100)), { total: 11591, compared: 101, differs: 100 });
  assert.equal(savedLine(GRAPH, GRAPH), "Every byte is the same as in the graph the first block saved.");
  const s = story(GRAPH, { change: null, refused: null, back: flipped(GRAPH, 3300) });
  assert.equal(s.frames[8].says, "Compared one by one, byte 3300 differs from the byte that was sent.");
  assert.equal(statusOf(s), "11,591 bytes sent, 11,591 came back: byte 3300 differs.");
});

// ---------------------------------------------------------------- run export

test("the exported file is named after the graph, with the format's extension", () => {
  assert.equal(fileNameOf("journey.graph", "tsv"), "journey.tsv");
  assert.equal(fileNameOf("journey", "tsv"), "journey.tsv");
  assert.equal(fileNameOf("journey.graph", ".md"), "journey.md");
  assert.equal(fileNameOf("my.journey.graph", "ann"), "my.journey.ann");
  assert.equal(fileNameOf(".graph", "csv"), ".graph.csv");
});

test("the note says the file's name, its bytes, its lines and its media type", () => {
  const text = textOf(TSV);
  assert.equal(TSV.length, 2183);
  assert.equal(linesIn(text), 72);
  assert.equal(noteOf("journey.tsv", TSV.length, linesIn(text), "text/tab-separated-values; charset=utf-8"), "journey.tsv: 2,183 bytes, 72 lines, text/tab-separated-values; charset=utf-8.");
  assert.equal(linesIn("a\nb"), 2);
  assert.equal(linesIn(""), 0);
  assert.equal(noteOf("a.md", 1, 1, "text/markdown"), "a.md: 1 byte, 1 line, text/markdown.");
  assert.equal(textOf(new Uint8Array([0x57, 0x00, 0x0a, 0x09, 0x1b])), "W\u00b7\n\t\u00b7");
});

test("the csv reader reads quoted fields, doubled quotes, commas and line breaks in a field, and CRLF", () => {
  assert.deepEqual(readCsv('a,b,c\r\n1,"x, y","say ""hi"""\r\n"two\r\nlines",,\r\n'), [
    ["a", "b", "c"],
    ["1", "x, y", 'say "hi"'],
    ["two\r\nlines", "", ""],
  ]);
  assert.deepEqual(readCsv("a,b\nc,d"), [
    ["a", "b"],
    ["c", "d"],
  ]);
  assert.deepEqual(readCsv('""'), [[""]]);
  assert.deepEqual(readCsv(""), []);
  const rows = readCsv(textOf(CSV));
  assert.equal(rows.length, 72);
  assert.deepEqual(rows[0], ["sentence", "token", "start", "end", "text", "pos", "lemma", "stem", "entity", "stopword"]);
  assert.deepEqual(rows[11], ["1", "10", "56", "62", "London", "", "", "", "B-location", "false"]);
  assert.deepEqual(tableOf("csv", textOf(CSV)), rows);
});

test("the tsv table of the lesson's graph: a line of heads, then 71 words; token 10 is London, a location", () => {
  const rows = readTsv(textOf(TSV));
  assert.equal(rows.length, 72);
  assert.deepEqual(rows[0], ["sentence", "token", "start", "end", "text", "pos", "lemma", "stem", "entity", "stopword"]);
  assert.deepEqual(rows[1], ["0", "0", "2", "7", "Round", "", "", "", "O", "false"]);
  assert.deepEqual(rows[11], ["1", "10", "56", "62", "London", "", "", "", "B-location", "false"]);
  // pos, lemma and stem are empty on every line.
  for (const r of rows.slice(1)) assert.deepEqual([r.length, r[5], r[6], r[7]], [10, "", "", ""]);
  assert.deepEqual(rows.slice(1).filter((r) => r[8] !== "O").map((r) => r[4]), ["London", "Brindisi", "Suez", "Bombay", "Calcutta", "Hong", "Kong", "Yokohama", "San", "Francisco", "New", "York"]);
  assert.deepEqual(tableOf("tsv", textOf(TSV)), rows);
  assert.equal(tableOf("markdown", "# a"), null);
});

test("the Format choices are the block's own first, then the server's others, each with its display name", () => {
  const f = (formatId: string, displayName: string, fileExtension: string, requiredLayers: string[] = []) => ({ formatId, displayName, fileExtension, requiredLayers, description: `${formatId} file`, mediaType: "", binary: false, lossless: false }) as unknown as Parameters<typeof formatRows>[0][number];
  const listed = [f("brat", "Brat Standoff (.ann)", "ann"), f("tsv", "Token TSV Table", "tsv", ["turbo:tokens"])];
  assert.deepEqual(formatChoices(listed, "tsv"), [
    { value: "tsv", label: "tsv: Token TSV Table" },
    { value: "brat", label: "brat: Brat Standoff (.ann)" },
  ]);
  assert.deepEqual(formatChoices(null, "tsv"), [{ value: "tsv", label: "tsv" }]);
  assert.deepEqual(formatRows(listed), [
    ["brat", "Brat Standoff (.ann)", ".ann", "", "brat file"],
    ["tsv", "Token TSV Table", ".tsv", "turbo:tokens", "tsv file"],
  ]);
});

test("a graph can be written to the formats whose layers it has", () => {
  assert.deepEqual([...(layersIn(GRAPH) ?? [])], LAYERS);
  const [brat, tsv, concepts, both] = [[], ["turbo:tokens"], ["turbo:concepts"], ["turbo:tokens", "turbo:concepts"]].map((requiredLayers) => ({ requiredLayers }));
  assert.deepEqual(formatsFor([brat, tsv, concepts, both], layersIn(GRAPH)), [brat, tsv]);
  // Before there is a graph, and for bytes that are none, every format stays.
  assert.deepEqual(formatsFor([brat, tsv, concepts, both], null), [brat, tsv, concepts, both]);
  assert.equal(layersIn(new Uint8Array([1, 2, 3])), null);
});

test("a layer whose step failed is not there for a format", () => {
  const layers = walkGraph(GRAPH).parts?.find((p) => p.name === "layers")?.parts ?? [];
  const at = layers[2].parts?.find((p) => p.name === "status")?.at ?? -1;
  assert.equal(GRAPH[at], 0);
  // The status of the tokens, from complete (0) to skipped (1) for a reason of no characters.
  const skipped = new Uint8Array([...GRAPH.subarray(0, at), 1, 0, 0, 0, 0, ...GRAPH.subarray(at + 1)]);
  assert.deepEqual([...(layersIn(skipped) ?? [])], LAYERS.filter((l) => l !== "turbo:tokens"));
});
