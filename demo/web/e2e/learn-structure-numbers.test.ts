// The numbers of the lesson "Document structure", on the real model it
// names: this file's stack serves potion-base-8M from the folder
// TURBO_E2E_LESSON_BUNDLES names. What the lesson says and its tables
// are read from its Markdown. Each number is worked out here a second
// time, from the blocks, the segments and the vectors the server answers
// with and with this file's own arithmetic, and then read from the page
// and from what the two programs print. Without the folder these tests
// are skipped.

import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { test } from "node:test";
import type { Locator, Page } from "playwright";
import { boxes, htmlTable, lineBoxes, run, shownCommand, typedCommand } from "./lesson-page.js";
import { cut, direct, LESSON, noteOf, onLesson, PAGE, ranking, SHIRTS, stackFor, WAY, wayTo, type Block, type Blocks, type Direct } from "./structure-page.js";

// A folder of the real bundles the lessons name, each under its model's name.
const BUNDLES = process.env.TURBO_E2E_LESSON_BUNDLES ?? "";
const BIN = process.env.TURBO_E2E_BIN ?? "";
const DEVICE = process.env.TURBO_E2E_DEVICE ?? "0";
const MODELS = [`bundle=${BUNDLES}/potion-base-8M,device=${DEVICE},sessions=2`];
const DESK = { width: 1280, height: 900, reducedMotion: "reduce" } as const;
const says = LESSON.says;
const QUERY = (LESSON.runs[1].lines.get("query") ?? [])[0];

const lesson = async (body: (page: Page, blocks: Blocks, ask: Direct) => Promise<void>): Promise<void> => {
  const stack = await stackFor(MODELS);
  await onLesson(stack.url, DESK, (page, blocks) => body(page, blocks, direct(stack.url)));
};
const server = async (): Promise<Direct> => direct((await stackFor(MODELS)).url);

const grouped = (n: number): string => String(n).replace(/\B(?=(\d{3})+$)/g, ",");
const f3 = (v: number): string => v.toFixed(3);
const oneLine = (s: string): string => s.replace(/\s+/g, " ").trim();

function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let [dot, aa, bb] = [0, 0, 0];
  for (let d = 0; d < a.length; d++) [dot, aa, bb] = [dot + a[d] * b[d], aa + a[d] * a[d], bb + b[d] * b[d]];
  return dot / Math.sqrt(aa * bb);
}

/** A passage of a page: its text, and the text that is sent for it in its context. */
interface Passage {
  alone: string;
  within: string;
}

/** The paragraphs of a page and the rows of its tables below the header, each with the headings it is under, the items it is in and, for a row, the names of its columns. */
function passagesOf(text: string, blocks: readonly Block[]): Passage[] {
  const words = (i: number): string => oneLine(cut(text, blocks[i].start, blocks[i].end)).replace(/^#+ /, "");
  const inside = (i: number, kind: string): number[] => blocks.flatMap((b, k) => (b.parent === i && b.kind === kind ? [k] : []));
  return blocks.flatMap((b, i): Passage[] => {
    const around = wayTo(blocks, i).slice(0, -1).flatMap((p) => (blocks[p].kind === "section" ? [words(inside(p, "heading")[0])] : blocks[p].kind === "list_item" ? [words(inside(p, "paragraph")[0])] : []));
    if (b.kind === "paragraph") return [{ alone: words(i), within: [...around.filter((a) => a !== words(i)), words(i)].join(" > ") }];
    if (b.kind !== "table_row") return [];
    const rows = inside(b.parent ?? -1, "table_row");
    if (rows[0] === i) return [];
    const [names, cells] = [rows[0], i].map((row) => inside(row, "table_cell").map(words));
    return [{ alone: words(i), within: [...around, names.map((n, k) => `${n}: ${cells[k]}`).join(", ")].join(" > ") }];
  });
}

/** Both rankings of a page's passages for a question: each passage's cosine and place, by itself and in its context. */
async function ranked(ask: Direct, text: string, query: string): Promise<(Passage & { by: [place: number, cosine: number]; in: [place: number, cosine: number] })[]> {
  const { blocks } = await ask.blocks(text);
  const passages = passagesOf(text, blocks);
  const [asked, ...rest] = await ask.vectors([query, ...passages.map((p) => p.alone), ...passages.map((p) => p.within)]);
  const scores = rest.map((v) => cosine(asked, v));
  const place = (all: number[], i: number): number => 1 + all.filter((v) => v > all[i]).length;
  const [alone, within] = [scores.slice(0, passages.length), scores.slice(passages.length)];
  return passages.map((p, i) => ({ ...p, by: [place(alone, i), alone[i]], in: [place(within, i), within[i]] }));
}

/** The row of the table under the second picture for the passage `text`: its place and cosine by itself, then in context. */
async function shown(context: Locator, text: string): Promise<string[]> {
  const row = (await htmlTable(context.locator(".cx-table"))).find((r) => r[0] === text);
  if (!row) throw new Error(`the table has no passage "${text}"`);
  return row.slice(2);
}

const ordinal = (n: number): string => `${n}${n % 10 === 1 && n !== 11 ? "st" : n % 10 === 2 && n !== 12 ? "nd" : n % 10 === 3 && n !== 13 ? "rd" : "th"}`;

test("what the lesson says of the page, of the block with the shirts and of the path to it", { skip: !BUNDLES }, async () => {
  const { blocks } = await (await server()).blocks(PAGE);
  says("The table under that line has all 56 blocks.");
  assert.equal(blocks.length, 56);
  says("On this page every block has one except block 0, the section of the first heading, which is the whole page.");
  assert.deepEqual(blocks.flatMap((b, i) => (b.parent === undefined ? [[i, b.kind, b.start, b.end]] : [])), [[0, "section", 0, new TextEncoder().encode(PAGE).length]]);
  // The parent is the smallest block around a block, and two blocks are one inside the other or apart.
  for (const [i, b] of blocks.entries()) {
    const around = blocks.flatMap((a, k) => (k !== i && a.start <= b.start && b.end <= a.end && !(a.start === b.start && a.end === b.end && k > i) ? [k] : []));
    const least = Math.min(...around.map((k) => blocks[k].end - blocks[k].start));
    assert.deepEqual(b.parent, around.filter((k) => blocks[k].end - blocks[k].start === least).at(-1), `the parent of block ${i}`);
    for (const a of blocks) assert.ok(a.end <= b.start || b.end <= a.start || (a.start <= b.start && b.end <= a.end) || (b.start <= a.start && a.end <= b.end));
  }
  assert.ok(LESSON.captions[0].includes("comes apart into 56 blocks"));
  says("This is what they say about `two shirts`, which is block 49. The first block is number 0.");
  const shirts = blocks[SHIRTS];
  assert.equal(cut(PAGE, shirts.start, shirts.end), "two shirts");
  assert.deepEqual(LESSON.table("What the server sends back").map((r) => r.slice(0, 2)), [["`kind`", `\`${shirts.kind}\``], ["`parent_index`", String(shirts.parent)], ["`depth`", String(shirts.depth)]]);
  const points = (bytes: number): number => [...cut(PAGE, 0, bytes)].length;
  says(`With the annotation comes the block's place in the text: it starts at byte ${shirts.start} and ends before byte ${shirts.end}. These are bytes, and \`£\` takes two of them. A Python program would ask the server for code points, and gets ${points(shirts.start)} and ${points(shirts.end)}.`);
  assert.equal(new TextEncoder().encode("£").length, 2);
  says(`For block 49 the path is ${WAY.join(", ")}: the section of the page's title, the section \`The luggage\`, the list, the item with the carpet bag, the list in that item, the item with the shirts and the paragraph in it. At the end of the picture, these seven cards have a thick outline.`);
  assert.equal(WAY.length, 7);
  assert.deepEqual(wayTo(blocks, SHIRTS), WAY);
  assert.deepEqual(WAY.map((b) => blocks[b].kind), ["section", "section", "list", "list_item", "list", "list_item", "paragraph"]);

  says("Block 33 is the number of days from Yokohama to San Francisco, and its text is `22`, without the bars and the spaces around it.");
  const row = blocks[33].parent ?? -1;
  assert.deepEqual([blocks[33].kind, cut(PAGE, blocks[33].start, blocks[33].end), oneLine(cut(PAGE, blocks[row].start, blocks[row].end))], ["table_cell", "22", "| Yokohama | San Francisco | 22 |"]);
  says("A list item keeps its dash, and the paragraph in the item starts after it.");
  assert.equal(cut(PAGE, blocks[48].start, blocks[48].end), "- two shirts");
  says("The line of dashes in the table belongs to the table, but to none of its rows.");
  const dashes = new TextEncoder().encode(PAGE.slice(0, PAGE.indexOf("|--"))).length;
  assert.deepEqual(blocks.flatMap((b) => (b.start <= dashes && dashes < b.end ? [b.kind] : [])), ["section", "section", "table"]);
  says("There are 16 kinds of block, and this page has eight of them.");
  assert.equal(new Set(blocks.map((b) => b.kind)).size, 8);
});

test("the kinds this page does not have are read as the lesson says", { skip: !BUNDLES }, async () => {
  const ask = await server();
  says("Quotes, code, HTML and footnotes are four more, and a list with blank lines between its items, or inside one of them, is a `loose_list`.");
  const kinds = async (text: string): Promise<string[]> => [...new Set((await ask.blocks(text)).blocks.map((b) => b.kind))];
  assert.ok((await kinds("> said Fogg")).includes("quote"));
  assert.ok((await kinds("```\n22\n```")).includes("code"));
  assert.ok((await kinds("<div>\n22\n</div>")).includes("html"));
  assert.ok((await kinds("Fogg[^1]\n\n[^1]: a member of the Reform Club")).includes("footnote"));
  for (const loose of ["- two shirts\n\n- a coat", "- two shirts\n\n  of wool\n- a coat"]) assert.ok((await kinds(loose)).includes("loose_list"), loose);
  says("The other three are `caption`, `page_header` and `page_footer`.");
  says("It keeps a link definition, such as `[regex]: https://docs.rs/regex`, as a paragraph. A README can have many of them, and the second block ranks them as passages.");
  assert.deepEqual(await kinds("[regex]: https://docs.rs/regex"), ["paragraph"]);
  says("It reads a line like `Stake: £20,000` as a paragraph, not as a key and its value.");
  assert.deepEqual(await kinds("Stake: £20,000"), ["paragraph"]);
  says("the next heading of the same level or a higher one. (`##` is level 2, and `#`, level 1, is higher.)");
  const { blocks } = await ask.blocks("# A\n\n## B\n\n### C\n\n## D\n\n# E");
  assert.deepEqual(blocks.filter((b) => b.kind === "section").map((b) => [b.depth, b.parent]), [[1, undefined], [2, 0], [3, 2], [2, 0], [1, undefined]]);
  says("A page with two `#` headings, or with text before its first heading, has several blocks without a parent.");
  for (const text of ["# A\n\n# B", "Fogg\n\n# A"]) assert.equal((await ask.blocks(text)).blocks.filter((b) => b.parent === undefined).length, 2, text);
});

test("the depth of a block is what the lesson's table says of it", { skip: !BUNDLES }, async () => {
  assert.equal(LESSON.table("What the server sends back")[2][2], "for a heading or a section, its level. For a list or a list item, how many lists deep it is, and for a quote, how many quotes deep. For everything else, 0.");
  const text = "# A\n\n## B\n\n- one\n  - two\n    - three\n\n> said\n>\n> > Fogg\n\n| a |\n|---|\n| 1 |\n\n```\n22\n```";
  const { blocks } = await (await server()).blocks(text);
  const lists = ["list", "loose_list"];
  for (const [i, b] of blocks.entries()) {
    const around = wayTo(blocks, i).map((k) => blocks[k].kind);
    const want =
      b.kind === "section" || b.kind === "heading"
        ? /^#+/.exec(cut(text, b.start, b.end))?.[0].length
        : [...lists, "list_item"].includes(b.kind)
          ? around.filter((k) => lists.includes(k)).length
          : b.kind === "quote"
            ? around.filter((k) => k === "quote").length
            : 0;
    assert.equal(b.depth, want, `block ${i}, a ${b.kind}`);
  }
  assert.deepEqual([...new Set(blocks.map((b) => b.depth))].sort(), [0, 1, 2, 3]);
});

test("where the passages come by themselves and in their context, in the lesson, on the page and worked out here", { skip: !BUNDLES }, async () => {
  await lesson(async (_page, { blocks, context }, ask) => {
    const all = await ranked(ask, PAGE, QUERY);
    says("Take every paragraph of the page as a passage, and every row of its table below the header: 14 passages.");
    assert.equal(all.length, 14);
    await run(blocks);
    await run(context);
    const f = (at: [number, number]): string[] => [String(at[0]), f3(at[1])];
    for (const p of all) assert.deepEqual(await shown(context, p.alone), [...f(p.by), ...f(p.in)], p.alone);

    const by = (p: (typeof all)[number]): string[] => [`\`${p.alone}\``, `${ordinal(p.by[0])}, ${f3(p.by[1])}`, `${ordinal(p.in[0])}, ${f3(p.in[1])}`];
    const order = [...all].sort((a, b) => a.in[0] - b.in[0]);
    says("These are the first five passages of the second ranking, each with its place and its cosine in both:");
    assert.deepEqual(LESSON.table("Help a search find the line"), order.slice(0, 5).map(by));
    says("The page lists four things that are in the bag, each on a line of its own. When every passage is embedded by itself, those four lines come last, from 11th to 14th place.");
    const [bag, ...things] = PAGE.slice(PAGE.indexOf("- Mr. Fogg's")).split("\n").map((l) => l.replace(/^ *- /, ""));
    assert.equal(things.length, 4);
    assert.deepEqual(all.filter((p) => things.includes(p.alone)).map((p) => p.by[0]).sort(), [11, 12, 13, 14]);
    assert.ok(LESSON.captions[1].endsWith('the line "two shirts" goes from 12th place to 2nd.'));
    says("The model now gets this for `two shirts`: `Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts`");
    assert.equal(order[1].within, "Around the World in Eighty Days > The luggage > Mr. Fogg's carpet bag > two shirts");
    says("A search that returns the first five passages now has the whole answer. Before, it had the bag and nothing that is in it.");
    assert.deepEqual(order.slice(0, 5).map((p) => p.alone).sort(), [bag, ...things].sort());
    const before = [...all].sort((a, b) => a.by[0] - b.by[0]).slice(0, 5).map((p) => p.alone);
    assert.deepEqual(before.filter((t) => [bag, ...things].includes(t)), [bag]);
    says("`| Yokohama | San Francisco | 22 |` is sent as `From: Yokohama, To: San Francisco, Days: 22`, after the two headings.");
    assert.equal(all.find((p) => p.alone.includes("Yokohama | San"))?.within, "Around the World in Eighty Days > The route > From: Yokohama, To: San Francisco, Days: 22");
  });
});

test("a question about the shirts themselves finds them first without the context, and third with it", { skip: !BUNDLES }, async () => {
  await lesson(async (_page, { blocks, context }, ask) => {
    const asked = "What clothes do I need for a trip around the world?";
    says(`Type \`${asked}\` into the second block and click **Run**. By itself, \`two shirts\` comes first, with a cosine of 0.262. In context its cosine goes up to 0.388, and still it only comes 3rd. The rows of the table are about nothing but the trip, and now that each of them says so, two of them come first.`);
    const all = await ranked(ask, PAGE, asked);
    const shirts = all.find((p) => p.alone === "two shirts");
    assert.deepEqual([shirts?.by.map((v) => Number(f3(v))), shirts?.in.map((v) => Number(f3(v)))], [[1, 0.262], [3, 0.388]]);
    const first = [...all].sort((a, b) => a.in[0] - b.in[0]).slice(0, 2);
    assert.ok(first.every((p) => p.alone.startsWith("| ")), first.map((p) => p.alone).join(", "));
    await run(blocks);
    await lineBoxes(context).fill(asked);
    await run(context);
    assert.deepEqual(await shown(context, "two shirts"), ["1", "0.262", "3", "0.388"]);
  });
});

test("the model reads 512 tokens, and the server drops the rest without an error", { skip: !BUNDLES }, async () => {
  says("`potion-base-8M` takes 512, and the server drops the rest without an error. With the context in front, it's the end of the passage that is lost.");
  const [long, short] = ["trip ".repeat(600), "trip ".repeat(100)];
  const [a, b, c, d] = await (await server()).vectors([`${long}shirts`, `${long}banknotes`, `${short}shirts`, `${short}banknotes`]);
  assert.deepEqual([...a], [...b], "what comes after 600 words is not in the vector");
  assert.ok(cosine(c, d) < 0.9999, "what comes after 100 words is");
});

test("without the page's title the shirts come closer to the question", { skip: !BUNDLES }, async () => {
  await lesson(async (_page, { blocks, context }, ask) => {
    says("Delete the first line of the page, `# Around the World in Eighty Days`, and run both blocks again with the first question: `two shirts` goes from 0.677 up to 0.787.");
    const [title, ...rest] = PAGE.split("\n");
    assert.equal(title, "# Around the World in Eighty Days");
    const without = rest.join("\n");
    const of = async (text: string): Promise<string> => f3((await ranked(ask, text, QUERY)).find((p) => p.alone === "two shirts")?.in[1] ?? NaN);
    assert.deepEqual([await of(PAGE), await of(without)], ["0.677", "0.787"]);
    await boxes(blocks).fill(without);
    await run(blocks);
    await run(context);
    assert.equal((await shown(context, "two shirts"))[3], "0.787");
  });
});

test("under a heading of level 3 the luggage becomes a part of the route", { skip: !BUNDLES }, async () => {
  await lesson(async (_page, { blocks, context }, ask) => {
    says("Change `## The luggage` to `### The luggage` and run both blocks. Level 3 is lower than level 2, so the luggage becomes a part of `The route`, and `two shirts` gets that heading in front of it as well. Its cosine goes down to 0.639, and it still comes 2nd.");
    const lower = PAGE.replace("## The luggage", "### The luggage");
    const shirts = (await ranked(ask, lower, QUERY)).find((p) => p.alone === "two shirts");
    assert.deepEqual(shirts?.in.map((v) => Number(f3(v))), [2, 0.639]);
    await boxes(blocks).fill(lower);
    await run(blocks);
    await run(context);
    assert.deepEqual((await shown(context, "two shirts")).slice(2), ["2", "0.639"]);
    const row = (await htmlTable(context.locator(".cx-table"))).find((r) => r[0] === "two shirts");
    assert.equal(row?.[1], "Around the World in Eighty Days > The route > The luggage > Mr. Fogg's carpet bag");
    const drawn = (await ranking(context)).find((r) => r !== "gap" && r.text === "two shirts");
    if (!drawn || drawn === "gap") throw new Error("the list does not have the shirts");
    assert.equal(drawn.around, "Around the World in Eighty Days > The route > The luggage > Mr. Fogg's carpet bag > ");
  });
});

test("the graph's size and the segment of the line, as the second call answers", { skip: !BUNDLES }, async () => {
  await lesson(async (_page, { blocks }, ask) => {
    const { graph, blocks: all } = await ask.blocks(PAGE);
    says(`The second one sent only those ${grouped(graph.length)} bytes, to a call that reads a saved graph and runs no step, \`InspectDocumentWindow\`.`);
    await run(blocks);
    assert.ok((await noteOf(blocks)).endsWith(`a document graph of ${grouped(graph.length)} bytes.`), await noteOf(blocks));
    const { segments, window } = await ask.window(graph);
    assert.equal(window?.text, PAGE);
    says("It returns the text in short segments, each with the blocks around it, the outermost first.");
    const line = segments.find((s) => s.start === all[SHIRTS].start && s.end === all[SHIRTS].end);
    if (!line) throw new Error("no segment has the words two shirts alone");
    const named = line.annotations.map((a) => `${a.label} ${a.item}`);
    says(`For the segment \`two shirts\` they are ${named.slice(0, -1).join(", ")} and ${named.at(-1)}. That is the path from above,`);
    assert.deepEqual(line.annotations.map((a) => a.item), WAY);
    says("(This call writes a kind as `ListItem`, where the annotation has `list_item`.)");
    assert.deepEqual([line.annotations[3].label, all[45].kind], ["ListItem", "list_item"]);
  });
});

test("the commands of the lesson, and those the blocks show, print what the lesson prints", { skip: !BUNDLES }, async () => {
  const stack = await stackFor(MODELS);
  const dir = mkdtempSync(`${tmpdir()}/lesson-`);
  /** A command with the graph's file in a folder of the test's own. */
  const here = (command: string): string => command.replace(/(--(?:save|graph) '?)([\w.]+)/, `$1${dir}/$2`);
  try {
    await lesson(async (_page, { blocks, context }) => {
      const [outline, table] = LESSON.fences("Optional: run it from a terminal", "text");
      const [first, second, own] = LESSON.fences("Optional: run it from a terminal", "sh").map((c) => c.trimEnd());
      says("The [blocks program](../examples/blocks.rs) prints all 56 blocks and writes the graph to a file:");
      for (const command of [first, await shownCommand(blocks)]) {
        const printed = await typedCommand(here(command), "blocks", stack.grpc, BIN);
        assert.ok(printed.startsWith(`${new TextEncoder().encode(PAGE).length} bytes, 56 blocks nested 7 deep, a graph of 3260 bytes\n\n`), printed);
        assert.ok(printed.includes(`\n${outline}`), printed);
        assert.equal(printed.split("\n").filter((l) => /^ *\d+ +\d+\.\.\d+ /.test(l)).length, 56);
      }
      for (const command of [second, await shownCommand(context)]) {
        const printed = await typedCommand(here(command), "context", stack.grpc, BIN);
        assert.ok(printed.startsWith(table), printed);
        says("After the table it prints the first three texts with their context, as they were sent.");
        assert.equal(printed.trimEnd().split("\n").slice(-3).every((l) => l.startsWith("Around the World in Eighty Days > The luggage > ")), true, printed);
      }
      says("This lesson is a Markdown page too:");
      assert.match(await typedCommand(here(own), "blocks", stack.grpc, BIN), /^\d+ bytes, \d{3} blocks nested \d deep, a graph of \d+ bytes\n/);
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("the lesson counts the CommonMark examples as the reference page does", () => {
  says("The blocks agree in 577 of its 652 examples. In 74 of the other 75 the difference is a link definition, which this step keeps as a paragraph.");
  const page = new TextDecoder().decode(readFileSync("docs/structure-conformance.md")).replace(/\s+/g, " ");
  for (const words of ["| All spec examples | 577 | 652 |", "The 75 remaining differences are 74 examples containing link reference"]) assert.ok(page.includes(words), words);
});
