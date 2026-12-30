// What `run blocks` tells: a page of Markdown comes apart into the
// blocks the server found in it, one level of the tree after another,
// and in the end the innermost block is lit with everything it is part
// of. Of a long page the picture has the start, and the story goes no
// deeper than the picture. Here are the frames, what the reading line
// says of a block, and the rows of the table; learn/pageview.ts draws
// them.

import { aKind, childrenOf, countsOf, kindWords, pathOf, short, textAt, textOf, titleOf, wordsOf, type Block, type Page } from "./blocktree.js";
import type { Layers } from "./pagelayers.js";
import { oneLine } from "./recallstory.js";
import { grouped } from "./scorestory.js";
import { code, say, type Sentence } from "./sentence.js";
import { counted } from "./streamstory.js";

export interface BlockFrame {
  says: Sentence;
  /** How many levels have come off the page. With none it is seen from the front. */
  level: number;
  /** The block that is lit with every block it is in, or null. */
  lit: number | null;
}

/** The most characters of a text that a sentence quotes. */
const QUOTED = 40;

/** What the first level is: the page's one section, or the blocks that are in no other. */
function outermost(page: Page): Sentence {
  const roots = childrenOf(page, null);
  const title = roots.length === 1 && roots[0].kind === "section" ? titleOf(page, roots[0]) : "";
  if (title) {
    // Lines that are in no block: front matter over the first heading, or a rule after the last paragraph.
    const more = [textAt(page, 0, roots[0].start), textAt(page, roots[0].end, page.bytes.length)].some((text) => text.trim());
    return say`The heading ${code(short(title, QUOTED))} opens a section: the heading and everything under it. ${more ? "The lines outside it are in no block" : "Here that is the whole page"}.`;
  }
  return say`${roots.length === 1 ? "One block is" : `${grouped(roots.length)} blocks are`} in no other: ${countsOf(roots)}.`;
}

/** What is new at a level. */
function further(page: Page, layers: Layers, level: number): Sentence {
  const here = page.blocks.filter((b) => b.level === level);
  const is = here.length === 1 ? "is" : "are";
  const among = say`Inside ${level === 2 ? (childrenOf(page, null).length === 1 ? "it" : "them") : "those"} ${is} ${countsOf(here)}.`;
  // A list inside an item is what a page of lines does not show.
  const lists = here.filter((b) => b.kind === "list" || b.kind === "loose_list");
  const inner = lists.filter((b) => b.parent !== undefined && page.blocks[b.parent].kind === "list_item");
  const item = inner.length === 1 && layers.cards[inner[0].i] ? titleOf(page, page.blocks[inner[0].parent!]) : "";
  return item ? say`${among} ${lists.length === 1 ? "The list" : "One of the lists"} is part of the item ${code(short(item, QUOTED))}.` : among;
}

/** The innermost block of the picture: the first of its cards on the highest level. A cell with no text has no card. */
export const innermost = (page: Page, layers: Layers): Block | undefined => page.blocks.find((b) => layers.cards[b.i] && b.level === layers.levels);

/** The titles of the blocks around `b`, the nearest first, without its own words: a heading names its own section, which is then nothing it is part of. */
function around(page: Page, b: Block): string[] {
  const own = wordsOf(page, b);
  return pathOf(page, b.i)
    .slice(0, -1)
    .reverse()
    .map((x) => titleOf(page, x))
    .filter((t) => t && t !== own);
}

/** What the innermost block is part of. */
function partOf(page: Page, b: Block): Sentence {
  const names = around(page, b);
  const own = code(short(wordsOf(page, b), QUOTED));
  if (!names.length) return say`On top is ${own}, ${aKind(b.kind)}. Behind it ${b.level === 2 ? "is 1 block" : `are ${b.level - 1} blocks`}.`;
  const parts = names.map((t) => code(short(t, QUOTED)));
  let list: Sentence = say`${parts[0]}`;
  parts.slice(1).forEach((p, i) => (list = say`${list}${i === parts.length - 2 ? " and " : ", "}${p}`));
  return say`${own} is part of ${list}.`;
}

/** The story of a page that has blocks, and whose picture is `layers`. */
export function blockStory(page: Page, layers: Layers): BlockFrame[] {
  const { lines, levels, whole } = layers;
  const text = say`The page is a text of ${counted(lines, "line")} and ${counted(page.bytes.length, "byte")}. So far that is all a program knows about it.`;
  const frames: BlockFrame[] = [{ level: 0, lit: null, says: whole ? text : say`${text} The picture shows the start of it, and the counts are for the whole page.` }];
  for (let level = 1; level <= levels; level++) frames.push({ level, lit: null, says: level === 1 ? outermost(page) : further(page, layers, level) });
  const top = innermost(page, layers);
  if (top && top.level > 1) frames.push({ level: levels, lit: top.i, says: partOf(page, top) });
  return frames;
}

/** The words a block goes by on a way through the page: its title when it has blocks inside it, and else its own. A heading and a row of a table are as the page has them. */
function calledOf(page: Page, b: Block): string {
  if (b.kind === "heading" || b.kind === "table_row") return oneLine(textOf(page, b));
  return childrenOf(page, b.i).length ? titleOf(page, b) : wordsOf(page, b);
}

/** What the reading line says of a block: the way to it from the whole page, and its bytes. */
export function blockReads(page: Page, i: number): Sentence {
  const b = page.blocks[i];
  const way = pathOf(page, i);
  let out: Sentence = [];
  way.forEach((x, k) => {
    const words = calledOf(page, x);
    // The words of an item are those of the paragraph in it: the way says them once.
    const again = way.slice(k + 1).some((y) => calledOf(page, y) === words);
    const step = words && !again ? say`${kindWords(x.kind)} ${code(short(words, QUOTED))}` : say`${kindWords(x.kind)}`;
    out = k ? say`${out} \u203a ${step}` : step;
  });
  return say`${out}: bytes ${grouped(b.start)} to ${grouped(b.end)}.`;
}

/** The table's column headings and the cells of a block's row; the first line of its text is the last cell. */
export const HEADINGS = ["#", "kind", "parent", "depth", "bytes", "text"];
export function blockRow(page: Page, b: Block): string[] {
  return [String(b.i), b.kind, b.parent === undefined ? "" : String(b.parent), String(b.depth), `${b.start}..${b.end}`, short(textOf(page, b).split("\n")[0], 60)];
}

/** The caption over the table. */
export const tableSays = (page: Page): string => `The ${counted(page.blocks.length, "block")}, one per row, in the order of the text: ${countsOf(page.blocks)}`;

/** The line over the figure: what was sent and what came back. */
export const pageNote = (page: Page, graph: number): string => `${counted(page.bytes.length, "byte")} of Markdown, ${counted(page.blocks.length, "block")}${page.levels > 1 ? ` nested ${page.levels} deep` : ""}, and a document graph of ${counted(graph, "byte")}.`;

/** What the figure says under a picture that has only the start of the page. */
export const CUT = "The picture has only the start of the page. The table has every block.";
