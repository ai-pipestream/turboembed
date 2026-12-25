// The blocks of a page as the tree they form: what each is called, which
// block it is in, how deep it lies, and the words for a count of them.
// A block is a stretch of the text that is one thing, such as a heading
// or a row of a table. Of any two blocks one is inside the other or they
// share nothing (docs/structure-conformance.md). `run blocks` draws them.

import { short as cut } from "../short.js";
import { oneLine } from "./recallstory.js";
import { listed } from "./streamstory.js";
import { spanDecoder } from "./units.js";

/** One block, as the answer's structure layer has it. */
export interface BlockIn {
  kind: string;
  /** The number of the smallest block around it; undefined for a block that is in no other. */
  parent?: number;
  /** The level of a heading or a section, how many lists deep a list or an item is, how many quotes deep a quote is; 0 for any other kind. */
  depth: number;
  /** Its bytes in the text. */
  start: number;
  end: number;
}

/** One block of a page. */
export interface Block extends BlockIn {
  /** Its number: its place in the layer, from 0. */
  i: number;
  /** How deep it is nested: 1 for a block that has no parent. */
  level: number;
}

/** A page with its blocks. */
export interface Page {
  text: string;
  blocks: Block[];
  /** How deep the blocks are nested. */
  levels: number;
  /** The text's bytes, which the blocks count in. */
  bytes: Uint8Array;
  /** The blocks directly in each block, by its number, and by -1 those that are in no other: a page can have thousands. */
  within: ReadonlyMap<number, Block[]>;
}

/** The page of `text` and the blocks the server found in it, in the order of the layer: a parent before its children. */
export function pageOf(text: string, found: readonly BlockIn[]): Page {
  const blocks: Block[] = [];
  const within = new Map<number, Block[]>();
  for (const [i, b] of found.entries()) {
    const parent = b.parent === undefined ? undefined : blocks[b.parent];
    if (b.parent !== undefined && !parent) throw new Error(`block ${i} is in block ${b.parent}, which does not come before it`);
    const block = { ...b, i, level: parent ? parent.level + 1 : 1 };
    blocks.push(block);
    const beside = within.get(b.parent ?? -1);
    if (beside) beside.push(block);
    else within.set(b.parent ?? -1, [block]);
  }
  return { text, blocks, levels: blocks.reduce((n, b) => Math.max(n, b.level), 0), bytes: new TextEncoder().encode(text), within };
}

/** The text of a stretch of the page, by bytes. */
export const textAt = (page: Page, start: number, end: number): string => spanDecoder.decode(page.bytes.subarray(start, end));

/** A block's own text. */
export const textOf = (page: Page, b: Pick<Block, "start" | "end">): string => textAt(page, b.start, b.end);

/** The blocks directly in block `i`, in text order; with null, the blocks that are in no other. */
export const childrenOf = (page: Page, i: number | null): readonly Block[] => page.within.get(i ?? -1) ?? [];

/** Block `i` and every block it is in, the outermost first. */
export function pathOf(page: Page, i: number): Block[] {
  const out: Block[] = [];
  for (let at: number | undefined = i; at !== undefined; at = page.blocks[at].parent) out.unshift(page.blocks[at]);
  return out;
}

// A kind in words, one and many, in the order the kinds are counted in.
const KINDS: Record<string, readonly [string, string]> = {
  section: ["section", "sections"],
  heading: ["heading", "headings"],
  paragraph: ["paragraph", "paragraphs"],
  list: ["list", "lists"],
  loose_list: ["loose list", "loose lists"],
  list_item: ["list item", "list items"],
  table: ["table", "tables"],
  table_row: ["table row", "table rows"],
  table_cell: ["table cell", "table cells"],
  quote: ["quote", "quotes"],
  code: ["code block", "code blocks"],
  html: ["HTML block", "HTML blocks"],
  footnote: ["footnote", "footnotes"],
  caption: ["caption", "captions"],
  page_header: ["page header", "page headers"],
  page_footer: ["page footer", "page footers"],
};

/** A kind in words: `table_row` is a table row. One this page does not know is shown as the server spells it. */
export const kindWords = (kind: string): string => KINDS[kind]?.[0] ?? kind;

/** `a list item`, `an HTML block`. */
export const aKind = (kind: string): string => `${/^(?:[aeio]|HTML)/i.test(kindWords(kind)) ? "an" : "a"} ${kindWords(kind)}`;

/** `3 headings`, `1 list`. */
export const countWords = (kind: string, n: number): string => `${n.toLocaleString("en-US")} ${KINDS[kind]?.[n === 1 ? 0 : 1] ?? `of kind ${kind}`}`;

/** How many blocks of each kind there are, in words: `2 sections, 1 heading and 1 paragraph`. */
export function countsOf(blocks: readonly Pick<Block, "kind">[]): string {
  const n = new Map<string, number>();
  for (const b of blocks) n.set(b.kind, (n.get(b.kind) ?? 0) + 1);
  const order = [...Object.keys(KINDS), ...[...n.keys()].filter((k) => !KINDS[k]).sort()];
  return listed(order.filter((k) => n.has(k)).map((k) => countWords(k, n.get(k) ?? 0)));
}

/** A text on one line, cut to `most` characters and not after a space. */
export const short = (text: string, most: number): string => cut(oneLine(text), most).replace(/ \u2026$/, "\u2026");

/** The words of a heading without its marks: `## The route` is The route, and so is a line underlined with `---`. */
export function headingWords(text: string): string {
  const [first, ...rest] = text.split("\n");
  // The words are what is left when the marks at both ends are gone, which is nothing in `## ##`.
  const atx = /^ {0,3}#{1,6}(?:[ \t]+(.*?))??(?:[ \t]+#+)?[ \t]*$/.exec(first);
  if (atx) return oneLine(atx[1] ?? "");
  return oneLine([first, ...rest].filter((line) => !/^ {0,3}(?:=+|-+)[ \t]*$/.test(line)).join(" "));
}

/** The block inside `b` that says what `b` is: a section's heading, or the first paragraph of a list item or a quote. A list or a table has none. */
export function namerOf(page: Page, b: Block): Block | undefined {
  const kind = b.kind === "section" ? "heading" : b.kind === "list_item" || b.kind === "quote" ? "paragraph" : "";
  return kind ? childrenOf(page, b.i).find((c) => c.kind === kind) : undefined;
}

/** What a block is called: the words of the block that names it, or "" when none does. */
export function titleOf(page: Page, b: Block): string {
  const namer = namerOf(page, b);
  return namer ? wordsOf(page, namer) : "";
}

/** The words of a block on one line: those of a heading without its marks, and in a quote without the marks that each line may start with. */
export function wordsOf(page: Page, b: Block): string {
  const quotes = pathOf(page, b.i).filter((x) => x.kind === "quote" && x !== b).length;
  const text = quotes ? textOf(page, b).replace(new RegExp(`\\n(?:[ \\t]*>){1,${quotes}}`, "g"), "\n") : textOf(page, b);
  return b.kind === "heading" ? headingWords(text) : oneLine(text);
}
