// `turbo run export`: the graph the first block of the lesson kept
// (learn/desk.ts) sent to `FormatDocument`, which writes it out as a
// file another tool reads. The block draws the file the server made (a
// table for `tsv` and `csv`, the text with its lines numbered for any
// other), a button that saves it, and the formats that the graph can be
// written to. `ListOutputFormats` lists every format of the server once
// for the page, with the layers that each of them needs.

import { create } from "@bufbuild/protobuf";
import { download, el } from "../../dom.js";
import { AnalysisService, FormatDocumentRequestSchema, type FormatDocumentRequest, type FormatDocumentResponse, type OutputFormatDescriptorProto } from "../../gen/turbo_analysis_pb.js";
import { walkGraph, type Part } from "../../graphwire.js";
import { group } from "../../viz/streamstory.js";
import { recipe, type Pick as Box, type Settings } from "../contract.js";
import { OffsetMode } from "../../gen/turbo_typed_annotations_pb.js";
import { kept, sourceOf, watch } from "../desk.js";
import { fileCard, formatsTable } from "../filecard.js";
import { followCalls, graphName, keptGraph, staleWhenKept } from "./roundtrip.js";

/** The format a block asks for when it names none. */
export const DEFAULT_FORMAT = "tsv";

/** The format a block's `format` names. */
export function formatOf(settings: Settings): string {
  return settings.one("format") || DEFAULT_FORMAT;
}

/** The file's name: the graph's name with the format's extension in place of its own (`journey.graph` to `journey.tsv`). */
export function fileNameOf(graph: string, extension: string): string {
  const ext = extension.replace(/^\./, "");
  const dot = graph.lastIndexOf(".");
  const stem = dot > 0 ? graph.slice(0, dot) : graph;
  return ext ? `${stem}.${ext}` : stem;
}

/** How many lines a text has: a line break ends a line, and a last line without one still counts. */
export function linesIn(text: string): number {
  if (!text) return 0;
  const breaks = text.split("\n").length - 1;
  return text.endsWith("\n") ? breaks : breaks + 1;
}

/** The note over the file: its name, its bytes, its lines and its media type. */
export function noteOf(name: string, bytes: number, lines: number, mediaType: string): string {
  return `${name}: ${group(bytes)} ${bytes === 1 ? "byte" : "bytes"}, ${group(lines)} ${lines === 1 ? "line" : "lines"}, ${mediaType}.`;
}

/** A file's text as far as it is text: control characters other than tabs and line breaks show as a middle dot. */
export function textOf(content: Uint8Array): string {
  return new TextDecoder("utf-8").decode(content).replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, "\u00b7");
}

/**
 * The records of a CSV text, read by RFC 4180: fields between commas,
 * a quoted field may hold commas, line breaks and doubled quotes, and a
 * record ends at CRLF (a bare LF is taken too). A line break at the end
 * of the text ends the last record and starts none.
 */
export function readCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  // Whether the record under way has any character yet: a quoted empty field is one.
  let begun = false;
  let i = 0;
  const endRow = (): void => {
    row.push(field);
    rows.push(row);
    row = [];
    field = "";
    begun = false;
  };
  while (i < text.length) {
    const c = text[i];
    begun = true;
    if (quoted) {
      if (c === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 2;
          continue;
        }
        quoted = false;
      } else field += c;
      i++;
      continue;
    }
    if (c === '"' && field === "") quoted = true;
    else if (c === ",") {
      row.push(field);
      field = "";
    } else if (c === "\r" && text[i + 1] === "\n") {
      endRow();
      i++;
    } else if (c === "\n") endRow();
    else field += c;
    i++;
  }
  if (begun) endRow();
  return rows;
}

/** The records of a TSV text: one a line, fields between tabs; a line break at the end starts no record. */
export function readTsv(text: string): string[][] {
  const lines = text.split("\n").map((l) => (l.endsWith("\r") ? l.slice(0, -1) : l));
  if (lines.length && lines[lines.length - 1] === "") lines.pop();
  return lines.map((l) => l.split("\t"));
}

/** The records of a file the block draws as a table, or null for one it shows as text. */
export function tableOf(formatId: string, text: string): string[][] | null {
  if (formatId === "tsv") return readTsv(text);
  if (formatId === "csv") return readCsv(text);
  return null;
}

/** The layers in the bytes of a graph, by id: those that their step finished. Null for bytes that are no graph this page can read. */
export function layersIn(graph: Uint8Array): Set<string> | null {
  let layers: Part[];
  try {
    layers = walkGraph(graph).parts?.find((p) => p.name === "layers")?.parts ?? [];
  } catch {
    return null;
  }
  const field = (layer: Part, name: string): string => layer.parts?.find((p) => p.name === name)?.value ?? "";
  return new Set(layers.filter((l) => field(l, "status") === "complete" && !field(l, "instance")).map((l) => field(l, "layer")));
}

/** The formats that a graph with these layers can be written to: the server refuses a format that needs a layer which is not there. With null, no graph is known yet, and every format stays. */
export function formatsFor<T extends { requiredLayers: readonly string[] }>(formats: readonly T[], layers: ReadonlySet<string> | null): T[] {
  return formats.filter((f) => !layers || f.requiredLayers.every((layer) => layers.has(layer)));
}

/** The choices under Format: the block's own first, then the others in the server's order, each its id with its display name. */
export function formatChoices(formats: readonly OutputFormatDescriptorProto[] | null, own: string): { value: string; label: string }[] {
  if (!formats?.length) return [{ value: own, label: own }];
  const named = (f: OutputFormatDescriptorProto) => ({ value: f.formatId, label: `${f.formatId}: ${f.displayName}` });
  const mine = formats.find((f) => f.formatId === own);
  return [mine ? named(mine) : { value: own, label: own }, ...formats.filter((f) => f.formatId !== own).map(named)];
}

/** The table of formats under FORMATS_HEAD: one row a format, as the server describes it. */
export function formatRows(formats: readonly OutputFormatDescriptorProto[]): string[][] {
  return formats.map((f) => [f.formatId, f.displayName, f.fileExtension ? `.${f.fileExtension.replace(/^\./, "")}` : "", f.requiredLayers.join(", "), f.description]);
}

/** The formats the server lists, asked once for the page; null until it answered, or when it could not. */
let listed: OutputFormatDescriptorProto[] | null = null;
let asking: Promise<void> | null = null;

/** The formats as the page holds them: for tests, and for the drawing. */
export const formats = {
  get: (): OutputFormatDescriptorProto[] | null => listed,
  set: (f: OutputFormatDescriptorProto[] | null): void => {
    listed = f;
  },
};

/** The choices under Format for the graph kept under `name`. */
function choicesFor(name: string, own: string): { value: string; label: string }[] {
  const graph = kept(name);
  return formatChoices(listed && formatsFor(listed, graph ? layersIn(graph) : null), own);
}

/** The names whose blocks' Format already follows the desk. */
const followed = new Set<string>();

/**
 * Each time a graph is kept under `name`, Format offers what this graph
 * can be written to, in every block that sends it. When the format on
 * show is not among them, the block's own takes its place, as if the
 * reader had chosen it.
 */
function followFormats(name: string): void {
  if (followed.has(name) || typeof document === "undefined") return;
  followed.add(name);
  watch(name, () => {
    for (const block of document.querySelectorAll<HTMLElement>('figure.turbo-block[data-turbo-name="export"]')) {
      const select = block.querySelector<HTMLSelectElement>(".turbo-pick select");
      if (!select || block.dataset.setGraph !== name) continue;
      const now = select.value;
      const choices = choicesFor(name, block.dataset.setFormat || DEFAULT_FORMAT);
      select.replaceChildren(...choices.map((c) => el("option", { value: c.value, text: c.label })));
      const stays = choices.some((c) => c.value === now);
      select.value = stays ? now : choices[0].value;
      if (!stays) select.dispatchEvent(new Event("change"));
    }
  });
}

/** The graph's name each request was made for: the file is named after it. */
const named = new WeakMap<FormatDocumentRequest, string>();

/** The request a block's settings make: the kept graph and the format, for the document `lesson`. */
export function exportRequest(settings: Settings, ctx: Parameters<typeof keptGraph>[1]): FormatDocumentRequest {
  const graph = keptGraph(settings, ctx);
  const formatId = formatOf(settings);
  const offsets = formatId === "brat" ? OffsetMode.CODE_POINT : OffsetMode.UTF8;
  const request = create(FormatDocumentRequestSchema, { docId: "lesson", graph, formatId, offsets });
  named.set(request, graphName(settings));
  return request;
}

export const exportRun = recipe<FormatDocumentRequest, FormatDocumentResponse>({
  method: AnalysisService.method.formatDocument,
  // Writing a graph out needs no model.
  off: () => "",
  async ready(_settings, ctx) {
    if (listed || ctx.source.kind !== "live") return;
    // A list that could not be had leaves the block's own format the one choice; a later run asks again.
    asking ??= ctx.clients.analysis.listOutputFormats({}, { signal: ctx.signal }).then(
      (r) => void (listed = [...r.formats]),
      () => void (asking = null),
    );
    await asking;
  },
  picks(settings): Box[] {
    const graph = settings.one("graph") ?? "";
    if (graph) {
      // An open "Show the call" lists the graph the first block keeps now, not the one it kept when the panel opened.
      followCalls(graph);
      followFormats(graph);
    }
    return [{ kind: "choice", key: "format", label: "Format", options: choicesFor(graph, formatOf(settings)) }];
  },
  request: exportRequest,
  call: (request, ctx) => ctx.clients.analysis.formatDocument(request, { signal: ctx.signal }),
  draw(box, answer, request) {
    const graph = named.get(request) ?? "document.graph";
    const name = fileNameOf(graph, answer.fileExtension || answer.formatId);
    const text = textOf(answer.content);
    const descriptor = listed?.find((f) => f.formatId === answer.formatId);
    // A recorded answer was made from a graph that is not here.
    const fitting = listed && formatsFor(listed, request.graph.length ? layersIn(request.graph) : null);
    const source = answer.formatId === "brat" ? sourceOf(request.graph) : undefined;
    const txt = fileNameOf(graph, "txt");
    const saveText = source === undefined ? null : el("button", { type: "button", class: "sc-save fc-source", text: `Save ${txt}` });
    if (source !== undefined) saveText?.addEventListener("click", () => download(txt, [source], "text/plain;charset=utf-8"));
    const drawn = el(
      "div",
      { class: "fc-run" },
      el("p", { class: "turbo-note fc-note", text: noteOf(name, answer.content.length, linesIn(text), answer.mediaType) }),
      fileCard(answer, name, text, tableOf(answer.formatId, text), descriptor?.binary ?? false),
      saveText ? el("p", { class: "turbo-note" }, "Keep the annotations beside their original text. ", saveText) : null,
      fitting ? formatsTable(formatRows(fitting), answer.formatId) : el("p", { class: "turbo-note", text: "The server did not list its formats." }),
    );
    box.replaceChildren(drawn);
    if (named.has(request)) staleWhenKept(box, graph, drawn, request.graph);
  },
});
