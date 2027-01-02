import { comparison, isVoter, voterName } from "./ensemble.js";
// The entity views in Analyze, from InspectDocumentGraph's typed layers:
// the entities as a graph (a node per entity, sized by its mentions,
// coloured by its kind, with the relations between them as labelled
// arrows), and mention strips (a row per entity, a mark at each
// mention along the document, under the chunks).

import { LayerWireStatus, OffsetMode, type TypedDocumentResult, type TypedLayer } from "../gen/turbo_typed_annotations_pb.js";
import { $, count, el, failed, options, table } from "../dom.js";
import { doc, onDoc } from "../doc.js";
import { latest } from "../latest.js";
import { KINDS, constellation, strips, type Seen } from "../learn/figures/constellation.js";
import { analysis, explain } from "../rpc.js";
import { PLACE_SCORE, finest, gather, isDoubtful, kindSlots, link, together, within, type Mention, type Relation } from "../viz/entities.js";
import { take } from "./take.js";

const MOST = 30;

const box = () => $("entities-out");
const picker = () => $("entities-layer") as HTMLSelectElement;
const keyOf = (l: TypedLayer): string => `${l.id}#${l.instance}`;
const nameOf = (l: TypedLayer): string => `${l.id}${l.instance ? ` (${l.instance})` : ""}`;
const has = (l: TypedLayer, kind: string): boolean => l.status === LayerWireStatus.OK && l.annotations.some((a) => a.value.case === kind);

function indexesEntities(l: TypedLayer, entities: TypedLayer): boolean {
  if (!l.indexesLayer.length) return entities.id === "turbo:entities" && !entities.instance;
  return l.indexesLayer.some(b => b.layer === entities.id && b.instance === entities.instance);
}

/** The step that wrote `l`, by the model entry its provenance names. */
function annotatorOf(r: TypedDocumentResult, l: TypedLayer): string {
  const made = r.provenance.find((p) => p.layer === l.id && p.instance === l.instance);
  return r.models.find((m) => m.modelRef === made?.modelRef)?.annotator ?? "";
}

/** How many annotations of `l` are drawn: all but those the place-name step is not sure of. */
function drawn(r: TypedDocumentResult, l: TypedLayer): number {
  const annotator = annotatorOf(r, l);
  return l.annotations.filter((a) => !isDoubtful(annotator, a.probability)).length;
}

/**
 * The relations that index into `entities`: its relation layers, else
 * its edge layers. `named` is whether they come from relation layers.
 */
function relationsOf(r: TypedDocumentResult, entities: TypedLayer): { relations: Relation[]; named: boolean } {
  const out: Relation[] = [];
  for (const l of r.layers.filter((x) => has(x, "relation") && indexesEntities(x, entities))) {
    for (const a of l.annotations) if (a.value.case === "relation") out.push({ subject: a.value.value.subjectEntity, object: a.value.value.objectEntity, kind: a.value.value.kind, score: a.probability });
  }
  if (out.length) return { relations: out, named: true };
  for (const l of r.layers.filter((x) => has(x, "edge") && x.indexesLayer.length > 0 && indexesEntities(x, entities))) {
    for (const a of l.annotations) if (a.value.case === "edge") out.push({ subject: a.value.value.fromIndex, object: a.value.value.toIndex, kind: a.value.value.kind, score: a.value.value.score });
  }
  return { relations: out, named: false };
}

function show(r: TypedDocumentResult): void {
  const ensemble = r.layers.some(isVoter);
  const layers = r.layers.filter((l) => has(l, "entity") || (ensemble && l.id === "turbo:entities" && l.status === LayerWireStatus.OK));
  const keep = picker().value;
  options(picker(), layers.map(keyOf), layers.map((l) => `${isVoter(l) ? voterName(r, l) : ensemble && l.id === "turbo:entities" && !l.instance ? "turbo:entities · consensus" : nameOf(l)} ${l.annotations.length}`), "no entity layer");
  $("entities-pick").hidden = layers.length < 2;
  if (!layers.length) {
    return void box().replaceChildren(el("p", { class: "muted", text: "No entities in this graph. Analyze with an open-span model and labels, or with a profile that has an entity step (default-v1 finds place names)." }));
  }
  // The layer picked before, else the one with the most to show.
  const layer = layers.find((l) => keyOf(l) === keep) ?? (ensemble ? layers.find((l) => l.id === "turbo:entities" && !l.instance) : undefined) ?? [...layers].sort((a, b) => drawn(r, b) - drawn(r, a))[0];
  picker().value = keyOf(layer);
  const annotator = annotatorOf(r, layer);
  // Positions in `mentions` are positions in the layer, which relations index.
  const mentions: Mention[] = layer.annotations.map((a) => {
    const start = a.spans[0]?.start ?? 0;
    const end = a.spans[a.spans.length - 1]?.end ?? start;
    const e = a.value.case === "entity" ? a.value.value : null;
    return { start, end, kind: e?.kind || "entity", canonical: e?.canonical ?? "", text: r.rawText.slice(start, end), doubtful: isDoubtful(annotator, a.probability) };
  });
  const sure = drawn(r, layer);
  const left = mentions.length - sure;
  const all = gather(mentions);
  const { relations, named } = relationsOf(r, layer);
  // Edge layers carry coreference links too, which mostly join mentions of one name.
  const edgesAll = link(relations, all.of, named);
  const sameName = named ? within(relations, all.of) : [];
  const span = (m: Mention): string => `${m.text} [${m.start}, ${m.end})`;
  // The most mentioned entities are drawn; the rest stay in the table.
  const entities = all.entities.slice(0, MOST);
  const edges = edgesAll.filter((e) => e.from < MOST && e.to < MOST);
  const slots = kindSlots(all.entities.map((e) => e.kind), KINDS);
  const spansOf = (kind: string): { start: number; end: number }[] =>
    r.layers.filter((l) => has(l, kind)).flatMap((l) => l.annotations.flatMap((a) => (a.spans.length ? [{ start: a.spans[0].start, end: a.spans[a.spans.length - 1].end }] : [])));
  const sentences = spansOf("sentence");
  const pairs = together(mentions, all.of, sentences).filter((p) => p.from < MOST && p.to < MOST);
  const seen: Seen = { entities, mentions, edges, pairs, slots, text: r.rawText, sentences, chunks: finest(spansOf("chunk")) };
  const listeners: ((e: number | null) => void)[] = [];
  const light = (e: number | null): void => listeners.forEach((l) => l(e));
  const onLight = (l: (e: number | null) => void): void => void listeners.push(l);
  const info = el("p", { class: "info", role: "status", text: "Point at an entity to see its relations, or at a mark to read its sentence." });
  const shownKinds = [...slots].filter(([, slot], i, list) => list.findIndex(([, x]) => x === slot) === i);
  const legend = el(
    "div",
    { class: "legend" },
    shownKinds.map(([kind, slot]) => el("span", { class: "swatch", style: `--mark: var(--m${slot})` }, el("i", {}), ` ${slot === KINDS - 1 && slots.size > KINDS ? "other kinds" : kind}`)),
    el("span", { class: "muted", text: "size: how often it is mentioned" }),
    edges.length ? el("span", { class: "swatch arrow-key" }, el("i", {}), " a relation, from subject to object") : null,
    pairs.length ? el("span", { class: "swatch together-key" }, el("i", {}), " mentioned in the same sentence") : null,
  );
  const relationLayer = r.layers.find(l => l.id === "turbo:relations" && l.status === LayerWireStatus.OK && indexesEntities(l, layer));
  const provenance = relationLayer && r.provenance.find(p => p.layer === relationLayer.id && p.instance === relationLayer.instance);
  const model = provenance && r.models.find(m => m.modelRef === provenance.modelRef);
  const votes = comparison(r);
  box().replaceChildren(
    el("p", { class: "muted", text: `${count(all.entities.length, "entity", "entities")} from ${count(sure, "mention")} in ${nameOf(layer)}${edgesAll.length ? `, ${count(edgesAll.length, "relation")}` : relationLayer ? ", 0 relations" : "; no relation layer indexes it, so there are no arrows (a relation model adds them)"}.${all.entities.length > MOST ? ` The ${MOST} most mentioned are drawn.` : ""}${left ? ` ${count(left, "name is", "names are")} not drawn, with a score below ${PLACE_SCORE.toFixed(2)}: doubtful places, and organisations and persons around a place. The layer's own table has each with its score.` : ""}` }),
    ...(model?.bundle ? [el("p", { id: "entities-relation-model", class: "muted", text: `Relation model: ${model.bundle.id}${model.execution?.device ? " · " + model.execution.device + " encoder" : ""}` })] : []),
    el("h3", { text: "Entity constellation" }),
    el("div", { class: "figure" }, constellation(seen, info, light, onLight), legend),
    ...(votes ? [votes] : []),
    el("h3", { text: "Mention strips" }),
    el("div", { class: "figure" }, strips(seen, info, light, onLight), info),
    el(
      "details",
      { class: "tables" },
      el("summary", { text: "As tables" }),
      table(["entity", "kind", "mentions", "at"], all.entities.map((e) => [e.name, e.kind, String(e.mentions.length), e.mentions.map((i) => String(mentions[i].start)).join(", ")])),
      take("Entities", () => [["entity", "kind", "mentions", "starts"], ...all.entities.map((e) => [e.name, e.kind, String(e.mentions.length), e.mentions.map((i) => String(mentions[i].start)).join(" ")])]),
      edgesAll.length ? table(["subject", "relation", "object", "score", "found"], edgesAll.map((e) => [all.entities[e.from].name, e.kind, all.entities[e.to].name, e.score === undefined ? "" : e.score.toFixed(3), String(e.support)])) : "",
      sameName.length ? el("h4", { text: "Relations between mentions grouped under one name" }) : "",
      sameName.length ? table(["subject (UTF-16 span)", "relation", "object (UTF-16 span)", "score"], sameName.map((e) => [span(mentions[e.subject]), e.kind, span(mentions[e.object]), e.score === undefined ? "" : e.score.toFixed(3)])) : "",
    ),
  );
}

let last: TypedDocumentResult | null = null;

// Only the latest call draws (latest.ts).
const freshRender = latest();
async function render(): Promise<void> {
  const mine = freshRender();
  const d = doc();
  last = null;
  $("entities-pick").hidden = true;
  if (!d) return void box().replaceChildren(el("p", { class: "muted", text: "Analyze a document or open a saved graph to see its entities." }));
  box().replaceChildren(el("p", { class: "muted", text: "Reading the document graph…" }));
  try {
    const r = await analysis.inspectDocumentGraph({ docId: "page", graph: d.graph, view: 0, offsets: OffsetMode.UTF16 });
    if (!mine()) return;
    last = r;
    show(last);
  } catch (e) {
    if (!mine()) return;
    last = null;
    rendered = undefined;
    box().replaceChildren(failed(explain(e)));
  }
}

let rendered: ReturnType<typeof doc> | undefined;

function refresh(): void {
  const visible = $("entity-views").parentElement?.id === "relationships-slot" || ($("analyze-entities") as HTMLDetailsElement).open;
  if (visible && rendered !== doc()) {
    rendered = doc();
    void render();
  }
}

export function place(dedicated: boolean): void {
  const dest = $(dedicated ? "relationships-slot" : "analyze-entities-slot");
  const view = $("entity-views");
  if (view.parentElement !== dest) dest.append(view);
  refresh();
}

export function init(): void {
  $("analyze-entities").addEventListener("toggle", refresh);
  onDoc(refresh);
  picker().addEventListener("change", () => last && show(last));
}
