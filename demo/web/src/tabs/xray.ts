// Normalization X-Ray in Analyze: InspectDocumentWindow with
// xray_target_view for the two views picked, drawn by the figure the
// lessons share (learn/figures/xray.ts).

import { OffsetMode } from "../gen/turbo_typed_annotations_pb.js";
import { $, el, failed, lazy, options } from "../dom.js";
import { doc, onDoc } from "../doc.js";
import { analysis, explain } from "../rpc.js";
import { latest } from "../latest.js";
import { xray } from "../learn/figures/xray.js";

const box = () => $("xray-out");
const from = () => $("xray-from") as HTMLSelectElement;
const to = () => $("xray-to") as HTMLSelectElement;
const unit = () => $("xray-offsets") as HTMLSelectElement;
const UNITS: Record<string, [OffsetMode, string]> = {
  utf8: [OffsetMode.UTF8, "UTF-8 bytes"],
  utf16: [OffsetMode.UTF16, "UTF-16 units"],
  cp: [OffsetMode.CODE_POINT, "code points"],
};

export function viewName(instance: string, i: number): string {
  return `${i}: ${instance || "source"}`;
}

// Only the latest call draws (latest.ts).
const freshRender = latest();
async function render(): Promise<void> {
  const mine = freshRender();
  const d = doc();
  if (!d) return void box().replaceChildren(el("p", { class: "muted", text: "Analyze a document first." }));
  if (d.views.length < 2) {
    return void box().replaceChildren(el("p", { class: "muted", text: "This document has one view: the profile ran no normalization step." }));
  }
  const a = parseInt(from().value, 10) || 0;
  const b = parseInt(to().value, 10) || 0;
  const [offsets, unitName] = UNITS[unit().value] ?? UNITS.utf16;
  try {
    const r = await analysis.inspectDocumentWindow({ graph: d.graph, view: a, offsets, pageSize: 1, page: 0, xrayTargetView: b });
    if (!mine()) return;
    const x = r.xray;
    if (!x) return void box().replaceChildren(el("p", { class: "muted", text: "The server gave no X-Ray for these views." }));
    box().replaceChildren(...xray(x, unitName));
  } catch (e) {
    if (!mine()) return;
    box().replaceChildren(failed(explain(e)));
  }
}

export function init(): void {
  const again = lazy($("analyze-xray") as HTMLDetailsElement, () => void render());
  onDoc((d) => {
    const views = d?.views ?? [];
    const values = views.map((_, i) => String(i));
    const labels = views.map((v, i) => viewName(v.instance, i));
    options(from(), values, labels, "analyze a document first");
    options(to(), values, labels, "analyze a document first");
    from().value = "0";
    to().value = String(Math.max(0, views.length - 1));
    again();
  });
  from().addEventListener("change", () => void render());
  unit().addEventListener("change", () => void render());
  to().addEventListener("change", () => void render());
}
