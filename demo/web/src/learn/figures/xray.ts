// Normalization X-Ray: the edit runs that turn one view's text into
// another's (equal, replaced, inserted, deleted) and the normalization
// steps between them.

import { XrayEditKindProto, type NormalizationXrayProto } from "../../gen/turbo_analysis_pb.js";
import { el, table } from "../../dom.js";

function runs(x: NormalizationXrayProto): HTMLElement {
  const text = el("div", { class: "doc xray" });
  for (const r of x.runs) {
    const where = `${r.parentStart}..${r.parentEnd} \u2192 ${r.childStart}..${r.childEnd}`;
    if (r.kind === XrayEditKindProto.EQUAL) text.append(r.childText);
    else if (r.kind === XrayEditKindProto.INSERTED) text.append(el("ins", { title: `inserted ${where}`, text: r.childText }));
    else if (r.kind === XrayEditKindProto.DELETED) text.append(el("del", { title: `deleted ${where}`, text: r.parentText }));
    else text.append(el("del", { title: `replaced ${where}`, text: r.parentText }), el("ins", { title: `replaced ${where}`, text: r.childText }));
  }
  return text;
}

/**
 * The X-Ray `x`, its offsets counted in `unitName`: how many edits,
 * the text with each edit marked, and the steps as a table.
 */
export function xray(x: NormalizationXrayProto, unitName: string): HTMLElement[] {
  const edits = x.runs.filter((r) => r.kind !== XrayEditKindProto.EQUAL).length;
  return [
    el("p", { class: "muted", text: `${edits} edits from view ${x.fromView} to view ${x.toView}, offsets in ${unitName}. Hover an edit for its spans.` }),
    runs(x),
    el("h3", { text: "Steps" }),
    table(
      ["view", "parent", "instance", "annotator", "edits", "bytes in", "bytes out"],
      x.steps.map((s) => [String(s.view), s.parentView === undefined ? "" : String(s.parentView), s.instance, `${s.annotator} ${s.version}`, String(s.editCount), String(s.parentBytes), String(s.childBytes)]),
    ),
  ];
}
