import { DeviceBackend, type BundleCapabilities } from "../gen/turbo_analysis_pb.js";
import { $, el, input, table } from "../dom.js";
import { LayerWireStatus, type TypedDocumentResult, type TypedLayer } from "../gen/turbo_typed_annotations_pb.js";

const checked = () => Array.from($("ensemble-members").querySelectorAll<HTMLInputElement>("input:checked"), (e) => e.value);

/** One served implementation per independently trained checkpoint. Prefer a
 * live accelerator session and then the longest available window. */
export function checkpoints(models: BundleCapabilities[]): BundleCapabilities[] {
  const unique = new Map<string, BundleCapabilities>();
  const accelerated = (m: BundleCapabilities) => Number((m.execution?.parts?.encoder?.backend ?? m.execution?.backend ?? DeviceBackend.UNSPECIFIED) > DeviceBackend.CPU);
  for (const model of models.filter(m => m.task === "TASK_OPEN_SPAN")) {
    const hash = model.checkpointSha256;
    if (!hash) continue;
    const previous = unique.get(hash);
    if (!previous || accelerated(model) > accelerated(previous) ||
        (accelerated(model) === accelerated(previous) && model.contextLimit > previous.contextLimit)) unique.set(hash, model);
  }
  return [...unique.values()];
}

export function members(primary: string, models: BundleCapabilities[]): void {
  const previous = new Set(checked());
  const toggle = input("ensemble-enable");
  const choices = checkpoints(models);
  const hash = models.find(m => m.task === "TASK_OPEN_SPAN" && m.name === primary)?.checkpointSha256;
  $("ensemble-picker").hidden = !choices.length;
  toggle.disabled = choices.length < 2 || !hash;
  $("ensemble-picker").title = choices.length > 1 && !hash ? "Choose an NER model first: it casts the first vote." : "";
  $("ensemble-hint").hidden = choices.length !== 1;
  if (toggle.disabled) toggle.checked = false;
  $("ensemble-settings").hidden = !toggle.checked;
  const rest = choices.filter(m => m.checkpointSha256 !== hash).map(m => m.name);
  $("ensemble-members").replaceChildren(...rest.map((name) => {
    const box = el("input", { type: "checkbox", value: name });
    box.checked = previous.has(name);
    return el("label", {}, box, name);
  }));
}

export function ensembleRequest() {
  if (!input("ensemble-enable").checked) return undefined;
  const additionalModels = checked();
  const minVotes = input("ensemble-quorum").valueAsNumber;
  if (!additionalModels.length || additionalModels.length > 7) throw new Error("Choose one to seven additional voters.");
  if (!Number.isInteger(minVotes) || minVotes < 1 || minVotes > additionalModels.length + 1) {
    throw new Error(`Enter a voting threshold from 1 to ${additionalModels.length + 1}.`);
  }
  return { additionalModels, minVotes };
}

export function isVoter(l: TypedLayer): boolean {
  return l.id === "turbo:entities" && /^ner-voter-[1-8]$/.test(l.instance);
}

export function voterName(r: TypedDocumentResult, layer: TypedLayer): string {
  const ref = r.provenance.find((p) => p.layer === layer.id && p.instance === layer.instance)?.modelRef;
  const m = r.models.find((m) => m.modelRef === ref);
  return m?.bundle?.id ?? layer.instance;
}

export function comparison(r: TypedDocumentResult): HTMLElement | null {
  const voters = r.layers.filter(isVoter);
  if (!voters.length) return null;
  const bySpan = new Map<string, { start: number; end: number; kind: string; names: Set<string>; kept: boolean }>();
  for (const layer of [...voters, ...r.layers.filter((l) => l.id === "turbo:entities" && !l.instance)]) {
    const name = layer.instance;
    for (const a of layer.annotations) {
      if (a.value.case !== "entity" || !a.spans.length) continue;
      const start = a.spans[0].start, end = a.spans[a.spans.length - 1].end, kind = a.value.value.kind;
      const key = `${start}/${end}/${kind}`;
      const row = bySpan.get(key) ?? { start, end, kind, names: new Set<string>(), kept: false };
      if (isVoter(layer)) row.names.add(name);
      else row.kept = true;
      bySpan.set(key, row);
    }
  }
  const rows = [...bySpan.values()].filter((e) => e.names.size < voters.length).sort((a, b) => a.start - b.start || b.end - a.end || a.kind.localeCompare(b.kind));
  const names = new Map(voters.map(l => [l.instance, voterName(r, l)]));
  const devices = voters.map(l => {
    const ref = r.provenance.find(p => p.layer === l.id && p.instance === l.instance)?.modelRef;
    const m = r.models.find(m => m.modelRef === ref);
    const exec = m?.execution;
    return `${voterName(r, l)} (${l.status !== LayerWireStatus.OK ? "unavailable" : exec?.device || "device unreported"})`;
  });
  return el("section", { id: "ensemble-disagreements" },
    el("h3", { text: "Model disagreements" }), el("p", { class: "muted", text: devices.join(" · ") }),
    rows.length ? el("p", { text: "Each row shows an exact span or label the models disagreed on. Overlapping spans with the same label can vote together." }) : null,
    table(["Document span", "UTF-16 offsets", "Label", "Exact span proposed by", "In consensus"], rows.map(e => [
      r.rawText.slice(e.start, e.end), `${e.start}–${e.end}`, e.kind, [...e.names].map(n => names.get(n) ?? n).join(", "), e.kept ? "Yes" : "No",
    ]), "", voters.some(l => l.status !== LayerWireStatus.OK) ? "A voter did not finish." : "All voters proposed the same spans and labels."));
}
