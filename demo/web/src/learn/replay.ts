// Static export only. The response lives in the same folder as the page.
import { el } from "../dom.js";
import { settingsOf } from "./contract.js";
import { exercise, supported } from "./recording.js";
import { ledgerExercise, calendarExercise } from "./recorded-values.js";
import { isTextKind, textExercise, type TextKind } from "./recorded-text.js";
import { stemExercise } from "./recorded-stems.js";
import { currencyExercise } from "./recorded-money.js";

// Export embeds the checked request and response digests in this script.
declare const RECORDED_PAIRS: readonly string[];
declare const RECORDED_RULES: boolean;
declare const RECORDED_FILES: Record<string, string> | null;
const slug = (document.currentScript as HTMLScriptElement | null)?.dataset.lesson;

type Kind = "money" | "values" | "filters" | "stems" | TextKind | "embedding";

async function recorded(index: number, kind: Kind): Promise<Uint8Array> {
  if (RECORDED_FILES) {
    const encoded = RECORDED_FILES[`${slug}/${kind}-${index}`];
    if (!encoded) throw new Error("The recording is unavailable.");
    const bytes = atob(encoded);
    if (bytes.length > 65536) throw Error("Invalid recording size.");
    return Uint8Array.from(bytes, (c) => c.charCodeAt(0));
  }
  const stream = kind !== "filters" && kind !== "stems" && kind !== "embedding";
  const response = await fetch(`./${kind}-${index}.pb${stream ? ".gz" : ""}`, { redirect: "error", mode: "same-origin" });
  if (!response.ok) throw new Error("The recording is unavailable.");
  const reader = response.body?.getReader();
  if (!reader) throw Error("Missing recording.");
  const data = new Uint8Array(65536);
  let at = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return data.subarray(0, at);
      if (value.length > data.length - at) throw Error("Invalid recording size.");
      data.set(value, at);
      at += value.length;
    }
  } finally {
    await reader.cancel();
  }
}

document.querySelectorAll<HTMLElement>('figure[data-turbo-kind="run"]').forEach((block, i) => {
  const name = block.dataset.turboName;
  if (!name) return;
  const kind = RECORDED_RULES && (name === "money" || name === "values" || name === "filters" || name === "stems" || isTextKind(name)) ? name : "embedding";
  if (kind === "embedding" && !supported(name)) return;
  const settings = settingsOf(block.attributes);
  const keys = ["model", "text", "query", "example", "k", "seed", "restarts"];
  const lesson = kind === "money" ? currencyExercise(settings)
    : kind === "stems" ? stemExercise(settings)
    : isTextKind(kind) ? textExercise(kind, settings)
    : kind === "values" ? ledgerExercise(settings)
    : kind === "filters" ? calendarExercise(settings)
    : exercise(name, Object.fromEntries(keys.map((key) => [key, settings.all(key)])));
  const run = el("button", { type: "button", class: "turbo-run", text: "Run" });
  const answer = el("div", { class: "turbo-answer", "aria-live": "polite" });
  const model = "request" in lesson ? lesson.request.modelName : "requests" in lesson ? lesson.requests[0].model : "";
  const note = el("p", { class: "turbo-note", text: model ? `Recorded with ${model}, revision 1 on CPU. The inputs are fixed.` : "Recorded on CPU with rules. The inputs are fixed." });
  const panel = el("div", { class: "turbo-live" }, note, run, answer);
  block.prepend(panel);
  run.addEventListener("click", async () => {
    run.disabled = true;
    try {
      const data = await recorded(i + 1, kind);
      if (!RECORDED_PAIRS.includes(lesson.pair(data))) throw new Error("The recording does not match this request.");
      await lesson.draw(answer, data);
      block.dataset.turboLive = "on";
    } catch (e) {
      block.dataset.turboLive = "off";
      answer.textContent = e instanceof Error ? e.message : "The recording could not be read.";
    } finally {
      run.disabled = false;
    }
  });
});
