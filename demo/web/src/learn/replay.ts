// Static export only. The response lives in the same folder as the page.
import { el } from "../dom.js";
import { settingsOf } from "./contract.js";
import { exercise, supported } from "./recording.js";
import { currencyExercise } from "./recorded-money.js";

// Export embeds the checked request and response digests in this script.
declare const RECORDED_PAIRS: readonly string[];
declare const RECORDED_MONEY: boolean;

async function recorded(index: number, stream: boolean): Promise<Uint8Array> {
  const response = await fetch(stream ? `./money-${index}.pb.gz` : `./embedding-${index}.pb`, { redirect: "error", mode: "same-origin" });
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
  const stream = RECORDED_MONEY && name === "money";
  if (!name || (!stream && !supported(name))) return;
  const settings = settingsOf(block.attributes);
  const keys = ["model", "text", "query", "example", "k", "seed", "restarts"];
  const lesson = stream ? currencyExercise(settings) : exercise(name, Object.fromEntries(keys.map((key) => [key, settings.all(key)])));
  const run = el("button", { type: "button", class: "turbo-run", text: "Run" });
  const answer = el("div", { class: "turbo-answer", "aria-live": "polite" });
  const note = el("p", { class: "turbo-note", text: "request" in lesson ? `Recorded with ${lesson.request.modelName}, revision 1 on CPU. The inputs are fixed.` : "Recorded on CPU with currency rules. The text, dates and currency settings are fixed." });
  const panel = el("div", { class: "turbo-live" }, note, run, answer);
  block.prepend(panel);
  run.addEventListener("click", async () => {
    run.disabled = true;
    try {
      const data = await recorded(i + 1, stream);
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
