// Static export only. The response lives in the same folder as the page.
import { el } from "../dom.js";
import { settingsOf } from "./contract.js";
import { exercise, supported } from "./recording.js";

// Export embeds the checked request and response digests in this script.
declare const RECORDED_PAIRS: readonly string[];

async function recorded(index: number): Promise<Uint8Array> {
  const response = await fetch(`./embedding-${index}.pb`, { redirect: "error", mode: "same-origin" });
  if (!response.ok) throw new Error("The recording is unavailable.");
  return new Uint8Array(await response.arrayBuffer());
}

document.querySelectorAll<HTMLElement>('figure[data-turbo-kind="run"]').forEach((block, i) => {
  const name = block.dataset.turboName;
  if (!name || !supported(name)) return;
  const settings = settingsOf(block.attributes);
  if (name === "centroids" && settings.one("model") === "potion-multilingual-128M") return;
  const keys = ["model", "text", "query", "example", "k", "seed", "restarts"];
  const lesson = exercise(name, Object.fromEntries(keys.map((key) => [key, settings.all(key)])));
  const run = el("button", { type: "button", class: "turbo-run", text: "Run" });
  const answer = el("div", { "aria-live": "polite" });
  const note = el("p", { class: "turbo-note", text: `Recorded with ${lesson.request.modelName}, revision 1 on CPU. The inputs are fixed.` });
  const panel = el("div", { class: "turbo-live" }, note, run, answer);
  block.prepend(panel);
  run.addEventListener("click", async () => {
    run.disabled = true;
    try {
      const data = await recorded(i + 1);
      if (!RECORDED_PAIRS.includes(lesson.pair(data))) throw new Error("The recording does not match this request.");
      lesson.draw(answer, data);
      block.dataset.turboLive = "on";
    } catch (e) {
      block.dataset.turboLive = "off";
      answer.textContent = e instanceof Error ? e.message : "The recording could not be read.";
    } finally {
      run.disabled = false;
    }
  });
});
