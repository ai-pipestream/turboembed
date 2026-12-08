import { $, options, say } from "../dom.js";
import { busy } from "../act.js";

type Sample = { title: string; author: string; file: string; passage: string; chapter?: { title: string; last: string } };

async function asset(path: string): Promise<Response> {
  const response = await fetch("/samples/" + path);
  if (!response.ok) throw new Error(`Could not load sample data (HTTP ${response.status}).`);
  return response;
}

export async function init(): Promise<void> {
  const picker = $("sample-document") as HTMLSelectElement;
  const button = $("sample-load") as HTMLButtonElement;
  const field = $("analyze-text") as HTMLTextAreaElement;
  const note = $("sample-note");
  try {
    const entries: Sample[] = await (await asset("catalog.json")).json();
    options(picker, entries.map(s => s.file), entries.map(s => s.title), "No samples available");
    const length = $("sample-length") as HTMLSelectElement;
    const lengths = () => {
      const chapter = entries[picker.selectedIndex]?.chapter;
      options(length, chapter ? ["passage", "chapter", "full"] : ["passage", "full"],
        chapter ? ["Short passage", chapter.title, "Full text"] : ["Short passage", "Full text"]);
    };
    picker.addEventListener("change", lengths);
    lengths();
    button.disabled = entries.length === 0;
    button.addEventListener("click", () => void busy(button, async () => {
      const sample = entries[picker.selectedIndex];
      const selection = length.value;
      const original = field.value;
      try {
        const text = await (await asset("texts/" + encodeURIComponent(sample.file))).text();
        if (picker.value !== sample.file || length.value !== selection) {
          return say(note, "The sample selection changed. Click Load sample to load your selection.");
        }
        if (field.value !== original) return say(note, "The document was edited while loading. Load the sample again to replace it.");
        const start = text.indexOf(sample.passage);
        if (start < 0) throw new Error("The passage could not be found in the sample.");
        const passage = text.slice(start).split(/\r?\n\s*\r?\n/, 1)[0];
        let excerpt = selection === "full" ? text : passage;
        if (selection === "chapter" && sample.chapter) {
          const end = text.indexOf(sample.chapter.last, start);
          if (end < 0) throw new Error("The chapter ending could not be found in the sample.");
          excerpt = text.slice(start, end + sample.chapter.last.length);
        }
        field.value = excerpt;
        field.dispatchEvent(new Event("input", { bubbles: true }));
        say(note, `${sample.title} · ${sample.author} · ${selection === "full" ? "Full text" : selection === "chapter" ? sample.chapter?.title : "Short passage"}`);
      } catch (e) {
        say(note, String(e), "error");
      }
    }));
  } catch (e) {
    say(note, String(e), "error");
  }
}
