// The workbench's sample texts as the lessons' blocks load them: the
// catalog, which has their titles, and each text by its file name. Both
// are loaded once, whichever block asks first.

import { asset } from "../samples.js";
import type { Pick, Settings } from "./contract.js";

/** One sample text of the workbench, as its catalog lists it. */
export interface Sample {
  title: string;
  file: string;
}

/**
 * How a block loads a sample file: the workbench's own loader, the
 * page's one way to the sample texts. Tests put their own data here.
 */
export const samples = { load: asset };

let catalog: Sample[] | null = null;
const texts = new Map<string, string>();

async function loaded(path: string): Promise<Response> {
  try {
    return await samples.load(path);
  } catch (e) {
    const status = /HTTP (\d+)/.exec(e instanceof Error ? e.message : String(e))?.[1];
    throw new Error(`the sample texts could not be loaded${status ? ` (HTTP ${status})` : ""}`);
  }
}

/** Loads the catalog and the text `file`, for a recipe's `ready`. */
export async function loadSample(file: string): Promise<void> {
  catalog ??= (await (await loaded("catalog.json")).json()) as Sample[];
  if (!texts.has(file)) texts.set(file, await (await loaded(`texts/${encodeURIComponent(file)}`)).text());
}

/** The sample a block names. */
export const sampleFile = (settings: Settings): string => settings.one("sample") ?? "";

/** Whether the catalog is there: a page away from the workbench has none. */
export const listed = (): boolean => catalog !== null;

/** The text of `file`, once it is loaded. */
export function sampleText(file: string): string {
  const text = texts.get(file);
  if (text === undefined) throw new Error(`the sample text ${file} is not loaded yet`);
  return text;
}

/** The title of `file`, or its name when the catalog has none. */
export const sampleTitle = (file: string): string => catalog?.find((s) => s.file === file)?.title ?? file;

/** The choice among the samples, the block's own first. */
export function samplePick(own: string): Pick {
  const all = catalog ?? [];
  const ordered = [...all.filter((s) => s.file === own), ...all.filter((s) => s.file !== own)];
  return { kind: "choice", key: "sample", label: "Text", options: ordered.map((s) => ({ value: s.file, label: s.title })) };
}
