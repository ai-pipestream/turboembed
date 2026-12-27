// What one block of a lesson page saves for the blocks after it
// (docs/manual.md, A block that saves for a later block). A block that
// gets a document graph, or makes the ranges of a set of vectors, keeps
// the bytes here under the name its `save` setting gives, as a program
// would write a file of that name, and a later block reads them by the
// same name from the setting that names its input (`graph`, `ranges`).
// The bytes live as long as the page: nothing is stored.

const held = new Map<string, Uint8Array>();
// Keep the exact input with its graph, even when the reader has
// since run the block again under the same file name.
const sources = new WeakMap<Uint8Array, string>();
export const sourceOf = (bytes: Uint8Array): string | undefined => sources.get(bytes);
const watchers = new Map<string, Set<() => void>>();

/** Keeps `bytes` under `name`, in place of what was kept there, and tells who watches the name. */
export function keep(name: string, bytes: Uint8Array, source?: string): void {
  const copy = bytes.slice();
  held.set(name, copy);
  if (source !== undefined) sources.set(copy, source);
  for (const told of [...(watchers.get(name) ?? [])]) told();
}

/** The bytes kept under `name`, or undefined when no block has saved them yet. */
export function kept(name: string): Uint8Array | undefined {
  return held.get(name);
}

/** Calls `told` each time bytes are kept under `name`; the function returned stops it. */
export function watch(name: string, told: () => void): () => void {
  const set = watchers.get(name) ?? new Set<() => void>();
  watchers.set(name, set);
  set.add(told);
  return () => void set.delete(told);
}

/** What a block says when it is run before the block that saves `name`. */
export function missing(name: string): string {
  return `Run the first block of this lesson first. This block sends what that block saves as ${name}.`;
}

/** Forgets everything: for tests. */
export function clear(): void {
  held.clear();
  watchers.clear();
}
