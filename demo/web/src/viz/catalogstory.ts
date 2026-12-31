// What `run catalog` tells of one entry: its place among everything the
// catalog lists, which of its licences puts it on its shelf, what a user
// would have to accept, and that listed, installed and loaded are three
// things. learn/catalogview.ts draws it.

import { count, listed, quoted, say, type Sentence } from "./sentence.js";

export interface Licensed {
  name: string;
  licence: string;
}

export interface CatalogDoc {
  entries: readonly { id: string; licenceClass: string }[];
  id: string;
  version: string;
  licence: string;
  licenceClass: string;
  sources: readonly Licensed[];
  terms: readonly string[];
  files: number;
  bytes: number;
  installed: boolean;
  /** The names under which the server serves a model that carries the entry's name. */
  loaded: readonly string[];
}

/** The shelves from the least to the most restrictive, as docs/zoo.md orders the classes. */
const SHELVES = [
  { cls: "CLASS_PERMISSIVE", name: "permissive", means: "nothing to accept, and it may be passed on with the credit its licence asks for" },
  { cls: "CLASS_LGPL", name: "LGPL", means: "you accept the licence before you fetch it, and this project ships no copy" },
  { cls: "CLASS_SHARE_ALIKE", name: "share-alike", means: "you accept the licence before you fetch it, and this project ships no copy" },
  { cls: "CLASS_GPL", name: "GPL", means: "you accept the licence before you fetch it, and this project ships no copy" },
  { cls: "CLASS_LOCAL_ONLY", name: "local only", means: "you accept the terms before you fetch it, and it stays on your own machine" },
];

export interface Shelf {
  cls: string;
  name: string;
  means: string;
  ids: readonly string[];
}

/** The shelves that hold something, the friendliest first. A class this page doesn't know keeps its own name. */
export function shelves(doc: CatalogDoc): Shelf[] {
  const known = new Set(SHELVES.map((s) => s.cls));
  const others = [...new Set(doc.entries.map((e) => e.licenceClass))].filter((cls) => !known.has(cls)).map((cls) => ({ cls, name: cls, means: "look it up in the class table" }));
  return [...SHELVES, ...others].map((s) => ({ ...s, ids: doc.entries.filter((e) => e.licenceClass === s.cls).map((e) => e.id) })).filter((s) => s.ids.length);
}

const thousands = (n: number): string => n.toLocaleString("en-US");
const shelfOf = (doc: CatalogDoc): string => SHELVES.find((s) => s.cls === doc.licenceClass)?.name ?? doc.licenceClass;

export type Stage = "shelves" | "entry" | "licence" | "states";

export function catalogStory(doc: CatalogDoc): { says: Sentence; stage: Stage }[] {
  const kinds = shelves(doc);
  const sources = doc.sources.length ? ` Trained on ${listed(doc.sources.map((s) => `${s.name} (${s.licence})`))}.` : " It names no training data.";
  return [
    { says: say`The catalog lists ${count(doc.entries.length, "thing")} on ${count(kinds.length, "shelf", "shelves")}. Reading the list downloads none of them.`, stage: "shelves" },
    { says: say`This is ${quoted(doc.id)}, version ${doc.version}: ${count(doc.files, "file")}, ${thousands(doc.bytes)} bytes.`, stage: "entry" },
    { says: say`Its own licence is ${doc.licence}.${sources} The strictest of these picks the shelf: ${shelfOf(doc)}.`, stage: "licence" },
    {
      says: say`${doc.terms.length ? `To install it, you'd first accept ${listed(doc.terms)}. You haven't done that by reading this.` : "There are no terms to accept before you install it."} Listed, installed and loaded are three different things.`,
      stage: "states",
    },
  ];
}

export interface State {
  name: string;
  yes: boolean;
  what: string;
}

export const states = (doc: CatalogDoc): State[] => [
  { name: "Listed", yes: true, what: "the catalog knows where to get it" },
  { name: "Installed", yes: doc.installed, what: doc.installed ? "its files are in the catalog's folder" : "its files aren't in the catalog's folder" },
  { name: "Loaded", yes: doc.loaded.length > 0, what: doc.loaded.length ? `the server answers with ${listed(doc.loaded)}` : "the server has no model of that name in memory" },
];

export const shelfReads = (doc: CatalogDoc, i: number): Sentence => {
  const s = shelves(doc)[i];
  return say`${count(s.ids.length, "entry", "entries")} of the class ${s.cls}: ${s.means}.`;
};
