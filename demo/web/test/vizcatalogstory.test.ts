// The four frames of `run catalog`, for the two entries of the lesson.
import assert from "node:assert/strict";
import { test } from "node:test";
import { catalogStory, shelfReads, shelves, states, type CatalogDoc } from "../src/viz/catalogstory.js";
import { plain } from "../src/viz/sentence.js";

const entry = (id: string, licenceClass: string) => ({ id, licenceClass });
const POTION: CatalogDoc = {
  entries: [entry("urchade-gliner-small-v2.1", "CLASS_LOCAL_ONLY"), entry("minishlab-potion-base-8m", "CLASS_PERMISSIVE"), entry("deepset-roberta-base-squad2", "CLASS_SHARE_ALIKE"), entry("minilm", "CLASS_PERMISSIVE")],
  id: "minishlab-potion-base-8m", version: "1", licence: "MIT", licenceClass: "CLASS_PERMISSIVE",
  sources: [{ name: "allenai/c4", licence: "ODC-By-1.0" }], terms: [], files: 4, bytes: 30981519, installed: false, loaded: ["potion-base-8M", "potion-base-8M-fast"],
};
const GLINER: CatalogDoc = {
  ...POTION, id: "urchade-gliner-small-v2.1", version: "4e09", licence: "Apache-2.0", licenceClass: "CLASS_LOCAL_ONLY",
  sources: [{ name: "urchade/pile-mistral-v0.1", licence: "Apache-2.0" }, { name: "The Pile", licence: "LicenseRef-RestrictedPublic" }], terms: ["LicenseRef-RestrictedPublic"], files: 2, bytes: 610652711, loaded: [],
};
const says = (doc: CatalogDoc): string[] => catalogStory(doc).map((f) => plain(f.says));

test("the friendliest shelf comes first, whatever the order of the list, and empty ones are left out", () => {
  assert.deepEqual(shelves(POTION).map((s) => [s.name, s.ids.length]), [["permissive", 2], ["share-alike", 1], ["local only", 1]]);
  assert.equal(says(POTION)[0], "The catalog lists 4 things on 3 shelves. Reading the list downloads none of them.");
  assert.equal(plain(shelfReads(POTION, 2)), "1 entry of the class CLASS_LOCAL_ONLY: you accept the terms before you fetch it, and it stays on your own machine.");
});

test("a class the page does not know keeps its own name instead of vanishing", () => {
  const doc = { ...POTION, entries: [...POTION.entries, entry("new", "CLASS_NEW")], licenceClass: "CLASS_NEW" };
  assert.equal(shelves(doc).at(-1)!.name, "CLASS_NEW");
  assert.ok(says(doc)[2].endsWith("The strictest of these picks the shelf: CLASS_NEW."));
});

test("the training data can put a friendly licence on the strictest shelf", () => {
  assert.equal(says(GLINER)[2], "Its own licence is Apache-2.0. Trained on urchade/pile-mistral-v0.1 (Apache-2.0) and The Pile (LicenseRef-RestrictedPublic). The strictest of these picks the shelf: local only.");
  assert.ok(says(GLINER)[3].startsWith("To install it, you'd first accept LicenseRef-RestrictedPublic. You haven't done that by reading this."));
  assert.ok(says(POTION)[3].startsWith("There are no terms to accept before you install it."));
});

test("listed, installed and loaded are answered one by one", () => {
  assert.deepEqual(states(POTION).map((s) => [s.name, s.yes]), [["Listed", true], ["Installed", false], ["Loaded", true]]);
  assert.equal(states(POTION)[2].what, "the server answers with potion-base-8M and potion-base-8M-fast");
  assert.deepEqual(states({ ...GLINER, installed: true }).map((s) => s.yes), [true, true, false]);
  assert.equal(says(POTION)[1], "This is “minishlab-potion-base-8m”, version 1: 4 files, 30,981,519 bytes.");
});
