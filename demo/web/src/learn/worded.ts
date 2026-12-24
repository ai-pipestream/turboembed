// A figure's sentence on the page: its words as text, and the names in
// it, such as a step's, set as code.

import { el } from "../dom.js";
import type { Sentence } from "../viz/sentence.js";

export const worded = (sentence: Sentence): (Node | string)[] => sentence.map((part) => (typeof part === "string" ? part : el("code", { text: part.code })));
