// "Show the call": what a run block sends, read from the generated
// descriptors so it is never a hand-written copy of the proto. The
// method by its full name, and each field of the request message with
// its type and the value this block sets.

import type { DescField, DescMessage, DescMethod, Message } from "@bufbuild/protobuf";
import { el, table } from "../dom.js";
import { path } from "./contract.js";

/** A field's type as the proto writes it: `string`, `repeated InferInputTensor`, `map<string, InferParameter>`. */
export function typeOf(f: DescField): string {
  const one = (): string => {
    if (f.message) return f.message.name;
    if (f.enum) return f.enum.name;
    return f.scalar === undefined ? "" : SCALAR[f.scalar] ?? "";
  };
  if (f.fieldKind === "list") return `repeated ${one()}`;
  if (f.fieldKind === "map") return `map<${SCALAR[f.mapKey] ?? "?"}, ${f.mapKind === "message" ? f.message.name : f.mapKind === "enum" ? f.enum.name : SCALAR[f.scalar] ?? "?"}>`;
  return one();
}

// ScalarType's numbers (descriptor.proto), by the names a .proto file uses.
const SCALAR: Record<number, string> = {
  1: "double", 2: "float", 3: "int64", 4: "uint64", 5: "int32", 6: "fixed64", 7: "fixed32", 8: "bool", 9: "string",
  12: "bytes", 13: "uint32", 15: "sfixed32", 16: "sfixed64", 17: "sint32", 18: "sint64",
};

const SHOWN = 4;
const DEPTH = 4;

function quoted(text: string): string {
  return `"${text.length > 80 ? `${text.slice(0, 79)}\u2026` : text}"`;
}

/** Bytes that are text read as the text, as a client library sends it; any others by their length. */
function bytes(b: Uint8Array): string {
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(b);
    // Text has no control characters but line breaks (Windows' too) and tabs.
    for (const ch of text) if (ch < " " && ch !== "\n" && ch !== "\r" && ch !== "\t") return `${b.length} bytes`;
    return quoted(text);
  } catch {
    return `${b.length} bytes`;
  }
}

/** One value of field `f`: a scalar, an enum value by name, or a message in braces. */
function one(f: DescField, v: unknown, depth: number): string {
  if (typeof v === "string") return quoted(v);
  if (v instanceof Uint8Array) return bytes(v);
  if (typeof v === "number" && f.enum) return f.enum.value[v]?.name ?? String(v);
  if (typeof v === "number" || typeof v === "bigint" || typeof v === "boolean") return String(v);
  if (f.message && typeof v === "object" && v !== null) return depth >= DEPTH ? "{\u2026}" : `{${textOf(f.message, v as Record<string, unknown>, depth + 1)}}`;
  return "";
}

/** What `message` holds for `f`, in a line; "" when the field is left unset. */
export function valueOf(f: DescField, message: Record<string, unknown>, depth = 0): string {
  let v = message[f.localName];
  if (f.oneof) {
    const chosen = message[f.oneof.localName] as { case?: string; value?: unknown } | undefined;
    v = chosen?.case === f.localName ? chosen.value : undefined;
  }
  if (v === undefined || v === null) return "";
  if (f.fieldKind === "list") {
    const items = v as unknown[];
    if (!items.length) return "";
    const shown = items.slice(0, SHOWN).map((x) => one(f, x, depth));
    return `[${shown.join(", ")}${items.length > SHOWN ? `, \u2026 ${items.length} in all` : ""}]`;
  }
  if (f.fieldKind === "map") {
    const entries = Object.entries(v as object);
    if (!entries.length) return "";
    const shown = entries.slice(0, SHOWN).map(([k, x]) => `${k}: ${one(f, x, depth)}`);
    return `{${shown.join(", ")}${entries.length > SHOWN ? `, \u2026 ${entries.length} in all` : ""}}`;
  }
  // A scalar at its default is not sent, unless the field tracks presence.
  const unset = v === "" || v === 0 || v === false || v === 0n || (v instanceof Uint8Array && !v.length);
  if (unset && !f.oneof && !f.proto.proto3Optional) return "";
  return one(f, v, depth);
}

/**
 * The fields `message` sets, as `name: value` pairs with the proto's own
 * field names: close to the protobuf text format, and to what a reader
 * writes in any other language's client.
 */
export function textOf(desc: DescMessage, message: Record<string, unknown>, depth = 0): string {
  const out: string[] = [];
  for (const f of desc.fields) {
    const s = valueOf(f, message, depth);
    if (s) out.push(`${f.name}: ${s}`);
  }
  return out.join(", ");
}

/** The fields of `schema` with what `request` sets, as rows of name, type and value. */
export function fieldRows(schema: DescMessage, request: Message): string[][] {
  const set = request as unknown as Record<string, unknown>;
  return schema.fields.map((f) => [f.name, typeOf(f), valueOf(f, set) || "not set"]);
}

/** The panel's contents for `method` and the `request` the block makes. */
export function callPanel(method: DescMethod, request: Message): HTMLElement {
  return el(
    "div",
    { class: "turbo-call-body" },
    el("p", {}, "Method: ", el("code", { text: path(method).slice(1) })),
    el("p", {}, "Request: ", el("code", { text: method.input.typeName }), ", sent as binary protobuf. Answer: ", el("code", { text: method.output.typeName }), "."),
    el("div", { class: "turbo-scroll", tabindex: "0", role: "group", "aria-label": "The request's fields" }, table(["field", "type", "this block sends"], fieldRows(method.input, request), "turbo-fields")),
  );
}
