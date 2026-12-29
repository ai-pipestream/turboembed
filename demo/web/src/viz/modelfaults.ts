// A refused or failed call of `run models` as a card says it: one plain
// sentence chosen by the call, its gRPC status and the server's own code,
// then where that leaves the model, and the server's words apart from it
// for a reader who wants them. No page here: tested under Node.

import { Code, ConnectError } from "@connectrpc/connect";
import { size } from "../dom.js";
import { codeName } from "../errors.js";
import { licenceName } from "./modelterms.js";
import { listed } from "./streamstory.js";

/** A failure as a card shows it. `said` is the server's own words, "" for a failure of the page's own. */
export interface Fault {
  sentence: string;
  said: string;
}

/** The summary of the server's own words. */
export const SAID = "What the server said";

/** What a failure happened to: the model, the user, the licences its card asks for, and the file on its way. */
export interface About {
  id: string;
  name: string;
  user: string;
  licences: readonly string[];
  /** The path of the file the server last said it asked for, "" before the first. */
  file: string;
  /** Whether the install had said that every file is checked. */
  verified: boolean;
}

/** The numbers of the server's codes (`turbo-code`) that a card has a sentence for. */
const CODE = {
  invalidArgument: 256,
  invalidState: 261,
  outOfMemory: 768,
  busy: 769,
  capacity: 771,
  deviceNotFound: 1024,
  deviceUnavailable: 1025,
  runtime: 1026,
  notFound: 1280,
  invalid: 1281,
  integrity: 1282,
  noArtifact: 1283,
};

const turboCode = (e: ConnectError): number => Number(e.metadata.get("turbo-code") ?? 0);

/**
 * Whether a call got no answer at all: the server stopped, or the
 * workbench in front of it did. A connection that breaks in the middle of
 * an answer has the status UNKNOWN, with none of the server's own codes.
 */
function away(e: ConnectError): boolean {
  return e.cause instanceof TypeError || ((e.code === Code.Unavailable || e.code === Code.Unknown) && !turboCode(e));
}

/** A status in words: `permission denied`. */
export function statusWords(code: Code): string {
  return codeName(code).replaceAll("_", " ");
}

/** A status as gRPC writes it: `PERMISSION_DENIED`. */
export function statusName(code: Code): string {
  return codeName(code).toUpperCase();
}

/** The server's words, whole: its status, and its message with its own code. */
function saidOf(e: ConnectError): string {
  return `${statusName(e.code)}: ${e.rawMessage}`;
}

/** `64 MiB`, `586.2 MiB`: a size with no `.0`. */
const sized = (bytes: bigint): string => size(bytes).replace(".0 ", " ");

/**
 * What the server said of a file's own address. One message names every
 * place it tried: a store it was given, the address in the catalog, then
 * the same address as a registry's (`GET URL: STORE: ERROR; origin:
 * address: ERROR; registry: ERROR`).
 */
function atAddress(message: string): string {
  return /^.*(?:: |; )address: (.*?)(?:; registry: .*)?$/.exec(message)?.[1] ?? message;
}

/** A file whose fetch failed: the address answered with a status, was not reached at all, or stopped. */
function fetchFault(message: string, file: string): string {
  const what = file || "a file";
  const answered = /http status: (\d{3})/.exec(message);
  if (answered) return `The server could not download ${what}: its address answered ${answered[1]}.`;
  if (/timeout: (?!resolve|connect)/i.test(message)) return `The server could not download ${what}: its address stopped answering.`;
  if (/host not found|failed to lookup address|connection failed|connection refused|timeout: (?:resolve|connect)|network is unreachable|no route to host/i.test(message)) return `The server could not reach the address of ${what}. Check that this machine is online.`;
  return `The server could not download ${what}.`;
}

/** What a file that failed a check failed, by the server's name for the check. */
const CHECKS: Record<string, string> = {
  size: "its size is",
  "SHA-256": "its SHA-256 is",
  "SHA-512": "its SHA-512 is",
  "download size": "the size of its download is",
  "download SHA-256": "the SHA-256 of its download is",
  "unpacked file": "what its download unpacks to is",
};

const CHECKED = new RegExp(`([^:;]+): (${Object.keys(CHECKS).join("|")}) is .*, the index says `);

/** A file that is not the one the catalog lists: `ID/weights/model.safetensors: SHA-256 is A, the index says B`. */
function checkFault(message: string, about: About): string {
  const found = CHECKED.exec(message);
  if (!found) return "The server checked the files, and they are not the ones the catalog lists.";
  const file = found[1].trim().replace(`${about.id}/`, "");
  return `The server checked ${file} and did not keep it: ${CHECKS[found[2]]} not what the catalog lists.`;
}

/** The disk has no room, from the server's own count: `ID needs N bytes and a margin of M bytes; the cache's file system has F free`. */
function roomFault(message: string): string {
  const n = /needs (\d+) bytes and a margin of (\d+) bytes; .* has (\d+) free/.exec(message);
  if (!n) return "The server's disk has no room for this model.";
  return `The server's disk has no room for this model: it needs ${sized(BigInt(n[1]))} with ${sized(BigInt(n[2]))} to spare, and ${sized(BigInt(n[3]))} are free.`;
}

const unagreed = (about: About, before: string): string => {
  const licences = about.licences.length ? listed(about.licences.map(licenceName)) : "this model's terms";
  return `The server has no agreement from ${about.user || "you"} to ${licences}, and it needs one before it ${before} the model.`;
};

/** The server's message without its machine code. */
function unmarked(message: string): string {
  return message.replace(/^TURBO_E_[A-Z0-9_]+(?: field \d+)?: /, "");
}

const refused = (e: ConnectError): string => `The server refused: ${statusWords(e.code)}.`;

function installSentence(e: ConnectError, about: About): string {
  const message = unmarked(e.rawMessage);
  switch (turboCode(e)) {
    case CODE.busy:
      return "The server is busy with another install, and it takes one at a time. Try again when that one has ended.";
    case CODE.notFound:
      return `The server's catalog has no entry named ${about.id}.`;
    case CODE.invalidState:
      return wantsAgreement(e) ? unagreed(about, "fetches") : refused(e);
    case CODE.capacity:
      return roomFault(message);
    case CODE.integrity:
      return checkFault(message, about);
    case CODE.runtime: {
      if (!message.startsWith("GET ")) return /no space left/i.test(message) ? "The server's disk is full." : refused(e);
      // A file is checked as it arrives from each place, so one that fails is in the same message as an address that fails.
      const said = atAddress(message);
      return CHECKED.test(said) ? checkFault(said, about) : fetchFault(said, about.file);
    }
    default:
      return refused(e);
  }
}

/** What the page says of a model whose install failed: installed only when the server had checked every file. */
const NOT_INSTALLED = "The model is not installed.";
const NOT_LOADED = "The model's files are installed, and the model is not loaded.";

/** A failure as the page's own code raised it: its message, with nothing the server said. */
const own = (e: unknown, after: string): Fault => ({ sentence: `${e instanceof Error ? e.message : String(e)} ${after}`, said: "" });

/** An `InstallModel` call that failed. */
export function installFault(e: unknown, about: About): Fault {
  const after = about.verified ? NOT_LOADED : NOT_INSTALLED;
  if (!(e instanceof ConnectError)) return own(e, after);
  // With no answer the page does not know how the install ended: the server may have gone on with it.
  if (away(e)) return { sentence: about.verified ? `The server stopped answering. ${after}` : "The server stopped answering before it said that the model is installed. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `${installSentence(e, about)} ${after}`, said: saidOf(e) };
}

/** Whether `LoadBundle` was refused because the server serves the name already, which leaves the model loaded. */
export function alreadyServed(e: unknown): boolean {
  return e instanceof ConnectError && /a model named .+ is already served/.test(e.rawMessage);
}

/** Whether a call was refused for want of an agreement, so that the card has to ask again. */
export function wantsAgreement(e: unknown): boolean {
  return e instanceof ConnectError && turboCode(e) === CODE.invalidState && /has not accepted/.test(e.rawMessage);
}

function loadSentence(e: ConnectError, about: About): string {
  switch (turboCode(e)) {
    case CODE.invalidState:
      return wantsAgreement(e) ? unagreed(about, "loads") : refused(e);
    case CODE.outOfMemory:
      return "The server has too little memory left for this model.";
    case CODE.deviceNotFound:
      return "The server has no device that can run this model.";
    case CODE.deviceUnavailable:
      return "The device for this model cannot be used now: it may be busy or gone.";
    case CODE.notFound:
    case CODE.invalid:
    case CODE.integrity:
    case CODE.noArtifact:
      return "The server could not read the model from its files.";
    default:
      // A server that was started without --admin does not serve this call at all.
      if (e.code === Code.Unimplemented) return "This server does not load a model while it runs: it was started without --admin.";
      return refused(e);
  }
}

/** A `LoadBundle` call, or the `ListInstalledModels` before it, that failed. */
export function loadFault(e: unknown, about: About): Fault {
  // A failure of the page's own here is the folder that the server no longer lists: nothing is known of the files then.
  if (!(e instanceof ConnectError)) return { sentence: e instanceof Error ? e.message : String(e), said: "" };
  if (away(e)) return { sentence: "The server stopped answering before it said that the model is loaded. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `${loadSentence(e, about)} ${NOT_LOADED}`, said: saidOf(e) };
}

/** What the page says when an install ended with no folder named in it. */
export const NO_DIR = "The server ended the install without saying where the model is.";

/** What the page says when the server lists no folder for a model it had listed as installed. */
export const noFolder = (id: string): string => `The server lists no folder for ${id} any more. Click Run to read its catalog again.`;

/** A `RecordLicenceAcceptance` call for `licence` that failed; `installed` when the model's files are there already. */
export function agreeFault(e: unknown, licence: string, installed: boolean): Fault {
  const after = `Your agreement to ${licenceName(licence)} is not recorded. ${installed ? NOT_LOADED : NOT_INSTALLED}`;
  if (!(e instanceof ConnectError)) return own(e, after);
  return { sentence: `${away(e) ? "The server did not answer." : refused(e)} ${after}`, said: saidOf(e) };
}

/** Whether a try was refused because the server does not serve the model any more, so that the card is not loaded. */
export function notServed(e: unknown): boolean {
  return e instanceof ConnectError && turboCode(e) === CODE.notFound && /no model .+ is served here/.test(e.rawMessage);
}

/** The call that tries a loaded model on the sample failed: the model stays loaded, unless the server says otherwise or nothing. */
export function tryFault(e: unknown): Fault {
  if (!(e instanceof ConnectError)) return { sentence: `The model is loaded, and this page could not read its answer to the sample: ${e instanceof Error ? e.message : String(e)}.`, said: "" };
  if (notServed(e)) return { sentence: "The server does not serve this model any more: it was unloaded, or the server was started again.", said: saidOf(e) };
  if (away(e)) return { sentence: "The server stopped answering while the model ran on the sample. Look at its terminal, then click Run.", said: saidOf(e) };
  return { sentence: `The model is loaded, and the call to try it on the sample failed (${statusName(e.code)}).`, said: saidOf(e) };
}
