// What a lesson needs from the server, held against what the server
// says it serves. The lesson's header lists its needs; the page reads
// them from the rendered `li.lesson-need` elements and asks here which
// are missing, and what provides each. The arithmetic is apart from the
// page so it is tested without a browser.

import { Code, ConnectError } from "@connectrpc/connect";
import { explain } from "../errors.js";
import type { CapabilitiesResponse, ProfileCapabilities } from "../gen/turbo_analysis_pb.js";

const NO_ANSWER = "The server did not answer, so this lesson's calls cannot run. Start turbo-kserve and load the page again.";

/**
 * Why the page has no answer about what the server serves, from the
 * failed `Capabilities` call: a workbench that asks for its token is
 * not a server that is down, and the reader is told which it is.
 */
export function down(e: unknown): string {
  if (ConnectError.from(e).code === Code.Unauthenticated) {
    return "This workbench requires a bearer token. Enter it in the Bearer token box at the top of the workbench, then open Learn from there in the same browser tab.";
  }
  return `The workbench couldn't check which models and features are available. ${explain(e).text}`;
}

/**
 * Why the page holds every block back while the server is up and not
 * yet ready: it is loading its models, and what it lists is not yet
 * what it will serve. `asking` is whether the page will ask again by
 * itself.
 */
export function loading(asking: boolean): string {
  const still = "The server is still loading its models.";
  return asking ? `${still} The Run button will be available when the required models are ready.` : `${still} Refresh this page once the models have loaded.`;
}

/** The steps only a loaded model's head runs: the tagger's, and the two open-schema ones. */
const headStep = (step: string): boolean => step.startsWith("turbo-tagger:") || step === "turbo:gliner" || step === "turbo:zero-shot-relations";

/** A requirement of a profile (`required_bundles`), in words, with its name. */
function model(requirement: string): string {
  if (requirement === "TASK_EMBED") return "an embedding model (TASK_EMBED)";
  if (requirement.startsWith("TASK_")) return `a model with the ${requirement.slice(5).toLowerCase().replaceAll("_", " ")} task (${requirement})`;
  if (requirement === "embed.sparse") return "an embedding model that gives learned sparse terms (embed.sparse)";
  if (requirement === "head.any") return "a model with a task head (head.any)";
  return `a model with the ${requirement.slice(5)} head (${requirement})`;
}

/**
 * Which of `profile`'s required bundles no loaded model provides, as
 * the server holds them when the profile runs. The server lists every
 * profile it knows, whatever is loaded, so a profile that is listed is
 * not yet one that runs. A requirement this page does not know is not
 * held back here: the call itself answers.
 */
export function lacking(profile: ProfileCapabilities, served: CapabilitiesResponse): string[] {
  const loaded = served.bundles;
  return profile.requiredBundles.filter((r) => {
    if (r.startsWith("TASK_")) return !loaded.some((b) => b.task === r);
    if (r === "embed.sparse") return !loaded.some((b) => b.sparseEmbeddings === true);
    if (r === "head.any") return !loaded.some((b) => b.headSteps.length > 0);
    if (r.startsWith("head.")) return !loaded.some((b) => b.headSteps.includes(`turbo-tagger:${r.slice(5)}`));
    return false;
  });
}

const LOAD = "Open the Models tab to check which models are available. If you run the server, load a compatible model with --model bundle=DIR,device=cpu.";

/** One need: its kind (`task`, `profile`, `step`, `write`) and its name. */
export interface Need {
  kind: string;
  name: string;
}

/**
 * Why `need` is not met, with what provides it, or "" when it is met.
 * `served` is null when the server did not answer, and then every need
 * is unmet for that one reason, `down`. `forwarded` is null when the
 * bridge did not say which writes it forwards, and then a write is not
 * held back here: the call itself answers.
 */
export function unmet(need: Need, served: CapabilitiesResponse | null, forwarded: string[] | null, down = NO_ANSWER): string {
  if (!served) return down;
  const name = need.name;
  if (need.kind === "task") {
    // A lesson writes `extractive-qa`; the server's enum is TASK_EXTRACTIVE_QA.
    const task = `TASK_${name.toUpperCase().replaceAll("-", "_")}`;
    if (served.bundles.some((b) => b.task === task)) return "";
    if (name === "embed") return `This lesson needs an embedding model. ${LOAD}`;
    return `No loaded model supports the ${name} task. ${LOAD}`;
  }
  if (need.kind === "profile") {
    const profile = served.profiles.find((p) => p.name === name);
    if (!profile) return `The server has no profile named ${name}. Add it to the server's configuration file (--config) and start the server again.`;
    const lacks = lacking(profile, served);
    if (!lacks.length) return "";
    return `The profile ${name} needs ${lacks.map(model).join(" and ")}, and none is loaded. ${LOAD}`;
  }
  if (need.kind === "step") {
    // A loaded model's head brings the step, and `turbo-tagger:heads` is every head a model has.
    if (served.bundles.some((b) => b.headSteps.includes(name) || (name === "turbo-tagger:heads" && b.headSteps.length > 0))) return "";
    if (headStep(name)) return `None of the loaded models supports this operation. It needs the step ${name}. ${LOAD}`;
    // A profile that lists the step runs it once its own models are loaded.
    const listing = served.profiles.filter((p) => p.steps.includes(name));
    if (listing.length && !listing.some((p) => !lacking(p, served).length)) {
      const [first] = listing;
      return `This operation needs the profile ${first.name}, and that profile's models are not loaded: it needs ${lacking(first, served).map(model).join(" and ")}. It needs the step ${name}. ${LOAD}`;
    }
    // Any other step may be one the server runs with no model, which it
    // does not list: the page does not hold it back, and the call answers.
    return "";
  }
  if (need.kind === "write") {
    // A lesson names the method (`IndexDocuments`) or its whole path.
    const whole = name.replace(/^\//, "");
    const is = (path: string): boolean => (whole.includes("/") ? path === `/${whole}` : path.endsWith(`/${whole}`));
    const answered = served.methods.find(is);
    if (served.methods.length && !answered) return `This server cannot run ${whole}. The running build does not include that call.`;
    // The bridge must forward the very method the server answers, not
    // another service's method of the same short name.
    const sent = (path: string): boolean => (answered ? path === answered : is(path));
    if (forwarded && !forwarded.some(sent)) {
      const path = (answered ?? whole).replace(/^\//, "");
      return `The workbench does not forward ${whole}, a call that changes the server. Start the server with --admin and --workbench-allow ${path} (--allow on turbo-kserve-demo).`;
    }
    return "";
  }
  return `This lesson has an unrecognized requirement "${need.kind} ${name}".`;
}

/** Every unmet need's reason, in the lesson's order, each once. */
export function missing(needs: Need[], served: CapabilitiesResponse | null, forwarded: string[] | null, down?: string): string[] {
  const out: string[] = [];
  for (const need of needs) {
    const why = unmet(need, served, forwarded, down);
    if (why && !out.includes(why)) out.push(why);
  }
  return out;
}
