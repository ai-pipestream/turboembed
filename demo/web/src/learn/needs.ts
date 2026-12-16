// What a lesson needs from the server, held against what the server
// says it serves. The lesson's header lists its needs; the page reads
// them from the rendered `li.lesson-need` elements and asks here which
// are missing, and what provides each. The arithmetic is apart from the
// page so it is tested without a browser.

import { Code, ConnectError } from "@connectrpc/connect";
import { explain } from "../errors.js";
import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";

const NO_ANSWER = "The server did not answer, so this lesson's calls cannot run. Start turbo-kserve and load the page again.";

/**
 * Why the page has no answer about what the server serves, from the
 * failed `Capabilities` call: a workbench that asks for its token is
 * not a server that is down, and the reader is told which it is.
 */
export function down(e: unknown): string {
  if (ConnectError.from(e).code === Code.Unauthenticated) {
    return "This workbench asks for its token. Enter it in the Bearer token box at the top of the workbench, then open Learn from there in the same browser tab.";
  }
  return `This lesson's calls cannot run: the page could not ask the server what it serves. ${explain(e).text}`;
}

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
    const task = `TASK_${name.toUpperCase()}`;
    if (served.bundles.some((b) => b.task === task)) return "";
    return `No model with the ${name} task is loaded. Install and load one in the workbench's Models tab, or start the server with --model bundle=DIR,device=cpu for such a bundle.`;
  }
  if (need.kind === "profile") {
    if (served.profiles.some((p) => p.name === name)) return "";
    return `The server has no profile named ${name}. Add it to the server's configuration file (--config) and start the server again.`;
  }
  if (need.kind === "step") {
    // A step is provided by a profile, or by a loaded bundle's head.
    const provided = served.profiles.some((p) => p.steps.includes(name)) || served.bundles.some((b) => b.headSteps.includes(name));
    if (provided) return "";
    return `Nothing the server serves provides the step ${name}: no profile runs it and no loaded model brings it. Load a model that does in the Models tab, or add the step to a profile.`;
  }
  if (need.kind === "write") {
    // A lesson names the method (`IndexDocuments`) or its whole path.
    const whole = name.replace(/^\//, "");
    const is = (path: string): boolean => (whole.includes("/") ? path === `/${whole}` : path.endsWith(`/${whole}`));
    const answered = served.methods.find(is);
    if (served.methods.length && !answered) return `This server does not answer ${whole}: its build leaves the method out.`;
    if (forwarded && !forwarded.some(is)) {
      const path = (answered ?? whole).replace(/^\//, "");
      return `The workbench does not forward ${whole}, a call that changes the server. Start the server with --admin and --workbench-allow ${path} (--allow on turbo-kserve-demo).`;
    }
    return "";
  }
  return `This page does not know the need "${need.kind} ${name}".`;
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
