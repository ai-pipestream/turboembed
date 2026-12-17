// Server: liveness and metadata, read again every few seconds so the
// header follows the server, Capabilities (bundles, profiles, limits),
// and bundle load and unload. The catalog is the Models tab.

import { plain } from "../catalogfilter.js";
import { Code, ConnectError } from "@connectrpc/connect";
import { busy, confirmed, submitter } from "../act.js";
import { $, el, input, say, table } from "../dom.js";
import { analysis, describe, explain, inference, setToken, token } from "../rpc.js";
import { lock, off } from "../permit.js";
import { allAccepted, licencesToAccept } from "../loadterms.js";
import { AnalysisService } from "../gen/turbo_analysis_pb.js";
import { onReachable, onServed, permits, reachable, refresh, setStatus } from "../state.js";
import type { CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";

// How often the status is read again while the page is open and in view.
const EVERY_MS = 10_000;

let checking: { controller: AbortController; done: Promise<void> } | null = null;

/** Whether `e` says nothing answered, rather than an answer that refuses. */
function unreached(e: unknown): boolean {
  const c = ConnectError.from(e).code;
  return c !== Code.Unauthenticated && c !== Code.PermissionDenied;
}

async function check(signal: AbortSignal): Promise<void> {
  const s = $("server");
  try {
    const [live, ready, meta] = await Promise.all([
      inference.serverLive({}, { signal }),
      inference.serverReady({}, { signal }),
      inference.serverMetadata({}, { signal }),
    ]);
    if (signal.aborted) return;
    const state = ready.ready ? "ready" : live.live ? "live, still loading" : "not live";
    s.textContent = `${meta.name || "server"} ${meta.version}: ${state}`;
    s.className = ready.ready ? "muted status up" : "muted status";
    setStatus(true, ready.ready);
  } catch (e) {
    if (signal.aborted) return;
    if (unreached(e)) {
      s.textContent = "server not reachable";
      s.className = "error status down";
      $("down-why").textContent = describe(e);
      setStatus(false, false);
    } else {
      // Something answered and refused (a missing or wrong token): that
      // is not an unreachable server, and each list shows the refusal.
      s.textContent = describe(e);
      s.className = "error status";
      setStatus(true, false);
    }
  }
}

/** Polls share a read. New credentials supersede a read made with the previous token. */
function status(credentialsChanged = false): Promise<void> {
  if (checking && !credentialsChanged) return checking.done;
  checking?.controller.abort();
  const controller = new AbortController();
  const done = check(controller.signal).finally(() => {
    if (!controller.signal.aborted) checking = null;
  });
  checking = { controller, done };
  return done;
}

/** Reads the status every few seconds while the page is in view, and when it comes back into view. */
function watch(): void {
  setInterval(() => {
    if (!document.hidden) void status();
  }, EVERY_MS);
  addEventListener("focus", () => void status());
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) void status();
  });
  const retry = $("down-retry") as HTMLButtonElement;
  retry.addEventListener("click", () => void busy(retry, status));
  onReachable((up) => ($("down").hidden = up));
  // What the server serves is read once the status is known, and again
  // when it is back or turns ready, so every tab refills.
  onServed(() => void reload());
}

function renderCapabilities(c: CapabilitiesResponse): void {
  const box = $("server-caps");
  const bundles = table(
    ["name", "task", "model", "widths", "context", "text budget", "batch", "roles", ""],
    c.bundles.map((b) => [
      b.name,
      plain(b.task, "TASK_"),
      b.model ? `${b.model.id}@${b.model.revision}` : "",
      b.widths.join(", "),
      String(b.contextLimit),
      b.truncateLimit ? String(b.truncateLimit) : "",
      String(b.batchLimit),
      b.roles.map((r) => plain(r, "PROMPT_")).join(", "),
      unloadButton(b.name),
    ]),
  );
  const profiles = table(
    ["profile", "version", "steps", "layers", "needs"],
    c.profiles.map((p) => [p.name, p.version, p.steps.join(" \u2192 "), p.layers.join(", "), p.requiredBundles.join(", ")]),
  );
  const l = c.server;
  const limits = l
    ? el("p", { class: "muted", text: `At most ${l.maxLoadedModels} served models and ${l.maxSessionsPerModel} sessions per model.` })
    : "";
  box.replaceChildren(el("h3", { text: "Bundles" }), bundles, limits, el("h3", { text: "Analysis profiles" }), profiles);
}

function unloadButton(name: string): HTMLElement {
  return confirmed("Unload", `Unload ${name}?`, async () => {
    await analysis.unloadBundle({ name });
    say($("server-load-note"), `Unloaded ${name}.`);
    await reload();
  }, off(AnalysisService.method.unloadBundle));
}

async function reload(): Promise<void> {
  try {
    renderCapabilities(await refresh());
  } catch (e) {
    const why = reachable() === false ? "The server is not reachable, so what it serves cannot be listed." : describe(e);
    $("server-caps").replaceChildren(el("p", { class: "error", text: why }));
  }
}

/**
 * A box asking the person to accept each of `licences` for one load: a
 * tick box per licence, and a button, off until every box is ticked,
 * that runs `load` with them.
 */
function termsBox(licences: readonly string[], load: (accepted: string[]) => Promise<void>): HTMLElement {
  const boxes = licences.map((id) => el("input", { type: "checkbox", "data-licence": id }));
  const go = el("button", { type: "button", text: "Load with these terms accepted" });
  const sync = () => (go.disabled = !allAccepted(boxes.map((b) => b.checked)));
  for (const b of boxes) b.addEventListener("change", sync);
  sync();
  go.addEventListener("click", () => void busy(go, () => load([...licences])));
  return el(
    "div",
    { id: "server-load-terms", class: "terms", role: "group", "aria-label": "Licence terms to accept" },
    el("p", { text: "This bundle loads only once you accept its licence terms. Read each one, as the message above says where, then tick it. The acceptance holds for this load only and is not recorded." }),
    el(
      "ul",
      {},
      licences.map((id, i) => el("li", {}, el("label", {}, boxes[i], ` I have read the ${id} terms and accept them for this load`))),
    ),
    go,
  );
}

async function load(ev: Event): Promise<void> {
  ev.preventDefault();
  const note = $("server-load-note");
  document.getElementById("server-load-terms")?.remove();
  if (!input("server-load-name").value.trim() || !input("server-load-path").value.trim()) return say(note, "Name the bundle and give its path on the server.", "error");
  const request = {
    name: input("server-load-name").value.trim(),
    bundle: input("server-load-path").value.trim(),
    sessions: Math.max(1, parseInt(input("server-load-sessions").value, 10) || 1),
    selectDevice: input("server-load-select").checked,
  };
  // A load refused for its licences asks the person to accept each one,
  // and only their ticks send them back (loadterms.ts).
  const send = async (acceptLicences: string[]): Promise<void> => {
    say(note, "Loading\u2026", "busy");
    try {
      const r = await analysis.loadBundle({ ...request, acceptLicences });
      document.getElementById("server-load-terms")?.remove();
      say(note, `Loaded ${r.capabilities?.name ?? ""} (${r.capabilities?.task ?? ""}).`);
      await reload();
    } catch (e) {
      document.getElementById("server-load-terms")?.remove();
      say(note, explain(e));
      const asked = licencesToAccept(e);
      if (asked.length > 0) note.after(termsBox(asked, send));
    }
  };
  await busy(submitter(ev), () => send([]));
}

export function init(): void {
  const t = input("token");
  t.value = token();
  t.addEventListener("change", () => {
    setToken(t.value.trim());
    void status(true);
    void permits().then(reload);
  });
  $("server-load").addEventListener("submit", load);
  lock($("server-load"), AnalysisService.method.loadBundle);
  watch();
  void status();
}
