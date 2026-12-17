// Licence terms a refused LoadBundle names (docs/kserve.md, Licences at
// load): the server answers FAILED_PRECONDITION with one `turbo-licence`
// metadata value per licence still to accept, percent-encoded. The page
// shows each with an "I have read and accept" box, and only once every
// box is ticked sends the load again with them in `accept_licences`
// (the box is tabs/server.ts's). Nothing is accepted for the person.

import { Code, ConnectError } from "@connectrpc/connect";

/** The licences a refused load asks the person to accept, decoded; none for any other error. */
export function licencesToAccept(e: unknown): string[] {
  if (!(e instanceof ConnectError) || e.code !== Code.FailedPrecondition) return [];
  const raw = e.metadata.get("turbo-licence");
  if (!raw) return [];
  // Several values arrive joined by ", "; a comma inside one is %2C.
  return raw
    .split(",")
    .map((v) => v.trim())
    .filter((v) => v !== "")
    .map((v) => {
      try {
        return decodeURIComponent(v);
      } catch {
        return v;
      }
    });
}

/** Whether every licence has its box ticked. */
export function allAccepted(ticked: readonly boolean[]): boolean {
  return ticked.length > 0 && ticked.every(Boolean);
}
