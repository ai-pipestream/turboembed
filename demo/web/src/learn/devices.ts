// The hardware the server found, in words: the devices of
// `CapabilitiesResponse.devices`, the backends this build leaves out or
// could not probe, and where one served model runs. A lesson shows them
// so a reader knows which device answered before reading a number.

import { DeviceBackend, DeviceKind, type CapabilitiesResponse } from "../gen/turbo_analysis_pb.js";
import { size } from "../dom.js";

const BACKEND: Record<number, string> = {
  [DeviceBackend.CPU]: "CPU",
  [DeviceBackend.CUDA]: "CUDA",
  [DeviceBackend.LEVELZERO]: "Intel Level Zero",
  [DeviceBackend.METAL]: "Apple Metal",
  [DeviceBackend.HAILO]: "Hailo",
  [DeviceBackend.NPU]: "Intel NPU",
};

const KIND: Record<number, string> = {
  [DeviceKind.CPU]: "CPU",
  [DeviceKind.GPU]: "GPU",
  [DeviceKind.IGPU]: "integrated GPU",
  [DeviceKind.NPU]: "NPU",
};

/** A backend's name as a reader knows it. */
export function backendName(backend: number): string {
  return BACKEND[backend] ?? "an unknown backend";
}

/** One line per device found: its backend, what the driver calls it, its kind, label and memory. */
export function deviceLines(served: CapabilitiesResponse): string[] {
  return served.devices.map((d) => {
    const parts = [d.deviceName || `device ${d.ordinal}`];
    if (KIND[d.kind] && KIND[d.kind] !== backendName(d.backend)) parts.push(KIND[d.kind]);
    if (d.arch) parts.push(d.arch);
    if (d.memoryTotal > 0n) parts.push(`${size(d.memoryTotal)} of memory`);
    return `${backendName(d.backend)}: ${parts.join(", ")}`;
  });
}

/**
 * What is not there and why: a backend whose probe failed, with the
 * runtime's reason, and the backends this build does not include.
 */
export function absentLines(served: CapabilitiesResponse): string[] {
  const out = served.backends.filter((b) => b.linked && b.probeFailure).map((b) => `${backendName(b.backend)} could not be probed: ${b.probeFailure}`);
  const none = served.backends.filter((b) => b.linked && !b.devices && !b.probeFailure).map((b) => backendName(b.backend));
  if (none.length) out.push(`No device found for: ${none.join(", ")}.`);
  const left = served.backends.filter((b) => !b.linked).map((b) => backendName(b.backend));
  if (left.length) out.push(`Not in this build: ${left.join(", ")}.`);
  return out;
}

/** Where the served model `name` runs, as "CPU, Intel Xeon"; "" when the server does not say. */
export function where(served: CapabilitiesResponse | null, name: string): string {
  const on = served?.bundles.find((b) => b.name === name)?.execution;
  if (!on) return "";
  // A backend the page cannot name is left out; the device's own name
  // is still shown when the server gives one.
  return [BACKEND[on.backend], on.deviceName].filter(Boolean).join(", ");
}
