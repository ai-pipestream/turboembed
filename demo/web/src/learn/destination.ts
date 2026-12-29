// The reader's currency is a suggestion for the target menu only. Keep
// the exercise's initial selection, including when storage is blocked.
import { recall, remember } from "../keep.js";
import type { Pick } from "./contract.js";

const KEY = "lesson-convert-to";
const BY_REGION = new Map([
  ["US", "USD"], ["KR", "KRW"], ["GB", "GBP"], ["JP", "JPY"], ["AU", "AUD"],
  ["CA", "CAD"], ["HK", "HKD"], ["NZ", "NZD"], ["SG", "SGD"],
]);
// A small set of regional hints, not a locale-to-currency database.
for (const country of "AT BE CY DE EE ES FI FR GR HR IE IT LT LU LV MT NL PT SI SK".split(" ")) BY_REGION.set(country, "EUR");

export function suggestion(locale: string, saved: string | null, supported: readonly string[]): string {
  if (saved && supported.includes(saved)) return `previous choice ${saved}`;
  try {
    // No maximize(): a language alone doesn't tell us a region.
    const { region } = new Intl.Locale(locale);
    const code = region && BY_REGION.get(region);
    if (code && supported.includes(code)) return `browser suggests ${code}`;
  } catch {
    // Invalid or unsupported locale. Leave the choice to the reader.
  }
  return "";
}

export function destination(live: boolean, options: { value: string; label: string }[], now: string): Pick {
  const hint = live ? suggestion(navigator.language, recall(KEY), options.map((o) => o.value)) : "";
  return {
    kind: "choice", key: "target-currency", label: hint ? `Convert to (${hint})` : "Convert to", options, now,
    onChoice: live ? (value) => remember(KEY, value) : undefined,
  };
}
