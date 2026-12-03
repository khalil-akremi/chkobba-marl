export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)} %`;

export const pctRange = ([lo, hi]: [number, number], digits = 1) =>
  `${(lo * 100).toFixed(digits)}–${(hi * 100).toFixed(digits)} %`;

export function compactNumber(n: number): string {
  if (Math.abs(n) >= 1e6) return `${trim(n / 1e6)}M`;
  if (Math.abs(n) >= 1e3) return `${trim(n / 1e3)}k`;
  return String(n);
}

const trim = (x: number) => (Math.round(x * 100) / 100).toString();

export const signed = (x: number, digits = 2) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x).toFixed(digits)}`;

/** CI fields are lists in JSON summaries and "lo;hi" strings in CSV-derived ones. */
export function parseCi(ci: unknown): [number, number] | null {
  if (Array.isArray(ci) && ci.length === 2 && ci.every((v) => typeof v === "number")) {
    return [ci[0] as number, ci[1] as number];
  }
  if (typeof ci === "string" && ci.includes(";")) {
    const [a, b] = ci.split(";").map(Number);
    if (Number.isFinite(a) && Number.isFinite(b)) return [a as number, b as number];
  }
  return null;
}

/** Shannon entropy (nats) of a probability vector, ignoring zeros. */
export function entropy(ps: number[]): number {
  return -ps.reduce((s, p) => (p > 0 ? s + p * Math.log(p) : s), 0);
}
