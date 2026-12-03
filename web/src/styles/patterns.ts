// Khatam (eight-pointed star) tile, the motif of Tunisian zellige, as an
// SVG data URI. Used for the table surface and the card backs.
function khatam(stroke: string, size = 56): string {
  const c = size / 2;
  const r = size * 0.32;
  const sq = (rot: number) => {
    const pts = [0, 1, 2, 3].map((i) => {
      const a = (Math.PI / 2) * i + rot;
      return `${(c + r * Math.cos(a)).toFixed(2)},${(c + r * Math.sin(a)).toFixed(2)}`;
    });
    return `<polygon points='${pts.join(" ")}'/>`;
  };
  const svg =
    `<svg xmlns='http://www.w3.org/2000/svg' width='${size}' height='${size}'>` +
    `<g fill='none' stroke='${stroke}' stroke-width='1'>${sq(0)}${sq(Math.PI / 4)}` +
    `<circle cx='${c}' cy='${c}' r='${(r * 0.36).toFixed(2)}'/></g></svg>`;
  return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
}

export const TABLE_PATTERN = khatam("rgba(238,242,244,0.07)", 64);
export const CARD_BACK_PATTERN = khatam("rgba(238,242,244,0.28)", 22);
