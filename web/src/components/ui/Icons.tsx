// Minimal stroke icons (24px grid, currentColor).
import type { SVGProps } from "react";

const base = (props: SVGProps<SVGSVGElement>) => ({
  width: "1em", height: "1em", viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
  strokeWidth: 2, strokeLinecap: "round" as const, strokeLinejoin: "round" as const,
  "aria-hidden": true, ...props,
});

export const PlayIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M7 5l12 7-12 7z" fill="currentColor" /></svg>
);
export const PauseIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M8 5v14M16 5v14" /></svg>
);
export const StepIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M6 5l9 7-9 7z" fill="currentColor" /><path d="M18 5v14" /></svg>
);
export const BackIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M18 5l-9 7 9 7z" fill="currentColor" /><path d="M6 5v14" /></svg>
);
export const FirstIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M5 5v14M19 5l-9 7 9 7" /></svg>
);
export const LastIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M19 5v14M5 5l9 7-9 7" /></svg>
);
export const DownloadIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M12 4v11M7 10l5 5 5-5M5 20h14" /></svg>
);
export const UploadIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base(p)}><path d="M12 20V9M7 14l5-5 5 5M5 4h14" /></svg>
);
export const StarIcon = (p: SVGProps<SVGSVGElement>) => (
  <svg {...base({ ...p, strokeWidth: 0 })}>
    <path fill="currentColor" d="M12 2l2.6 6.4L21 11l-6.4 2.6L12 20l-2.6-6.4L3 11l6.4-2.6z" />
  </svg>
);
