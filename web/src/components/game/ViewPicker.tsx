import type { View } from "../../api/types";
import { VIEWS } from "../../api/types";
import { viewLabel } from "../../game/seats";
import { Segmented } from "../ui";

/** Who is looking: decides which hands and decisions the server sends. */
export function ViewPicker({ value, onChange, allowOmniscient }: {
  value: View; onChange: (v: View) => void; allowOmniscient: boolean;
}) {
  return (
    <Segmented
      label="Whose view"
      value={value}
      onChange={onChange}
      options={VIEWS.map((v) => ({
        value: v,
        label: viewLabel(v),
        disabled: v === "omniscient" && !allowOmniscient,
        title: v === "spectator" ? "Public information only"
          : v === "omniscient" ? (allowOmniscient ? "Every hand and every decision" : "Disabled for this game")
            : `What player ${v.slice(-1)} knows: their own hand and decisions`,
      }))}
    />
  );
}
