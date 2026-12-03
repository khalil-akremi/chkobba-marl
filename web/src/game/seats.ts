import type { Seat, Team, View } from "../api/types";

export type Side = "bottom" | "right" | "top" | "left";

const SIDES: Side[] = ["bottom", "right", "top", "left"];

/**
 * Where each seat sits on screen. Play passes 0 → 1 → 2 → 3, drawn
 * counter-clockwise from the bottom. A player view rotates the table so
 * that player sits at the bottom; partners always face each other.
 */
export function sideOf(seat: Seat, bottomSeat: Seat = 0): Side {
  return SIDES[(seat - bottomSeat + 4) % 4] as Side;
}

export function bottomSeatFor(view: View): Seat {
  return view.startsWith("player_") ? (Number(view.slice(-1)) as Seat) : 0;
}

/** Unit vector from the table centre towards a side (for card flights). */
export function sideVector(side: Side): { x: number; y: number } {
  switch (side) {
    case "bottom": return { x: 0, y: 1 };
    case "top": return { x: 0, y: -1 };
    case "left": return { x: -1, y: 0 };
    case "right": return { x: 1, y: 0 };
  }
}

export const teamOf = (seat: Seat): Team => (seat % 2) as Team;
export const partnerOf = (seat: Seat): Seat => ((seat + 2) % 4) as Seat;

export const TEAM_NAMES: Record<Team, string> = { 0: "Team 0", 1: "Team 1" };
export const teamSeatsLabel = (team: Team) => (team === 0 ? "seats 0 and 2" : "seats 1 and 3");

export function viewLabel(view: View): string {
  if (view === "spectator") return "Spectator";
  if (view === "omniscient") return "All hands";
  return `Player ${view.slice(-1)}`;
}

export const SEATS: Seat[] = [0, 1, 2, 3];
