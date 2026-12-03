import type { GameEvent, GameState, GameSummary, MoveEvent, View } from "../api/types";
import { VIEWS } from "../api/types";

/** A finished (or in-progress) game as the server recorded it, for replay/export. */
export interface Recording {
  format: "chkobba-recording";
  version: 1;
  exported_at: string;
  view: View;
  game: GameSummary;
  events: GameEvent[];
}

/** One replay position: an event that carries a full state. */
export interface Frame {
  event: GameEvent;
  state: GameState;
  /** Move that produced this state (null for deals and the end screen). */
  move: MoveEvent | null;
  /** State just before this frame (the position the mover decided in). */
  before: GameState | null;
}

export function framesOf(events: GameEvent[]): Frame[] {
  const frames: Frame[] = [];
  let prev: GameState | null = null;
  for (const e of events) {
    if (!("state" in e) || !e.state) continue;
    frames.push({ event: e, state: e.state, move: e.type === "move" ? e : null, before: prev });
    prev = e.state;
  }
  return frames;
}

export function makeRecording(game: GameSummary, view: View, events: GameEvent[]): Recording {
  return { format: "chkobba-recording", version: 1, exported_at: new Date().toISOString(), view, game, events };
}

export class RecordingError extends Error {}

/** Validates the shape of an imported file before anything renders it. */
export function parseRecording(text: string): Recording {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new RecordingError("The file is not valid JSON.");
  }
  const r = data as Partial<Recording>;
  if (!r || r.format !== "chkobba-recording") {
    throw new RecordingError("This is not a Chkobba recording. Export one from the Replay page.");
  }
  if (r.version !== 1) throw new RecordingError(`Unsupported recording version ${String(r.version)}.`);
  if (!r.view || !VIEWS.includes(r.view)) throw new RecordingError("The recording has no valid view.");
  if (!r.game || typeof r.game.game_id !== "string" || !Array.isArray(r.game.agents)) {
    throw new RecordingError("The recording has no game summary.");
  }
  if (!Array.isArray(r.events) || !r.events.every((e) => e && typeof e.seq === "number" && typeof e.type === "string")) {
    throw new RecordingError("The recording's events are malformed.");
  }
  if (framesOf(r.events).length === 0) {
    throw new RecordingError("The recording has no board states. Export it with states included.");
  }
  return r as Recording;
}

export function downloadRecording(rec: Recording) {
  const blob = new Blob([JSON.stringify(rec)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `chkobba-${rec.game.game_id}-seed${rec.game.seed}-${rec.view}.json`;
  a.click();
  URL.revokeObjectURL(url);
}
