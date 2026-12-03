import { useSyncExternalStore } from "react";

// The game the user last opened, so Live / Replay / Analysis links follow it.
const KEY = "chkobba.currentGame";
const listeners = new Set<() => void>();

export function setCurrentGame(id: string | null) {
  try {
    if (id) localStorage.setItem(KEY, id);
    else localStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: links simply fall back to the game list */
  }
  listeners.forEach((l) => l());
}

function read(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export function useCurrentGame(): string | null {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    read,
    () => null,
  );
}
