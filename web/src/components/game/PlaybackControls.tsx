import { Button, Segmented } from "../ui";
import { BackIcon, FirstIcon, LastIcon, PauseIcon, PlayIcon, StepIcon } from "../ui/Icons";
import s from "./game.module.css";

export interface Speed {
  label: string;
  /** milliseconds between moves */
  delay: number;
}

export const SPEEDS: Speed[] = [
  { label: "Slow", delay: 1400 },
  { label: "Normal", delay: 700 },
  { label: "Fast", delay: 300 },
  { label: "Instant", delay: 0 },
];

/** Seconds per card animation for a playback delay. */
export const tempoFor = (delayMs: number) => Math.max(0.12, Math.min(0.5, (delayMs / 1000) * 0.6));

export function PlaybackControls({
  playing, canStep, canBack, onPlay, onPause, onStep, onBack, onFirst, onLast, speed, onSpeed, disabled,
}: {
  playing: boolean;
  canStep: boolean;
  canBack?: boolean;
  onPlay: () => void;
  onPause: () => void;
  onStep: () => void;
  onBack?: () => void;
  onFirst?: () => void;
  onLast?: () => void;
  speed: number;
  onSpeed: (delay: number) => void;
  disabled?: boolean;
}) {
  return (
    <div className={s.controls}>
      <div className={s.controlButtons}>
        {onFirst && <Button variant="quiet" aria-label="First move" icon={<FirstIcon />} onClick={onFirst} disabled={disabled || !canBack} />}
        {onBack && <Button variant="quiet" aria-label="Previous move" icon={<BackIcon />} onClick={onBack} disabled={disabled || playing || !canBack} />}
        {playing ? (
          <Button variant="primary" icon={<PauseIcon />} onClick={onPause} disabled={disabled}>Pause</Button>
        ) : (
          <Button variant="primary" icon={<PlayIcon />} onClick={onPlay} disabled={disabled || !canStep}>Play</Button>
        )}
        <Button icon={<StepIcon />} onClick={onStep} disabled={disabled || playing || !canStep}>Next move</Button>
        {onLast && <Button variant="quiet" aria-label="Last move" icon={<LastIcon />} onClick={onLast} disabled={disabled || !canStep} />}
      </div>
      <Segmented
        label="Playback speed"
        value={speed}
        onChange={onSpeed}
        options={SPEEDS.map((sp) => ({ value: sp.delay, label: sp.label }))}
      />
    </div>
  );
}
