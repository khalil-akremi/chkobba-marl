import type { ButtonHTMLAttributes, ReactNode, SelectHTMLAttributes, InputHTMLAttributes } from "react";
import { useId } from "react";
import type { GameStatus, Team } from "../../api/types";
import { TEAM_NAMES } from "../../game/seats";
import s from "./ui.module.css";

const cx = (...c: (string | false | undefined | null)[]) => c.filter(Boolean).join(" ");

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "default" | "primary" | "quiet" | "danger";
  size?: "default" | "small";
  icon?: ReactNode;
};

export function Button({ variant = "default", size = "default", icon, className, children, ...rest }: ButtonProps) {
  return (
    <button
      type="button"
      className={cx(s.button, variant !== "default" && s[variant], size === "small" && s.small, className)}
      {...rest}
    >
      {icon}
      {children}
    </button>
  );
}

export function Segmented<T extends string | number>({
  options, value, onChange, label, disabled,
}: {
  options: { value: T; label: string; disabled?: boolean; title?: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <div className={s.segmented} role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          className={s.segment}
          aria-pressed={o.value === value}
          disabled={disabled || o.disabled}
          title={o.title}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Panel({ title, hint, actions, children, className }: {
  title?: ReactNode; hint?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={cx(s.panel, className)}>
      {(title || actions) && (
        <header className={s.panelHead}>
          <div>
            {title && <h2>{title}</h2>}
            {hint && <p className={s.panelHint}>{hint}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

export function SelectField({ label, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement> & { label: string }) {
  const id = useId();
  return (
    <div className={s.field}>
      <label className={s.fieldLabel} htmlFor={id}>{label}</label>
      <select id={id} className={s.select} {...rest}>{children}</select>
    </div>
  );
}

export function InputField({ label, ...rest }: InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  const id = useId();
  return (
    <div className={s.field}>
      <label className={s.fieldLabel} htmlFor={id}>{label}</label>
      <input id={id} className={s.input} {...rest} />
    </div>
  );
}

export function Checkbox({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className={s.checkbox}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export function Notice({ title, children, tone = "info", action }: {
  title?: string; children?: ReactNode; tone?: "info" | "error"; action?: ReactNode;
}) {
  return (
    <div className={cx(s.notice, tone === "error" && s.noticeError)} role={tone === "error" ? "alert" : "status"}>
      <div style={{ flex: 1 }}>
        {title && <p className={s.noticeTitle}>{title}</p>}
        {children}
      </div>
      {action}
    </div>
  );
}

export function EmptyState({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className={s.empty}>
      <h2>{title}</h2>
      {children && <p>{children}</p>}
      {action}
    </div>
  );
}

const STATUS_TEXT: Record<GameStatus, string> = {
  paused: "Paused", running: "Playing", finished: "Finished", error: "Stopped by an error",
};

export function StatusPill({ status }: { status: GameStatus | null }) {
  return (
    <span className={s.pill} data-status={status ?? "unknown"}>
      <span className={s.dot} aria-hidden />
      {status ? STATUS_TEXT[status] : "Connecting"}
    </span>
  );
}

export function TeamChip({ team, children }: { team: Team; children?: ReactNode }) {
  return (
    <span className={s.teamChip}>
      <span className={s.teamSwatch} style={{ background: `var(--team-${team})` }} aria-hidden />
      {children ?? TEAM_NAMES[team]}
    </span>
  );
}

export { cx };
