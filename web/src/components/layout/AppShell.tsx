import { NavLink, Outlet } from "react-router-dom";
import { useCurrentGame } from "../../game/currentGame";
import s from "./layout.module.css";

export function AppShell() {
  const game = useCurrentGame();
  const links = [
    { to: "/", label: "New game", end: true },
    { to: game ? `/games/${game}` : "/games", label: "Live game" },
    { to: game ? `/replay/${game}` : "/replay", label: "Replay" },
    { to: game ? `/analysis/${game}` : "/analysis", label: "Agent analysis" },
    { to: "/benchmarks", label: "Benchmarks" },
  ];
  return (
    <div className={s.shell}>
      <a className={s.skip} href="#main">Skip to content</a>
      <header className={s.header}>
        <NavLink to="/" className={s.brand} aria-label="Chkobba MARL, new game">
          <span className={s.brandMark} aria-hidden>✦</span>
          <span className={s.brandName}>Chkobba</span>
          <span className={s.brandSub}>multi-agent RL lab</span>
        </NavLink>
        <nav className={s.nav} aria-label="Main">
          {links.map((l) => (
            <NavLink key={l.label} to={l.to} end={l.end} className={({ isActive }) => (isActive ? s.active : undefined)}>
              {l.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <main id="main" className={s.main}>
        <Outlet />
      </main>
    </div>
  );
}

export function PageHeader({ title, lead, children }: { title: string; lead?: React.ReactNode; children?: React.ReactNode }) {
  return (
    <div className={s.pageHeader}>
      <div className={s.pageTitle}>
        <h1>{title}</h1>
        {lead && <p className={s.lead}>{lead}</p>}
      </div>
      {children && <div className={s.pageActions}>{children}</div>}
    </div>
  );
}
