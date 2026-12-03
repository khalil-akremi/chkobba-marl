import { describe, expect, it } from "vitest";
import { summariseSeats } from "../game/analysis";
import { applyEvent, emptyLiveGame, liveReducer } from "../game/liveReducer";
import { framesOf, makeRecording, parseRecording, RecordingError } from "../game/recording";
import { bottomSeatFor, sideOf } from "../game/seats";
import { variantOf } from "../lib/agents";
import { baselineRefs, groupRuns, summariseVariants } from "../lib/benchmarks";
import { entropy, parseCi, pct } from "../lib/format";
import type { EvalPoint, Pairing, RunInfo } from "../api/types";
import { decision, move, state, summary } from "./fixtures";

describe("seats", () => {
  it("draws play counter-clockwise from the bottom and rotates for player views", () => {
    expect([0, 1, 2, 3].map((s) => sideOf(s as 0))).toEqual(["bottom", "right", "top", "left"]);
    expect(sideOf(2, bottomSeatFor("player_2"))).toBe("bottom");
    expect(sideOf(0, bottomSeatFor("player_2"))).toBe("top");
    expect(bottomSeatFor("omniscient")).toBe(0);
  });
});

describe("liveReducer", () => {
  it("takes state from hello, then from each event", () => {
    let g = liveReducer(emptyLiveGame, { kind: "message", message: { type: "hello", view: "spectator", game: summary(), state: state() } });
    expect(g.status).toBe("paused");
    g = liveReducer(g, { kind: "message", message: move(1, 0, { state: state({ turn: 1 }) }) });
    expect(g.state?.turn).toBe(1);
    expect(g.lastMove?.seq).toBe(1);
    expect(g.summary?.turn).toBe(1);
  });

  it("ignores duplicate or older events (history replay overlapping live pushes)", () => {
    let g = applyEvent(emptyLiveGame, move(1, 0));
    g = applyEvent(g, move(2, 1));
    const again = applyEvent(g, move(2, 1));
    expect(again).toBe(g);
    expect(applyEvent(g, move(1, 0)).events).toHaveLength(2);
  });

  it("tracks status, game over, errors and agent changes", () => {
    let g = liveReducer(emptyLiveGame, { kind: "message", message: { type: "hello", view: "spectator", game: summary(), state: state() } });
    g = applyEvent(g, { seq: 1, type: "status", game_id: "g1", turn: 0, status: "running" });
    expect(g.status).toBe("running");
    g = applyEvent(g, { seq: 2, type: "status", game_id: "g1", turn: 0, status: "paused",
      agent_changed: { seat: 1, team: 1, type: "checkpoint", label: "IPPO", seed: 1, checkpoint: "x.pt", algo: "ippo" } });
    expect(g.summary?.agents[1]?.label).toBe("IPPO");
    g = applyEvent(g, { seq: 3, type: "error", game_id: "g1", turn: 0, message: "boom" });
    expect(g.status).toBe("error");
    expect(g.summary?.error).toBe("boom");
    const cmd = liveReducer(g, { kind: "message", message: { type: "command_error", command: "step", message: "Game is error" } });
    expect(cmd.commandError).toBe("Game is error");
    expect(liveReducer(cmd, { kind: "clearCommandError" }).commandError).toBeNull();
  });

  it("a new round clears the last move", () => {
    let g = applyEvent(emptyLiveGame, move(1, 0));
    g = applyEvent(g, { seq: 2, type: "round_started", game_id: "g1", turn: 1, round: 2, starting_player: 1, state: state({ round: 2 }) });
    expect(g.lastMove).toBeNull();
    expect(g.state?.round).toBe(2);
  });
});

describe("recordings", () => {
  const events = [
    { seq: 0, type: "game_started" as const, game_id: "g1", turn: 0, seed: 7, target_score: 21, starting_player: 0 as const, agents: [], state: state() },
    { seq: 1, type: "status" as const, game_id: "g1", turn: 0, status: "running" as const },
    move(2, 0, { state: state({ turn: 1 }) }),
    move(3, 1, { state: state({ turn: 2 }) }),
  ];

  it("frames skip state-less events and know the position before each move", () => {
    const frames = framesOf(events);
    expect(frames.map((f) => f.event.seq)).toEqual([0, 2, 3]);
    expect(frames[0]!.before).toBeNull();
    expect(frames[2]!.before?.turn).toBe(1);
    expect(frames[1]!.move?.player_id).toBe(0);
  });

  it("round-trips through export and import", () => {
    const rec = makeRecording(summary(), "omniscient", events);
    expect(parseRecording(JSON.stringify(rec)).events).toHaveLength(4);
  });

  it.each([
    ["not json", "{"],
    ["wrong format", JSON.stringify({ format: "other" })],
    ["bad view", JSON.stringify({ format: "chkobba-recording", version: 1, view: "god", game: summary(), events })],
    ["no states", JSON.stringify({ format: "chkobba-recording", version: 1, view: "spectator", game: summary(), events: [events[1]] })],
    ["bad version", JSON.stringify({ format: "chkobba-recording", version: 9, view: "spectator", game: summary(), events })],
  ])("rejects %s", (_name, text) => {
    expect(() => parseRecording(text)).toThrow(RecordingError);
  });
});

describe("analysis", () => {
  it("summarises only the decisions this view can see", () => {
    const moves = [
      move(1, 0, { decision: decision([0.7, 0.3], 0) }),
      move(2, 0, { decision: decision([0.2, 0.8], 0) }),
      move(3, 0, { decision: decision([1], 0) }),
      move(4, 1, { decision: decision([-0.5, 0.25], 1, "q_values") }),
      move(5, 2, { decision: null }),
      move(6, 3, { decision: decision([null, null], 1, "none") }),
    ];
    const [s0, s1, s2, s3] = summariseSeats(moves, summary().agents);
    expect(s0!.kind).toBe("probabilities");
    expect(s0!.meanChosenProbability).toBeCloseTo((0.7 + 0.2 + 1) / 3);
    expect(s0!.playedTopShare).toBeCloseTo(0.5);   // the forced move is not a choice
    expect(s0!.forced).toBe(1);
    expect(s1!.kind).toBe("q_values");
    expect(s1!.playedTopShare).toBe(1);
    expect(s1!.meanChosenProbability).toBeNull();
    expect(s2!.kind).toBe("hidden");
    expect(s3!.kind).toBe("none");
    expect(s3!.playedTopShare).toBeNull();
  });
});

describe("benchmarks", () => {
  const run = (id: string, algo: string, sharing: string, seed: number): RunInfo => ({
    id, algo, sharing, seed, run_name: null, total_decisions: 2_000_000, started: null, config_hash: null,
    has_eval: true, has_final_eval: false, checkpoints: [],
  });
  const point = (decisions: number, greedy: number): EvalPoint => ({
    update: decisions / 1000, decisions,
    opponents: { greedy: { win_rate: greedy, ci95: [greedy - 0.1, greedy + 0.1], avg_score_diff: 0, avg_score_diff_ci95: [0, 0], draw_rate: 0, illegal_actions: 0, matches: 100 } },
  });

  it("separates MAPPO's independent-actor ablation from MAPPO", () => {
    expect(variantOf("mappo", "shared").key).toBe("mappo");
    expect(variantOf("mappo", "independent").key).toBe("mappo-indep");
    expect(variantOf("ippo", "independent").key).toBe("ippo");
  });

  it("uses each run's latest evaluation and keeps algorithms without data as empty rows", () => {
    const runs = [run("ippo/s0", "ippo", "independent", 0), run("ippo/s1", "ippo", "independent", 1), run("dqn/s0", "dqn", "independent", 0)];
    const evals = new Map([
      ["ippo/s0", [point(1000, 0.3), point(2000, 0.5)]],
      ["ippo/s1", [point(1000, 0.4)]],
    ]);
    const rows = summariseVariants(groupRuns(runs, evals), "greedy");
    expect(rows.map((r) => r.variant.key)).toEqual(["ippo", "mappo", "mappo-indep", "dqn", "qmix"]);
    const ippo = rows[0]!;
    expect(ippo.latest.map((l) => l.result.win_rate)).toEqual([0.5, 0.4]);
    expect(ippo.meanWinRate).toBeCloseTo(0.45);
    const dqn = rows[3]!;
    expect(dqn.runs).toHaveLength(1);
    expect(dqn.latest).toHaveLength(0);
    expect(dqn.meanWinRate).toBeNull();
    expect(rows[4]!.runs).toHaveLength(0);
  });

  it("reads baseline references in either orientation and skips mirrors", () => {
    const p = (a: string, b: string, w: number, ci: string): Pairing => ({
      agent_a: a, agent_b: b, matches: 2000, deals: 1000, a_win_rate: w, a_win_rate_ci95: ci, b_win_rate: 1 - w,
      draw_rate: 0, avg_score_diff: 0,
    });
    const refs = baselineRefs([
      p("greedy", "greedy", 0.5, "0.48;0.52"),
      p("heuristic", "greedy", 0.638, "0.617;0.659"),
      p("heuristic", "random", 0.989, "0.98;0.99"),
      p("random", "greedy", 0.0145, "0.01;0.02"),
    ], "greedy");
    expect(refs.map((r) => [r.agent, r.winRate])).toEqual([["heuristic", 0.638], ["random", 0.0145]]);
    const vsRandom = baselineRefs([p("random", "greedy", 0.0145, "0.010;0.020")], "random");
    expect(vsRandom[0]!.agent).toBe("greedy");
    expect(vsRandom[0]!.winRate).toBeCloseTo(0.9855);
    expect(vsRandom[0]!.ci![0]).toBeCloseTo(0.98);
  });
});

describe("format", () => {
  it("parses CIs from JSON lists and CSV strings", () => {
    expect(parseCi([0.1, 0.2])).toEqual([0.1, 0.2]);
    expect(parseCi("0.1;0.2")).toEqual([0.1, 0.2]);
    expect(parseCi("n/a")).toBeNull();
  });
  it("formats and measures", () => {
    expect(pct(0.638)).toBe("63.8 %");
    expect(entropy([0.5, 0.5])).toBeCloseTo(Math.log(2));
    expect(entropy([1, 0])).toBeCloseTo(0);
  });
});

describe("chart ticks", async () => {
  const { niceTicks } = await import("../components/charts/LearningCurves");
  it("uses round steps within the data range", () => {
    expect(niceTicks(2_009_088)).toEqual([0, 1_000_000, 2_000_000]);
    expect(niceTicks(1_000_000)).toEqual([0, 250_000, 500_000, 750_000, 1_000_000]);
  });
});
