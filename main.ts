// Undervisited Radar — rank small games by their projected visits 30 days
// after the snapshot, and name the ones most likely to pass 100,000.
//
// Approach: for every eligible game (visits < 25,000) fit a robust
// log-linear trend (Theil–Sen median pairwise slope, so a one-day spike
// cannot hijack the fit) to its recent daily visits, then project 30 days forward with the
// daily growth damped by two "staying power" signals (the share of visits
// that became favorites, and average session length) and by the game's age
// (young launches sustain growth, old games fade). The week's kind is read
// from the platform drift — the median trend of established games — and a
// deeply negative drift is answered with an empty list, because in such a
// week nothing breaks out.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

interface GameRecord {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: GameRecord[];
}

// Slope of log(daily + 1), estimated the Theil–Sen way: the median of all
// pairwise slopes. A least-squares fit is dragged around by a one-day
// spike; the median pairwise slope barely notices one, and the snapshot
// histories are full of spikes that fade within days. Returns 0 when there
// are fewer than two points to fit.
function logTrend(days: number[]): number {
  const n = days.length;
  if (n < 2) return 0;
  const logs = days.map((v) => Math.log(v + 1));
  const slopes: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      slopes.push((logs[j] - logs[i]) / (j - i));
    }
  }
  return median(slopes);
}

// Median of a list of numbers (0 for an empty list).
function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

// The part of the daily history that counts: from the first day with any
// visits. Days before a young game's release are recorded as zeros and
// would otherwise flatten its trend.
function activeDays(game: GameRecord): number[] {
  const first = game.daily_visits.findIndex((v) => v > 0);
  return first === -1 ? [] : game.daily_visits.slice(first);
}

// How well a game's growth is expected to hold up. Favorites share and
// session length carry the staying-power signal; age scales it, because a
// fresh launch keeps its momentum longer than an old game does.
function stayingPower(game: GameRecord): number {
  const favShare = game.visits > 0 ? game.favorites / game.visits : 0;
  let factor = 1 + favShare * 6 + (game.avg_session_min - 8) * 0.06;
  const age = game.days_since_release;
  if (age <= 14) factor *= 1.3;
  else if (age <= 30) factor *= 1.15;
  else if (age > 90) factor *= 0.8;
  return factor;
}

// Projected total visits 30 days after the snapshot: today's total plus a
// month of daily visits that follow the fitted trend, with the growth rate
// decaying 10% a day so a hot streak cools instead of compounding forever.
// The starting level is the median of the last three days, so a single
// spike day cannot inflate the whole projection.
function projectVisits(game: GameRecord): number {
  const days = activeDays(game);
  if (days.length === 0) return game.visits;
  const trend = logTrend(days);
  let level = median(days.slice(-3));
  let growth = Math.max(-0.25, Math.min(0.35, trend)) * stayingPower(game);
  let added = 0;
  for (let t = 0; t < 30; t++) {
    level *= Math.exp(growth);
    growth *= 0.9;
    added += level;
  }
  return game.visits + added;
}

// The week's weather: the median trend of established games (25,000 visits
// or more). Viral weeks drift up, quiet weeks drift down, and a week where
// nothing breaks out is weaker still.
function platformDrift(games: GameRecord[]): number {
  const trends: number[] = [];
  for (const game of games) {
    if (game.visits >= 25000) trends.push(logTrend(activeDays(game)));
  }
  return median(trends);
}

// Rank the eligible games likeliest to pass 100,000 visits within 30 days.
// A deeply negative platform drift means an empty week, answered with no
// picks at all; otherwise every game projected to reach at least 65,000 is
// picked (at most ten), and if fewer than three clear that bar the three
// strongest projections are picked anyway.
function rankBreakouts(snapshot: Snapshot): string[] {
  if (platformDrift(snapshot.games) < -0.018) return [];
  const scored: { id: string; projected: number }[] = [];
  for (const game of snapshot.games) {
    if (game.visits < 25000) {
      scored.push({ id: game.id, projected: projectVisits(game) });
    }
  }
  scored.sort((a, b) => {
    if (b.projected !== a.projected) return b.projected - a.projected;
    return a.id < b.id ? -1 : 1;
  });
  const strong = scored.filter((s) => s.projected >= 65000).slice(0, 10);
  const picks = strong.length >= 3 ? strong : scored.slice(0, 3);
  return picks.map((s) => s.id);
}

// Entry point: answer every snapshot in the input directory, one .out file
// per .in file, named after it.
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const names = readdirSync(inputDir)
    .filter((name) => name.endsWith(".in"))
    .sort();
  for (const name of names) {
    const raw = readFileSync(join(inputDir, name), "utf8").replace(/^﻿/, "");
    const snapshot = JSON.parse(raw) as Snapshot;
    const answer = JSON.stringify({ ranked: rankBreakouts(snapshot) });
    writeFileSync(join(outputDir, name.slice(0, -3) + ".out"), answer + "\n", "utf8");
  }
}

main();
