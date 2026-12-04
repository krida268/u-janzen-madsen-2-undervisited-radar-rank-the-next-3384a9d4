// Undervisited Radar: rank eligible games by projected 30-day visits.
// Model: exponential-trend projection of daily visits, growth damped by
// favorites share + session length (staying power) and age (young launches
// sustain growth, old games fade); growth decays 5%/day. Week kind is read
// from the platform drift (median log-trend of established games): a deeply
// negative drift means a week where nothing breaks out, answered empty.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function slopeOf(seg: number[]): number {
  const n = seg.length;
  if (n < 2) return 0;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  seg.forEach((v, i) => {
    const y = Math.log(v + 1);
    sx += i; sy += y; sxx += i * i; sxy += i * y;
  });
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

function features(g: Game) {
  const d = g.daily_visits;
  const firstNz = d.findIndex((v) => v > 0);
  const seg = firstNz >= 0 ? d.slice(firstNz) : d;
  const n = seg.length;
  const last3 = seg.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, n);
  return {
    id: g.id,
    visits: g.visits,
    age: g.days_since_release,
    slope: slopeOf(seg),
    last3,
    favRate: g.visits > 0 ? g.favorites / g.visits : 0,
    sess: g.avg_session_min,
  };
}

type Feat = ReturnType<typeof features>;

// Projected total visits 30 days after the snapshot.
function project(f: Feat): number {
  let persist = 1 + (f.favRate * 6 + (f.sess - 8) * 0.06);
  persist *= f.age <= 14 ? 1.3 : f.age <= 30 ? 1.15 : f.age > 90 ? 0.8 : 1;
  let g = Math.max(-0.25, Math.min(0.35, f.slope)) * persist;
  let sum = 0;
  let cur = Math.max(f.last3, 1);
  for (let t = 1; t <= 30; t++) {
    cur *= Math.exp(g);
    g *= 0.95;
    sum += cur;
  }
  return f.visits + sum;
}

// Platform drift: median log-trend of established games (visits >= 25,000).
function platformDrift(games: Game[]): number {
  const slopes = games
    .filter((g) => g.visits >= 25000)
    .map((g) => features(g).slope)
    .sort((a, b) => a - b);
  if (slopes.length === 0) return 0;
  return slopes[Math.floor(slopes.length / 2)];
}

function rankSnapshot(games: Game[]): string[] {
  if (platformDrift(games) < -0.018) return [];
  const scored = games
    .filter((g) => g.visits < 25000)
    .map((g) => {
      const f = features(g);
      return { id: f.id, proj: project(f) };
    })
    .sort((a, b) => b.proj - a.proj || (a.id < b.id ? -1 : 1));
  const strong = scored.filter((s) => s.proj >= 65000).slice(0, 10);
  const picks = strong.length >= 3 ? strong : scored.slice(0, 3);
  return picks.map((s) => s.id);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
mkdirSync(outputDir, { recursive: true });
for (const name of readdirSync(inputDir).sort()) {
  if (!name.endsWith(".in")) continue;
  const snap = JSON.parse(readFileSync(join(inputDir, name), "utf8")) as { games: Game[] };
  const ranked = rankSnapshot(snap.games);
  writeFileSync(join(outputDir, name.slice(0, -3) + ".out"), JSON.stringify({ ranked }) + "\n", "utf8");
}
