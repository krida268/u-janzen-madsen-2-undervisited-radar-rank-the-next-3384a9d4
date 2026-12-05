// Undervisited Radar: rank the eligible games likeliest to pass 100,000
// visits within 30 days after the snapshot.
//
// Approach: a two-model ensemble (logistic regression on the breakout
// label + ridge regression on the log margin to the 100k threshold),
// each Platt-calibrated with a platform-drift covariate, combined by
// geometric mean. The pick list length is chosen by exact expected
// points: enumerate which picks are correct, convolve the remaining
// candidates into a Poisson-binomial distribution of the total number
// of breakouts, condition on each week kind (whose prior comes from
// the platform drift of established games), and score every list
// length against the 0.2/0.4/0.6 bars and the empty-list week.
// All constants were fitted on the 12 public practice snapshots.
import fs from 'node:fs';
import path from 'node:path';

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const med = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y); const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
};
const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;

function theilSen(y: number[]): { slope: number; inter: number } {
  const n = y.length;
  if (n < 2) return { slope: 0, inter: y[0] || 0 };
  const sl: number[] = [];
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) sl.push((y[j] - y[i]) / (j - i));
  const slope = med(sl);
  const inter = med(y.map((v, i) => v - slope * i));
  return { slope, inter };
}

interface Game {
  id: string; visits: number; favorites: number;
  avg_session_min: number; days_since_release: number; daily_visits: number[];
}

function snapshotDrift(games: Game[]): { drift: number; up: number; totSlope: number } {
  const est = games.filter(g => g.visits >= 25000);
  if (!est.length) return { drift: 0, up: 0.4, totSlope: 0 };
  const slopes = est.map(g => theilSen(g.daily_visits.map(v => Math.log(v + 1))).slope);
  const n = est[0].daily_visits.length;
  const tot = new Array(n).fill(0);
  est.forEach(g => g.daily_visits.forEach((v, i) => tot[i] += v));
  const totSlope = theilSen(tot.map(v => Math.log(v + 1))).slope;
  return { drift: med(slopes), up: slopes.filter(x => x > 0.005).length / slopes.length, totSlope };
}

function gameFeatures(g: Game, driftInfo: { drift: number; up: number; totSlope: number }): number[] {
  const dAll = g.daily_visits; const nAll = dAll.length;
  const V = g.visits; const need = 100000 - V;
  const age = g.days_since_release;
  // effective series: drop pre-release zero days for young games
  const effN = clamp(Math.min(nAll, Math.max(age, 1)), 1, nAll);
  const d = dAll.slice(nAll - effN); const n = d.length;
  const y = d.map(v => Math.log(v + 1));
  const nz = d.filter(v => v > 0).length;
  const ts = theilSen(y);
  const slopeShrunk = ts.slope * nz / (nz + 2);
  const w7 = y.slice(Math.max(0, n - 7));
  const ts7 = theilSen(w7);
  const nz7 = Math.min(nz, 7);
  const slope7 = ts7.slope * nz7 / (nz7 + 2);
  const logLevelFit = ts.inter + ts.slope * (n - 1);
  const levelNow = Math.max(0, Math.exp(logLevelFit) - 1);
  const last3 = d.slice(-3), last5 = d.slice(-5);
  const med3raw = med(last3);
  const logMed3 = Math.log(med3raw + 1);
  const logMean5 = Math.log(mean(last5) + 1);
  const logLast = Math.log(d[n - 1] + 1);
  const nzVals = d.filter(v => v > 0);
  const spike = Math.max(...d) / Math.max(1, nzVals.length ? med(nzVals) : 1);
  const prev = d.slice(Math.max(0, n - 6), n - 1);
  const lastJump = Math.log((d[n - 1] + 1) / ((prev.length ? med(prev) : d[n - 1]) + 1));
  const favshare = g.favorites / Math.max(1, V);
  const session = g.avg_session_min;
  const isLaunch = age <= 14 ? 1 : 0;
  const stayScore = 0.5 * clamp(favshare * 8, 0, 1) + 0.5 * clamp(session / 15, 0, 1);
  const baseLevel = Math.max(levelNow, med3raw);
  const proj = (h: number, g0: number) => {
    let lvl = baseLevel; let sum = 0;
    for (let t = 1; t <= 30; t++) { lvl *= (1 + g0 * Math.pow(0.5, (t - 1) / h)); sum += lvl; }
    return sum;
  };
  const gSlope = clamp(Math.exp(slopeShrunk) - 1, -0.2, 0.5);
  const h = 5 + 25 * stayScore;
  const marginG = Math.log((proj(h, gSlope) + 1) / need);
  const marginFlat = Math.log((baseLevel * 30 + 1) / need);
  const marginH4 = Math.log((proj(4, gSlope) + 1) / need);
  const marginH10 = Math.log((proj(10, gSlope) + 1) / need);
  const marginH25 = Math.log((proj(25, gSlope) + 1) / need);
  const marginOnset = Math.log((proj(18, 0.07 * stayScore) + 1) / need);
  let gStar = -0.05;
  if (baseLevel > 0) {
    let lo = -0.05, hi = 1.0;
    const sumAt = (gg: number) => { let s = 0, l = baseLevel; for (let t = 1; t <= 30; t++) { l *= (1 + gg); s += l; } return s; };
    if (sumAt(lo) < need) { for (let it = 0; it < 40; it++) { const mid = (lo + hi) / 2; if (sumAt(mid) < need) lo = mid; else hi = mid; } gStar = (lo + hi) / 2; }
  } else gStar = 1.0;
  const headroom = slopeShrunk - Math.log(1 + gStar);
  const flatness = Math.exp(-Math.abs(slopeShrunk) * 8);
  const drift = driftInfo.drift, up = driftInfo.up;
  return [
    Math.log(V + 1), Math.log(need / 30), slopeShrunk, slope7, logLevelFit, logMed3, logMean5, logLast,
    Math.log(spike + 0.001), lastJump, favshare, Math.log(g.favorites + 1), session, Math.log(age), isLaunch,
    isLaunch * logLevelFit, V / 25000, (V / 25000) * slopeShrunk, nz / n, flatness,
    favshare * flatness * clamp((logLevelFit - 4.5) / 2, 0, 1), marginG, marginFlat,
    drift, up, slopeShrunk * drift * 10, marginG * drift * 10, stayScore, stayScore * logLevelFit,
    marginH4, marginH10, marginH25, marginOnset, headroom, slope7 - slopeShrunk, isLaunch * marginH4,
  ];
}

// within-snapshot percentile features (marginG idx21, logLevelFit idx4, slope idx2)
function appendPercentiles(rows: { x: number[] }[]): void {
  const pct = (idx: number) => {
    const sorted = rows.map(r => r.x[idx]).sort((a, b) => a - b);
    return (v: number) => {
      let lo = 0, hi = sorted.length;
      while (lo < hi) { const m = (lo + hi) >> 1; if (sorted[m] < v) lo = m + 1; else hi = m; }
      return sorted.length > 1 ? lo / (sorted.length - 1) : 0.5;
    };
  };
  const pM = pct(21), pL = pct(4), pS = pct(2);
  rows.forEach(r => { r.x.push(pM(r.x[21]), pL(r.x[4]), pS(r.x[2])); });
}

// ---- fitted constants (12 practice snapshots, LOSO-validated) ----
const MU: number[] = [8.060291,8.045785,0.006868,0.000366,4.638675,4.699264,4.764362,4.727516,0.67794,0.064313,0.052467,4.968955,13.89871,3.572775,0.267957,1.524368,0.246005,0.000494,1,0.732608,0.010737,-3.188029,-3.331573,-0.001082,0.398391,0.003999,0.08186,0.584014,2.716007,-3.28634,-3.236358,-3.170222,-2.864008,-0.151408,-0.006502,-0.62642,0.5,0.499699,0.493672];
const SD: number[] = [1.31499,0.071477,0.067228,0.102537,1.489553,1.531144,1.554966,1.571009,0.802604,0.613398,0.029847,1.41451,7.748136,1.581743,0.442895,2.582633,0.255202,0.019628,1,0.221452,0.016918,1.919765,1.606974,0.018433,0.292704,0.012618,0.676047,0.225715,1.415993,1.698095,1.815631,1.960929,1.623414,0.101199,0.085934,1.2204,0.290169,0.290637,0.291141];
const WL: number[] = [-6.601044,-0.294251,0.282297,0.276971,0.204954,0.583254,-0.028955,-0.063549,0.303093,-0.76024,0.053039,0.177156,0.300211,0.123029,-0.094435,-0.279968,-0.468367,-0.360146,0.652673,0,0.358052,-0.213388,0.27831,0.156737,0.406472,0.061246,0.32954,-0.3713,0.158763,0.536358,0.207068,0.241477,0.279327,0.171257,0.236584,0.027874,-0.418384,-0.249655,0.677782,-0.51341];
const WR: number[] = [-3.437512,0.024561,-0.072581,0.092835,0.016243,1.029252,-0.292301,-0.103552,0.417269,-0.232484,0.110258,0.017566,-0.030978,0.013088,-0.073244,-0.15685,-0.125315,-0.058374,-0.026469,0,0.114564,-0.040479,0.564612,-0.028573,0.268749,-0.07664,0.139055,0.054951,-0.06827,0.248815,0.015379,0.03967,0.056669,-0.03426,-0.228481,-0.053246,-0.144201,0.071444,0.039328,0.086718];
const SIGMA = 0.598501;
const PL: number[] = [0.000604,1.016105,0.001689];
const PR: number[] = [0.258916,0.726984,0.038462];
const KINDW: number[][] = [[-0.386771,-3.353947,-0.861862,-3.418457],[1.100529,-2.079722,-1.70626,2.135681],[1.476082,1.443669,1.051059,-0.867997],[-2.189841,3.989999,1.517062,2.150773]];

const sigmoid = (z: number) => 1 / (1 + Math.exp(-clamp(z, -30, 30)));
const logit = (p: number) => { const q = clamp(p, 1e-9, 1 - 1e-9); return Math.log(q / (1 - q)); };
function phi(z: number): number {
  const zz = clamp(z, -8, 8);
  const t = 1 / (1 + 0.2316419 * Math.abs(zz));
  const poly = t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const p = 1 - Math.exp(-zz * zz / 2) / Math.sqrt(2 * Math.PI) * poly;
  return zz >= 0 ? p : 1 - p;
}
const platt = (w: number[], p: number, drift: number) =>
  sigmoid(w[0] + w[1] * clamp(logit(p), -8, 8) + w[2] * drift);

function breakoutProb(x: number[], drift: number): number {
  const xs = x.map((v, j) => (Number.isFinite(v) ? v - MU[j] : 0) / (SD[j] > 1e-6 ? SD[j] : 1));
  const pL = platt(PL, sigmoid(WL[0] + xs.reduce((s, v, j) => s + v * WL[j + 1], 0)), drift);
  const pR = platt(PR, phi((WR[0] + xs.reduce((s, v, j) => s + v * WR[j + 1], 0)) / SIGMA), drift);
  return clamp(Math.sqrt(pL * pR), 1e-4, 0.999);
}

function kindProbs(drift: number, up: number, totSlope: number): number[] {
  const x = [1, drift * 40, up, totSlope * 40];
  const zs = KINDW.map(w => w.reduce((s, v, j) => s + v * x[j], 0));
  const mx = Math.max(...zs);
  const es = zs.map(z => Math.exp(z - mx));
  const s = es.reduce((a, b) => a + b, 0);
  return es.map(e => e / s);
}

// ---- exact expected-points list-length policy ----
const DISC = [0]; for (let i = 1; i <= 10; i++) DISC[i] = 1 / Math.log2(i + 1);
const DIDEAL = [0]; for (let i = 1; i <= 10; i++) DIDEAL[i] = DIDEAL[i - 1] + DISC[i];
const KIND_RANGES: [number, number][] = [[0, 0], [2, 4], [4, 8], [11, 18]];

function poissonBinomial(ps: number[]): number[] {
  let dist = [1];
  for (const p of ps) {
    const nd = new Array(dist.length + 1).fill(0);
    for (let i = 0; i < dist.length; i++) { nd[i] += dist[i] * (1 - p); nd[i + 1] += dist[i] * p; }
    dist = nd;
  }
  return dist;
}

function chooseList(ps: number[], kindP: number[]): number {
  const restPB: number[][] = [];
  for (let k = 0; k <= 10; k++) restPB[k] = poissonBinomial(ps.slice(k));
  const allPB = restPB[0];
  let bestK = 0, bestEP = -1;
  for (let k = 0; k <= 10; k++) {
    let ep = kindP[0] * (k === 0 ? 5 : 0);
    const picks = ps.slice(0, k);
    const subsets: { pr: number; num: number; cnt: number }[] = [];
    for (let mask = 0; mask < (1 << k); mask++) {
      let pr = 1, num = 0, cnt = 0;
      for (let i = 0; i < k; i++) {
        if (mask & (1 << i)) { pr *= picks[i]; num += DISC[i + 1]; cnt++; }
        else pr *= (1 - picks[i]);
      }
      subsets.push({ pr, num, cnt });
    }
    for (let kind = 1; kind <= 3; kind++) {
      if (kindP[kind] < 1e-9) continue;
      const [lo, hi] = KIND_RANGES[kind];
      let pInRange = 0;
      for (let t = lo; t <= hi && t < allPB.length; t++) pInRange += allPB[t];
      const conditioned = pInRange >= 1e-9;
      let p02 = 0, p04 = 0, p06 = 0;
      const rpb = restPB[k];
      for (const s of subsets) {
        for (let r = 0; r < rpb.length; r++) {
          const T = s.cnt + r;
          if (conditioned && (T < lo || T > hi)) continue;
          const w = s.pr * rpb[r] / (conditioned ? pInRange : 1);
          const denom = DIDEAL[Math.min(10, Math.max(k, T))];
          const score = denom > 0 ? s.num / denom : 0;
          if (score >= 0.2) p02 += w;
          if (score >= 0.4) p04 += w;
          if (score >= 0.6) p06 += w;
        }
      }
      ep += kindP[kind] * 2 * (p02 + p04 + p06);
    }
    if (ep > bestEP + 1e-12) { bestEP = ep; bestK = k; }
  }
  return bestK;
}

// ---- entrypoint ----
function solveSnapshot(games: Game[]): string[] {
  const driftInfo = snapshotDrift(games);
  const rows = games
    .filter(g => g.visits < 25000)
    .map(g => ({ id: g.id, x: gameFeatures(g, driftInfo), p: 0 }));
  appendPercentiles(rows);
  rows.forEach(r => { r.p = breakoutProb(r.x, driftInfo.drift); });
  rows.sort((a, b) => b.p - a.p);
  const k = chooseList(rows.map(r => r.p), kindProbs(driftInfo.drift, driftInfo.up, driftInfo.totSlope));
  return rows.slice(0, k).map(r => r.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  let cases: string[] = [];
  try { cases = fs.readdirSync(inDir).filter(f => f.endsWith('.in')).map(f => f.slice(0, -3)).sort(); }
  catch { cases = []; }
  if (!cases.length) {
    const hint = process.env.MAKEFUN_CASE_ID || process.argv[2];
    if (hint) cases = [path.basename(hint).replace(/\.in$/, '')];
  }
  fs.mkdirSync(outDir, { recursive: true });
  for (const id of cases) {
    const raw = fs.readFileSync(path.join(inDir, id + '.in'), 'utf8').replace(/^﻿/, '');
    const snap = JSON.parse(raw);
    const ranked = solveSnapshot(snap.games as Game[]);
    fs.writeFileSync(path.join(outDir, id + '.out'), JSON.stringify({ ranked }));
  }
}

main();
