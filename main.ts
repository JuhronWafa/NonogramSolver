// Nonogram solver: loopy belief propagation to seed a block-shift local search
// (with transpose alternation and a column-repair pass). Pure JS/TS, Node 22, no deps.
// Deterministic: fixed-seed PRNG and work budgets counted in moves, never wall-clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import os from 'node:os';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle { w: number; h: number; rows: number[][]; cols: number[][]; }

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const cl = (s: string) => { s = s.trim(); return s === '0' ? [] : s.split(/\s+/).map(Number); };
  return { w, h, rows: lines.slice(1, 1 + h).map(cl), cols: lines.slice(1 + h, 1 + h + w).map(cl) };
}

function prng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- exact line DP: nearest valid pattern + factor marginals ----------
class Line {
  maxLen: number; maxK: number; stride: number;
  dp: Float64Array; ch: Uint8Array; pe: Float64Array; pf: Float64Array;
  F: Float64Array; G: Float64Array; bw: Float64Array; diff: Float64Array;
  constructor(maxLen: number, maxK: number) {
    this.maxLen = maxLen; this.maxK = maxK; this.stride = maxLen + 1;
    const cells = (maxK + 1) * (maxLen + 1);
    this.dp = new Float64Array(cells); this.ch = new Uint8Array(cells);
    this.pe = new Float64Array(maxLen + 1); this.pf = new Float64Array(maxLen + 1);
    this.F = new Float64Array(cells); this.G = new Float64Array(cells);
    this.bw = new Float64Array(Math.max(1, maxK) * (maxLen + 1));
    this.diff = new Float64Array(maxLen + 2);
  }
  // nearest valid pattern (Hamming) to target t[0..L); writes 0/1 into out
  project(t: ArrayLike<number>, L: number, clue: number[], out: Uint8Array) {
    const S = this.stride, dp = this.dp, ch = this.ch, pe = this.pe, pf = this.pf;
    const K = clue.length;
    let ae = 0, af = 0; pe[0] = 0; pf[0] = 0;
    for (let i = 0; i < L; i++) { ae += t[i]; af += 1 - t[i]; pe[i + 1] = ae; pf[i + 1] = af; }
    const bk = K * S;
    for (let i = 0; i <= L; i++) dp[bk + i] = pe[L] - pe[i];
    for (let j = K - 1; j >= 0; j--) {
      const c = clue[j], b = j * S, bn = b + S, last = j + 1 === K;
      for (let i = L; i >= 0; i--) {
        let best = Infinity, chc = 0;
        if (i < L) { best = t[i] + dp[b + i + 1]; chc = 0; }
        if (i + c <= L) {
          let v = pf[i + c] - pf[i];
          if (last) v += dp[bk + i + c];
          else if (i + c + 1 <= L) v += t[i + c] + dp[bn + i + c + 1];
          else v = Infinity;
          if (v < best) { best = v; chc = 1; }
        }
        dp[b + i] = best; ch[b + i] = chc;
      }
    }
    let i = 0, j = 0;
    out.fill(0, 0, L);
    while (j < K) {
      if (i > L) break;
      if (!ch[j * S + i]) { i++; continue; }
      const c = clue[j];
      for (let x = i; x < i + c; x++) out[x] = 1;
      i += c;
      if (j + 1 < K) i++;
      j++;
    }
  }
  // factor->cell marginals given per-cell weights A (0) and B (1); writes into out
  marginals(A: Float64Array, B: Float64Array, L: number, clue: number[], out: Float64Array) {
    const S = this.stride, F = this.F, G = this.G, bw = this.bw, diff = this.diff;
    const K = clue.length;
    let ma = 0, mb = 0;
    for (let i = 0; i < L; i++) { const a = A[i], b = B[i]; if (a > ma) ma = a; if (b > mb) mb = b; }
    if (ma > 0) for (let i = 0; i < L; i++) A[i] /= ma;
    if (mb > 0) for (let i = 0; i < L; i++) B[i] /= mb;
    const bwStride = this.maxLen + 1;
    for (let j = 0; j < K; j++) {
      const c = clue[j], base = j * bwStride;
      for (let s = 0; s + c <= L; s++) {
        let w = 1;
        for (let t = s; t < s + c; t++) w *= B[t];
        bw[base + s] = w;
      }
    }
    F.fill(0, 0, (K + 1) * S); F[0] = 1;
    for (let j = 0; j <= K; j++) {
      const b = j * S;
      if (j === K) { for (let i = 0; i < L; i++) F[b + i + 1] += F[b + i] * A[i]; break; }
      const c = clue[j], bwBase = j * bwStride;
      for (let i = 0; i < L; i++) {
        const f = F[b + i];
        if (f === 0) continue;
        F[b + i + 1] += f * A[i];
        if (i + c <= L) {
          const w = f * bw[bwBase + i];
          if (j + 1 < K) { if (i + c + 1 <= L) F[b + S + i + c + 1] += w * A[i + c]; }
          else F[K * S + i + c] += w;
        }
      }
    }
    const bk = K * S;
    let suf = 1; G[bk + L] = 1;
    for (let i = L - 1; i >= 0; i--) { suf *= A[i]; G[bk + i] = suf; }
    for (let j = K - 1; j >= 0; j--) {
      const b = j * S, bn = b + S, c = clue[j], bwBase = j * bwStride;
      for (let i = L; i >= 0; i--) {
        let g = i < L ? A[i] * G[b + i + 1] : 0;
        if (i + c <= L) {
          const w = bw[bwBase + i];
          const aft = j + 1 < K ? ((i + c < L) ? A[i + c] * G[bn + i + c + 1] : 0) : G[bk + i + c];
          g += w * aft;
        }
        G[b + i] = g;
      }
    }
    const Z = G[0];
    if (!(Z > 0)) { out.fill(0.5, 0, L); return; }
    diff.fill(0, 0, L + 2);
    for (let j = 0; j < K; j++) {
      const b = j * S, c = clue[j], bwBase = j * bwStride;
      for (let s = 0; s + c <= L; s++) {
        const f = F[b + s];
        if (f === 0) continue;
        const aft = j + 1 < K ? ((s + c < L) ? A[s + c] * G[b + S + s + c + 1] : 0) : G[bk + s + c];
        const v = f * bw[bwBase + s] * aft;
        if (v !== 0) { diff[s] += v; diff[s + c] -= v; }
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += diff[i];
      const m1 = run / B[i], m0 = (Z - run) / A[i];
      const den = m1 + m0;
      out[i] = den > 0 ? m1 / den : 0.5;
    }
  }
}

// ---------- board helpers ----------
function lineOK(g: Uint8Array, off: number, stride: number, L: number, clue: number[]) {
  let j = 0, run = 0;
  for (let i = 0; i < L; i++) {
    if (g[off + i * stride]) run++;
    else if (run) { if (j >= clue.length || clue[j] !== run) return false; j++; run = 0; }
  }
  if (run) { if (j >= clue.length || clue[j] !== run) return false; j++; }
  return j === clue.length;
}

class Board {
  p: Puzzle; w: number; h: number; g: Uint8Array;
  cd: Int32Array; runs: Int32Array;
  line: Line;
  constructor(p: Puzzle, g: Uint8Array) {
    this.p = p; this.w = p.w; this.h = p.h; this.g = g;
    const maxK = Math.max(1, ...p.cols.map(c => c.length), ...p.rows.map(c => c.length));
    this.cd = new Int32Array((p.h + 1) * (maxK + 1));
    this.runs = new Int32Array(p.h + 1);
    this.line = new Line(Math.max(p.w, p.h), maxK);
  }
  colCost(x: number): number {
    const { g, w, h } = this, cd = this.cd, runs = this.runs;
    let m = 0, run = 0;
    for (let y = 0; y < h; y++) {
      if (g[y * w + x]) run++;
      else if (run) { runs[m++] = run; run = 0; }
    }
    if (run) runs[m++] = run;
    const clue = this.p.cols[x], K = clue.length, S = K + 1;
    for (let j = 0; j <= K; j++) cd[j] = j;
    for (let i = 1; i <= m; i++) {
      const b = i * S, bp = b - S;
      cd[b] = i;
      const ri = runs[i - 1];
      for (let j = 1; j <= K; j++) {
        let v = cd[bp + j] + 1;
        const t = cd[b + j - 1] + 1; if (t < v) v = t;
        const u = cd[bp + j - 1] + (ri === clue[j - 1] ? 0 : 1); if (u < v) v = u;
        cd[b + j] = v;
      }
    }
    return cd[m * S + K];
  }
  totalCost(): number { let s = 0; for (let x = 0; x < this.w; x++) s += this.colCost(x); return s; }
  solved(): boolean {
    const { p, g, w, h } = this;
    for (let y = 0; y < h; y++) if (!lineOK(g, y * w, 1, w, p.rows[y])) return false;
    for (let x = 0; x < w; x++) if (!lineOK(g, x, w, h, p.cols[x])) return false;
    return true;
  }
}

// ---------- belief propagation ----------
function bpRun(p: Puzzle, sweeps: number, lambda: number) {
  const { w, h, rows, cols } = p;
  const N = w * h;
  const R = new Float64Array(N), C = new Float64Array(N);
  R.fill(0.5); C.fill(0.5);
  const maxK = Math.max(1, ...rows.map(c => c.length), ...cols.map(c => c.length));
  const line = new Line(Math.max(w, h), maxK);
  const A = new Float64Array(Math.max(w, h)), B = new Float64Array(Math.max(w, h)), out = new Float64Array(Math.max(w, h));
  const grid = new Uint8Array(N);
  const clamp = (v: number) => v < 1e-5 ? 1e-5 : v > 1 - 1e-5 ? 1 - 1e-5 : v;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    for (let y = 0; y < h; y++) {
      const off = y * w;
      for (let x = 0; x < w; x++) { const q = clamp(C[off + x]); A[x] = 1 - q; B[x] = q; }
      line.marginals(A, B, w, rows[y], out);
      for (let x = 0; x < w; x++) R[off + x] = (1 - lambda) * R[off + x] + lambda * out[x];
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) { const q = clamp(R[y * w + x]); A[y] = 1 - q; B[y] = q; }
      line.marginals(A, B, h, cols[x], out);
      for (let y = 0; y < h; y++) C[y * w + x] = (1 - lambda) * C[y * w + x] + lambda * out[y];
    }
    for (let i = 0; i < N; i++) {
      const r = R[i], c = C[i];
      const q = (r * c) / (r * c + (1 - r) * (1 - c));
      grid[i] = q >= 0.5 ? 1 : 0;
    }
    const bd = new Board(p, grid);
    if (bd.solved()) return { grid, ok: true };
  }
  return { grid, ok: false };
}

// ---------- block-shift local search over row-valid grids ----------
function blockSearch(p: Puzzle, seed: number, moves: number, T0: number, T1: number, init: Uint8Array | null, zeroProb: number) {
  const { w, h, rows, cols } = p;
  const rnd = prng(seed);
  const g = new Uint8Array(w * h);
  const bd = new Board(p, g);
  const line = bd.line;
  const totalRuns = rows.reduce((s, c) => s + c.length, 0);
  const starts = new Int32Array(Math.max(1, totalRuns)), rowOff = new Int32Array(h + 1);
  const tline = new Float64Array(w), proj = new Uint8Array(w);
  let off = 0;
  for (let y = 0; y < h; y++) {
    rowOff[y] = off; off += rows[y].length;
    if (init) {
      for (let x = 0; x < w; x++) tline[x] = init[y * w + x];
      line.project(tline.subarray(0, w), w, rows[y], proj.subarray(0, w));
      let bi = 0, run = 0;
      for (let x = 0; x < w; x++) g[y * w + x] = proj[x];
      for (let x = 0; x <= w; x++) { if (x < w && proj[x]) run++; else if (run) { starts[rowOff[y] + bi++] = x - run; run = 0; } }
    } else {
      const clue = rows[y];
      let sum = 0; for (const c of clue) sum += c;
      const extra = w - sum - Math.max(0, clue.length - 1);
      const gaps = new Array(clue.length + 1).fill(0);
      for (let t = 0; t < Math.max(0, extra); t++) gaps[(rnd() * (clue.length + 1)) | 0]++;
      let q = gaps[0];
      for (let j = 0; j < clue.length; j++) {
        starts[rowOff[y] + j] = q;
        for (let x = q; x < q + clue[j]; x++) g[y * w + x] = 1;
        q += clue[j] + 1 + gaps[j + 1];
      }
    }
  }
  const cost = new Int32Array(w);
  let total = 0;
  for (let x = 0; x < w; x++) { cost[x] = bd.colCost(x); total += cost[x]; }
  const dbg = !!process.env.DBGMR;
  if (dbg) console.error('init total', total);
  const aff = new Int32Array(w + 1), nc = new Int32Array(w + 1);
  const randRow = new Uint8Array(w);
  const step = Math.max(1, moves >> 10);
  const decay = T0 > 0 ? T1 / T0 : 0;
  let T = T0;
  for (let it = 0; it < moves; it++) {
    if (it % step === 0) T = T0 * Math.pow(decay, it / moves);
    if (total === 0) break;
    if (!init && rnd() < 5e-5) {
      const y = (rnd() * h) | 0;
      const clue = rows[y];
      let sum = 0; for (const c of clue) sum += c;
      const extra = w - sum - Math.max(0, clue.length - 1);
      const gaps = new Array(clue.length + 1).fill(0);
      for (let t = 0; t < Math.max(0, extra); t++) gaps[(rnd() * (clue.length + 1)) | 0]++;
      let q = gaps[0], bi = 0;
      randRow.fill(0, 0, w);
      for (let j = 0; j < clue.length; j++) {
        starts[rowOff[y] + j] = q;
        for (let x = q; x < q + clue[j]; x++) randRow[x] = 1;
        q += clue[j] + 1 + gaps[j + 1];
      }
      for (let x = 0; x < w; x++) g[y * w + x] = randRow[x];
      let delta = 0;
      for (let x = 0; x < w; x++) { const v = bd.colCost(x); nc[x] = v; delta += v - cost[x]; }
      for (let x = 0; x < w; x++) cost[x] = nc[x];
      total += delta;
      continue;
    }
    const y = (rnd() * h) | 0;
    const clue = rows[y], K = clue.length;
    if (K === 0) continue;
    const j = (rnd() * K) | 0, len = clue[j], base = rowOff[y];
    const old = starts[base + j];
    const left = j > 0 ? starts[base + j - 1] + clue[j - 1] + 1 : 0;
    const right = j + 1 < K ? starts[base + j + 1] - len - 1 : w - len;
    if (left > right) continue;
    let ns = left + ((rnd() * (right - left + 1)) | 0);
    if (ns === old) continue;
    const a0 = old < ns ? old : ns, a1 = (old > ns ? old : ns) + len;
    for (let x = old; x < old + len; x++) g[y * w + x] = 0;
    for (let x = ns; x < ns + len; x++) g[y * w + x] = 1;
    let delta = 0, na = 0;
    for (let x = a0; x < a1; x++) { const v = bd.colCost(x); aff[na] = x; nc[na] = v; na++; delta += v - cost[x]; }
    let accept: boolean;
    if (delta < 0) accept = true;
    else if (delta === 0) accept = rnd() < zeroProb;
    else accept = rnd() < Math.exp(-delta / T);
    if (accept) {
      for (let k = 0; k < na; k++) cost[aff[k]] = nc[k];
      total += delta;
      starts[base + j] = ns;
    } else {
      for (let x = ns; x < ns + len; x++) g[y * w + x] = 0;
      for (let x = old; x < old + len; x++) g[y * w + x] = 1;
    }
  }
  return { grid: g, total };
}

// ---------- column-repair pass: snap a bad column, re-project rows ----------
function repairSearch(p: Puzzle, seed: number, rounds: number, init: Uint8Array) {
  const { w, h, rows, cols } = p;
  const rnd = prng(seed);
  const g = Uint8Array.from(init);
  const bd = new Board(p, g);
  const line = bd.line;
  const tline = new Float64Array(w), proj = new Uint8Array(w);
  const colv = new Float64Array(Math.max(w, h)), colOut = new Uint8Array(Math.max(w, h));
  let total = bd.totalCost();
  const cost = new Int32Array(w);
  for (let x = 0; x < w; x++) cost[x] = bd.colCost(x);
  for (let r = 0; r < rounds && total > 0; r++) {
    let x = 0;
    for (let t = 0; t < 40; t++) { const xx = (rnd() * w) | 0; if (cost[xx] > 0) { x = xx; break; } }
    for (let y = 0; y < h; y++) colv[y] = g[y * w + x] + (rnd() - 0.5) * 1.5;
    line.project(colv.subarray(0, h), h, cols[x], colOut.subarray(0, h));
    const saved = new Uint8Array(h);
    for (let y = 0; y < h; y++) { saved[y] = g[y * w + x]; g[y * w + x] = colOut[y]; }
    // re-project every row toward the new grid
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < w; i++) tline[i] = g[y * w + i];
      line.project(tline.subarray(0, w), w, rows[y], proj.subarray(0, w));
      for (let i = 0; i < w; i++) g[y * w + i] = proj[i];
    }
    const nt = bd.totalCost();
    if (nt <= total) {
      total = nt;
      for (let i = 0; i < w; i++) cost[i] = bd.colCost(i);
    } else {
      for (let y = 0; y < h; y++) g[y * w + x] = saved[y];
      for (let y = 0; y < h; y++) {
        for (let i = 0; i < w; i++) tline[i] = g[y * w + i];
        line.project(tline.subarray(0, w), w, rows[y], proj.subarray(0, w));
        for (let i = 0; i < w; i++) g[y * w + i] = proj[i];
      }
    }
  }
  return { grid: g, total };
}

function transposeGrid(g: Uint8Array, w: number, h: number) {
  const o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) o[x * h + y] = g[y * w + x];
  return o;
}
const transposePuzzle = (p: Puzzle): Puzzle => ({ w: p.h, h: p.w, rows: p.cols, cols: p.rows });

// ---------- column LNS: repair a violated column, then re-project rows ----------
function colLNS(p: Puzzle, seed: number, rounds: number, init: Uint8Array): { grid: Uint8Array; total: number } {
  const { w, h, rows, cols } = p;
  const rnd = prng(seed);
  const g = Uint8Array.from(init);
  const bd = new Board(p, g);
  const line = bd.line;
  const tline = new Float64Array(w), proj = new Uint8Array(w);
  const cv = new Float64Array(h), co = new Uint8Array(h);
  const snap = new Uint8Array(w * h);
  const cost = new Int32Array(w);
  let total = 0;
  for (let x = 0; x < w; x++) { cost[x] = bd.colCost(x); total += cost[x]; }
  const projectAll = () => {
    for (let y = 0; y < h; y++) {
      for (let i = 0; i < w; i++) tline[i] = g[y * w + i];
      line.project(tline, w, rows[y], proj);
      g.set(proj, y * w);
    }
  };
  const recount = () => { total = 0; for (let x = 0; x < w; x++) { cost[x] = bd.colCost(x); total += cost[x]; } return total; };
  const best = Uint8Array.from(g);
  let bestTotal = total;
  const amps = [0, 0.35, 0.7, 1.1, 1.8, 2.6];
  for (let r = 0; r < rounds && bestTotal > 0; r++) {
    const bad: number[] = [];
    for (let x = 0; x < w; x++) if (cost[x] > 0) bad.push(x);
    if (bad.length === 0) break;
    const x = bad[(rnd() * bad.length) | 0];
    snap.set(g);
    let pickGrid: Uint8Array | null = null, pickTotal = total;
    for (const amp of amps) {
      g.set(snap);
      for (let y = 0; y < h; y++) cv[y] = g[y * w + x] + (rnd() - 0.5) * amp;
      line.project(cv, h, cols[x], co);
      for (let y = 0; y < h; y++) g[y * w + x] = co[y];
      projectAll();
      const t = recount();
      if (t < pickTotal) { pickTotal = t; pickGrid = Uint8Array.from(g); }
    }
    if (pickGrid && (pickTotal < total || (pickTotal === total && rnd() < 0.5))) {
      g.set(pickGrid);
      recount();
    } else {
      g.set(snap);
      recount();
    }
    if (total < bestTotal) { bestTotal = total; best.set(g); }
  }
  return { grid: best, total: bestTotal };
}

// ---------- targeted block-shift repair driven by a violated column ----------
function cellFix(p: Puzzle, seed: number, rounds: number, init: Uint8Array): { grid: Uint8Array; total: number } {
  const { w, h, rows, cols } = p;
  const rnd = prng(seed);
  const g = Uint8Array.from(init);
  const bd = new Board(p, g);
  const line = bd.line;
  const totalRuns = rows.reduce((s, c) => s + c.length, 0);
  const starts = new Int32Array(Math.max(1, totalRuns)), rowOff = new Int32Array(h + 1);
  {
    let off = 0;
    for (let y = 0; y < h; y++) {
      rowOff[y] = off;
      let bi = 0, run = 0;
      for (let x = 0; x <= w; x++) {
        if (x < w && g[y * w + x]) run++;
        else if (run) { starts[off + bi++] = x - run; run = 0; }
      }
      off += rows[y].length;
    }
  }
  const cost = new Int32Array(w), nc = new Int32Array(w), aff = new Int32Array(w + 1);
  let total = 0;
  for (let x = 0; x < w; x++) { cost[x] = bd.colCost(x); total += cost[x]; }
  let T = 0.8;
  const best = Uint8Array.from(g);
  let bestTotal = total;
  const cv = new Float64Array(h), co = new Uint8Array(h);
  for (let r = 0; r < rounds && bestTotal > 0; r++) {
    const bad: number[] = [];
    for (let x = 0; x < w; x++) if (cost[x] > 0) bad.push(x);
    if (bad.length === 0) break;
    const x = bad[(rnd() * bad.length) | 0];
    // every single-cell flip that reduces this column's cost (or makes it valid)
    const cand: number[] = [];
    for (let y = 0; y < h; y++) {
      g[y * w + x] ^= 1;
      if (bd.colCost(x) <= 1) cand.push(y);  // accept if cost reduces or stays same
      g[y * w + x] ^= 1;
    }
    if (cand.length === 0) continue;
    // best single-block shift that fixes the target bit at column x
    let bestDelta = Infinity, bestY = -1, bestJ = -1, bestS = -1;
    let eqCount = 0, eqY = -1, eqJ = -1, eqS = -1;
    const T0 = 0.8, Tk = 0.02, steps = 3;
    for (const y of cand) {
      const clue = rows[y], K = clue.length, base = rowOff[y];
      const want = g[y * w + x] ^ 1; // 0: must clear x, 1: must cover x
      for (let j = 0; j < K; j++) {
        const len = clue[j], old = starts[base + j];
        const covers = old <= x && x < old + len;
        if (want === 0 && !covers) continue;
        const left = j > 0 ? starts[base + j - 1] + clue[j - 1] + 1 : 0;
        const right = j + 1 < K ? starts[base + j + 1] - len - 1 : w - len;
        for (let s = left; s <= right; s++) {
          if (s === old) continue;
          const ncovers = s <= x && x < s + len;
          if (ncovers !== (want === 1)) continue;
          for (let t = old; t < old + len; t++) g[y * w + t] = 0;
          for (let t = s; t < s + len; t++) g[y * w + t] = 1;
          const a0 = old < s ? old : s, a1 = (old > s ? old : s) + len;
          let delta = 0;
          for (let t = a0; t < a1; t++) { const v = bd.colCost(t); delta += v - cost[t]; }
          if (delta < bestDelta) { bestDelta = delta; bestY = y; bestJ = j; bestS = s; }
          else if (delta === 0) { eqCount++; if (rnd() * eqCount < 1) { eqY = y; eqJ = j; eqS = s; } }
          for (let t = s; t < s + len; t++) g[y * w + t] = 0;
          for (let t = old; t < old + len; t++) g[y * w + t] = 1;
        }
      }
    }
    let my = -1, mj = -1, ms = -1;
    if (bestY >= 0) { my = bestY; mj = bestJ; ms = bestS; }
    else if (eqY >= 0 && rnd() < 0.5) { my = eqY; mj = eqJ; ms = eqS; }
    if (my < 0) continue;
    const base = rowOff[my], len = rows[my][mj], old = starts[base + mj];
    for (let t = old; t < old + len; t++) g[my * w + t] = 0;
    for (let t = ms; t < ms + len; t++) g[my * w + t] = 1;
    const a0 = old < ms ? old : ms, a1 = (old > ms ? old : ms) + len;
    let delta = 0, na = 0;
    for (let t = a0; t < a1; t++) { const v = bd.colCost(t); aff[na] = t; nc[na] = v; na++; delta += v - cost[t]; }
    for (let k = 0; k < na; k++) cost[aff[k]] = nc[k];
    total += delta;
    // simulated annealing acceptance
    let accept = false;
    if (delta <= 0) accept = true;
    else accept = rnd() < 1 / (1 + delta);
    if (accept) {
      starts[base + mj] = ms;
      if (total < bestTotal) { bestTotal = total; best.set(g); }
    } else {
      // revert grid changes for this move
      for (let t = old; t < old + len; t++) g[my * w + t] = 1;
      for (let t = ms; t < ms + len; t++) g[my * w + t] = 0;
      // also revert cost array for affected columns
      for (let t = a0; t < a1; t++) { cost[t] -= nc[t - a0]; }
      total -= delta;
    }
    // decay temperature
    T *= 1 - 1 / (steps + r);
  }
  return { grid: best, total: bestTotal };
}

// ---------- orchestration (deterministic work budgets) ----------
function solveInstance(p: Puzzle) {
  const side = Math.max(p.w, p.h);
  const big = side >= 55;
  const moves = 200000;

  let best: { grid: Uint8Array; total: number } | null = null;
  const consider = (grid: Uint8Array, total: number) => {
    if (!best || total < best.total) best = { grid: Uint8Array.from(grid), total };
    return total === 0;
  };

  const bp = bpRun(p, 100, 0.5);
  if (bp.ok) return { grid: bp.grid, total: 0 };
  {
    let hsh = 2166136261 >>> 0;
    for (let i = 0; i < bp.grid.length; i++) hsh = Math.imul(hsh ^ bp.grid[i], 16777619) >>> 0;
    console.error('bphash', p.w + 'x' + p.h, hsh.toString(16));
    const bd0 = new Board(p, bp.grid);
    const pg = Uint8Array.from(bp.grid);
    const proj2 = new Uint8Array(p.w), tl = new Float64Array(p.w);
    for (let y = 0; y < p.h; y++) {
      for (let x = 0; x < p.w; x++) tl[x] = pg[y * p.w + x];
      bd0.line.project(tl, p.w, p.rows[y], proj2);
      pg.set(proj2, y * p.w);
    }
    let h2 = 2166136261 >>> 0;
    for (let i = 0; i < pg.length; i++) h2 = Math.imul(h2 ^ pg[i], 16777619) >>> 0;
    console.error('projhash', p.w + 'x' + p.h, h2.toString(16), 'total', bd0.totalCost());
    {
      let s = '';
      for (let y = 0; y < p.h; y++) {
        for (let x = 0; x < p.w; x++) s += pg[y * p.w + x] ? '#' : '.';
        s += '\n';
      }
      const scratchDir = join(os.tmpdir(), 'nonogram-solver-debug');
      mkdirSync(scratchDir, { recursive: true });
      writeFileSync(join(scratchDir, 'mainproj.txt'), s);
    }
  }
  consider(bp.grid, new Board(p, bp.grid).totalCost());
  console.error('dbg seedtotal', best!.total);

  // alternate row/column orientation each phase, each phase starting from the best grid
  const runPhases = (seed: number, init: Uint8Array | null, T0: number, T1: number, nphase: number) => {
    let cur: Uint8Array = init ? Uint8Array.from(init) : new Uint8Array(p.w * p.h);
    let pz = p, flipped = false;
    for (let ph = 0; ph < nphase; ph++) {
      const r = blockSearch(pz, (seed * 7919 + ph * 101 + 13) >>> 0, moves, T0, T1, ph === 0 ? init : cur, 0.05);
      console.error('dbgphase', p.w + 'x' + p.h, ph, 'total', r.total, 'it', r.it);
      const g0 = flipped ? transposeGrid(r.grid, pz.w, pz.h) : Uint8Array.from(r.grid);
      if (consider(g0, r.total)) return true;
      cur = transposeGrid(r.grid, pz.w, pz.h);
      pz = transposePuzzle(pz);
      flipped = !flipped;
    }
    return false;
  };

  if (runPhases(1, bp.grid, 0.2, 1e-4, 3)) return { grid: best!.grid, total: 0 };
  if (runPhases(2, bp.grid, 0.35, 1e-3, 2)) return { grid: best!.grid, total: 0 };
  // far from a solution only: a random restart with a hot schedule (deterministic)
  if (best!.total > 25 && runPhases(3, null, 2.0, 0.01, 3)) return { grid: best!.grid, total: 0 };
  // recently: puzzle nearly done (small cost) - add extra hot phases
  if (best!.total > 0 && best!.total <= 25 && runPhases(4, null, 0.5, 0.05, 4)) return { grid: best!.grid, total: 0 };

  // targeted column LNS on the best grid, then in the transposed orientation
  if (best!.total > 0) {
    const seeds = (process.env.LNS_SEEDS ?? '11,12').split(',').map(Number);
    const rounds = Number(process.env.LNS_ROUNDS ?? 150);
    for (const s of seeds) {
      let r = colLNS(p, s, rounds, best!.grid);
      if (consider(r.grid, r.total)) return { grid: best!.grid, total: 0 };
      r = colLNS(transposePuzzle(p), s + 1, rounds, transposeGrid(best!.grid, p.w, p.h));
      if (consider(transposeGrid(r.grid, p.h, p.w), r.total)) return { grid: best!.grid, total: 0 };
    }
  }
  if (best!.total > 0) {
    const rounds = Number(process.env.CF_ROUNDS ?? 5000);
    for (const s of [21, 22, 23]) {
      let r = cellFix(p, s, rounds, best!.grid);
      if (consider(r.grid, r.total)) return { grid: best!.grid, total: 0 };
      r = cellFix(transposePuzzle(p), s + 1, rounds, transposeGrid(best!.grid, p.w, p.h));
      if (consider(transposeGrid(r.grid, p.h, p.w), r.total)) return { grid: best!.grid, total: 0 };
    }
  }
  return { grid: best!.grid, total: best!.total };
}

function main() {
  const ids = readdirSync(IN).filter((d) => d.startsWith('i')).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    const { grid, total } = solveInstance(puzzle);
    const { w, h } = puzzle;
    const lines: string[] = [];
    for (let y = 0; y < h; y++) {
      let s = '';
      for (let x = 0; x < w; x++) s += grid[y * w + x] ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(OUT, id), { recursive: true });
    writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
    console.error(id, `${w}x${h}`, total === 0 ? 'SOLVED' : 'unsolved cost=' + total);
  }
}
main();
