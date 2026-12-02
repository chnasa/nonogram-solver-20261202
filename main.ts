// Nonogram solver: exact line solving + loopy belief propagation + stable
// decimation, with seeded restarts. Written from scratch for this bounty.
//
// Method (own implementation of standard ideas):
//  - Each row/column clue is a regular constraint. A forward/backward dynamic
//    program over a line's block placements gives, exactly, which cells the
//    line forces and which placements are consistent with the known cells.
//  - Belief propagation treats rows and columns as factors of a factor graph:
//    each factor sends a message to each of its cells (the cavity marginal:
//    the fraction of the line's placements, weighted by the perpendicular
//    factor's messages, that fill the cell). Messages iterate to a fixed
//    point (damped, bounded sweeps). The belief of a cell is the product of
//    its row and column messages.
//  - Decimation fixes cells whose belief is extreme in two consecutive
//    rounds (stable), or, when no cell is stable, the single most extreme
//    cell (a guess, jittered by a seeded RNG so restarts differ).
//  - If a run contradicts, restart with a different seed/parameters.
//    All budgets count work (line solves / BP sweeps), never wall time,
//    so two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Deterministic RNG (mulberry32). Seeded per attempt; the only randomness.
// ---------------------------------------------------------------------------
export function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const raw = text.split('\n');
  const lines: string[] = [];
  for (const l of raw) {
    const t = l.trim();
    if (t.length > 0) lines.push(t);
  }
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l === '0' ? [] : l.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

export function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    const row: number[] = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]!);
    if (!same(clueOf(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(clueOf(col), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Scratch buffers shared by the line routines (allocated once per puzzle).
// ---------------------------------------------------------------------------
interface Scratch {
  // boolean DP tables for exact line solving
  fwdB: Uint8Array;
  bwdB: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  // weighted DP tables for belief propagation
  fwd: Float64Array;
  bwd: Float64Array;
  preProd: Float64Array;
  preZero: Int32Array;
  diff: Float64Array;
  cavE: Float64Array;
  msg: Float64Array;
  // line buffers
  line: Int8Array;
  w1: Float64Array;
  w0: Float64Array;
  out: Int8Array;
  maxL: number;
  maxK: number;
}

export function makeScratch(maxL: number, maxK: number): Scratch {
  const W1 = maxL + 1;
  const W2 = maxL + 2;
  return {
    fwdB: new Uint8Array((maxK + 1) * W1),
    bwdB: new Uint8Array((maxK + 1) * W2),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * W1),
    bwd: new Float64Array((maxK + 1) * W2),
    preProd: new Float64Array(maxL + 1),
    preZero: new Int32Array(maxL + 1),
    diff: new Float64Array(maxL + 1),
    cavE: new Float64Array(maxL),
    msg: new Float64Array(maxL),
    line: new Int8Array(maxL),
    w1: new Float64Array(maxL),
    w0: new Float64Array(maxL),
    out: new Int8Array(maxL),
    maxL,
    maxK,
  };
}

// ---------------------------------------------------------------------------
// Exact line solving: which cells of one line are forced by its clue.
// Writes the forced values into `out` (UNKNOWN where the line does not
// decide). Returns false when no placement fits the known cells.
// ---------------------------------------------------------------------------
export function solveLineExact(line: Int8Array, clue: number[], out: Int8Array, S: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = S.fwdB;
  const bwd = S.bwdB;
  // fwd[j][i]: first j blocks fit in the first i cells.
  for (let i = 0; i <= L; i++) fwd[i] = 1;
  for (let i = 1; i <= L; i++) if (line[i - 1] === FILLED) {
    for (let t = i; t <= L; t++) fwd[t] = 0;
    break;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no blocks fit in zero cells
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] === FILLED ? 0 : fwd[base + i - 1];
      const s = i - len;
      if (s >= 0) {
        let clear = 1;
        for (let c = s; c < i; c++) if (line[c] === EMPTY) { clear = 0; break; }
        if (clear) {
          if (j === 1) {
            if (fwd[s]) v = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
            v = 1;
          }
        }
      }
      fwd[base + i] = v;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j][i]: blocks j..k-1 fit in cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = 1;
  for (let i = L - 1; i >= 0; i--) {
    if (line[i] === FILLED) {
      for (let t = i; t >= 0; t--) bwd[k * W2 + t] = 0;
      break;
    }
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks remain, no cells left
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] === FILLED ? 0 : bwd[base + i + 1];
      const e = i + len;
      if (e <= L) {
        let clear = 1;
        for (let c = i; c < e; c++) if (line[c] === EMPTY) { clear = 0; break; }
        if (clear) {
          if (j === k - 1) {
            if (bwd[k * W2 + e]) v = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
            v = 1;
          }
        }
      }
      bwd[base + i] = v;
    }
  }
  // A cell can be empty when some split of the blocks leaves it out.
  // (A known-filled cell is never empty: the fwd/bwd split leaves the
  // cell itself unconstrained, so it must be skipped here.)
  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fb = j * W1;
    const bb = j * W2;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      if (fwd[fb + c] && bwd[bb + c + 1]) canEmpty[c] = 1;
    }
  }
  // A cell can be filled when some block placement covers it.
  const fillMark = S.fillMark;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let clear = 1;
      for (let c = s; c < e; c++) if (line[c] === EMPTY) { clear = 0; break; }
      if (!clear) continue;
      let left: number;
      if (j === 0) left = fwd[s];
      else left = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (!left) continue;
      let right: number;
      if (j === k - 1) right = bwd[k * W2 + e];
      else right = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point over the grid (dirty-line tracking).
// `initRows`/`initCols` name the lines dirty at the start (null = all).
// Returns status, the line solves spent, the cells newly fixed, and, on
// contradiction, the line that contradicted (for conflict-directed repair).
export function lineSolve(
  p: Puzzle, grid: Int8Array, S: Scratch, budget: number,
  initRows: Uint8Array | null = null, initCols: Uint8Array | null = null,
): { status: string; work: number; fixed: number; badRow: number; badCol: number } {
  const { width: W, height: H } = p;
  const rowDirty = initRows ? initRows.slice() : new Uint8Array(H).fill(1);
  const colDirty = initCols ? initCols.slice() : new Uint8Array(W).fill(1);
  let work = 0;
  let fixed = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        S.line[x] = grid[y * W + x]!;
        if (S.line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work, fixed, badRow: -1, badCol: -1 };
      if (!solveLineExact(S.line.subarray(0, W), p.rows[y]!, S.out, S)) {
        return { status: 'contradiction', work, fixed, badRow: y, badCol: -1 };
      }
      for (let x = 0; x < W; x++) {
        if (S.out[x] !== S.line[x]) {
          grid[y * W + x] = S.out[x]!;
          fixed++;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        S.line[y] = grid[y * W + x]!;
        if (S.line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work, fixed, badRow: -1, badCol: -1 };
      if (!solveLineExact(S.line.subarray(0, H), p.cols[x]!, S.out, S)) {
        return { status: 'contradiction', work, fixed, badRow: -1, badCol: x };
      }
      for (let y = 0; y < H; y++) {
        if (S.out[y] !== S.line[y]) {
          grid[y * W + x] = S.out[y]!;
          fixed++;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work, fixed, badRow: -1, badCol: -1 };
  return { status: verifyGrid(p, grid) ? 'solved' : 'contradiction', work, fixed, badRow: -1, badCol: -1 };
}

// ---------------------------------------------------------------------------
// Belief propagation: one line's factor-to-variable messages.
// w1[c]/w0[c] are the incoming weights for cell c from the perpendicular
// factor (probabilities, clamped away from 0/1). Returns the message array
// (probability the cell is filled) or null on contradiction.
// ---------------------------------------------------------------------------
const EPS = 1e-4;
const clamp01 = (v: number): number => (v < EPS ? EPS : v > 1 - EPS ? 1 - EPS : v);

export function lineMessages(line: Int8Array, clue: number[], w1: Float64Array, w0: Float64Array, S: Scratch): Float64Array | null {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = S.fwd;
  const bwd = S.bwd;
  const preProd = S.preProd;
  const preZero = S.preZero;
  preProd[0] = 1;
  preZero[0] = 0;
  for (let i = 0; i < L; i++) {
    const w = w1[i]!;
    preProd[i + 1] = preProd[i]! * (w === 0 ? 1 : w);
    preZero[i + 1] = preZero[i]! + (w === 0 ? 1 : 0);
  }
  const blockW = (s: number, e: number): number => {
    if (preZero[e]! - preZero[s]! > 0) return 0;
    return preProd[e]! / preProd[s]!;
  };
  for (let i = 0; i <= L; i++) fwd[i] = 0;
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1]! * w0[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no blocks fit in zero cells
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1]! * w0[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const bw = blockW(s, i);
        if (bw > 0) {
          if (j === 1) v += fwd[s]! * bw;
          else if (s >= 1) v += fwd[prev + s - 1]! * w0[s - 1]! * bw;
        }
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L]!;
  if (!(total > 0)) return null;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = 0;
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = w0[i]! * bwd[k * W2 + i + 1]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // blocks remain, no cells left
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = w0[i]! * bwd[base + i + 1]!;
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, e);
        if (bw > 0) {
          if (j === k - 1) v += bw * bwd[k * W2 + e]!;
          else if (e < L) v += bw * w0[e]! * bwd[next + e + 1]!;
        }
      }
      bwd[base + i] = v;
    }
  }
  const cavE = S.cavE;
  for (let c = 0; c < L; c++) cavE[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fb = j * W1;
    const bb = j * W2;
    for (let c = 0; c < L; c++) cavE[c] = cavE[c]! + fwd[fb + c]! * bwd[bb + c + 1]!;
  }
  const diff = S.diff;
  for (let c = 0; c <= L; c++) diff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let left: number;
      if (j === 0) left = fwd[s]!;
      else left = s >= 1 ? fwd[j * W1 + s - 1]! * w0[s - 1]! : 0;
      if (!(left > 0)) continue;
      let right: number;
      if (j === k - 1) right = bwd[k * W2 + e]!;
      else right = e < L ? w0[e]! * bwd[(j + 1) * W2 + e + 1]! : 0;
      if (!(right > 0)) continue;
      const bw = blockW(s, e);
      if (!(bw > 0)) continue;
      const v = left * right * bw;
      diff[s] = diff[s]! + v;
      diff[e] = diff[e]! - v;
    }
  }
  const msg = S.msg;
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c]!;
    const w = w1[c]!;
    const f = w > 0 ? run / w : 0;
    const e = cavE[c]!;
    const sum = f + e;
    if (!(sum > 0)) return null;
    msg[c] = f / sum;
  }
  return msg;
}

// ---------------------------------------------------------------------------
// One decimation attempt on a puzzle.
// ---------------------------------------------------------------------------
interface AttemptOpts {
  seed: number;
  sweepBudget: number;
  damping: number;
  batchCap: number;
  thresh: number;
  jitter: number;
  maxSweepsPerRound: number;
  tol: number;
  stableNeeded?: number;
  // Test/diagnostic hook: force the guessed cell's value at a given round.
  guessOverride?: (round: number, cell: number, bel: number) => number | null;
  onGuess?: (round: number, cell: number, bel: number) => void;
}

interface AttemptResult {
  status: string;
  grid: Int8Array;
  sweeps: number;
  rounds: number;
  repairs: number;
}

export function attempt(p: Puzzle, o: AttemptOpts): AttemptResult {
  const { width: W, height: H } = p;
  const N = W * H;
  let maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const S = makeScratch(maxL, maxK);
  // `decided` holds the decimation decisions only; `grid` is their closure
  // under line solving. A decision is flipped at most once (repair).
  const decided = new Int8Array(N);
  const grid = new Int8Array(N);
  const fixOrder = new Int32Array(N);
  const flipped = new Uint8Array(N);
  let fixCounter = 0;
  let status = lineSolve(p, grid, S, 1000000).status;
  if (status !== 'stuck') return { status, grid, sweeps: 0, rounds: 0, repairs: 0 };
  const R = new Float64Array(N).fill(0.5);
  const C = new Float64Array(N).fill(0.5);
  const prevBel = new Float64Array(N).fill(0.5);
  const stab = new Int16Array(N);
  const rng = makeRng(o.seed);
  let sweeps = 0;
  let rounds = 0;
  let repairs = 0;

  const dirtyFor = (cell: number): { r: Uint8Array; c: Uint8Array } => {
    const r = new Uint8Array(H);
    const c = new Uint8Array(W);
    r[(cell / W) | 0] = 1;
    c[cell % W] = 1;
    return { r, c };
  };

  // Re-derive the whole grid from the decisions (needed after a flip,
  // because line solving cannot un-derive what the old value implied).
  const recompute = (): string => {
    grid.set(decided);
    return lineSolve(p, grid, S, 1000000).status;
  };

  // Try to repair a contradiction found in one line: flip the most
  // recently decided cell of that line (or, failing that, the most recent
  // decision overall), re-derive, and keep the flip only if the grid
  // becomes consistent again. Returns 'solved' | 'stuck' | 'failed'.
  const repair = (badRow: number, badCol: number): string => {
    const cands: number[] = [];
    const consider = (cell: number): void => {
      if (decided[cell] !== UNKNOWN && !flipped[cell] && !cands.includes(cell)) cands.push(cell);
    };
    if (badRow >= 0) for (let x = 0; x < W; x++) consider(badRow * W + x);
    if (badCol >= 0) for (let y = 0; y < H; y++) consider(y * W + badCol);
    cands.sort((a, b) => fixOrder[b]! - fixOrder[a]!);
    // Fallback: the most recent decision anywhere.
    let latest = -1;
    for (let i = 0; i < N; i++) {
      if (decided[i] !== UNKNOWN && !flipped[i] && fixOrder[i]! > (latest < 0 ? 0 : fixOrder[latest]!)) latest = i;
    }
    if (latest >= 0 && !cands.includes(latest)) cands.push(latest);
    for (const cell of cands.slice(0, 2)) {
      const oldVal = decided[cell]!;
      const newVal = oldVal === FILLED ? EMPTY : FILLED;
      decided[cell] = newVal;
      flipped[cell] = 1;
      fixOrder[cell] = ++fixCounter;
      repairs++;
      const st = recompute();
      if (st === 'stuck' || st === 'solved') {
        // Stability counts were built on the pre-flip grid; restart them.
        stab.fill(0);
        prevBel.fill(0.5);
        return st;
      }
      // The flip did not help: restore the original decision and try
      // the next candidate from the original (contradictory) grid.
      decided[cell] = oldVal;
      recompute();
    }
    return 'failed';
  };

  // Fix one cell by decision, propagating incrementally. Returns the new
  // status ('stuck' | 'solved' | 'contradiction' | 'failed'). Keeps the
  // last consistent grid in `snapGrid` so a failed attempt still hands
  // back something repairable.
  let snapGrid = grid.slice();
  const addDecision = (cell: number, value: number): string => {
    snapGrid = grid.slice();
    decided[cell] = value;
    grid[cell] = value;
    fixOrder[cell] = ++fixCounter;
    const d = dirtyFor(cell);
    const r = lineSolve(p, grid, S, 1000000, d.r, d.c);
    if (r.status === 'contradiction') {
      const rs = repair(r.badRow, r.badCol);
      if (rs === 'failed') return 'failed';
      return rs === 'solved' ? 'solved' : 'repaired';
    }
    return r.status;
  };

  const runBP = (): boolean => {
    for (let s = 0; s < o.maxSweepsPerRound; s++) {
      if (sweeps >= o.sweepBudget) return true; // budget spent: keep going with stale messages
      sweeps++;
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          S.line[x] = grid[i]!;
          if (grid[i] === UNKNOWN) {
            unk++;
            const cw = clamp01(C[i]!);
            S.w1[x] = cw;
            S.w0[x] = 1 - cw;
          } else if (grid[i] === FILLED) {
            S.w1[x] = 1;
            S.w0[x] = 0;
          } else {
            S.w1[x] = 0;
            S.w0[x] = 1;
          }
        }
        if (unk === 0) continue;
        const m = lineMessages(S.line.subarray(0, W), p.rows[y]!, S.w1, S.w0, S);
        if (!m) return false;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const upd = o.damping * R[i]! + (1 - o.damping) * clamp01(m[x]!);
          const d = Math.abs(upd - R[i]!);
          if (d > maxDelta) maxDelta = d;
          R[i] = upd;
        }
      }
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          S.line[y] = grid[i]!;
          if (grid[i] === UNKNOWN) {
            unk++;
            const rw = clamp01(R[i]!);
            S.w1[y] = rw;
            S.w0[y] = 1 - rw;
          } else if (grid[i] === FILLED) {
            S.w1[y] = 1;
            S.w0[y] = 0;
          } else {
            S.w1[y] = 0;
            S.w0[y] = 1;
          }
        }
        if (unk === 0) continue;
        const m = lineMessages(S.line.subarray(0, H), p.cols[x]!, S.w1, S.w0, S);
        if (!m) return false;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const upd = o.damping * C[i]! + (1 - o.damping) * clamp01(m[y]!);
          const d = Math.abs(upd - C[i]!);
          if (d > maxDelta) maxDelta = d;
          C[i] = upd;
        }
      }
      if (maxDelta < o.tol) break;
    }
    return true;
  };

  while (status === 'stuck') {
    rounds++;
    if (rounds > 20000) return { status: 'round-cap', grid, sweeps, rounds, repairs };
    if (sweeps >= o.sweepBudget) return { status: 'budget', grid, sweeps, rounds, repairs };
    if (!runBP()) {
      // BP found a line with no consistent placement: repair it.
      // (runBP does not report the line; fall back to a full line solve
      // to locate it.)
      const chk = lineSolve(p, grid, S, 1000000);
      if (chk.status === 'contradiction') {
        const rs = repair(chk.badRow, chk.badCol);
        if (rs === 'solved') { status = 'solved'; break; }
        if (rs === 'stuck') continue;
        return { status: 'contradiction', grid: snapGrid, sweeps, rounds, repairs };
      }
      if (chk.status === 'solved') { status = 'solved'; break; }
      continue; // BP artifact: the grid itself is consistent; retry.
    }
    // Beliefs, stability tracking, and the most extreme cells.
    const cands: number[] = [];
    const top: { conf: number; cell: number; bel: number }[] = [];
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const a = R[i]!;
      const c = C[i]!;
      const bel = (a * c) / (a * c + (1 - a) * (1 - c));
      const conf = Math.abs(bel - 0.5);
      const dir = bel >= 0.5 ? 1 : -1;
      const prevDir = prevBel[i]! >= 0.5 ? 1 : -1;
      const ext = bel >= o.thresh || bel <= 1 - o.thresh;
      const prevExt = prevBel[i]! >= o.thresh || prevBel[i]! <= 1 - o.thresh;
      if (ext && prevExt && dir === prevDir) stab[i] = stab[i]! + 1;
      else if (ext) stab[i] = 1;
      else stab[i] = 0;
      if (ext && stab[i]! >= (o.stableNeeded ?? 2)) cands.push(i, bel);
      prevBel[i] = bel;
      if (top.length < 8 || conf > top[top.length - 1]!.conf) {
        top.push({ conf, cell: i, bel });
        top.sort((u, v) => v.conf - u.conf);
        if (top.length > 8) top.length = 8;
      }
    }
    // Early rounds decide little at a time: the grid is still loose, so
    // a wrong fix hides longest there. Later rounds may fix large batches.
    const cap = rounds <= 8 ? Math.min(o.batchCap, 8) : rounds <= 20 ? Math.min(o.batchCap, 40) : o.batchCap;
    if (cands.length > 0) {
      const scored: { conf: number; cell: number; bel: number }[] = [];
      for (let q = 0; q < cands.length; q += 2) {
        scored.push({ conf: Math.abs(cands[q + 1]! - 0.5), cell: cands[q]!, bel: cands[q + 1]! });
      }
      scored.sort((a, b) => b.conf - a.conf);
      const take = scored.slice(0, cap);
      let repaired = false;
      for (const t of take) {
        if (decided[t.cell] !== UNKNOWN) continue; // already decided by propagation
        stab[t.cell] = 0;
        const st = addDecision(t.cell, t.bel >= 0.5 ? FILLED : EMPTY);
        if (st === 'failed') return { status: 'contradiction', grid: snapGrid, sweeps, rounds, repairs };
        if (st === 'solved') { status = 'solved'; break; }
        if (st === 'repaired') { repaired = true; break; }
      }
      if (status === 'solved') break;
      if (repaired) continue; // re-run BP on the repaired grid
      status = 'stuck';
    } else if (top.length > 0) {
      // Single guess: jittered pick among the most extreme cells.
      let pick = top[0]!;
      let bestScore = -1;
      for (const t of top) {
        const score = t.conf + (rng() - 0.5) * o.jitter;
        if (score > bestScore) {
          bestScore = score;
          pick = t;
        }
      }
      if (o.onGuess) o.onGuess(rounds, pick.cell, pick.bel);
      const forced = o.guessOverride ? o.guessOverride(rounds, pick.cell, pick.bel) : null;
      const value = forced !== null && forced !== undefined ? forced : pick.bel >= 0.5 ? FILLED : EMPTY;
      stab[pick.cell] = 0;
      const st = addDecision(pick.cell, value);
      if (st === 'failed') return { status: 'contradiction', grid: snapGrid, sweeps, rounds, repairs };
      status = st === 'solved' ? 'solved' : st === 'repaired' ? 'stuck' : 'stuck';
    } else {
      return { status: 'stuck-no-cell', grid, sweeps, rounds, repairs };
    }
  }
  if (status === 'solved') {
    return { status: verifyGrid(p, grid) ? 'solved' : 'bad-verify', grid, sweeps, rounds, repairs };
  }
  return { status, grid, sweeps, rounds, repairs };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: seeded restarts until solved or the work budget ends.
// ---------------------------------------------------------------------------
const DAMPINGS = [0.5, 0.35, 0.65, 0.45];
const BATCHCAPS = [120, 40, 200, 60];

export function sizeClass(p: Puzzle): 'small' | 'medium' | 'big' {
  const m = Math.max(p.width, p.height);
  if (m <= 30) return 'small';
  if (m <= 50) return 'medium';
  return 'big';
}

export function solvePuzzle(p: Puzzle, puzzleIdx: number, shared: { remaining: number; reserve: number }): AttemptResult {
  const cls = sizeClass(p);
  const maxAttempts = cls === 'small' ? 1 : cls === 'medium' ? 2 : 4;
  const perAttempt = cls === 'small' ? 250 : cls === 'medium' ? 700 : 1500;
  let best: AttemptResult | null = null;
  for (let a = 0; a < maxAttempts; a++) {
    const avail = shared.remaining - shared.reserve;
    if (avail <= 0) break;
    const budget = Math.min(perAttempt, avail);
    const res = attempt(p, {
      seed: 1000003 * (a + 1) + 7919 * (puzzleIdx + 1) + 12345,
      sweepBudget: budget,
      damping: DAMPINGS[a % DAMPINGS.length]!,
      batchCap: BATCHCAPS[a % BATCHCAPS.length]!,
      thresh: 0.999,
      jitter: 0.06,
      maxSweepsPerRound: 25,
      tol: 2e-3,
    });
    shared.remaining -= res.sweeps;
    if (!best) best = res;
    if (res.status === 'solved') return res;
  }
  return best ?? attempt(p, {
    seed: 12345, sweepBudget: 0, damping: 0.5, batchCap: 120,
    thresh: 0.999, jitter: 0.06, maxSweepsPerRound: 25, tol: 2e-3,
  });
}

// ---------------------------------------------------------------------------
// Main: solve every instance in the input dir, always writing an answer.
// Only runs when this file is the program entry point (not when imported
// by a test).
// ---------------------------------------------------------------------------
export function firstAttemptCap(p: Puzzle): number {
  const cls = sizeClass(p);
  return cls === 'small' ? 250 : cls === 'medium' ? 700 : 1500;
}

export function main(): void {
  const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const TOTAL_SWEEP_BUDGET = 9000;

  const ids = readdirSync(INPUT).sort();
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
      puzzles.push({ id, p: parsePuzzle(text) });
    } catch {
      // No puzzle file for this entry; skip it (no answer can be written).
    }
  }
  // Reserve first-attempt caps for later puzzles so no puzzle is starved.
  // If the caps do not fit the total budget (e.g. more than 10 puzzles),
  // scale them down proportionally instead of giving early puzzles zero.
  const reserves: number[] = [];
  {
    const caps = puzzles.map(({ p }) => firstAttemptCap(p));
    const totalFirst = caps.reduce((a, b) => a + b, 0);
    const scale = totalFirst > TOTAL_SWEEP_BUDGET ? TOTAL_SWEEP_BUDGET / totalFirst : 1;
    let acc = 0;
    for (let i = puzzles.length - 1; i >= 0; i--) {
      reserves[i] = Math.floor(acc);
      acc += caps[i]! * scale;
    }
  }
  const shared = { remaining: TOTAL_SWEEP_BUDGET, reserve: 0 };
  for (let i = 0; i < puzzles.length; i++) {
    const { id, p } = puzzles[i]!;
    shared.reserve = reserves[i]!;
    const res = solvePuzzle(p, i, shared);
    const rows: string[] = [];
    for (let y = 0; y < p.height; y++) {
      let row = '';
      for (let x = 0; x < p.width; x++) {
        row += res.grid[y * p.width + x] === FILLED ? '#' : '.';
      }
      rows.push(row);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

const entryPoint = process.argv[1] != null && /main\.ts$/.test(process.argv[1]);
if (entryPoint) main();
