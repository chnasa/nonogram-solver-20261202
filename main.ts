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
//  - DPLL fallback (T12) for puzzles the heuristic phase fails: belief-
//    guided cell branching + whole-line placement branching, exact line-DP
//    propagation with reason tracking, conflict-directed backjumping,
//    budgeted in search nodes shared across the run (never wall time).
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

export function solvePuzzle(p: Puzzle, puzzleIdx: number, shared: { remaining: number; reserve: number; fallbackNodes: number }): AttemptResult {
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
  // Heuristic phase failed: systematic DPLL fallback, work-budgeted in
  // search nodes shared across the run's failed puzzles. On failure the
  // heuristic best is kept (no regression for the other puzzles).
  // Budget sizing (measured): a fallback node costs ~2-5 ms on big
  // puzzles (line-DP propagation dominates), so 4000 nodes cost at most
  // ~20 s; the heuristic phase costs at most ~30 s on the hardest set
  // seen, keeping the whole run under the 60 s grader limit. Practice
  // i008 needs 2808 nodes, inside the 3000 per-puzzle cap.
  if (best && best.status !== 'solved' && shared.fallbackNodes > 0) {
    const cap = Math.min(3000, shared.fallbackNodes);
    try {
      const fb = dpllFallback(p, cap);
      shared.fallbackNodes -= fb.nodes;
      if (fb.status === 'solved') {
        return { status: 'solved', grid: fb.grid, sweeps: best.sweeps, rounds: best.rounds, repairs: best.repairs };
      }
    } catch {
      // Fallback failed internally: keep the heuristic best.
    }
  }
  return best ?? attempt(p, {
    seed: 12345, sweepBudget: 0, damping: 0.5, batchCap: 120,
    thresh: 0.999, jitter: 0.06, maxSweepsPerRound: 25, tol: 2e-3,
  });
}

// ---------------------------------------------------------------------------
// DPLL fallback (T12): systematic search for puzzles the heuristic phase
// fails. Belief-guided branching (beliefs from one BP run on the root
// closure grid) + whole-line branching when a line has few placements +
// exact line-DP propagation + conflict-directed backjumping. The conflict
// set of a contradiction is the set of branch-decision levels reachable by
// following forcing links backwards from the bad line's assigned cells:
// replaying exactly those decisions reproduces the same forcing chain and
// the same contradiction, so jumping over levels outside the set is sound.
// The closure walk is capped (a superset — the whole current path — is
// used when the cap is hit, which is also sound). Runs ONLY for puzzles
// the heuristic attempts did not solve, under a work budget counted in
// search nodes (never wall time), so two runs write the same bytes.
// ---------------------------------------------------------------------------
const DPLL_CAP = 1000000;

export function countLineTotal(line: Int8Array, clue: number[], S: Scratch): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const fwd = S.fwd;
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = line[i - 1] === FILLED ? 0 : fwd[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] === FILLED ? 0 : fwd[base + i - 1]!;
      const s = i - len;
      if (s >= 0) {
        let clear = 1;
        for (let c = s; c < i; c++) if (line[c] === EMPTY) { clear = 0; break; }
        if (clear) {
          if (j === 1) {
            const a = fwd[s]!;
            if (a > 0) { v += a; if (v > DPLL_CAP) v = DPLL_CAP; }
          } else if (s >= 1 && line[s - 1] !== FILLED) {
            const a = fwd[prev + s - 1]!;
            if (a > 0) { v += a; if (v > DPLL_CAP) v = DPLL_CAP; }
          }
        }
      }
      fwd[base + i] = v;
    }
  }
  return fwd[k * W1 + L]!;
}

// Enumerate every placement of one line consistent with its known cells.
// The caller only branches on a line when the count is small (<= 32).
export function enumLinePlacements(line: Int8Array, clue: number[]): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  for (let i = 0; i < L; i++) cur[i] = line[i]!;
  const rec = (j: number, pos: number): void => {
    if (out.length > 512) return;
    if (j === k) {
      for (let i = pos; i < L; i++) {
        if (line[i] === FILLED) return;
        cur[i] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t]! + 1;
    const lastStart = L - len - rem;
    for (let st = pos; st <= lastStart; st++) {
      let ok = 1;
      for (let i = pos; i < st; i++) if (line[i] === FILLED) { ok = 0; break; }
      if (!ok) break;
      for (let c = st; c < st + len; c++) if (line[c] === EMPTY) { ok = 0; break; }
      if (!ok) continue;
      if (j > 0 && line[st - 1] === FILLED) continue;
      if (j === k - 1) {
        for (let i = st + len; i < L; i++) if (line[i] === FILLED) { ok = 0; break; }
        if (!ok) continue;
      } else if (st + len < L && line[st + len] === FILLED) continue;
      for (let i = pos; i < st; i++) cur[i] = EMPTY;
      for (let c = st; c < st + len; c++) cur[c] = FILLED;
      if (j < k - 1) cur[st + len] = EMPTY;
      rec(j + 1, st + len + 1);
      for (let i = pos; i < st; i++) cur[i] = line[i]!;
      for (let c = st; c < st + len; c++) cur[c] = line[c]!;
    }
  };
  rec(0, 0);
  return out;
}

// Line solving to a fixed point, mirroring lineSolve exactly, but also
// recording for each newly fixed cell which line forced it (fbRow/fbCol,
// -1 = branch decision) and at which decision level (fixLevel). A cell
// fixed before any decision (level 0) depends on no decision.
export function dpllPropagate(
  p: Puzzle, grid: Int8Array, S: Scratch,
  fbRow: Int32Array, fbCol: Int32Array, fixLevel: Int32Array,
  level: number, budget: number,
): { status: string; badRow: number; badCol: number } {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  let work = 0;
  for (let more = true; more;) {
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
      if (++work > budget) return { status: 'stuck', badRow: -1, badCol: -1 };
      if (!solveLineExact(S.line.subarray(0, W), p.rows[y]!, S.out, S)) {
        return { status: 'contradiction', badRow: y, badCol: -1 };
      }
      for (let x = 0; x < W; x++) {
        if (S.out[x] !== S.line[x]) {
          const cell = y * W + x;
          grid[cell] = S.out[x]!;
          fbRow[cell] = y;
          fbCol[cell] = -1;
          fixLevel[cell] = level;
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
      if (++work > budget) return { status: 'stuck', badRow: -1, badCol: -1 };
      if (!solveLineExact(S.line.subarray(0, H), p.cols[x]!, S.out, S)) {
        return { status: 'contradiction', badRow: -1, badCol: x };
      }
      for (let y = 0; y < H; y++) {
        if (S.out[y] !== S.line[y]) {
          const cell = y * W + x;
          grid[cell] = S.out[y]!;
          fbRow[cell] = -1;
          fbCol[cell] = x;
          fixLevel[cell] = level;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', badRow: -1, badCol: -1 };
  return { status: verifyGrid(p, grid) ? 'solved' : 'contradiction', badRow: -1, badCol: -1 };
}

// Conflict set of a contradiction: branch-decision levels reachable from
// the bad line's assigned cells by following forcing links backwards.
// `cap` bounds the walk; when it is hit the whole current path is used
// instead (a superset of any true reason, hence also a sound nogood).
export function dpllConflict(
  p: Puzzle, grid: Int8Array,
  fbRow: Int32Array, fbCol: Int32Array, fixLevel: Int32Array, decLevel: Int32Array,
  badRow: number, badCol: number, level: number, cap: number,
): Set<number> {
  const { width: W, height: H } = p;
  const N = W * H;
  const levels = new Set<number>();
  const full = (): Set<number> => {
    for (let lv = 1; lv <= level; lv++) levels.add(lv);
    return levels;
  };
  const seen = new Uint8Array(N);
  const stack: number[] = [];
  let pushed = 0;
  const pushLineCells = (isRow: boolean, idx: number): boolean => {
    if (isRow) {
      for (let x = 0; x < W; x++) {
        const c = idx * W + x;
        if (grid[c] !== UNKNOWN && !seen[c]) {
          if (++pushed > cap) return false;
          stack.push(c);
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        const c = y * W + idx;
        if (grid[c] !== UNKNOWN && !seen[c]) {
          if (++pushed > cap) return false;
          stack.push(c);
        }
      }
    }
    return true;
  };
  let ok = true;
  if (badRow >= 0) ok = pushLineCells(true, badRow);
  else if (badCol >= 0) ok = pushLineCells(false, badCol);
  else {
    for (let c = 0; c < N; c++) {
      if (grid[c] !== UNKNOWN && !seen[c]) {
        if (++pushed > cap) { ok = false; break; }
        stack.push(c);
      }
    }
  }
  if (!ok) return full();
  while (stack.length > 0) {
    const c = stack.pop()!;
    if (seen[c]) continue;
    seen[c] = 1;
    if (decLevel[c]! > 0) { levels.add(decLevel[c]!); continue; }
    if (fixLevel[c] === 0) continue;
    if (fbRow[c]! >= 0) { if (!pushLineCells(true, fbRow[c]!)) return full(); }
    else if (fbCol[c]! >= 0) { if (!pushLineCells(false, fbCol[c]!)) return full(); }
  }
  if (levels.size === 0) return full();
  return levels;
}

// Belief propagation on one grid (damped, bounded sweeps), returning the
// per-cell belief of being filled. Deterministic; always warm-started at
// 0.5, so no state is carried between calls.
export function dpllBeliefs(p: Puzzle, grid: Int8Array, S: Scratch, sweepsMax: number): Float64Array {
  const { width: W, height: H } = p;
  const N = W * H;
  const R = new Float64Array(N).fill(0.5);
  const C = new Float64Array(N).fill(0.5);
  for (let s = 0; s < sweepsMax; s++) {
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
      if (!m) break;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const upd = 0.5 * R[i]! + 0.5 * clamp01(m[x]!);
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
      if (!m) break;
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        if (grid[i] !== UNKNOWN) continue;
        const upd = 0.5 * C[i]! + 0.5 * clamp01(m[y]!);
        const d = Math.abs(upd - C[i]!);
        if (d > maxDelta) maxDelta = d;
        C[i] = upd;
      }
    }
    if (maxDelta < 2e-3) break;
  }
  const bel = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const a = R[i]!;
    const c = C[i]!;
    bel[i] = (a * c) / (a * c + (1 - a) * (1 - c));
  }
  return bel;
}

const DPLL_LINE_T = 32;
const DPLL_CONFLICT_CAP = 200;
const DPLL_MAX_DEPTH = 2000;

interface DpllResult {
  status: string;
  grid: Int8Array;
  nodes: number;
}

export function dpllFallback(p: Puzzle, nodeBudget: number): DpllResult {
  const { width: W, height: H } = p;
  const N = W * H;
  let maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const S = makeScratch(maxL, maxK);
  let nodes = 0;
  let aborted = false;

  // Root closure, then one BP run for the (static) branching beliefs.
  const start = new Int8Array(N);
  const fb0 = new Int32Array(N).fill(-1);
  const fc0 = new Int32Array(N).fill(-1);
  const fl0 = new Int32Array(N);
  const dl0 = new Int32Array(N);
  const root = dpllPropagate(p, start, S, fb0, fc0, fl0, 0, 1000000);
  if (root.status === 'solved') return { status: 'solved', grid: start, nodes: 1 };
  if (root.status === 'contradiction') return { status: 'failed', grid: start, nodes: 1 };
  const bel = dpllBeliefs(p, start, S, 25);

  const line = new Int8Array(Math.max(W, H));
  const pickBranch = (grid: Int8Array): { kind: string; cell: number; first: number; isRow: boolean; idx: number; placements: Int8Array[] } | null => {
    let best = -1;
    let bestConf = -1;
    let unk = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      unk++;
      const conf = Math.abs(bel[i]! - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; }
    }
    if (best < 0) return null;
    const cellPick = { kind: 'cell', cell: best, first: bel[best]! >= 0.5 ? FILLED : EMPTY, isRow: false, idx: -1, placements: [] as Int8Array[] };
    if (unk >= 3500) return cellPick;
    // Only lines with few unknowns can have few placements (measured on
    // i008: every line branch taken had 2-16 unknowns). Skipping the DP
    // for open lines keeps the per-node cost down; a skipped line simply
    // means a cell branch instead (correctness is unaffected).
    let bestLine = -1;
    let bestTot = Infinity;
    let bestIsRow = true;
    for (let y = 0; y < H; y++) {
      let u = 0;
      for (let x = 0; x < W; x++) { line[x] = grid[y * W + x]!; if (line[x] === UNKNOWN) u++; }
      if (u === 0 || u > 20) continue;
      const t = countLineTotal(line.subarray(0, W), p.rows[y]!, S);
      if (t > 1 && t < bestTot) { bestTot = t; bestLine = y; bestIsRow = true; }
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) { line[y] = grid[y * W + x]!; if (line[y] === UNKNOWN) u++; }
      if (u === 0 || u > 20) continue;
      const t = countLineTotal(line.subarray(0, H), p.cols[x]!, S);
      if (t > 1 && t < bestTot) { bestTot = t; bestLine = x; bestIsRow = false; }
    }
    if (bestLine >= 0 && bestTot <= DPLL_LINE_T) {
      const L = bestIsRow ? W : H;
      for (let i = 0; i < L; i++) line[i] = bestIsRow ? grid[bestLine * W + i]! : grid[i * W + bestLine]!;
      const placements = enumLinePlacements(line.subarray(0, L), bestIsRow ? p.rows[bestLine]! : p.cols[bestLine]!);
      if (placements.length > 1 && placements.length <= DPLL_LINE_T) {
        const scored = placements.map((pl, idx) => {
          let sc = 0;
          for (let i = 0; i < L; i++) {
            if (line[i] !== UNKNOWN) continue;
            const cell = bestIsRow ? bestLine * W + i : i * W + bestLine;
            const b = bel[cell]!;
            sc += pl[i] === FILLED ? Math.log(b + 1e-9) : Math.log(1 - b + 1e-9);
          }
          return { pl, sc, idx };
        });
        scored.sort((a, b) => b.sc - a.sc || a.idx - b.idx);
        return { kind: 'line', cell: -1, first: FILLED, isRow: bestIsRow, idx: bestLine, placements: scored.map((s) => s.pl) };
      }
    }
    return cellPick;
  };

  const dfs = (
    grid: Int8Array, fbRow: Int32Array, fbCol: Int32Array, fixLevel: Int32Array, decLevel: Int32Array,
    level: number,
  ): { solved: Int8Array | null; conflict: Set<number> | null; abort: boolean } => {
    if (aborted) return { solved: null, conflict: null, abort: true };
    if (++nodes > nodeBudget) { aborted = true; return { solved: null, conflict: null, abort: true }; }
    if (level > DPLL_MAX_DEPTH) { aborted = true; return { solved: null, conflict: null, abort: true }; }
    const r = dpllPropagate(p, grid, S, fbRow, fbCol, fixLevel, level, 1000000);
    if (r.status === 'solved') return { solved: grid, conflict: null, abort: false };
    if (r.status === 'contradiction') {
      const conf = dpllConflict(p, grid, fbRow, fbCol, fixLevel, decLevel, r.badRow, r.badCol, level, DPLL_CONFLICT_CAP);
      return { solved: null, conflict: conf, abort: false };
    }
    const pick = pickBranch(grid);
    if (!pick) {
      const conf = new Set<number>();
      for (let lv = 1; lv <= level; lv++) conf.add(lv);
      return { solved: null, conflict: conf, abort: false };
    }
    let union = new Set<number>();
    if (pick.kind === 'line') {
      for (const pl of pick.placements) {
        const g2 = grid.slice();
        const fr2 = fbRow.slice();
        const fc2 = fbCol.slice();
        const fl2 = fixLevel.slice();
        const dl2 = decLevel.slice();
        if (pick.isRow) {
          for (let x = 0; x < W; x++) {
            const c = pick.idx * W + x;
            if (g2[c] === UNKNOWN) { g2[c] = pl[x]!; fr2[c] = -1; fc2[c] = -1; fl2[c] = level + 1; dl2[c] = level + 1; }
          }
        } else {
          for (let y = 0; y < H; y++) {
            const c = y * W + pick.idx;
            if (g2[c] === UNKNOWN) { g2[c] = pl[y]!; fr2[c] = -1; fc2[c] = -1; fl2[c] = level + 1; dl2[c] = level + 1; }
          }
        }
        const res = dfs(g2, fr2, fc2, fl2, dl2, level + 1);
        if (res.solved) return res;
        if (res.abort) return res;
        if (!res.conflict!.has(level + 1)) return res;
        for (const lv of res.conflict!) if (lv !== level + 1) union.add(lv);
      }
      return { solved: null, conflict: union, abort: false };
    }
    const vals = pick.first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of vals) {
      const g2 = grid.slice();
      const fr2 = fbRow.slice();
      const fc2 = fbCol.slice();
      const fl2 = fixLevel.slice();
      const dl2 = decLevel.slice();
      g2[pick.cell] = v;
      fr2[pick.cell] = -1;
      fc2[pick.cell] = -1;
      fl2[pick.cell] = level + 1;
      dl2[pick.cell] = level + 1;
      const res = dfs(g2, fr2, fc2, fl2, dl2, level + 1);
      if (res.solved) return res;
      if (res.abort) return res;
      if (!res.conflict!.has(level + 1)) return res;
      for (const lv of res.conflict!) if (lv !== level + 1) union.add(lv);
    }
    return { solved: null, conflict: union, abort: false };
  };

  try {
    const res = dfs(start, fb0, fc0, fl0, dl0, 0);
    if (res.solved) return { status: 'solved', grid: res.solved, nodes };
    if (res.abort) return { status: 'budget', grid: start, nodes };
    return { status: 'failed', grid: start, nodes };
  } catch {
    return { status: 'failed', grid: start, nodes };
  }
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
  const TOTAL_FALLBACK_NODES = 4000;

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
  const shared = { remaining: TOTAL_SWEEP_BUDGET, reserve: 0, fallbackNodes: TOTAL_FALLBACK_NODES };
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
