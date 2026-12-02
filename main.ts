// Nonogram solver: line propagation plus deterministic backtracking.
//
// How it works, in brief. A grid cell is unknown, filled or empty. A line
// (one row or one column) is solved by dynamic programming: for every cell
// we ask whether some placement of the line's clues, consistent with what is
// already known, fills it, and whether some placement leaves it empty. A
// cell that can only be one way is fixed. Rows and columns take turns until
// nothing changes. If the grid is still unfinished, we branch on the line
// with the fewest consistent placements and try each placement in order,
// falling back to guessing one cell (filled first, then empty) when no line
// is branchable. Guesses are ordered and counted by a fixed node budget,
// never by the clock, so two runs write identical bytes.
//
// Input: /input/<id>/puzzle.txt, "<width> <height>", then height row-clue
// lines, then width column-clue lines; an empty clue is "0". Output:
// /output/<id>/solution.txt, one line per row, '#' filled, '.' empty.
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the two directories.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clues = number[][];

function parsePuzzle(text: string): { w: number; h: number; rows: Clues; cols: Clues } {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w: w!, h: h!, rows, cols };
}

// Solve one line in place. `cells` holds grid indexes along the line and
// `clue` its block lengths. Returns -1 when no placement fits the known
// cells, 1 when it fixed at least one cell, 0 when nothing changed.
function solveLine(grid: Int8Array, cells: number[], clue: number[]): number {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  // Local copy of the line's values: every check below reads this, not the
  // grid through an index array.
  const vals = new Uint8Array(n);
  for (let i = 0; i < n; i++) vals[i] = grid[cells[i]!]!;
  // Prefix count of cells that cannot be filled, so a block's fillability
  // is one subtraction instead of a scan.
  const noFill = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (vals[i] === EMPTY ? 1 : 0);
  const blockFillable = (s: number, e: number): boolean => noFill[e]! - noFill[s]! === 0;

  // prefA[i][j]: first j clues fit inside cells [0, i).
  // prefB[i][j]: same, and cell i-1 is empty (i > 0); prefB[0][0] is true.
  const prefA = new Uint8Array((n + 1) * W);
  const prefB = new Uint8Array((n + 1) * W);
  prefA[0] = 1;
  prefB[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const emptyHere = vals[i - 1] !== FILLED ? 1 : 0;
      let b = 0;
      if (emptyHere) b = prefA[(i - 1) * W + j];
      prefB[i * W + j] = b;
      let a = b;
      if (j > 0) {
        const len = clue[j - 1]!;
        const s = i - len;
        if (s >= 0 && prefB[s * W + (j - 1)] && blockFillable(s, i)) a = 1;
      }
      prefA[i * W + j] = a;
    }
  }
  if (!prefA[n * W + k]) return -1;

  // suffC[i][j]: clues j..k-1 fit inside cells [i, n).
  // suffD[i][j]: same, and cell i is empty.
  const suffC = new Uint8Array((n + 1) * W);
  const suffD = new Uint8Array((n + 1) * W);
  suffC[n * W + k] = 1;
  suffD[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      const emptyHere = vals[i] !== FILLED ? 1 : 0;
      let d = 0;
      if (emptyHere) d = suffC[(i + 1) * W + j];
      suffD[i * W + j] = d;
      let c = d;
      if (j < k) {
        const len = clue[j]!;
        const e = i + len;
        if (e <= n && suffD[e * W + (j + 1)] && blockFillable(i, e)) c = 1;
      }
      suffC[i * W + j] = c;
    }
  }

  // A cell can be filled exactly when some clue block can cover it: a start
  // s with the clues before it fitting in [0, s) ending on an empty cell,
  // the block itself fillable, and the clues after it fitting from s+len on
  // with the cell after the block empty. A difference array marks every
  // covered cell in one pass instead of painting each block.
  const diff = new Int16Array(n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!prefB[s * W + j] || !suffD[(s + len) * W + (j + 1)]) continue;
      if (!blockFillable(s, s + len)) continue;
      diff[s]!++;
      diff[s + len]!--;
    }
  }
  const fillable = new Uint8Array(n);
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p]!;
    if (run > 0) fillable[p] = 1;
  }
  let changed = false;
  for (let p = 0; p < n; p++) {
    // The cell can stay empty when some split of the clues puts j of them
    // before it and the rest after it.
    let emptiable = 0;
    for (let j = 0; j <= k; j++) {
      if (prefA[p * W + j] && suffC[(p + 1) * W + j]) { emptiable = 1; break; }
    }
    const idx = cells[p]!;
    if (fillable[p] && !emptiable) {
      if (grid[idx] === EMPTY) return -1;
      if (grid[idx] === UNKNOWN) { grid[idx] = FILLED; changed = true; }
    } else if (!fillable[p] && emptiable) {
      if (grid[idx] === FILLED) return -1;
      if (grid[idx] === UNKNOWN) { grid[idx] = EMPTY; changed = true; }
    } else if (!fillable[p] && !emptiable) {
      return -1;
    }
  }
  return changed ? 1 : 0;
}

interface LineCache {
  known: Int8Array;
  placements: Uint8Array[];
  truncated: boolean;
  aborted: boolean;
}

interface Ctx {
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
  lines: number[][];
  cache: (LineCache | null)[];
}

// A line's placements, cached on its known cells: a placement list only
// changes when the line's known cells change, so re-enumeration is skipped
// whenever the line is untouched since the last look.
function linePlacements(grid: Int8Array, ctx: Ctx, li: number): LineCache {
  const cells = ctx.lines[li]!;
  const known = new Int8Array(cells.length);
  for (let p = 0; p < cells.length; p++) known[p] = grid[cells[p]!]!;
  const hit = ctx.cache[li];
  if (hit && hit.known.length === known.length) {
    let same = true;
    for (let p = 0; p < known.length; p++) {
      if (hit.known[p] !== known[p]) { same = false; break; }
    }
    if (same) return hit;
  }
  const { placements, aborted, truncated } = enumeratePlacements(
    grid, cells, li < ctx.h ? ctx.rows[li]! : ctx.cols[li - ctx.h]!, 17, 5000,
  );
  const entry: LineCache = { known, placements, truncated, aborted };
  ctx.cache[li] = entry;
  return entry;
}

// Propagate to a fixpoint, starting from the seeded lines only; a line is
// re-solved when a cell it crosses changed, so one guess costs little.
// Returns false on contradiction.
function propagate(grid: Int8Array, ctx: Ctx, seed: number[]): boolean {
  const { w, h, rows, cols, lines } = ctx;
  const dirty = new Uint8Array(h + w);
  const queue: number[] = [];
  const push = (li: number): void => {
    if (!dirty[li]) { dirty[li] = 1; queue.push(li); }
  };
  for (const li of seed) push(li);
  let head = 0;
  while (head < queue.length) {
    const li = queue[head++]!;
    dirty[li] = 0;
    const cells = lines[li]!;
    const before: number[] = [];
    for (const i of cells) before.push(grid[i]!);
    const ok = solveLine(grid, cells, li < h ? rows[li]! : cols[li - h]!);
    if (ok < 0) return false;
    for (let p = 0; p < cells.length; p++) {
      if (grid[cells[p]!] !== before[p]) {
        const y = Math.floor(cells[p]! / w);
        const x = cells[p]! % w;
        push(li < h ? h + x : y);
      }
    }
  }
  return true;
}

// List every placement of a line's clues that agrees with the known cells,
// up to `cap` of them. A placement is the line's full cell values. Stops
// early once `cap` placements are found, and gives up (aborted) when the
// search work passes `workLimit`, so a wild line never stalls the solver.
function enumeratePlacements(
  grid: Int8Array, cells: number[], clue: number[], cap: number, workLimit: number,
): { placements: Uint8Array[]; aborted: boolean; truncated: boolean } {
  const n = cells.length;
  const k = clue.length;
  const known: number[] = [];
  for (const i of cells) known.push(grid[i]!);
  const placements: Uint8Array[] = [];
  let work = 0;
  let aborted = false;
  let truncated = false;
  const rec = (j: number, pos: number, cur: Uint8Array): void => {
    if (placements.length >= cap) { truncated = true; return; }
    if (aborted) return;
    if (++work > workLimit) { aborted = true; return; }
    if (j === k) {
      for (let p = pos; p < n; p++) {
        if (known[p] === FILLED) return;
        cur[p] = EMPTY;
      }
      placements.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    // Cells still needed after this block: the remaining clues' lengths
    // plus one separator between each pair of them.
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t]!;
    if (k - j - 1 > 1) rest += k - j - 2;
    for (let s = pos; s + len + 1 + rest <= n || (k - j - 1 === 0 && s + len <= n); s++) {
      if (placements.length >= cap) { truncated = true; return; }
      if (aborted) return;
      let ok = true;
      for (let p = pos; p < s; p++) {
        if (known[p] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      for (let p = s; p < s + len; p++) {
        if (known[p] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + len < n && known[s + len] === FILLED) continue;
      const next = cur.slice();
      for (let p = pos; p < s; p++) next[p] = EMPTY;
      for (let p = s; p < s + len; p++) next[p] = FILLED;
      if (s + len < n) next[s + len] = EMPTY;
      rec(j + 1, s + len + 1, next);
    }
  };
  rec(0, 0, new Uint8Array(n));
  return { placements, aborted, truncated };
}

// Find the line with the fewest consistent placements (at least 2, at most
// 16). Branching on a whole line fixes far more than guessing one cell.
function pickBranchLine(grid: Int8Array, ctx: Ctx): { line: number; placements: Uint8Array[] } | null {
  const { h, w, rows, cols, lines } = ctx;
  let best: { line: number; placements: Uint8Array[] } | null = null;
  for (let li = 0; li < h + w; li++) {
    const cells = lines[li]!;
    let unknown = 0;
    for (const i of cells) if (grid[i] === UNKNOWN) unknown++;
    // A line with many unknowns has far too many placements to count; only
    // near-decided lines can branch cheaply.
    if (unknown === 0 || unknown > 16) continue;
    const { placements, aborted, truncated } = linePlacements(grid, ctx, li);
    // A truncated count is not the true count: the line may hold placements
    // past the cap, so it is never safe to branch on it.
    if (aborted || truncated || placements.length < 2) continue;
    if (!best || placements.length < best.placements.length) {
      best = { line: li, placements };
      if (placements.length === 2) break;
    }
  }
  return best;
}

// Fallback branch cell: the first unknown cell on the line (row or column)
// with the fewest unknown cells left. Rows first, top to bottom.
function pickBranchCell(grid: Int8Array, ctx: Ctx): number {
  const { w, h, lines } = ctx;
  let best = -1;
  let bestUnknown = Infinity;
  for (let li = 0; li < h + w; li++) {
    const cells = lines[li]!;
    let unknown = 0;
    let first = -1;
    for (const i of cells) {
      if (grid[i] === UNKNOWN) { unknown++; if (first < 0) first = i; }
    }
    if (unknown > 0 && unknown < bestUnknown) { bestUnknown = unknown; best = first; }
  }
  return best;
}

// Keep only the placements of a line that survive a one-step check: apply
// each one to a copy and solve every crossed line once. A placement that
// already breaks a crossed line is dropped; one that passes may still fail
// deeper in the search, which is fine, because filtering only ever drops
// placements proven impossible. Skipping the full cascade here keeps the
// check cheap enough to run at every search node.
function filterPlacements(grid: Int8Array, ctx: Ctx, li: number, placements: Uint8Array[]): Uint8Array[] {
  const cells = ctx.lines[li]!;
  const survivors: Uint8Array[] = [];
  for (const placement of placements) {
    const next = grid.slice();
    for (let p = 0; p < cells.length; p++) next[cells[p]!] = placement[p]!;
    let ok = true;
    for (const i of cells) {
      const y = Math.floor(i / ctx.w);
      const x = i % ctx.w;
      const cross = li < ctx.h ? ctx.h + x : y;
      if (solveLine(next, ctx.lines[cross]!, cross < ctx.h ? ctx.rows[cross]! : ctx.cols[cross - ctx.h]!) < 0) {
        ok = false;
        break;
      }
    }
    if (ok) survivors.push(placement);
  }
  return survivors;
}

// Fix every cell of a line that all surviving placements agree on. Returns
// the perpendicular lines to re-propagate, or null when nothing was fixed.
function applyCommonCells(grid: Int8Array, ctx: Ctx, li: number, survivors: Uint8Array[]): number[] | null {
  const cells = ctx.lines[li]!;
  const seed: number[] = [];
  let fixed = false;
  for (let p = 0; p < cells.length; p++) {
    const idx = cells[p]!;
    if (grid[idx] !== UNKNOWN) continue;
    const v = survivors[0]![p]!;
    let same = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s]![p] !== v) { same = false; break; }
    }
    if (!same) continue;
    grid[idx] = v;
    fixed = true;
    const y = Math.floor(idx / ctx.w);
    const x = idx % ctx.w;
    seed.push(li < ctx.h ? ctx.h + x : y);
  }
  return fixed ? seed : null;
}

function isComplete(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return false;
  }
  return true;
}

// Probing: for every unknown cell, try both values with propagation. When
// one value contradicts, the other is forced. Repeat to a fixpoint. This is
// the deduction that cracks puzzles where no line on its own has few
// placements, because a single cell's value can cascade through the grid.
// Deterministic: cells are visited row by row, filled is tried first.
function probe(grid: Int8Array, ctx: Ctx, maxTrials: number): boolean {
  const { w, h } = ctx;
  let trials = 0;
  let changed = true;
  while (changed && trials < maxTrials) {
    changed = false;
    for (let y = 0; y < h && trials < maxTrials; y++) {
      for (let x = 0; x < w && trials < maxTrials; x++) {
        const idx = y * w + x;
        if (grid[idx] !== UNKNOWN) continue;
        trials++;
        const trial = grid.slice();
        trial[idx] = FILLED;
        if (!propagate(trial, ctx, [y, h + x])) {
          grid[idx] = EMPTY;
          if (!propagate(grid, ctx, [y, h + x])) return false;
          changed = true;
          continue;
        }
        trials++;
        const trial2 = grid.slice();
        trial2[idx] = EMPTY;
        if (!propagate(trial2, ctx, [y, h + x])) {
          grid[idx] = FILLED;
          if (!propagate(grid, ctx, [y, h + x])) return false;
          changed = true;
        }
      }
    }
  }
  return true;
}

// Depth-first search with fixed work budgets (counted branches and counted
// nodes, never the clock). Before branching, placement filtering is repeated
// to a fixpoint: each round drops placements that contradict and fixes the
// cells the survivors agree on. Returns a finished grid, or null when a
// budget runs out.
function search(grid: Int8Array, ctx: Ctx, seed: number[], budget: { left: number; nodes: number; maxNodes: number }): Int8Array | null {
  if (++budget.nodes > budget.maxNodes) return null;
  if (!propagate(grid, ctx, seed)) return null;
  let branch: { line: number; placements: Uint8Array[] } | null = null;
  for (;;) {
    if (isComplete(grid)) return grid;
    branch = pickBranchLine(grid, ctx);
    if (!branch) break;
    const survivors = filterPlacements(grid, ctx, branch.line, branch.placements);
    if (survivors.length === 0) return null;
    const fixed = applyCommonCells(grid, ctx, branch.line, survivors);
    if (!fixed) { branch = { line: branch.line, placements: survivors }; break; }
    if (!propagate(grid, ctx, fixed)) return null;
  }
  if (isComplete(grid)) return grid;
  if (budget.left <= 0) return null;
  budget.left--;
  if (branch) {
    const { line, placements } = branch;
    const cells = ctx.lines[line]!;
    const seedLines: number[] = [];
    for (const i of cells) {
      const y = Math.floor(i / ctx.w);
      const x = i % ctx.w;
      seedLines.push(line < ctx.h ? ctx.h + x : y);
    }
    for (const placement of placements) {
      const next = grid.slice();
      for (let p = 0; p < cells.length; p++) next[cells[p]!] = placement[p]!;
      const done = search(next, ctx, seedLines, budget);
      if (done) return done;
    }
    return null;
  }
  const cell = pickBranchCell(grid, ctx);
  if (cell < 0) return null;
  const y = Math.floor(cell / ctx.w);
  const x = cell % ctx.w;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    const done = search(next, ctx, [y, ctx.h + x], budget);
    if (done) return done;
  }
  return null;
}

// Work budgets by puzzle size: small grids get room to wander, big ones a
// tight leash, so the whole set stays inside one 60-second run. `guesses`
// bounds branch points, `maxNodes` bounds search calls (the wall clock's
// stand-in: every call costs a similar amount of work), and `probeTrials`
// bounds probing attempts.
function workBudget(w: number, h: number): { guesses: number; maxNodes: number; probeTrials: number } {
  const cells = w * h;
  if (cells <= 700) return { guesses: 60000, maxNodes: 20000, probeTrials: 30000 };
  if (cells <= 1600) return { guesses: 25000, maxNodes: 10000, probeTrials: 30000 };
  if (cells <= 2600) return { guesses: 10000, maxNodes: 3000, probeTrials: 20000 };
  return { guesses: 4000, maxNodes: 1200, probeTrials: 20000 };
}

function renderGrid(grid: Int8Array, w: number, h: number): string {
  const out: string[] = [];
  for (let y = 0; y < h; y++) {
    let line = '';
    for (let x = 0; x < w; x++) {
      line += grid[y * w + x] === FILLED ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function solvePuzzle(text: string): string {
  const { w, h, rows, cols } = parsePuzzle(text);
  const lines: number[][] = [];
  for (let y = 0; y < h; y++) {
    const cells: number[] = [];
    for (let x = 0; x < w; x++) cells.push(y * w + x);
    lines.push(cells);
  }
  for (let x = 0; x < w; x++) {
    const cells: number[] = [];
    for (let y = 0; y < h; y++) cells.push(y * w + x);
    lines.push(cells);
  }
  const ctx: Ctx = { w, h, rows, cols, lines, cache: lines.map(() => null) };
  const allLines: number[] = [];
  for (let li = 0; li < h + w; li++) allLines.push(li);
  const grid = new Int8Array(w * h);
  const budget = workBudget(w, h);
  const state = { left: budget.guesses, nodes: 0, maxNodes: budget.maxNodes };
  if (!propagate(grid, ctx, allLines)) return renderGrid(grid, w, h);
  if (!probe(grid, ctx, budget.probeTrials)) return renderGrid(grid, w, h);
  const done = search(grid, ctx, allLines, state);
  return renderGrid(done ?? grid, w, h);
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(IN).sort()) {
  const puzzle = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const answer = solvePuzzle(puzzle);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), answer);
}
