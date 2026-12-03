// A nonogram solver: exact line solving by forward/backward dynamic programming to a
// fixed point, probing (each unknown cell tried both ways, contradictions ruled out,
// cells both trials agree on kept), and depth-first search. Node 22, stdlib only,
// deterministic: the search is budgeted by line solves counted, never by the clock,
// so two runs on the same set answer byte for byte the same.
//
// Usage: MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// (defaults /input and /output). Each instance <id>/puzzle.txt is answered with
// <id>/solution.txt: one line a row, '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Scratch reused by the line solver (single-threaded; lines are at most 70 long here,
// the buffers cover 80 cells and 40 blocks).
const MAXL = 80;
const MAXK = 40;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const canBeEmpty = new Uint8Array(MAXL);
const fillCover = new Int32Array(MAXL + 1);

/** A puzzle's text: "<width> <height>", then a line of block lengths a row, then a column. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * One line solved exactly: `line` (cells) against `clue`, every arrangement of the
 * blocks consistent with it weighed. Writes the cells every arrangement agrees on
 * into `out` and answers true, or false when no arrangement fits.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // Boundary cells the loops below never write must be exact, not leftover scratch:
  // no blocks fit in zero cells, and blocks still to place fit in no cells left.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  // fwd[j][i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j][i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canBeEmpty[c] = 0;
  for (let c = 0; c <= L; c++) fillCover[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canBeEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillCover[s]++;
      fillCover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillCover[c];
    const canFill = run > 0;
    const canEmpty = canBeEmpty[c] === 1;
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty lines
 * given (all of them by default). Answers 'solved', 'stuck' or 'contradiction'.
 * `st.work` counts the line solves spent; past `st.maxWork` it stops with 'stuck'.
 */
function propagate(puzzle, grid, st, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      st.work++;
      if (st.work > st.maxWork) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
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
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      st.work++;
      if (st.work > st.maxWork) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineClue = (cells) => {
    const out = [];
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
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/** One cell set on a copy, propagated from that cell's row and column only. */
function trial(puzzle, grid, cell, value, st) {
  const g = grid.slice();
  g[cell] = value;
  const dirtyRows = new Uint8Array(puzzle.height);
  const dirtyCols = new Uint8Array(puzzle.width);
  dirtyRows[(cell / puzzle.width) | 0] = 1;
  dirtyCols[cell % puzzle.width] = 1;
  const status = propagate(puzzle, g, st, dirtyRows, dirtyCols);
  return { grid: g, status };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell tried
 * filled and empty; a value that contradicts is ruled out (the other set), and the
 * cells both trials agree on are set; it goes on until a full pass moves nothing.
 */
function probe(puzzle, grid, st) {
  let status = propagate(puzzle, grid, st);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work > st.maxWork) return 'stuck';
      const a = trial(puzzle, grid, cell, FILLED, st);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puzzle, grid, cell, EMPTY, st);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const s = propagate(puzzle, grid, st);
          if (s !== 'stuck') return s;
        }
      }
    }
  }
  return 'stuck';
}

/** The unknown cell to branch on: the first unknown cell of the line with the fewest. */
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search for one solution: probing at every node, then branching on the
 * most constrained line's first unknown cell, filled first. Answers the solved grid,
 * or null when the work budget runs out (the caller then answers with the partial
 * grid it kept, which is still in the stated format and earns nothing for the
 * instance rather than leaving it unanswered).
 */
function search(puzzle, maxWork) {
  const st = { work: 0, maxWork };
  const visit = (grid) => {
    if (st.work > maxWork) return null;
    const status = probe(puzzle, grid, st);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || st.work > maxWork) return null;
    const cell = branchCell(puzzle, grid);
    for (const value of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = value;
      const r = visit(g);
      if (r) return r;
      if (st.work > maxWork) return null;
    }
    return null;
  };
  const solved = visit(new Int8Array(puzzle.width * puzzle.height));
  if (solved) return { grid: solved, work: st.work };
  // Second chance on the work left: plain propagation's fixed point, so the answer
  // carries every cell line solving alone settles.
  const partial = new Int8Array(puzzle.width * puzzle.height);
  const st2 = { work: 0, maxWork: 5000 };
  propagate(puzzle, partial, st2);
  return { grid: partial, work: st.work };
}

/** The work budget for one puzzle, by its size: small ones are cheap, large ones get a share. */
function budgetFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return 20000;
  if (cells <= 2500) return 250000;
  return 100000;
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { grid } = search(puzzle, budgetFor(puzzle));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
