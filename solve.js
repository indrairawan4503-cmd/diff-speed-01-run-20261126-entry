// Variant B — "Choice-record Myers + single-pass formatter".
//
// An exact re-implementation of makefun-diff 1.0.0's patch, written from the
// rule in the vendor header (tokenize on '\n', common prefix/suffix trim,
// Myers greedy with deletion-on-tie and no edge pruning, then the
// 3-context-line hunk patch), made fast three ways:
//
//   1. Lines are interned to integer ids once per case (Map<string, number>),
//      so every later comparison is an int compare on typed arrays. The
//      intern key is the line's content without its newline (every
//      non-final line ends in '\n' by construction); a bare final line is
//      keyed by content + '\n', which can never collide with a content key.
//   2. The Myers search runs over one Int32Array V, but instead of keeping
//      a path object per diagonal it records a single byte per (d, k) —
//      0 = the step came by deletion from k-1, 1 = by insertion from k+1 —
//      in one flat triangular Uint8Array, and the exact script is rebuilt
//      afterwards by walking the recorded choices: the k-chain is fixed by
//      the choice bytes alone, then one bottom-up pass replays each
//      diagonal's snake. No path objects, no per-d V snapshots, ~1 byte of
//      history per step.
//   3. The formatter walks the rebuilt op list once and emits the patch
//      straight into one string array (joined at the end); lines are
//      rendered from the intern table only when they are printed, pushed
//      as separate pieces (op, content, newline) so no intermediate
//      string is ever built, and hunk bodies are buffered only until their
//      header is known.
//
// Nothing is cached from one case to the next; the same input always
// returns the same output.

const KEEP = 0;
const DEL = 1;
const INS = 2;

/**
 * Intern one text's lines to ids, sharing `table` (string -> id) with the
 * other text. `strings[id]` is the line's content without its newline and
 * `hasNl[id]` is 1 when the line ends in '\n' (0 only for a bare final line).
 */
function tokenize(text, table, strings, hasNl) {
  const parts = text.split('\n');
  const last = parts.length - 1;
  const ids = new Int32Array(last + (parts[last] !== '' ? 1 : 0));
  for (let i = 0; i < last; i++) {
    const s = parts[i];
    let id = table.get(s);
    if (id === undefined) {
      id = strings.length;
      table.set(s, id);
      strings.push(s);
      hasNl.push(1);
    }
    ids[i] = id;
  }
  if (parts[last] !== '') {
    // A bare final line: key it by content + '\n' so it never collides with
    // a content key (contents never contain '\n'), while the same bare
    // content in both texts still shares one id.
    const key = parts[last] + '\n';
    let id = table.get(key);
    if (id === undefined) {
      id = strings.length;
      table.set(key, id);
      strings.push(parts[last]);
      hasNl.push(0);
    }
    ids[last] = id;
  }
  return ids;
}

/** Length of the equal run on diagonal k starting at old index x (x - k is the new index). */
function snake(a, b, n, m, x, k) {
  while (x < n && x - k < m && a[x] === b[x - k]) x++;
  return x;
}

/** Triangular base offset of row d in the flat choices array: d * (d + 1) / 2. */
function rowBase(d) {
  return (d * (d + 1)) >> 1;
}

/**
 * Myers greedy search over the interned middle slices a[0..n), b[0..m).
 * Returns { d, k, choices } where choices is one flat Uint8Array holding
 * one byte per (d, j): choices[rowBase(d) + j] = 0 (deletion) or 1
 * (insertion) for diagonal k = -d + 2j. The search stops at the first
 * (d, k) in scan order that reaches both ends.
 */
function myers(a, b, n, m) {
  const offset = n + m + 2;
  const V = new Int32Array(2 * (n + m) + 5).fill(-1);
  let cap = 512; // rows the flat choices array can hold
  let choices = new Uint8Array((cap * (cap + 1)) >> 1);
  const grow = (d) => {
    // flat.length is rowBase(cap); row d needs indices up to rowBase(d) + d.
    while (rowBase(cap) < rowBase(d) + d + 1) {
      const next = new Uint8Array(((cap * 2) * (cap * 2 + 1)) >> 1);
      next.set(choices);
      choices = next;
      cap *= 2;
    }
  };
  // d = 0: the initial snake from (0, 0).
  let x = snake(a, b, n, m, 0, 0);
  V[offset] = x;
  choices[0] = 0;
  if (x === n && x === m) return { d: 0, k: 0, choices };
  const maxD = n + m;
  for (let d = 1; d <= maxD; d++) {
    grow(d);
    const base = rowBase(d);
    // V_{d-1}[k-1] for the first diagonal is never written (-1); each later
    // j reuses the previous j's V_{d-1}[k+1], so only one V read per step.
    let xDel = -1;
    for (let j = 0, idx = offset - d; j <= d; j++, idx += 2) {
      const k = idx - offset;
      const xIns = V[idx + 1];
      const dv = xDel >= 0 && xDel < n ? xDel + 1 : -1;
      const iv = xIns >= 0 && xIns - k <= m ? xIns : -1;
      if (dv < 0 && iv < 0) {
        V[idx] = -1;
        xDel = xIns;
        continue;
      }
      let xm;
      if (dv >= iv) {
        xm = dv;
        choices[base + j] = 0; // deletion wins the tie
      } else {
        xm = iv;
        choices[base + j] = 1;
      }
      // Inlined snake: y = xm - k, and the run stops at min(n, m + k).
      let xx = xm;
      const lim = m + k < n ? m + k : n;
      let y = xm - k;
      while (xx < lim && a[xx] === b[y]) {
        xx++;
        y++;
      }
      V[idx] = xx;
      xDel = xIns;
      if (xx === n && xx - k === m) return { d, k, choices };
    }
  }
  throw new Error('makefun-diff: the search ended without reaching both ends');
}

/** The choice byte recorded for step (d, k). */
function choiceAt(choices, d, k) {
  return choices[rowBase(d) + ((k + d) >> 1)];
}

/**
 * Rebuild the edit script from the recorded choices. The k-chain is fixed
 * by the choice bytes alone (walk down from the end), then one bottom-up
 * pass replays each diagonal's snake. Appends merged (kind, count) runs to
 * `kinds` / `counts` (0 = keep, 1 = delete, 2 = insert).
 */
function backtrack(a, b, n, m, D, kEnd, choices, kinds, counts) {
  const push = (kind, count) => {
    if (count <= 0) return;
    const L = kinds.length;
    if (L > 0 && kinds[L - 1] === kind) counts[L - 1] += count;
    else {
      kinds.push(kind);
      counts.push(count);
    }
  };
  const kChain = new Int32Array(D + 1);
  kChain[D] = kEnd;
  for (let d = D; d >= 1; d--) {
    const k = kChain[d];
    kChain[d - 1] = choiceAt(choices, d, k) === 0 ? k - 1 : k + 1;
  }
  const xChain = new Int32Array(D + 1);
  xChain[0] = snake(a, b, n, m, 0, 0);
  push(KEEP, xChain[0]);
  for (let d = 1; d <= D; d++) {
    const k = kChain[d];
    const c = choiceAt(choices, d, k);
    const xm = c === 0 ? xChain[d - 1] + 1 : xChain[d - 1];
    push(c === 0 ? DEL : INS, 1);
    const x = snake(a, b, n, m, xm, k);
    xChain[d] = x;
    push(KEEP, x - xm);
  }
}

/** The patch for one case, from the merged op runs over the full texts. */
function formatPatch(aIds, bIds, strings, hasNl, kinds, counts, n, m) {
  const out = [];
  let deleted = 0;
  let inserted = 0;
  let hunks = 0;
  let o = 0; // old lines consumed
  let p = 0; // new lines consumed
  let g = null; // open change group { o, p, dels, ins }
  let hb = null; // current hunk's buffered body pieces
  let hFirst = null;
  let hLast = null;
  let keptStart = 0; // old index where the current kept run began

  // One patch line, pushed as pieces so no intermediate string is built:
  // op + content + '\n', plus '%' on a line of its own when the line had none.
  const pushLine = (arr, op, id) => {
    arr.push(op, strings[id], hasNl[id] ? '\n' : '\n%\n');
  };
  const pushKept = (arr, from, to) => {
    for (let i = from; i < to; i++) pushLine(arr, '=', aIds[i]);
  };

  const flushHunk = () => {
    const first = hFirst;
    const last = hLast;
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    out.push(hb.join(''));
    hb = null;
    hFirst = null;
    hLast = null;
  };

  const closeGroup = () => {
    if (g === null) return;
    for (let i = 0; i < g.dels; i++) pushLine(hb, '-', aIds[g.o + i]);
    for (let i = 0; i < g.ins; i++) pushLine(hb, '+', bIds[g.p + i]);
    hLast = g;
    g = null;
  };

  const startGroup = () => {
    const gap = o - keptStart; // kept lines since the last group
    if (hb === null) {
      hb = [];
      hunks++;
      pushKept(hb, Math.max(keptStart, o - 3), o);
    } else if (gap <= 6) {
      pushKept(hb, keptStart, o);
    } else {
      pushKept(hb, keptStart, Math.min(keptStart + 3, o));
      flushHunk();
      hb = [];
      hunks++;
      pushKept(hb, Math.max(keptStart, o - 3), o);
    }
    g = { o, p, dels: 0, ins: 0 };
    if (hFirst === null) hFirst = g;
    hLast = g;
  };

  for (let r = 0; r < kinds.length; r++) {
    const kind = kinds[r];
    const count = counts[r];
    if (kind === KEEP) {
      closeGroup();
      keptStart = o;
      o += count;
      p += count;
    } else if (kind === DEL) {
      if (g === null) startGroup();
      g.dels += count;
      o += count;
      deleted += count;
    } else {
      if (g === null) startGroup();
      g.ins += count;
      p += count;
      inserted += count;
    }
  }
  closeGroup();
  if (hb !== null) {
    const tStart = hLast.o + hLast.dels;
    pushKept(hb, tStart, tStart + Math.min(3, n - tStart));
    flushHunk();
  }
  return `makefun-diff/1 old=${n} new=${m} hunks=${hunks} deleted=${deleted} inserted=${inserted}\n` + out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const table = new Map();
  const strings = [];
  const hasNl = [];
  const aIds = tokenize(input.old, table, strings, hasNl);
  const bIds = tokenize(input.new, table, strings, hasNl);
  const n = aIds.length;
  const m = bIds.length;

  // Common prefix, then common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  const an = n - prefix - suffix;
  const bn = m - prefix - suffix;
  const aMid = aIds.subarray(prefix, n - suffix);
  const bMid = bIds.subarray(prefix, m - suffix);

  const kinds = [];
  const counts = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const L = kinds.length;
    if (L > 0 && kinds[L - 1] === kind) counts[L - 1] += count;
    else {
      kinds.push(kind);
      counts.push(count);
    }
  };
  push(KEEP, prefix);
  if (an === 0) push(INS, bn);
  else if (bn === 0) push(DEL, an);
  else {
    const { d, k, choices } = myers(aMid, bMid, an, bn);
    backtrack(aMid, bMid, an, bn, d, k, choices, kinds, counts);
  }
  push(KEEP, suffix);
  return formatPatch(aIds, bIds, strings, hasNl, kinds, counts, n, m);
}
