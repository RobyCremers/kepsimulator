'use strict';

// Mulberry32 — fast, high-quality 32-bit PRNG
function mulberry32(seed) {
  return function () {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Bijective integer hash: combines a base seed and an index to produce an
 * independent 32-bit seed. Used for per-pair-type CRN seeding so that
 * each patient-donor pair type gets its own RNG for departures, independent
 * of all other pair types, while remaining identical across policies.
 */
function seedForKey(base, idx) {
  let s = ((base >>> 0) ^ ((idx * 0x9e3779b9) >>> 0)) >>> 0;
  s ^= s >>> 16;
  s = (Math.imul(s, 0x45d9f3b)) >>> 0;
  s ^= s >>> 16;
  return s;
}

// Poisson(λ) random variable
function poisson(lambda, rng) {
  if (lambda <= 0) return 0;
  if (lambda > 30) {
    let u;
    do { u = rng(); } while (u <= 0);
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
    return Math.max(0, Math.round(lambda + Math.sqrt(lambda) * z));
  }
  const L = Math.exp(-lambda);
  let k = 0, p = 1;
  do { k++; p *= rng(); } while (p > L);
  return k - 1;
}

// Binomial(n, p) random variable
function binomial(n, p, rng) {
  if (n <= 0 || p <= 0) return 0;
  if (p >= 1) return n;
  if (n > 100) {
    const mu = n * p, sigma = Math.sqrt(n * p * (1 - p));
    let u;
    do { u = rng(); } while (u <= 0);
    const z = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
    return Math.max(0, Math.min(n, Math.round(mu + sigma * z)));
  }
  let count = 0;
  for (let i = 0; i < n; i++) if (rng() < p) count++;
  return count;
}

/**
 * All permutations of array arr (helper for cycle generation/checking).
 */
function permsOf(arr) {
  if (arr.length <= 1) return [arr.slice()];
  const out = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = arr.slice(0, i).concat(arr.slice(i + 1));
    for (const p of permsOf(rest)) out.push([arr[i], ...p]);
  }
  return out;
}

/**
 * Check whether the given list of pair-keys can form a single feasible directed cycle.
 * For a 1-element list, the pair must be self-compatible (utility > 0) AND
 * self-matching must be enabled for it.
 * For 2+ elements, at least one cyclic ordering must have all cross-donations > 0.
 */
function canFormCycle(pairs, U, selfMatchEnabled) {
  const n = pairs.length;
  if (n === 0) return false;
  function util(p, d) { return (U[p] && U[p][d] != null) ? U[p][d] : 0; }
  if (n === 1) {
    const [p, d] = pairs[0].split('_');
    return util(p, d) > 0 && !!(selfMatchEnabled && selfMatchEnabled[pairs[0]]);
  }
  // Fix pairs[0]; try all (n-1)! orderings of the rest
  const rest = pairs.slice(1);
  for (const perm of permsOf(rest)) {
    const seq = [pairs[0], ...perm];
    let ok = true;
    for (let i = 0; i < n; i++) {
      const [, di] = seq[i].split('_');
      const [pj] = seq[(i + 1) % n].split('_');
      if (util(pj, di) <= 0) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

/**
 * Check whether `pairs` can be fully covered by one or more feasible cycles
 * (each non-empty part of the partition must itself be a feasible cycle).
 * Used recursively by isDominated.
 */
function canBeFullyCovered(pairs, U, sme) {
  if (pairs.length === 0) return true;
  const n = pairs.length;
  for (let mask = 1; mask <= (1 << n) - 1; mask++) {
    const subset = [], remaining = [];
    for (let i = 0; i < n; i++) ((mask >> i) & 1 ? subset : remaining).push(pairs[i]);
    if (canFormCycle(subset, U, sme) && canBeFullyCovered(remaining, U, sme)) return true;
  }
  return false;
}

/**
 * A cycle is dominated if its pairs can be partitioned into two or more non-empty
 * subsets each forming a feasible cycle (1-cycle = self-match for enabled pairs;
 * n-cycle for n >= 2).  This generalises the two-split check to any number of
 * sub-cycles, so e.g. a 5-cycle split into 2+2+1 is also detected.
 * Removing dominated cycles eliminates redundant matching policies.
 */
function isDominated(cycle, U, selfMatchEnabled) {
  const pairs = cycle.pairs;
  const n = pairs.length;
  // Try every proper non-empty subset as the first group; the rest must also be
  // fully coverable by feasible cycles.
  for (let mask = 1; mask < (1 << n) - 1; mask++) {
    const subset = [], remaining = [];
    for (let i = 0; i < n; i++) ((mask >> i) & 1 ? subset : remaining).push(pairs[i]);
    if (canFormCycle(subset, U, selfMatchEnabled) &&
        canBeFullyCovered(remaining, U, selfMatchEnabled)) return true;
  }
  return false;
}

/**
 * Generate all valid exchange cycles up to length maxK (capped at 4 — verified
 * that no non-dominated 5-cycles exist for any ABO configuration), filtered to
 * remove dominated cycles.  A cycle is dominated if its pairs can be split into
 * any number of smaller feasible cycles (including 1-cycles for
 * self-compatible+enabled pairs).
 *
 * selfMatchEnabled: map of pairKey → bool (which pairs may self-match).
 *
 * Returns array sorted by avgUtil descending.
 */
function generateMatches(types, utilityMatrix, maxK, selfMatchEnabled) {
  maxK = Math.min(maxK || 3, 4); // cap at 4: no non-dominated 5-cycles exist
  const U = utilityMatrix;
  const sme = selfMatchEnabled || {};
  const matches = [];

  function util(p, d) { return (U[p] && U[p][d] != null) ? U[p][d] : 0; }

  // All pair keys (non-same-type)
  const pairKeys = [];
  for (const p of types) for (const d of types) if (p !== d) pairKeys.push(p + '_' + d);
  const nk = pairKeys.length;

  // Helper: build a cycle object from an ordered sequence of pair-keys
  function makeCycle(seq) {
    const n = seq.length;
    const patUtil = {}, pus = [];
    let total = 0;
    for (let x = 0; x < n; x++) {
      const [, dx] = seq[x].split('_');
      const [py] = seq[(x + 1) % n].split('_');
      const u = util(py, dx);
      if (u <= 0) return null; // infeasible
      patUtil[seq[(x + 1) % n]] = u;
      pus.push(u);
      total += u;
    }
    return { pairs: seq.slice(), patUtil, avgUtil: total / n };
  }

  // 2-way cycles: deduplicated by requiring index i < j
  for (let i = 0; i < nk; i++) {
    for (let j = i + 1; j < nk; j++) {
      const k1 = pairKeys[i], k2 = pairKeys[j];
      const [p1, d1] = k1.split('_'), [p2, d2] = k2.split('_');
      const u1 = util(p1, d2), u2 = util(p2, d1);
      if (u1 > 0 && u2 > 0) {
        matches.push({ pairs: [k1, k2], patUtil: { [k1]: u1, [k2]: u2 }, avgUtil: (u1 + u2) / 2 });
      }
    }
  }

  // 3-way cycles: unordered triples (i < j < k), both directed directions
  if (maxK >= 3) {
    for (let i = 0; i < nk; i++) {
      for (let j = i + 1; j < nk; j++) {
        for (let k = j + 1; k < nk; k++) {
          const ki = pairKeys[i], kj = pairKeys[j], kk = pairKeys[k];
          const [pi, di] = ki.split('_'), [pj, dj] = kj.split('_'), [pk, dk] = kk.split('_');

          // Direction 1: ki → kj → kk → ki
          const a1 = util(pj, di), b1 = util(pk, dj), c1 = util(pi, dk);
          if (a1 > 0 && b1 > 0 && c1 > 0)
            matches.push({ pairs: [ki, kj, kk], patUtil: { [ki]: c1, [kj]: a1, [kk]: b1 }, avgUtil: (c1 + a1 + b1) / 3 });

          // Direction 2: ki → kk → kj → ki
          const a2 = util(pk, di), b2 = util(pj, dk), c2 = util(pi, dj);
          if (a2 > 0 && b2 > 0 && c2 > 0)
            matches.push({ pairs: [ki, kk, kj], patUtil: { [ki]: c2, [kk]: a2, [kj]: b2 }, avgUtil: (c2 + a2 + b2) / 3 });
        }
      }
    }
  }

  // 4-way cycles: unordered quadruples (i<j<k<l), fix first, permute rest (3!=6 orderings)
  if (maxK >= 4) {
    for (let i = 0; i < nk; i++) {
      for (let j = i + 1; j < nk; j++) {
        for (let k = j + 1; k < nk; k++) {
          for (let l = k + 1; l < nk; l++) {
            const rest = [pairKeys[j], pairKeys[k], pairKeys[l]];
            for (const perm of permsOf(rest)) {
              const c = makeCycle([pairKeys[i], ...perm]);
              if (c) matches.push(c);
            }
          }
        }
      }
    }
  }

  // Remove dominated cycles, then sort by avgUtil descending
  const nonDominated = matches.filter(m => !isDominated(m, U, sme));
  nonDominated.sort((a, b) => b.avgUtil - a.avgUtil);
  return nonDominated;
}

/**
 * Greedy matching pass over `state`.
 * Now also tracks per-pair matched counts and utilities.
 * If kPairCycles is provided (alternative policy), a match is skipped when any
 * pair type in that specific cycle has state[key] <= kPairCycles[cycleLabel][key].
 * kPairCycles: { [cycleLabel]: { [pairKey]: threshold } }
 */
function performMatching(state, matches, types, kPairCycles) {
  const s = Object.assign({}, state);
  const matchedCounts = {}, matchedUtilities = {}, matchUseCounts = {};
  const matchedCountsPair = {}, matchedUtilitiesPair = {};
  types.forEach(t => { matchedCounts[t] = 0; matchedUtilities[t] = 0; });

  for (const m of matches) {
    const label = m.pairs.join('+');
    const cycleKP = kPairCycles ? (kPairCycles[label] || null) : null;
    while (true) {
      let ok = true;
      for (const key of m.pairs) {
        const threshold = cycleKP ? ((cycleKP[key] || 0) + 1) : 1;
        if ((s[key] || 0) < threshold) { ok = false; break; }
      }
      if (!ok) break;
      for (const key of m.pairs) {
        s[key]--;
        const pt = key.split('_')[0];
        matchedCounts[pt]++;
        matchedUtilities[pt] += m.patUtil[key] || 0;
        matchedCountsPair[key] = (matchedCountsPair[key] || 0) + 1;
        matchedUtilitiesPair[key] = (matchedUtilitiesPair[key] || 0) + (m.patUtil[key] || 0);
      }
      matchUseCounts[label] = (matchUseCounts[label] || 0) + 1;
    }
  }
  return { newState: s, matchedCounts, matchedUtilities, matchUseCounts, matchedCountsPair, matchedUtilitiesPair };
}

/**
 * ILP matching pass: branch-and-bound to find the integer solution that
 * maximises total transplants (sum of cycle-use-counts × cycle-sizes).
 *
 * Upper bound at each node = currentScore + sum_k remaining[k] for all pair
 * keys that appear in at least one cycle. This is valid because every
 * transplant consumes exactly one unit of each pair type in its cycle.
 *
 * We initialise bestScore with the greedy solution so that most branches are
 * pruned immediately. A MAX_NODES safety cap ensures the function always
 * returns quickly (falling back to the greedy solution if the tree is large).
 *
 * Respects kPairCycles thresholds exactly as performMatching does.
 */
function performMatchingILP(state, matches, types, kPairCycles) {
  const n = matches.length;
  if (!n) {
    const mc = {}, mu = {};
    types.forEach(t => { mc[t] = 0; mu[t] = 0; });
    return { newState: Object.assign({}, state), matchedCounts: mc, matchedUtilities: mu,
             matchUseCounts: {}, matchedCountsPair: {}, matchedUtilitiesPair: {} };
  }

  // Threshold-adjusted max times cycle m can be used given remaining counts
  function maxUseForCycle(m, rem) {
    const label = m.pairs.join('+');
    const cycleKP = kPairCycles ? (kPairCycles[label] || null) : null;
    let mu = Infinity;
    for (const key of m.pairs) {
      const threshold = cycleKP ? (cycleKP[key] || 0) : 0;
      mu = Math.min(mu, Math.max(0, (rem[key] || 0) - threshold));
    }
    return mu === Infinity ? 0 : Math.floor(mu);
  }

  // Set of pair keys that appear in at least one cycle (for tight UB)
  const activePairKeys = new Set();
  for (const m of matches) for (const k of m.pairs) activePairKeys.add(k);

  // --- Greedy lower-bound initialisation ---
  const remGreedy = Object.assign({}, state);
  const greedyX = new Array(n).fill(0);
  let greedyScore = 0;
  for (let i = 0; i < n; i++) {
    const use = maxUseForCycle(matches[i], remGreedy);
    greedyX[i] = use;
    greedyScore += use * matches[i].pairs.length;
    for (const key of matches[i].pairs) remGreedy[key] = (remGreedy[key] || 0) - use;
  }

  let bestScore = greedyScore;
  let bestX = [...greedyX];

  // --- Branch-and-bound ---
  const x = new Array(n).fill(0);
  const rem = Object.assign({}, state);
  let nodes = 0;
  const MAX_NODES = 100000;

  function solve(idx, curScore) {
    if (++nodes > MAX_NODES) return;
    if (idx === n) {
      if (curScore > bestScore) { bestScore = curScore; bestX = [...x]; }
      return;
    }
    // Upper bound: curScore + sum of remaining capacity for active pair keys
    let ub = curScore;
    for (const k of activePairKeys) ub += rem[k] || 0;
    if (ub <= bestScore) return; // prune

    const mu = maxUseForCycle(matches[idx], rem);
    for (let use = mu; use >= 0; use--) {
      if (nodes > MAX_NODES) return;
      x[idx] = use;
      for (const key of matches[idx].pairs) rem[key] = (rem[key] || 0) - use;
      solve(idx + 1, curScore + use * matches[idx].pairs.length);
      for (const key of matches[idx].pairs) rem[key] = (rem[key] || 0) + use;
    }
  }

  solve(0, 0);

  // Apply best solution
  const s = Object.assign({}, state);
  const matchedCounts = {}, matchedUtilities = {}, matchUseCounts = {};
  const matchedCountsPair = {}, matchedUtilitiesPair = {};
  types.forEach(t => { matchedCounts[t] = 0; matchedUtilities[t] = 0; });
  for (let i = 0; i < n; i++) {
    const use = bestX[i];
    if (use <= 0) continue;
    const m = matches[i];
    const label = m.pairs.join('+');
    for (const key of m.pairs) {
      s[key] = (s[key] || 0) - use;
      const pt = key.split('_')[0];
      matchedCounts[pt] = (matchedCounts[pt] || 0) + use;
      matchedUtilities[pt] = (matchedUtilities[pt] || 0) + use * (m.patUtil[key] || 0);
      matchedCountsPair[key] = (matchedCountsPair[key] || 0) + use;
      matchedUtilitiesPair[key] = (matchedUtilitiesPair[key] || 0) + use * (m.patUtil[key] || 0);
    }
    matchUseCounts[label] = (matchUseCounts[label] || 0) + use;
  }
  return { newState: s, matchedCounts, matchedUtilities, matchUseCounts, matchedCountsPair, matchedUtilitiesPair };
}

/**
 * Self-matching pass: after cycle matching, pairs whose patient is compatible
 * with their own donor (utility[patient][donor] > 0) may transplant directly.
 * Now also tracks per-pair matched counts and utilities.
 */
function performSelfMatching(state, types, utilityMatrix, selfMatchEnabled, kSelf) {
  const s = Object.assign({}, state);
  const matchedCounts = {}, matchedUtilities = {}, matchUseCounts = {};
  const matchedCountsPair = {}, matchedUtilitiesPair = {};
  types.forEach(t => { matchedCounts[t] = 0; matchedUtilities[t] = 0; });

  for (const key of Object.keys(selfMatchEnabled || {})) {
    if (!selfMatchEnabled[key]) continue;
    const [p, d] = key.split('_');
    const u = (utilityMatrix[p] && utilityMatrix[p][d] != null) ? utilityMatrix[p][d] : 0;
    if (u <= 0) continue;
    const stock = (kSelf && kSelf[key]) ? kSelf[key] : 0;
    const available = Math.max(0, (s[key] || 0) - stock);
    if (available <= 0) continue;
    s[key] -= available;
    matchedCounts[p] += available;
    matchedUtilities[p] += available * u;
    matchedCountsPair[key] = (matchedCountsPair[key] || 0) + available;
    matchedUtilitiesPair[key] = (matchedUtilitiesPair[key] || 0) + available * u;
    matchUseCounts['self:' + key] = (matchUseCounts['self:' + key] || 0) + available;
  }
  return { newState: s, matchedCounts, matchedUtilities, matchUseCounts, matchedCountsPair, matchedUtilitiesPair };
}

/**
 * Merge cycle-match and self-match results into one object for addStats.
 */
function mergeMatchResults(cycleResult, selfResult, types) {
  const mc = {}, mu = {}, muc = Object.assign({}, cycleResult.matchUseCounts);
  const mcp = Object.assign({}, cycleResult.matchedCountsPair || {});
  const mup = Object.assign({}, cycleResult.matchedUtilitiesPair || {});
  types.forEach(t => {
    mc[t] = (cycleResult.matchedCounts[t] || 0) + (selfResult.matchedCounts[t] || 0);
    mu[t] = (cycleResult.matchedUtilities[t] || 0) + (selfResult.matchedUtilities[t] || 0);
  });
  for (const [k, v] of Object.entries(selfResult.matchUseCounts || {}))
    muc[k] = (muc[k] || 0) + v;
  for (const [k, v] of Object.entries(selfResult.matchedCountsPair || {}))
    mcp[k] = (mcp[k] || 0) + v;
  for (const [k, v] of Object.entries(selfResult.matchedUtilitiesPair || {}))
    mup[k] = (mup[k] || 0) + v;
  return { matchedCounts: mc, matchedUtilities: mu, matchUseCounts: muc, matchedCountsPair: mcp, matchedUtilitiesPair: mup };
}

/**
 * Apply dropout to remaining unmatched pairs (single-policy version).
 * Now also tracks per-pair dropped counts.
 */
function applyDropout(state, types, departureProbs, departurePenalties, rng) {
  const s = Object.assign({}, state);
  const droppedCounts = {}, droppedPenalties = {}, droppedCountsPair = {};
  types.forEach(t => { droppedCounts[t] = 0; droppedPenalties[t] = 0; });

  for (const key of Object.keys(s)) {
    const cnt = s[key] || 0;
    if (cnt <= 0) continue;
    const pt = key.split('_')[0];
    const p = departureProbs[pt] || 0;
    const pen = departurePenalties[pt] || 0;
    const dropped = binomial(cnt, p, rng);
    s[key] -= dropped;
    droppedCounts[pt] += dropped;
    droppedPenalties[pt] += dropped * pen;
    droppedCountsPair[key] = (droppedCountsPair[key] || 0) + dropped;
  }
  return { newState: s, droppedCounts, droppedPenalties, droppedCountsPair };
}

/**
 * Apply dropout to both greedy and alternative states simultaneously using
 * Common Random Numbers (CRN).
 *
 * For correctness, each patient-donor pair type gets its own independent RNG
 * seeded from (roundSeed, pairKeyIndex) via seedForKey().  This ensures the
 * draw sequence for pair type k is completely independent from pair type k',
 * regardless of how many pairs each policy has of other types.
 *
 * Within a single pair type, the first min(gCnt, aCnt) Bernoulli trials are
 * drawn identically for both policies.  The remaining |gCnt - aCnt| trials
 * are drawn for the policy that has more pairs of that type.  Therefore the
 * difference in departures for any pair type is at most |gCnt - aCnt|.
 *
 * pairKeysList must be the ordered canonical list of pair keys (same for every
 * call) so that indices are consistent and seeds match between policies.
 */
function applyDropoutCRN(gState, aState, types, departureProbs, departurePenalties, roundSeed, pairKeysList) {
  const gs = Object.assign({}, gState);
  const as = Object.assign({}, aState);
  const gdc = {}, adc = {}, gdp = {}, adp = {}, gdcp = {}, adcp = {};
  types.forEach(t => { gdc[t] = 0; adc[t] = 0; gdp[t] = 0; adp[t] = 0; });

  for (let idx = 0; idx < pairKeysList.length; idx++) {
    const key = pairKeysList[idx];
    const gCnt = gs[key] || 0;
    const aCnt = as[key] || 0;
    if (gCnt <= 0 && aCnt <= 0) continue;
    const pt = key.split('_')[0];
    const p = departureProbs[pt] || 0;
    const pen = departurePenalties[pt] || 0;

    // Independent RNG for this pair type, derived from the round seed
    const keySeed = seedForKey(roundSeed, idx);
    const keyRng = mulberry32(keySeed);

    const minCnt = Math.min(gCnt, aCnt);

    // Shared draws: identical for both policies
    let sharedDrop = 0;
    for (let i = 0; i < minCnt; i++) if (keyRng() < p) sharedDrop++;

    // Extra draws for whichever policy has more pairs of this type
    let gExtraDrop = 0, aExtraDrop = 0;
    for (let i = 0; i < gCnt - minCnt; i++) if (keyRng() < p) gExtraDrop++;
    for (let i = 0; i < aCnt - minCnt; i++) if (keyRng() < p) aExtraDrop++;

    const gD = sharedDrop + gExtraDrop;
    const aD = sharedDrop + aExtraDrop;
    gs[key] -= gD;
    as[key] -= aD;
    gdc[pt] += gD; adc[pt] += aD;
    gdp[pt] += gD * pen; adp[pt] += aD * pen;
    gdcp[key] = (gdcp[key] || 0) + gD;
    adcp[key] = (adcp[key] || 0) + aD;
  }
  return {
    gResult: { newState: gs, droppedCounts: gdc, droppedPenalties: gdp, droppedCountsPair: gdcp },
    aResult: { newState: as, droppedCounts: adc, droppedPenalties: adp, droppedCountsPair: adcp },
  };
}

function initStats(types, pairKeys) {
  const o = {
    matchedCounts: {}, matchedUtilities: {},
    droppedCounts: {}, droppedPenalties: {},
    matchUseCounts: {},
    matchedCountsPair: {}, matchedUtilitiesPair: {},
    droppedCountsPair: {},
    remainingCountsType: {}, remainingCountsPair: {},
    arrivedCounts: {}, arrivedCountsPair: {}
  };
  types.forEach(t => {
    o.matchedCounts[t] = 0; o.matchedUtilities[t] = 0;
    o.droppedCounts[t] = 0; o.droppedPenalties[t] = 0;
    o.remainingCountsType[t] = 0;
    o.arrivedCounts[t] = 0;
  });
  (pairKeys || []).forEach(k => {
    o.matchedCountsPair[k] = 0; o.matchedUtilitiesPair[k] = 0;
    o.droppedCountsPair[k] = 0; o.remainingCountsPair[k] = 0;
    o.arrivedCountsPair[k] = 0;
  });
  return o;
}

function addStats(acc, matchResult, dropResult, types, pairKeys, remainingState, arrivals) {
  types.forEach(t => {
    acc.matchedCounts[t] += matchResult.matchedCounts[t] || 0;
    acc.matchedUtilities[t] += matchResult.matchedUtilities[t] || 0;
    acc.droppedCounts[t] += dropResult.droppedCounts[t] || 0;
    acc.droppedPenalties[t] += dropResult.droppedPenalties[t] || 0;
    if (remainingState) {
      let remT = 0;
      for (const k of (pairKeys || [])) if (k.split('_')[0] === t) remT += remainingState[k] || 0;
      acc.remainingCountsType[t] = (acc.remainingCountsType[t] || 0) + remT;
    }
    if (arrivals) {
      let arrT = 0;
      for (const k of (pairKeys || [])) if (k.split('_')[0] === t) arrT += arrivals[k] || 0;
      acc.arrivedCounts[t] = (acc.arrivedCounts[t] || 0) + arrT;
    }
  });
  (pairKeys || []).forEach(k => {
    acc.matchedCountsPair[k] = (acc.matchedCountsPair[k] || 0) + (matchResult.matchedCountsPair?.[k] || 0);
    acc.matchedUtilitiesPair[k] = (acc.matchedUtilitiesPair[k] || 0) + (matchResult.matchedUtilitiesPair?.[k] || 0);
    acc.droppedCountsPair[k] = (acc.droppedCountsPair[k] || 0) + (dropResult.droppedCountsPair?.[k] || 0);
    if (remainingState) acc.remainingCountsPair[k] = (acc.remainingCountsPair[k] || 0) + (remainingState[k] || 0);
    if (arrivals) acc.arrivedCountsPair[k] = (acc.arrivedCountsPair[k] || 0) + (arrivals[k] || 0);
  });
  for (const [k, v] of Object.entries(matchResult.matchUseCounts || {})) {
    acc.matchUseCounts[k] = (acc.matchUseCounts[k] || 0) + v;
  }
}

let stopFlag = false;

/**
 * Core simulation loop for one set of settings.
 * Used by both runSimulation (main) and runSensitivity (sweep).
 *
 * settings.seed      – integer seed, or null/'' for a random seed.
 * settings.matchingMode – 'ilp' uses performMatchingILP; anything else uses performMatching.
 * settings.kPairCycles  – thresholds for the Alternative policy.
 */
function runSimulation(settings) {
  stopFlag = false;
  const { types, arrivalRates, utilityMatrix, departureProbs, departurePenalties,
          warmupRounds, simRounds, numRepetitions, kPairCycles,
          selfMatchEnabled, kSelf, maxCycleLength, matchingMode } = settings;

  // Use a user-supplied seed for full reproducibility, or a random one.
  const masterSeed = (settings.seed != null && settings.seed !== '')
    ? ((+settings.seed) >>> 0)
    : ((Date.now() ^ (Math.random() * 0xFFFFFFFF | 0)) >>> 0);
  const masterRng = mulberry32(masterSeed);

  const matches = generateMatches(types, utilityMatrix, maxCycleLength || 3, selfMatchEnabled);

  // All pair keys (non-same-type), canonical order — must be stable so that
  // seedForKey(roundDropSeed, idx) maps to the same pair type every call.
  const pairKeys = [];
  for (const p of types) for (const d of types) if (p !== d) pairKeys.push(p + '_' + d);

  const totalRounds = warmupRounds + simRounds;
  const doMatch = (matchingMode === 'ilp') ? performMatchingILP : performMatching;

  for (let rep = 0; rep < numRepetitions; rep++) {
    if (stopFlag) return;

    // Per-rep seed: derive arrival and dropout seeds from a single rep seed so
    // that both policies always share identical arrivals and departure seeds.
    const repSeed = (masterRng() * 0x100000000) >>> 0;
    const repRng  = mulberry32(repSeed);
    const arrivalSeed  = (repRng() * 0x100000000) >>> 0;
    const dropoutSeed  = (repRng() * 0x100000000) >>> 0;
    const rngArrival       = mulberry32(arrivalSeed);
    const rngDropoutMaster = mulberry32(dropoutSeed);

    // Fresh state per repetition
    let gState = {}, aState = {};
    pairKeys.forEach(k => { gState[k] = 0; aState[k] = 0; });

    const gStats = initStats(types, pairKeys);
    const aStats = initStats(types, pairKeys);

    for (let round = 0; round < totalRounds; round++) {
      if (stopFlag) return;

      // 1. Arrivals — identical for both policies
      const roundArrivals = {};
      for (const key of pairKeys) {
        const arr = poisson(arrivalRates[key] || 0, rngArrival);
        roundArrivals[key] = arr;
        gState[key] = (gState[key] || 0) + arr;
        aState[key] = (aState[key] || 0) + arr;
      }

      // 2. Cycle matching
      const gMatch = doMatch(gState, matches, types, null);
      gState = gMatch.newState;
      const aMatch = doMatch(aState, matches, types, kPairCycles);
      aState = aMatch.newState;

      // 3. Self-matching (after cycles, before dropout)
      const gSelf = performSelfMatching(gState, types, utilityMatrix, selfMatchEnabled, null);
      gState = gSelf.newState;
      const aSelf = performSelfMatching(aState, types, utilityMatrix, selfMatchEnabled, kSelf);
      aState = aSelf.newState;

      // Snapshot the pre-dropout state (vulnerable to departure).
      const gVulnerable = Object.assign({}, gState);
      const aVulnerable = Object.assign({}, aState);

      // 4. Dropout — per-pair-type CRN.
      // One seed per round derived from rngDropoutMaster; within the round,
      // each pair type gets its own seed via seedForKey(roundDropSeed, idx).
      const roundDropSeed = (rngDropoutMaster() * 0x100000000) >>> 0;
      const { gResult: gDrop, aResult: aDrop } = applyDropoutCRN(
        gState, aState, types, departureProbs, departurePenalties, roundDropSeed, pairKeys);
      gState = gDrop.newState;
      aState = aDrop.newState;

      // Accumulate stats only after warm-up
      if (round >= warmupRounds) {
        addStats(gStats, mergeMatchResults(gMatch, gSelf, types), gDrop, types, pairKeys, gVulnerable, roundArrivals);
        addStats(aStats, mergeMatchResults(aMatch, aSelf, types), aDrop, types, pairKeys, aVulnerable, roundArrivals);
      }

      // Progress update every 5 rounds
      if (round % 5 === 0) {
        self.postMessage({ type: 'progress', rep, round, totalRounds });
      }
    }

    self.postMessage({ type: 'result', rep, greedy: gStats, alt: aStats });
  }

  self.postMessage({ type: 'complete' });
}

/**
 * Sensitivity-analysis sweep.
 *
 * Runs the simulation for a range of k_self values (0 … sweepMax, step sweepStep)
 * and reports per-type and per-pair averaged matched/dropped counts for both
 * the Greedy and Alternative policies.
 *
 * CRN: the same master seed is used for every sweep value so that differences
 * in the output are due solely to the k_self parameter, not to different random draws.
 *
 * sweepMode === 'single':
 *   Overrides k_self for sweepSelfKey only; all other kSelf thresholds are taken
 *   from sweepKSelfBase (= the current settings.kSelf).
 * sweepMode === 'all':
 *   Sets ALL kSelf thresholds to the sweep value simultaneously.
 *
 * Reports 'sensitivity_result' per sweep point and 'sensitivity_complete' when done.
 */
function runSensitivity(settings) {
  stopFlag = false;
  const { types, arrivalRates, utilityMatrix, departureProbs, departurePenalties,
          warmupRounds, simRounds, numRepetitions, kPairCycles,
          selfMatchEnabled, maxCycleLength, matchingMode,
          sweepMode, sweepSelfKey, sweepMax, sweepStep, sweepKSelfBase } = settings;

  const masterSeed = (settings.seed != null && settings.seed !== '')
    ? ((+settings.seed) >>> 0)
    : ((Date.now() ^ (Math.random() * 0xFFFFFFFF | 0)) >>> 0);

  const matches = generateMatches(types, utilityMatrix, maxCycleLength || 3, selfMatchEnabled);
  const pairKeys = [];
  for (const p of types) for (const d of types) if (p !== d) pairKeys.push(p + '_' + d);

  const totalRounds = warmupRounds + simRounds;
  const doMatch = (matchingMode === 'ilp') ? performMatchingILP : performMatching;

  const step   = Math.max(1, sweepStep || 1);
  const maxVal = Math.max(0, sweepMax  || 10);
  const sweepValues = [];
  for (let v = 0; v <= maxVal; v += step) sweepValues.push(v);

  for (let vi = 0; vi < sweepValues.length; vi++) {
    if (stopFlag) return;
    const kv = sweepValues[vi];

    // Build kSelf for this sweep value.
    let sSelf;
    if (sweepMode === 'all') {
      sSelf = {};
      for (const key of Object.keys(sweepKSelfBase || {})) sSelf[key] = kv;
    } else {
      sSelf = JSON.parse(JSON.stringify(sweepKSelfBase || {}));
      if (sweepSelfKey) sSelf[sweepSelfKey] = kv;
    }

    // CRN: re-create the RNG from the same masterSeed for every sweep value.
    // This ensures the only source of variation is the k_self parameter.
    const crnRng = mulberry32(masterSeed);

    // Per-type / per-pair accumulators (summed across reps, then averaged at the end).
    const gMatchedType = {}, gDroppedType = {}, aMatchedType = {}, aDroppedType = {};
    const gMatchedPair = {}, gDroppedPair = {}, aMatchedPair = {}, aDroppedPair = {};
    types.forEach(t => { gMatchedType[t] = 0; gDroppedType[t] = 0; aMatchedType[t] = 0; aDroppedType[t] = 0; });
    pairKeys.forEach(k => { gMatchedPair[k] = 0; gDroppedPair[k] = 0; aMatchedPair[k] = 0; aDroppedPair[k] = 0; });
    let nReps = 0;

    for (let rep = 0; rep < numRepetitions; rep++) {
      if (stopFlag) return;
      const repSeed = (crnRng() * 0x100000000) >>> 0;
      const repRng  = mulberry32(repSeed);
      const arrivalSeed = (repRng() * 0x100000000) >>> 0;
      const dropoutSeed = (repRng() * 0x100000000) >>> 0;
      const rngA  = mulberry32(arrivalSeed);
      const rngDM = mulberry32(dropoutSeed);

      let gS = {}, aS = {};
      pairKeys.forEach(k => { gS[k] = 0; aS[k] = 0; });
      const gStats = initStats(types, pairKeys);
      const aStats = initStats(types, pairKeys);

      for (let round = 0; round < totalRounds; round++) {
        if (stopFlag) return;
        for (const key of pairKeys) {
          const arr = poisson(arrivalRates[key] || 0, rngA);
          gS[key] = (gS[key] || 0) + arr;
          aS[key] = (aS[key] || 0) + arr;
        }
        const gM = doMatch(gS, matches, types, null);          gS = gM.newState;
        const aM = doMatch(aS, matches, types, kPairCycles);   aS = aM.newState;
        const gSM = performSelfMatching(gS, types, utilityMatrix, selfMatchEnabled, null);   gS = gSM.newState;
        const aSM = performSelfMatching(aS, types, utilityMatrix, selfMatchEnabled, sSelf); aS = aSM.newState;
        const gV = Object.assign({}, gS), aV = Object.assign({}, aS);
        const rds = (rngDM() * 0x100000000) >>> 0;
        const { gResult: gD, aResult: aD } = applyDropoutCRN(
          gS, aS, types, departureProbs, departurePenalties, rds, pairKeys);
        gS = gD.newState; aS = aD.newState;
        if (round >= warmupRounds) {
          addStats(gStats, mergeMatchResults(gM, gSM, types), gD, types, pairKeys, gV);
          addStats(aStats, mergeMatchResults(aM, aSM, types), aD, types, pairKeys, aV);
        }
      }

      // Accumulate raw totals across repetitions
      types.forEach(t => {
        gMatchedType[t] += gStats.matchedCounts[t] || 0;
        gDroppedType[t] += gStats.droppedCounts[t] || 0;
        aMatchedType[t] += aStats.matchedCounts[t] || 0;
        aDroppedType[t] += aStats.droppedCounts[t] || 0;
      });
      pairKeys.forEach(k => {
        gMatchedPair[k] += gStats.matchedCountsPair[k] || 0;
        gDroppedPair[k] += gStats.droppedCountsPair[k] || 0;
        aMatchedPair[k] += aStats.matchedCountsPair[k] || 0;
        aDroppedPair[k] += aStats.droppedCountsPair[k] || 0;
      });
      nReps++;
    }

    // Divide by number of reps to get per-rep averages
    const avgObj = (obj, n) => {
      const r = {};
      for (const [k, v] of Object.entries(obj)) r[k] = n > 0 ? v / n : 0;
      return r;
    };

    self.postMessage({
      type: 'sensitivity_result',
      sweepValue: kv,
      sweepIndex: vi,
      totalSweepValues: sweepValues.length,
      greedyData: {
        matchedByType: avgObj(gMatchedType, nReps),
        droppedByType: avgObj(gDroppedType, nReps),
        matchedByPair: avgObj(gMatchedPair, nReps),
        droppedByPair: avgObj(gDroppedPair, nReps),
      },
      altData: {
        matchedByType: avgObj(aMatchedType, nReps),
        droppedByType: avgObj(aDroppedType, nReps),
        matchedByPair: avgObj(aMatchedPair, nReps),
        droppedByPair: avgObj(aDroppedPair, nReps),
      },
    });
  }

  self.postMessage({ type: 'sensitivity_complete' });
}

self.onmessage = function (e) {
  if (e.data.type === 'start') {
    try { runSimulation(e.data.settings); }
    catch (err) { self.postMessage({ type: 'error', message: err.message }); }
  } else if (e.data.type === 'sensitivity_start') {
    try { runSensitivity(e.data.settings); }
    catch (err) { self.postMessage({ type: 'error', message: err.message }); }
  } else if (e.data.type === 'stop') {
    stopFlag = true;
  }
};

