// Pure view-model helpers for the BTC page (no server-only import, so they
// are unit-testable). Signal thresholds mirror get_btc_signal() in Supabase.

import type { BtcContextFlag, BtcFlagChange, BtcKeyLevel } from './btc';
import type { BtcIndicatorKey } from './btc-indicators';
import { fmtUsd, sentenceCase } from './format';
import { STATUS_HEX } from './theme';

/** get_btc_signal() caps the flags' combined effect at ±this many points
 *  (migration 0010). Keep in step with the SQL and btc_build_request.js. */
export const BTC_MODIFIER_CAP = 2;

/** The band that sets the score changes only once the price is this far past a
 *  level (2.5%), so a small move across a level can't flip the signal back and
 *  forth. Mirrors btc_band_for_price() (migration 0019); keep the two in step. */
export const BTC_BAND_BUFFER = 0.025;

export interface BandMoves {
  /** The band's own level, and the next level up. Null below every level / at the top. */
  floor: number | null;
  ceiling: number | null;
  /** The band drops once the price is below this, and rises once it reaches upAt. */
  downBelow: number | null;
  upAt: number | null;
}

/**
 * The band that set the score (`bandLevel`, null = below every level), and the
 * prices that would move it. Same rule as btc_band_for_price(): down once the
 * price is 2.5% under the band's level, up once it's 2.5% over the next level.
 */
export function bandMoves(levels: BtcKeyLevel[], bandLevel: number | null): BandMoves {
  const ascending = [...new Set(levels.map((l) => l.level_usd))].sort((a, b) => a - b);
  // A level that has since moved maps to the band it now sits in, as in the SQL
  const floor = bandLevel === null ? null : (ascending.filter((l) => l <= bandLevel).pop() ?? null);
  const ceiling = ascending.find((l) => floor === null || l > floor) ?? null;
  return {
    floor,
    ceiling,
    downBelow: floor === null ? null : Math.round(floor * (1 - BTC_BAND_BUFFER)),
    upAt: ceiling === null ? null : Math.round(ceiling * (1 + BTC_BAND_BUFFER)),
  };
}

/** The price range the band holds in, after the word 'Holds': '$43,875–$51,250', or 'above $48,750' / 'below $43,050' at either end of the ladder. */
export function bandHoldText(moves: BandMoves): string | null {
  const { downBelow, upAt } = moves;
  if (downBelow !== null && upAt !== null) return `${fmtUsd(downBelow)}–${fmtUsd(upAt)}`;
  if (downBelow !== null) return `above ${fmtUsd(downBelow)}`;
  if (upAt !== null) return `below ${fmtUsd(upAt)}`;
  return null;
}

/** Warn when a level named after a moving indicator is more than this % away from it. */
export const BTC_DRIFT_WARN_PCT = 5;

/** Indicators a level is checked against. Only the 200-week average, which every
 *  source works out the same way. Realized price can differ by source: Coin Metrics
 *  matched Cowen's ~$54K from April to mid-November 2026, then read $51.4K on 9 Dec
 *  while he still quoted ~$54K. A gap there doesn't prove a level is stale. */
const DRIFT_CHECKED: BtcIndicatorKey[] = ['200w_avg'];

/** A level named after a moving indicator, against the live value: how far the
 *  indicator now sits from the level, in % of the level. */
export function levelDrift(
  level: BtcKeyLevel,
  live: Record<BtcIndicatorKey, number | null> | null,
): { key: BtcIndicatorKey; live: number; pct: number } | null {
  if (!level.tracks || !DRIFT_CHECKED.includes(level.tracks) || !live) return null;
  const value = live[level.tracks];
  if (value == null) return null;
  return { key: level.tracks, live: value, pct: Math.round(((value - level.level_usd) / level.level_usd) * 1000) / 10 };
}

/** Limit on active flags, enforced by apply_btc_flag_suggestion(): when the
 *  list is full, the flag that's gone longest without a refresh retires. */
export const BTC_MAX_ACTIVE_FLAGS = 20;

/** The flags' total as the score uses it: capped at ±BTC_MODIFIER_CAP. */
export function capModifiers(raw: number): number {
  return Math.round(Math.max(-BTC_MODIFIER_CAP, Math.min(BTC_MODIFIER_CAP, raw)) * 10) / 10;
}

/** Score a band produces with a given (raw) flag total — base + capped flags, clamped 1–10. */
export function effectiveScore(baseScore: number, rawModifier: number): number {
  return Math.max(1, Math.min(10, Math.round((baseScore + capModifiers(rawModifier)) * 10) / 10));
}

/** Same bands as get_btc_signal(): score → signal text. */
export function btcSignalForScore(score: number): string {
  if (score >= 9) return 'MAX BUY';
  if (score >= 7.5) return 'STRONG BUY';
  if (score >= 6) return 'BUY';
  if (score >= 5) return 'LIGHT BUY';
  if (score >= 4) return 'HOLD';
  if (score >= 2.5) return 'CAUTION / REDUCE';
  return 'SELL / TAKE PROFIT';
}

/**
 * The best score any price could produce with today's flags: the highest
 * band base plus the capped flag total, clamped 1–10 like get_btc_signal().
 * When this is still a sell, price no longer matters — the flags decide.
 */
export function scoreCeiling(levels: BtcKeyLevel[], rawModifier: number): { score: number; signal: string } | null {
  if (!levels.length) return null;
  const score = effectiveScore(Math.max(...levels.map((l) => l.base_score)), rawModifier);
  return { score, signal: btcSignalForScore(score) };
}

/**
 * The signal every price gives with today's flags, when the highest and lowest
 * band scores both land on it, so the flags decide and the price doesn't. Null
 * while the price still matters. (Matching the best possible signal isn't enough:
 * at Strong buy the price can still rise into Caution.)
 */
export function signalAtEveryPrice(levels: BtcKeyLevel[], rawModifier: number): string | null {
  if (!levels.length) return null;
  const bases = levels.map((l) => l.base_score);
  const best = btcSignalForScore(effectiveScore(Math.max(...bases), rawModifier));
  const worst = btcSignalForScore(effectiveScore(Math.min(...bases), rawModifier));
  return best === worst ? best : null;
}

export interface FlagGroup {
  category: string;
  flags: BtcContextFlag[];
  net: number;
  bearishCount: number;
  bullishCount: number;
  bearishSum: number;
  bullishSum: number;
}

const CATEGORY_ORDER = ['MACRO', 'ON_CHAIN', 'CYCLE'];

/** Active flags grouped by category, most negative modifier first. */
export function groupFlags(flags: BtcContextFlag[]): FlagGroup[] {
  const groups = new Map<string, BtcContextFlag[]>();
  for (const f of flags.filter((x) => x.is_active)) {
    const key = f.category ?? 'OTHER';
    groups.set(key, [...(groups.get(key) ?? []), f]);
  }
  const rank = (c: string) => (CATEGORY_ORDER.includes(c) ? CATEGORY_ORDER.indexOf(c) : CATEGORY_ORDER.length);
  return [...groups.entries()]
    .sort(([a], [b]) => rank(a) - rank(b) || a.localeCompare(b))
    .map(([category, list]) => {
      const sorted = [...list].sort((a, b) => a.score_modifier - b.score_modifier);
      const bearish = sorted.filter((f) => f.score_modifier < 0);
      const bullish = sorted.filter((f) => f.score_modifier > 0);
      const sum = (xs: BtcContextFlag[]) => Math.round(xs.reduce((s, f) => s + f.score_modifier, 0) * 10) / 10;
      return {
        category,
        flags: sorted,
        net: sum(sorted),
        bearishCount: bearish.length,
        bullishCount: bullish.length,
        bearishSum: sum(bearish),
        bullishSum: sum(bullish),
      };
    });
}

/** A live indicator shown among the key levels (display only, not a band). */
export interface LadderMarker {
  key: BtcIndicatorKey;
  label: string;
  value: number;
}

export type LadderRow =
  | { kind: 'level'; level: BtcKeyLevel; distancePct: number | null; isCurrentBand: boolean }
  | { kind: 'price'; price: number }
  | { kind: 'marker'; marker: LadderMarker; distancePct: number | null };

/** Key levels high → low, with the current price and any live markers slotted
 *  in where they sit. On a tie the price goes first, then markers, then the level. */
export function buildLadder(
  levels: BtcKeyLevel[],
  price: number | null,
  currentBand: string | null,
  markers: LadderMarker[] = [],
): LadderRow[] {
  const distance = (value: number) => (price ? Math.round(((value - price) / price) * 1000) / 10 : null);
  const rows: Array<{ value: number; rank: number; row: LadderRow }> = [
    ...levels.map((level) => ({
      value: level.level_usd,
      rank: 2,
      row: {
        kind: 'level' as const,
        level,
        distancePct: distance(level.level_usd),
        isCurrentBand: currentBand !== null && level.label === currentBand,
      },
    })),
    ...markers.map((marker) => ({ value: marker.value, rank: 1, row: { kind: 'marker' as const, marker, distancePct: distance(marker.value) } })),
    ...(price === null ? [] : [{ value: price, rank: 0, row: { kind: 'price' as const, price } }]),
  ];
  return rows.sort((a, b) => b.value - a.value || a.rank - b.rank).map((r) => r.row);
}

export const CHANGE_LABEL: Record<string, string> = {
  add: 'Added',
  update: 'Updated',
  retire: 'Retired',
};

/** A logged change's readable name: its own label, else the flag's, else its key. */
export function changeName(change: BtcFlagChange, flags: BtcContextFlag[]): string {
  return (
    change.flag_label ??
    flags.find((f) => f.flag_key === change.flag_key)?.flag_label ??
    change.flag_key.replace(/_/g, ' ')
  );
}

/** A video's stance as coloured text: red bearish, green bullish, grey otherwise. */
export function stanceClass(stance: string): string {
  switch (stance) {
    case 'bearish':
      return 'text-danger';
    case 'bullish':
      return 'text-go';
    default:
      return 'text-secondary';
  }
}

export const CATEGORY_LABEL: Record<string, string> = {
  MACRO: 'Macro',
  ON_CHAIN: 'On-chain',
  CYCLE: 'Cycle',
  OTHER: 'Other',
};

// Each signal's colour, as a solid fill (with ink on it), as a bar in a graphic,
// as text, and as hex for charts. Spelled out in full so Tailwind generates every class.
const SIGNAL_TONES: Record<string, { fill: string; bar: string; text: string; hex: string }> = {
  SELL: { fill: 'bg-danger text-ink', bar: 'bg-danger', text: 'text-danger', hex: STATUS_HEX.danger },
  CAUTION: { fill: 'bg-reduce text-ink', bar: 'bg-reduce', text: 'text-reduce', hex: STATUS_HEX.reduce },
  HOLD: { fill: 'bg-caution text-ink', bar: 'bg-caution', text: 'text-caution', hex: STATUS_HEX.caution },
  'LIGHT BUY': { fill: 'bg-light-buy text-ink', bar: 'bg-light-buy', text: 'text-light-buy', hex: STATUS_HEX['light-buy'] },
  BUY: { fill: 'bg-buy text-ink', bar: 'bg-buy', text: 'text-buy', hex: STATUS_HEX.buy },
  'STRONG BUY': { fill: 'bg-go text-ink', bar: 'bg-go', text: 'text-go', hex: STATUS_HEX.go },
};
const MAX_BUY_TONE = { fill: 'bg-max-buy text-ink', bar: 'bg-max-buy', text: 'text-max-buy', hex: STATUS_HEX['max-buy'] };

/** Accepts both the stored level labels ('LIGHT_BUY') and get_btc_signal() text ('CAUTION / REDUCE'). */
function signalTone(signal: string) {
  return SIGNAL_TONES[signal.replace(/_/g, ' ').split(' / ')[0]] ?? MAX_BUY_TONE;
}

/** Solid fill and ink. Only the page's one verdict uses this (web/DESIGN.md). */
export function levelSignalClass(signal: string): string {
  return signalTone(signal).fill;
}

/** The signal's colour as text, for everything that isn't the verdict. */
export function signalTextClass(signal: string): string {
  return signalTone(signal).text;
}

/** The signal's colour as hex, for chart marks. */
export function signalHex(signal: string): string {
  return signalTone(signal).hex;
}

/** The signal's colour as a bar's background: a mark inside a graphic, never a block with text on it. */
export function signalBarClass(signal: string): string {
  return signalTone(signal).bar;
}

/** A score or modifier with its sign and one decimal: '+0.5', '−1.8', '0.0'. */
export function signed(n: number): string {
  return `${n > 0 ? '+' : n < 0 ? '−' : ''}${Math.abs(n).toFixed(1)}`;
}

/** Red when flags take points off, green when they add them. */
export function modifierTone(n: number): string {
  return n < 0 ? 'text-danger' : n > 0 ? 'text-go' : 'text-tertiary';
}

/**
 * How far to shift a label (a translateX percent of its own width) that sits
 * over a mark `pos` percent across a bar: centred (−50) in the middle, easing
 * to 0 at the left end and −100 at the right, so it never hangs off the bar.
 */
export function edgeShift(pos: number): number {
  if (pos < 10) return -5 * Math.max(0, pos);
  if (pos > 90) return -50 - 5 * (Math.min(100, pos) - 90);
  return -50;
}

/** The signal's short name: 'CAUTION / REDUCE' → 'Caution', 'STRONG_BUY' → 'Strong buy'. */
export function signalName(signal: string): string {
  return sentenceCase(signal.replace(/_/g, ' ').split(' / ')[0]);
}

export interface LevelZone {
  /** Where the band starts; null for the stretch below the lowest level. */
  from: number | null;
  /** The next level up, where the band ends; null above the top level. */
  to: number | null;
  /** What a price in this band scores with today's flags, and that score's signal and colour. */
  score: number;
  signal: string;
  color: string;
}

/**
 * Every band of the ladder with what it scores at today's flags, for the chart's
 * background tints. Below the lowest level the deepest band's score applies, and
 * above the top level the top band's, as in get_btc_signal().
 */
export function levelZones(levels: BtcKeyLevel[], rawModifier: number): LevelZone[] {
  const byLevel = new Map<number, BtcKeyLevel>();
  for (const l of levels) if (!byLevel.has(l.level_usd)) byLevel.set(l.level_usd, l);
  const asc = [...byLevel.values()].sort((a, b) => a.level_usd - b.level_usd);
  if (!asc.length) return [];
  const zone = (level: BtcKeyLevel, from: number | null, to: number | null): LevelZone => {
    const score = effectiveScore(level.base_score, rawModifier);
    const signal = btcSignalForScore(score);
    return { from, to, score, signal, color: signalHex(signal) };
  };
  return [zone(asc[0], null, asc[0].level_usd), ...asc.map((l, i) => zone(l, l.level_usd, asc[i + 1]?.level_usd ?? null))];
}

/**
 * Spreads labels so none overlaps: each ends up at least `gap` px from its
 * neighbours, in the same order, and as close to its own spot as that allows (a
 * crowd centres on the middle of its labels), within [min, max]. `ys` are pixel
 * positions down the chart; the result lines up with them.
 */
export function spreadLabels(ys: number[], gap: number, min: number, max: number): number[] {
  const order = ys.map((y, i) => ({ y, i })).sort((a, b) => a.y - b.y || a.i - b.i);
  type Cluster = { items: typeof order; top: number };
  const place = (c: Cluster) => {
    const span = (c.items.length - 1) * gap;
    const mean = c.items.reduce((s, o) => s + o.y, 0) / c.items.length;
    c.top = Math.max(min, Math.min(mean - span / 2, max - span));
  };
  const clusters: Cluster[] = order.map((o) => ({ items: [o], top: o.y }));
  clusters.forEach(place);
  for (let k = 1; k < clusters.length; ) {
    const prev = clusters[k - 1];
    if (prev.top + prev.items.length * gap > clusters[k].top + 1e-9) {
      prev.items.push(...clusters[k].items);
      clusters.splice(k, 1);
      place(prev);
      k = Math.max(1, k - 1); // the grown crowd may now reach the one above it
    } else {
      k++;
    }
  }
  const out = new Array<number>(ys.length);
  for (const c of clusters) c.items.forEach((o, j) => (out[o.i] = c.top + j * gap));
  return out;
}

export interface BandBarLayout {
  /** Percent positions across the bar, 0 at the left: the range the band holds in,
   *  the band itself, and the price. */
  hold: [number, number];
  band: [number, number];
  price: number;
}

/**
 * The bar in "Why" that shows where the price sits in the band that set the
 * score, inside the wider range the band holds in (the buffer either side). Null
 * when the price is below every level. At the top of the ladder, with no level
 * above, the band runs off the right-hand end.
 */
export function bandBarLayout(moves: BandMoves, price: number): BandBarLayout | null {
  const { floor, ceiling, downBelow, upAt } = moves;
  if (floor === null || downBelow === null) return null;
  const lowEnd = Math.min(downBelow, price);
  const highEnd = Math.max(upAt ?? Math.max(floor, price) * 1.08, price);
  const pad = (highEnd - lowEnd) * 0.08;
  const lo = lowEnd - pad;
  const hi = highEnd + pad;
  const pct = (v: number) => Math.round(((v - lo) / (hi - lo)) * 1000) / 10;
  return {
    hold: [pct(downBelow), upAt === null ? 100 : pct(upAt)],
    band: [pct(floor), ceiling === null ? 100 : pct(ceiling)],
    price: pct(price),
  };
}

export interface ScoreBarLayout {
  /** Percent positions on the 1–10 scale. */
  score: number;
  base: number;
  /** The stretch the flags moved the score, lower end first; null when they didn't. */
  flags: [number, number] | null;
  /** True when the flags took points off. */
  flagsDown: boolean;
}

/** The bar in "Why" that shows the band score, what the flags did to it, and the score. */
export function scoreBarLayout(base: number, score: number): ScoreBarLayout {
  const pos = (s: number) => Math.round(((Math.min(10, Math.max(1, s)) - 1) / 9) * 1000) / 10;
  const b = pos(base);
  const s = pos(score);
  return { score: s, base: b, flags: b === s ? null : [Math.min(b, s), Math.max(b, s)], flagsDown: s < b };
}
