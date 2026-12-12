// Pure view-model helpers for the BTC page (no server-only import, so they
// are unit-testable). Signal thresholds mirror get_btc_signal() in Supabase.

import type { BtcContextFlag, BtcFlagChange, BtcKeyLevel } from './btc';
import type { BtcIndicatorKey } from './btc-indicators';
import { fmtUsd } from './format';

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

/** The price range the band holds in: '$43,875–$51,250', or one side at either end of the ladder. */
export function bandHoldText(moves: BandMoves): string | null {
  const { downBelow, upAt } = moves;
  if (downBelow !== null && upAt !== null) return `${fmtUsd(downBelow)}–${fmtUsd(upAt)}`;
  if (downBelow !== null) return `Above ${fmtUsd(downBelow)}`;
  if (upAt !== null) return `Below ${fmtUsd(upAt)}`;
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

// Each signal's colour, as a solid fill (with ink on it) and as text. Spelled out
// in full so Tailwind generates every class.
const SIGNAL_TONES: Record<string, { fill: string; text: string }> = {
  SELL: { fill: 'bg-danger text-ink', text: 'text-danger' },
  CAUTION: { fill: 'bg-reduce text-ink', text: 'text-reduce' },
  HOLD: { fill: 'bg-caution text-ink', text: 'text-caution' },
  'LIGHT BUY': { fill: 'bg-light-buy text-ink', text: 'text-light-buy' },
  BUY: { fill: 'bg-buy text-ink', text: 'text-buy' },
  'STRONG BUY': { fill: 'bg-go text-ink', text: 'text-go' },
};
const MAX_BUY_TONE = { fill: 'bg-max-buy text-ink', text: 'text-max-buy' };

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
