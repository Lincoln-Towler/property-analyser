// Pure view-model helpers for the BTC page (no server-only import, so they
// are unit-testable). Signal thresholds mirror get_btc_signal() in Supabase.

import type { BtcContextFlag, BtcFlagChange, BtcKeyLevel, BtcLogEntry } from './btc';
import { adelaideDay, fmtDayMonth, fmtSigned, fmtUsd, sentenceCase } from './format';
import type { Tone } from './theme';

/** get_btc_signal() caps the flags' combined effect at ±this many points
 *  (migration 0010). Keep in step with the SQL and btc_build_request.js. */
export const BTC_MODIFIER_CAP = 2;

/** The band that sets the score changes only once the price is this far past a
 *  level (2.5%), so a small move across a level can't flip the signal back and
 *  forth. Mirrors btc_band_for_price() (migration 0019); keep the two in step. */
export const BTC_BAND_BUFFER = 0.025;

/** The level of the band that set a reading's score, at today's figure. It's found
 *  by id because the levels move with the 200-week average. Null = below every level. */
export function heldLevel(levels: BtcKeyLevel[], reading: Pick<BtcLogEntry, 'band_id' | 'band_level'>): number | null {
  return levels.find((l) => l.id === reading.band_id)?.level_usd ?? reading.band_level;
}

/** The nearest levels either side of a price, as get_btc_signal() finds them. */
export function nearestLevels(levels: BtcKeyLevel[], price: number): { support: number | null; resistance: number | null } {
  const ascending = levels.map((l) => l.level_usd).sort((a, b) => a - b);
  return { support: ascending.filter((l) => l <= price).pop() ?? null, resistance: ascending.find((l) => l > price) ?? null };
}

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

/** The signals and the score each one starts at, highest first. */
export const BTC_SIGNALS: ReadonlyArray<{ from: number; signal: string }> = [
  { from: 9, signal: 'MAX BUY' },
  { from: 7.5, signal: 'STRONG BUY' },
  { from: 6, signal: 'BUY' },
  { from: 5, signal: 'LIGHT BUY' },
  { from: 4, signal: 'HOLD' },
  { from: 2.5, signal: 'CAUTION / REDUCE' },
  { from: 1, signal: 'SELL / TAKE PROFIT' },
];

/** Same bands as get_btc_signal(): score → signal text. */
export function btcSignalForScore(score: number): string {
  return (BTC_SIGNALS.find((s) => score >= s.from) ?? BTC_SIGNALS[BTC_SIGNALS.length - 1]).signal;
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

export type LadderRow =
  | { kind: 'level'; value: number; level: BtcKeyLevel; distancePct: number }
  | { kind: 'price'; value: number }
  | { kind: 'realized'; value: number; distancePct: number };

/** Key levels high → low, with the price and the realized price (shown, but not a
 *  level) slotted in where they sit. On a tie the price goes first, then the realized price. */
export function buildLadder(levels: BtcKeyLevel[], price: number, realized: number | null = null): LadderRow[] {
  const distance = (value: number) => Math.round(((value - price) / price) * 1000) / 10;
  const rows: LadderRow[] = [
    { kind: 'price', value: price },
    ...(realized === null ? [] : [{ kind: 'realized' as const, value: realized, distancePct: distance(realized) }]),
    ...levels.map((level) => ({ kind: 'level' as const, value: level.level_usd, level, distancePct: distance(level.level_usd) })),
  ];
  return rows.sort((a, b) => b.value - a.value);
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

/** A video's stance as a colour: red bearish, green bullish, grey otherwise. */
export function stanceTone(stance: string): Tone {
  return stance === 'bearish' ? 'danger' : stance === 'bullish' ? 'go' : 'steel';
}

export const CATEGORY_LABEL: Record<string, string> = {
  MACRO: 'Macro',
  ON_CHAIN: 'On-chain',
  CYCLE: 'Cycle',
  OTHER: 'Other',
};

const SIGNAL_TONES: Record<string, Tone> = {
  SELL: 'danger',
  CAUTION: 'reduce',
  HOLD: 'caution',
  'LIGHT BUY': 'light-buy',
  BUY: 'buy',
  'STRONG BUY': 'go',
  'MAX BUY': 'max-buy',
  'AGGRESSIVE BUY': 'max-buy',
};

/** The signal's colour. Accepts both the stored level labels ('LIGHT_BUY') and
 *  get_btc_signal() text ('CAUTION / REDUCE'). A name it doesn't know stays grey. */
export function signalTone(signal: string): Tone {
  return SIGNAL_TONES[signal.replace(/_/g, ' ').split(' / ')[0]] ?? 'steel';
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
  tone: Tone;
}

/**
 * Every band of the ladder with what it scores at today's flags, for colouring the
 * chart. Below the lowest level the deepest band's score applies, and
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
    return { from, to, score, signal, tone: signalTone(signal) };
  };
  return [zone(asc[0], null, asc[0].level_usd), ...asc.map((l, i) => zone(l, l.level_usd, asc[i + 1]?.level_usd ?? null))];
}

/** Neighbouring bands that give the same signal, joined: what the chart's price
 *  line and its ladder show, lowest first. */
export function signalSteps(zones: LevelZone[]): Array<{ from: number | null; to: number | null; tone: Tone; label: string }> {
  const steps: Array<{ from: number | null; to: number | null; tone: Tone; label: string }> = [];
  for (const z of zones) {
    const last = steps[steps.length - 1];
    if (last?.tone === z.tone) last.to = z.to;
    else steps.push({ from: z.from, to: z.to, tone: z.tone, label: signalName(z.signal) });
  }
  return steps;
}

/** Where the price sits in the range its band holds in, from 0 to 1. Null at
 *  either end of the ladder, where the range has no far edge. */
export function holdPosition(moves: BandMoves, price: number): number | null {
  const { downBelow, upAt } = moves;
  if (downBelow === null || upAt === null) return null;
  return Math.max(0, Math.min(1, (price - downBelow) / (upAt - downBelow)));
}

/** A score's place on the signal's own 1 to 10 scale, as a percentage. */
export function scorePosition(score: number): number {
  return Math.round(((Math.min(10, Math.max(1, score)) - 1) / 9) * 1000) / 10;
}

/** A stored name as the page writes it: 'Extreme Value Zone' → 'Extreme value
 *  zone', and '200W MA — core zone' → '200W MA, core zone'. A part with anything
 *  but plain capitalised words in it keeps its capitals, as they may be names. */
export function tidyLabel(label: string): string {
  return label
    .split(' — ')
    .map((part) => (/^([A-Z][a-z]+)( [A-Z][a-z]+)+$/.test(part) ? sentenceCase(part) : part))
    .join(', ');
}

const round1 = (v: number) => Math.round(v * 10) / 10;

export interface BuildStep {
  key: string;
  label: string;
  from: number;
  to: number;
}

/**
 * How a reading's score was reached from its band's: each group of flags in turn,
 * then the cap when it cut them. When the flags have changed since the reading,
 * today's groups no longer add up to it, so the flags are one step.
 */
export function signalBuild(base: number, modifier: number, score: number, groups: readonly FlagGroup[]): BuildStep[] {
  const steps: BuildStep[] = [];
  let at = base;
  const add = (key: string, label: string, by: number) => {
    const to = round1(at + by);
    if (to !== at) steps.push({ key, label, from: at, to });
    at = to;
  };
  const total = round1(groups.reduce((sum, g) => sum + g.net, 0));
  if (capModifiers(total) === modifier) {
    for (const g of groups) add(g.category, `${CATEGORY_LABEL[g.category] ?? g.category} flags`, g.net);
    add('cap', 'Limit on flags', modifier - total);
  } else {
    add('flags', 'Flags', modifier);
  }
  add('scale', 'End of the scale', score - at);
  return steps;
}

/** What the flags did to a reading, in a sentence. */
export function flagsSentence(modifier: number): string {
  if (modifier === 0) return 'The flags cancel out.';
  const most = Math.abs(modifier) === BTC_MODIFIER_CAP ? ', the most they can' : '';
  return `The flags ${modifier < 0 ? 'take off' : 'add'} ${Math.abs(modifier).toFixed(1)}${most}.`;
}

/**
 * Things worth knowing about today's reading, when there are any: a price that's
 * out of date, flags that have changed since it, a price that no longer matters,
 * and the cue to plan a selling side (Lincoln's decision, December 2026: buy and
 * hold until then).
 */
export function signalNotes({
  latest,
  levels,
  flagTotal,
  average,
  now,
}: {
  latest: BtcLogEntry;
  levels: BtcKeyLevel[];
  /** The active flags' sum, before the cap. */
  flagTotal: number;
  /** The 200-week average the levels are set from. */
  average: number | null;
  now: Date;
}): string[] {
  const notes: string[] = [];
  // Readings come once a morning, so yesterday's is normal until today's arrives.
  const days = (Date.parse(adelaideDay(now.toISOString())) - Date.parse(adelaideDay(latest.logged_at))) / 86_400_000;
  if (days >= 2) notes.push(`This price is from ${fmtDayMonth(latest.logged_at)}. No reading has arrived since.`);
  const counted = capModifiers(flagTotal);
  if (latest.base_score !== null && latest.modifier_total !== null && latest.modifier_total !== counted) {
    const next = effectiveScore(latest.base_score, flagTotal);
    const net = `They now add up to ${fmtSigned(flagTotal)}${flagTotal === counted ? '' : `, which counts as ${fmtSigned(counted)}`}`;
    notes.push(`Flags have changed since this reading. ${net}, so the next one at this price would score ${next.toFixed(1)}, ${signalName(btcSignalForScore(next))}.`);
  }
  const everywhere = signalAtEveryPrice(levels, flagTotal);
  if (everywhere) {
    notes.push(`With the flags counting as ${fmtSigned(counted)}, the signal is ${signalName(everywhere)} at every price.`);
  }
  if (average !== null && latest.price_usd > average) {
    notes.push(
      `Bitcoin is back above its 200-week average, ${fmtUsd(average)}. These levels were set for buying in a downturn and have no plan for selling, so it’s time to design one.`,
    );
  }
  return notes;
}
