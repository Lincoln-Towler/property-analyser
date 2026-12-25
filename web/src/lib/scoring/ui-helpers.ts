// What the site says about a reading, worked out from the config thresholds:
// its target, its warning level and its status, in plain words.

import type { IndicatorConfig } from './config';
import { classifyIndicator } from './commentary';
import { sentenceCase, stripLeadingEmoji } from '../format';
import { SIDE_STATUS, STATUS_META, type StatusKind, type Tone } from '../theme';

const amount = (v: number, unit: string) => `${v.toLocaleString('en-AU', { maximumFractionDigits: 2 })}${unit}`;

/** The target in words: "under 2%", "2.5–4%", "240,000 or more". */
export function indicatorTargetText(config: IndicatorConfig): string | null {
  const band = targetBand(config);
  if (!band) return null;
  const [lo, hi] = band;
  if (lo !== null && hi !== null) return `${amount(lo, '')}–${amount(hi, config.unit)}`;
  return lo !== null ? `${amount(lo, config.unit)} or more` : `under ${amount(hi!, config.unit)}`;
}

/** The target zone as numbers, for shading on charts. A null bound means the zone
 *  is open-ended on that side. */
export function targetBand(config: IndicatorConfig): [number | null, number | null] | null {
  if (config.impact === 'inverse') {
    if (config.optimal_below !== undefined) return [null, config.optimal_below];
    if (config.healthy_below !== undefined) return [null, config.healthy_below];
    if (config.optimal_max !== undefined && config.optimal_min !== undefined)
      return [config.optimal_min, config.optimal_max];
  } else if (config.impact === 'direct') {
    if (config.optimal_above !== undefined) return [config.optimal_above, null];
    if (config.healthy_above !== undefined) return [config.healthy_above, null];
    if (config.healthy_range !== undefined) return [config.healthy_range[0], config.healthy_range[1]];
  }
  return null;
}

export interface WarningLine {
  value: number;
  /** What the config calls it: Warning, Oversupply, Danger, Weak, Deficit or Crisis. */
  name: string;
  /** "above 30%" or "below 55%". */
  words: string;
}

/** The first threshold where the indicator turns bad, named for what it actually
 *  is, so a line drawn at the 30% warning level never reads as the 25% target. */
export function warningLine(config: IndicatorConfig): WarningLine | null {
  const line = (value: number | undefined, name: string, side: 'above' | 'below') =>
    value === undefined ? null : { value, name, words: `${side} ${amount(value, config.unit)}` };
  if (config.impact === 'inverse') {
    return (
      line(config.warning_above, 'Warning', 'above') ??
      line(config.oversupply_above, 'Oversupply', 'above') ??
      line(config.danger_above, 'Danger', 'above')
    );
  }
  return (
    line(config.weak_below, 'Weak', 'below') ??
    line(config.deficit_below, 'Deficit', 'below') ??
    line(config.crisis_below, 'Crisis', 'below')
  );
}

export interface ReadingStatus {
  kind: StatusKind;
  label: string;
  tone: Tone;
}

/** A reading's status, from the engine's own classifier, so no two pages can
 *  disagree. The engine also marks a reading down when it's under its healthy
 *  range but not yet at the warning line, and that one says so. */
export function readingStatus(value: number, config: IndicatorConfig): ReadingStatus {
  const kind = SIDE_STATUS[classifyIndicator(value, config)[0]];
  const meta = STATUS_META[kind];
  const warn = warningLine(config);
  const short = kind === 'danger' && warn && (config.impact === 'inverse' ? value <= warn.value : value >= warn.value);
  return { kind, label: short ? 'Below target' : meta.label, tone: meta.tone };
}

const INDICATOR_LABELS: Record<string, string> = {
  interest_rate: 'Cash rate',
  household_debt_gdp: 'Household debt',
  rental_vacancy_rate: 'Rental vacancy',
  building_approvals: 'Building approvals',
  mortgage_stress_rate: 'Mortgage stress',
  unemployment_rate: 'Unemployment',
  auction_clearance_rate: 'Auction clearance',
  credit_growth: 'Credit growth',
  wage_growth: 'Wage growth',
  mortgage_arrears_rate: 'Mortgage arrears',
  dwelling_supply_deficit: 'Dwelling supply deficit',
  population_growth: 'Population growth',
};

/** Short sentence-case name for the UI. The config's display_name stays as it
 *  is, because the parity-tested commentary uses it. */
export function indicatorLabel(name: string): string {
  return INDICATOR_LABELS[name] ?? sentenceCase(name.replace(/_/g, ' '));
}

const INDICATOR_WORDS: Record<string, string> = {
  interest_rate: 'the cash rate',
  rental_vacancy_rate: 'vacancy',
  building_approvals: 'approvals',
  auction_clearance_rate: 'auctions',
  credit_growth: 'credit',
  wage_growth: 'wages',
};

/** What to call an indicator inside a sentence: 'the cash rate', 'vacancy'. */
export function indicatorWords(name: string): string {
  return INDICATOR_WORDS[name] ?? indicatorLabel(name).toLowerCase();
}

/** "Late cycle, year 18 of 18.6", from the same numbers the score uses. */
export function cycleCaption(multiplier: number | undefined, position: number | undefined): string | null {
  if (position === undefined) return null;
  const phase = multiplier === 0.9 ? 'Late cycle' : multiplier === 1.1 ? 'Early cycle' : multiplier === 1.05 ? 'Mid cycle' : 'Cycle';
  return `${phase}, year ${Math.floor(position)} of 18.6`;
}

/** An engine risk warning as calm text, with the status it carries. */
export function riskNotice(warning: string): { status: 'success' | 'warning' | 'danger'; text: string } {
  const text = sentenceCase(stripLeadingEmoji(warning));
  if (/^opportunity/i.test(text)) return { status: 'success', text };
  if (/^oversupply/i.test(text)) return { status: 'warning', text };
  return { status: 'danger', text };
}

/** The newest daily snapshot at least `days` before the latest one: where the
 *  meter's trail starts. Null when the history is shorter than that. */
export function scoreDaysAgo(
  rows: Array<{ score_date: string; final_score: number }>,
  days = 30,
): { score: number; date: string } | null {
  if (!rows.length) return null;
  const sorted = [...rows].sort((a, b) => a.score_date.localeCompare(b.score_date));
  const cutoff = Date.parse(sorted[sorted.length - 1].score_date) - days * 86_400_000;
  let found: { score_date: string; final_score: number } | null = null;
  for (const r of sorted) {
    if (Date.parse(r.score_date) > cutoff) break;
    found = r;
  }
  return found ? { score: Number(found.final_score), date: found.score_date } : null;
}
