// Why the market score moved, worked out from what each day's snapshot saved about
// itself (market_score_history.breakdown). Display only: it compares two days the
// engine has already scored, and changes neither. tests/score-moves.test.ts checks
// that the causes add up to the move.

import type { IndicatorScore } from './scoring/engine';
import { indicatorLabel, indicatorWords, riskNotice } from './scoring/ui-helpers';
import { showReading } from './indicator-view';
import { NOTHING, effectsOf, penaltiesOf, type MakeUp } from './score-build';
import { PLAUSIBLE_RANGES, looksMonthly } from './transforms';
import { sentenceCase } from './format';

export interface Scored {
  score: number;
  made: MakeUp;
}

export interface ScoredDay {
  date: string;
  score: number;
  /** Null for a day that was saved without it. */
  made: MakeUp | null;
}

export interface Cause {
  /** An indicator's key, or 'rule', 'cycle', 'limit' or 'rounding'. */
  key: string;
  name: string;
  /** Points it added to the score or took away, to one decimal place. */
  change: number;
  /** What happened to it: 'Up from 1.45% to 1.62%, with bigger swings'. */
  how: string;
}

/** A day the score changed. */
export interface Move {
  date: string;
  from: number;
  to: number;
  /** Biggest first. Empty when either day was saved without its make-up. */
  causes: Cause[];
}

const total = (points: Record<string, number>) => Object.values(points).reduce((sum, p) => sum + p, 0);

function faulty(key: string, { value }: IndicatorScore): boolean {
  const range = PLAUSIBLE_RANGES[key];
  return !!range && (value < range[0] || value > range[1]);
}

/** Approvals were scored from the raw monthly count until August 2026, and as a
 *  yearly rate since. Comparing the two would show a building boom. */
const monthly = (key: string, { value }: IndicatorScore) => key === 'building_approvals' && looksMonthly([{ date: '', value }]);

function readingChange(key: string, was: IndicatorScore, is: IndicatorScore): string {
  const [before, after] = [was, is].map((s) => showReading(key, s.value));
  if (monthly(key, was) !== monthly(key, is)) return `Read as a ${monthly(key, is) ? 'monthly' : 'yearly'} figure from this day`;
  if (before !== after) {
    if (faulty(key, is)) return `A faulty reading of ${after}`;
    if (faulty(key, was)) return `Back to ${after}, after a faulty ${before}`;
    return `${is.value > was.value ? 'Up' : 'Down'} from ${before} to ${after}`;
  }
  if (was.trend === is.trend) return '';
  return is.trend === 'stable' ? `No longer counted as ${was.trend}` : `Now counted as ${is.trend}`;
}

/** What happened to an indicator between two days, in the terms the score uses: its
 *  reading, which way it's heading, and how much it swings about. */
function whatHappened(key: string, a: MakeUp, b: MakeUp): string {
  const [was, is] = [a.indicator_scores[key], b.indicator_scores[key]];
  if (!is) return 'No reading that day';
  if (!was) return `First reading, ${showReading(key, is.value)}`;
  const reading = readingChange(key, was, is);
  const less = (penaltiesOf(b)[key] ?? 0) - (penaltiesOf(a)[key] ?? 0);
  if (!less) return reading || 'Counted differently from this day';
  const swings = `${less < 0 ? 'bigger' : 'smaller'} swings`;
  return reading ? `${reading}, with ${swings}` : `${sentenceCase(swings)} over six months`;
}

const YEARS: Record<string, string> = { '0.9': 'late years', '1.1': 'early years', '1.05': 'middle years' };
const yearsOf = ({ cycle_multiplier: m }: MakeUp) => YEARS[String(m)] ?? 'in-between years';

/** To one decimal place, as fmtSigned shows it. */
const tenth = (points: number) => Math.sign(points) * Number(Math.abs(points).toFixed(1));

/** The engine rounds as it goes, so the biggest cause takes what's left over. The
 *  figures on the page then add up to the change shown above them. */
function addUp(causes: Cause[], change: number): Cause[] {
  const shown = causes.map((c) => ({ ...c, change: tenth(c.change) }));
  const rest = tenth(change) - shown.reduce((sum, c) => sum + c.change, 0);
  return shown.map((c, i) => (i ? c : { ...c, change: tenth(c.change + rest) }));
}

/** More than the engine's rounding can account for. */
const REAL = 0.15;

/** What moved the score from one day to another, biggest first. An indicator's
 *  swings count as its own doing. */
export function causesOf({ score: from, made: a }: Scored, { score: to, made: b }: Scored): Cause[] {
  const [effectsA, effectsB, swingsA, swingsB] = [effectsOf(a), effectsOf(b), penaltiesOf(a), penaltiesOf(b)];
  const by = a.cycle_multiplier;
  const causes: Cause[] = [...new Set([...Object.keys(effectsA), ...Object.keys(effectsB)])].map((key) => ({
    key,
    name: indicatorLabel(key),
    change: ((effectsB[key] ?? 0) + (swingsB[key] ?? 0) - (effectsA[key] ?? 0) - (swingsA[key] ?? 0)) * by,
    how: '',
  }));

  // A risk rule is whatever the base holds beyond what the readings add up to.
  const rule = (b.base_score - total(effectsB) - (a.base_score - total(effectsA))) * by;
  if (Math.abs(rule) >= REAL) {
    const [was, is] = [a, b].map((m) => m.risk_warnings.map((w) => riskNotice(w).text).join('; '));
    causes.push({ key: 'rule', name: 'A risk rule', change: rule, how: is || `No longer applies: ${was}` });
  }

  if (a.cycle_multiplier !== b.cycle_multiplier) {
    causes.push({
      key: 'cycle',
      name: 'Land cycle',
      change: (b.base_score + total(swingsB)) * (b.cycle_multiplier - by),
      how: `Went from its ${yearsOf(a)} to its ${yearsOf(b)}`,
    });
  }

  const change = to - from;
  const rest = change - causes.reduce((sum, c) => sum + c.change, 0);
  if (Math.abs(rest) >= REAL) causes.push({ key: 'limit', name: 'The ends of the scale', change: rest, how: 'The score stays within 0 to 100' });

  const shown = causes
    .filter((c) => Math.abs(c.change) >= NOTHING)
    .map((c) => (c.how ? c : { ...c, how: whatHappened(c.key, a, b) }))
    .sort((p, q) => Math.abs(q.change) - Math.abs(p.change));
  if (!shown.length && tenth(change)) return [{ key: 'rounding', name: 'Rounding', change: tenth(change), how: 'No reading moved enough to show' }];
  return addUp(shown, change);
}

/** Every day the score changed, oldest first, with what changed it. */
export function movesOf(days: readonly ScoredDay[]): Move[] {
  return days.flatMap((is, i) => {
    const was = days[i - 1];
    if (!was || Math.abs(is.score - was.score) < NOTHING) return [];
    const causes = was.made && is.made ? causesOf({ score: was.score, made: was.made }, { score: is.score, made: is.made }) : [];
    return [{ date: is.date, from: was.score, to: is.score, causes }];
  });
}

const CAUSE_WORDS: Record<string, string> = {
  rental_vacancy_rate: 'rental vacancy',
  rule: 'a risk rule',
  cycle: 'the land cycle',
  limit: 'the ends of the scale',
  rounding: 'rounding',
};
const words = ({ key }: Cause) => CAUSE_WORDS[key] ?? indicatorWords(key);

/** The main reason in a few words: 'Mostly rental vacancy', 'From auctions', 'From
 *  the cash rate and unemployment'. Null when the score didn't move. */
export function mainCause(causes: readonly Cause[], change: number): string | null {
  const [first, second, ...more] = causes.filter((c) => c.change * change > 0);
  if (Math.abs(change) < NOTHING || !first) return null;
  if (!second || Math.abs(first.change) >= Math.abs(second.change) * 2) return `${causes.length > 1 ? 'Mostly' : 'From'} ${words(first)}`;
  return `${more.length ? 'Mostly' : 'From'} ${words(first)} and ${words(second)}`;
}
