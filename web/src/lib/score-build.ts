// How the market score is made, one step at a time, for the "How it's made"
// panel and the number in each tile's corner. Display only: it reads the
// engine's own breakdown and never changes the score. tests/score-build.test.ts
// checks that the steps add up to the engine's answer.
//
// The engine's order: weigh every indicator around a neutral 50, apply any risk
// rule, take off the volatility penalty, multiply by the cycle, keep it in 0–100.

import type { IndicatorScore, ScoreV3Result } from './scoring/engine';
import { indicatorLabel, indicatorWords, riskNotice } from './scoring/ui-helpers';
import { clamp } from './chart';
import { joinNames } from './format';

export const NEUTRAL = 50;

/** One step of the score, in points to one decimal place. */
export interface ScoreStep {
  /** An indicator's key, or 'rule', 'volatility', 'cycle' or 'limit'. */
  key: string;
  label: string;
  change: number;
  from: number;
  to: number;
}

export interface ScoreBuild {
  steps: ScoreStep[];
  total: number;
}

/** Too small to show at one decimal place. */
export const NOTHING = 0.05;

/** Points as they're shown, to one decimal place. */
export const tenth = (points: number): number => Math.sign(points) * Number(Math.abs(points).toFixed(1));

/** What a score was made of: the parts of the engine's breakdown the site explains.
 *  The daily snapshot saves them too, under the same names (see data.ts). */
export interface MakeUp {
  /** After any risk rule, before the swings and the cycle. Rounded to one place. */
  base_score: number;
  cycle_multiplier: number;
  risk_warnings: string[];
  indicator_scores: Record<string, IndicatorScore>;
  volatility_analysis: Record<string, { penalty: number }>;
}

/** Null when no indicator had a reading. */
export function makeUpOf({ breakdown: b }: Pick<ScoreV3Result, 'breakdown'>): MakeUp | null {
  if (typeof b.base_score !== 'number') return null;
  const { cycle_multiplier = 1, risk_warnings = [], indicator_scores = {}, volatility_analysis = {} } = b as Partial<MakeUp>;
  return { base_score: b.base_score, cycle_multiplier, risk_warnings, indicator_scores, volatility_analysis };
}

/** What each indicator adds to, or takes from, a neutral 50, in score points. */
export function effectsOf({ indicator_scores: scores }: Pick<MakeUp, 'indicator_scores'>): Record<string, number> {
  const weight = Object.values(scores).reduce((sum, s) => sum + s.weight, 0);
  return Object.fromEntries(
    Object.entries(scores).map(([key, s]) => [key, ((clamp(s.score + s.trend_bonus, 0, 100) - NEUTRAL) * s.weight) / weight]),
  );
}

/** What each indicator loses for swinging about, in score points: 0 or less. */
export function penaltiesOf({ volatility_analysis: analysis }: Pick<MakeUp, 'volatility_analysis'>): Record<string, number> {
  return Object.fromEntries(Object.entries(analysis).map(([key, { penalty }]) => [key, penalty]));
}

const CYCLE_STEP: Record<string, { label: string; note: string }> = {
  '0.9': { label: 'Late in the cycle', note: 'The last years of the land cycle then take 10% off.' },
  '1.1': { label: 'Early in the cycle', note: 'The first years of the land cycle then add 10%.' },
  '1.05': { label: 'Middle of the cycle', note: 'The middle years of the land cycle then add 5%.' },
};

/** The indicators that lost points for swinging about, in words, and what it cost in all. */
function swingsOf(made: MakeUp): { swung: string[]; cost: number } {
  const lost = Object.entries(penaltiesOf(made)).filter(([, points]) => points < 0);
  return { swung: lost.map(([key]) => indicatorWords(key)), cost: -lost.reduce((sum, [, points]) => sum + points, 0) };
}

/** What the steps don't say for themselves, a sentence each. */
export function buildNotes(result: ScoreV3Result): string[] {
  const made = makeUpOf(result);
  if (!made) return [];
  const { swung, cost } = swingsOf(made);
  const still = Object.entries(effectsOf(made)).filter(([, change]) => Math.abs(change) < NOTHING);
  return [
    swung.length > 0 && `Big moves in ${joinNames(swung)} over six months cost ${cost} points.`,
    CYCLE_STEP[String(made.cycle_multiplier)]?.note,
    still.length > 0 && `Sitting at ${NEUTRAL} today, so moving nothing: ${joinNames(still.map(([key]) => indicatorWords(key)))}.`,
  ].filter((note): note is string => Boolean(note));
}

/** The score, one step at a time. The engine rounds as it goes, so each level is
 *  kept to the one place it's shown to and a step is the gap between two levels.
 *  The steps then add up, as shown, to the score as shown, and none is out by as
 *  much as 0.1. */
export function buildScore(result: ScoreV3Result): ScoreBuild | null {
  const made = makeUpOf(result);
  if (!made) return null;

  const levels: Array<{ key: string; label: string; level: number }> = [];
  let level = NEUTRAL;
  for (const [key, change] of Object.entries(effectsOf(made))) {
    level += change;
    if (Math.abs(change) >= NOTHING) levels.push({ key, label: indicatorLabel(key), level });
  }

  // base_score holds any risk rule's change, and is otherwise only rounded.
  const base = made.base_score;
  if (Math.abs(base - level) > NOTHING + 1e-9) {
    levels.push({ key: 'rule', label: made.risk_warnings.map((w) => riskNotice(w).text).join('; '), level: base });
  } else if (levels.length) {
    levels[levels.length - 1].level = base;
  }

  const { swung, cost } = swingsOf(made);
  const calm = base - cost;
  if (swung.length) levels.push({ key: 'volatility', label: `Swings in ${swung.length === 1 ? swung[0] : 'the readings'}`, level: calm });

  const multiplier = made.cycle_multiplier;
  const cycled = calm * multiplier;
  if (multiplier !== 1) levels.push({ key: 'cycle', label: CYCLE_STEP[String(multiplier)]?.label ?? 'Land cycle', level: cycled });
  if (cycled < 0 || cycled > 100) levels.push({ key: 'limit', label: 'Kept within 0 to 100', level: result.score });
  if (levels.length) levels[levels.length - 1].level = result.score;

  let at = NEUTRAL;
  const steps = levels.flatMap((l) => {
    const [from, to] = [at, tenth(l.level)];
    at = to;
    return to === from ? [] : [{ key: l.key, label: l.label, change: tenth(to - from), from, to }];
  });
  return { steps, total: result.score };
}
