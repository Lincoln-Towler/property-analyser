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

export const NEUTRAL = 50;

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
  /** Indicators that sit at a neutral 50 today, so they don't move the score. */
  still: string[];
  total: number;
}

/** Too small to show at one decimal place. */
export const NOTHING = 0.05;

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

const CYCLE_STEP: Record<string, string> = {
  '0.9': 'Late in the cycle',
  '1.1': 'Early in the cycle',
  '1.05': 'Middle of the cycle',
};

export function buildScore(result: ScoreV3Result): ScoreBuild | null {
  const made = makeUpOf(result);
  if (!made) return null;

  const steps: ScoreStep[] = [];
  let at = NEUTRAL;
  const move = (key: string, label: string, to: number) => {
    if (Math.abs(to - at) >= NOTHING) steps.push({ key, label, change: to - at, from: at, to });
    at = to;
  };

  const effects = Object.entries(effectsOf(made));
  for (const [key, change] of effects) {
    if (Math.abs(change) >= NOTHING) move(key, indicatorLabel(key), at + change);
  }

  // base_score is already rounded to one place, and holds any risk rule's change.
  const rules = made.risk_warnings.map((w) => riskNotice(w).text);
  if (rules.length) move('rule', rules.join('; '), made.base_score);
  at = made.base_score;

  const penalties = Object.entries(penaltiesOf(made)).filter(([, points]) => points < 0);
  const swings = penalties.reduce((sum, [, points]) => sum + points, 0);
  move('volatility', penalties.length === 1 ? `Swings in ${indicatorWords(penalties[0][0])}` : 'Swings in the readings', at + swings);

  const multiplier = made.cycle_multiplier;
  move('cycle', CYCLE_STEP[String(multiplier)] ?? 'Land cycle', at * multiplier);
  move('limit', 'Kept within 0 to 100', result.score);

  return {
    steps,
    still: effects.filter(([, change]) => Math.abs(change) < NOTHING).map(([key]) => key),
    total: result.score,
  };
}
