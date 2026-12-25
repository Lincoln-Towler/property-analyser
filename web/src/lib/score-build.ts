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
const NOTHING = 0.05;

/** What each indicator adds to, or takes from, a neutral 50, in score points. */
export function indicatorEffects(result: ScoreV3Result): Record<string, number> {
  const scores = (result.breakdown.indicator_scores ?? {}) as Record<string, IndicatorScore>;
  const weight = Object.values(scores).reduce((sum, s) => sum + s.weight, 0);
  return Object.fromEntries(
    Object.entries(scores).map(([key, s]) => [key, ((clamp(s.score + s.trend_bonus, 0, 100) - NEUTRAL) * s.weight) / weight]),
  );
}

const CYCLE_STEP: Record<string, string> = {
  '0.9': 'Late in the cycle',
  '1.1': 'Early in the cycle',
  '1.05': 'Middle of the cycle',
};

export function buildScore(result: ScoreV3Result): ScoreBuild | null {
  const b = result.breakdown;
  if (typeof b.base_score !== 'number') return null;

  const steps: ScoreStep[] = [];
  let at = NEUTRAL;
  const move = (key: string, label: string, to: number) => {
    if (Math.abs(to - at) >= NOTHING) steps.push({ key, label, change: to - at, from: at, to });
    at = to;
  };

  const effects = Object.entries(indicatorEffects(result));
  for (const [key, change] of effects) {
    if (Math.abs(change) >= NOTHING) move(key, indicatorLabel(key), at + change);
  }

  // base_score is already rounded to one place, and holds any risk rule's change.
  const rules = ((b.risk_warnings as string[] | undefined) ?? []).map((w) => riskNotice(w).text);
  if (rules.length) move('rule', rules.join('; '), b.base_score);
  at = b.base_score;

  const analysis = (b.volatility_analysis ?? {}) as Record<string, { penalty: number }>;
  const shaky = Object.entries(analysis).filter(([, v]) => v.penalty < 0);
  const penalty = (b.total_volatility_penalty as number | undefined) ?? 0;
  move('volatility', shaky.length === 1 ? `Swings in ${indicatorWords(shaky[0][0])}` : 'Swings in the readings', at + penalty);

  const multiplier = (b.cycle_multiplier as number | undefined) ?? 1;
  move('cycle', CYCLE_STEP[String(multiplier)] ?? 'Land cycle', at * multiplier);
  move('limit', 'Kept within 0 to 100', result.score);

  return {
    steps,
    still: effects.filter(([, change]) => Math.abs(change) < NOTHING).map(([key]) => key),
    total: result.score,
  };
}
