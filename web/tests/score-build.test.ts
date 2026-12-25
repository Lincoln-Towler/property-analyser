// "How it's made" has to end on the score the engine gives, or it explains some
// other number. Checked against every scenario the parity test uses.

import { describe, expect, it } from 'vitest';
import { NEUTRAL, buildScore, indicatorEffects } from '../src/lib/score-build';
import { calculateMarketScoreV3, type IndicatorScore, type PropertyPoint, type SeriesMap } from '../src/lib/scoring/engine';
import golden from './fixtures/golden.json';

const NOW = new Date(`${golden.generated_on}T12:00:00Z`);

function score(name: keyof typeof golden.scenarios) {
  const { indicators, property_data } = golden.scenarios[name].inputs;
  const series: SeriesMap = {};
  for (const row of indicators) (series[row.name] ??= []).push({ date: row.date, value: row.value });
  const places: PropertyPoint[] = (property_data as Array<{ location: string; metric: string; date: string; value: number }>).map((p) => ({
    date: p.date,
    location: p.location,
    metric_name: p.metric,
    value: p.value,
  }));
  return calculateMarketScoreV3(series, places, NOW);
}

const names = (Object.keys(golden.scenarios) as Array<keyof typeof golden.scenarios>).filter((n) => n !== 'empty');

describe('buildScore', () => {
  it.each(names)('%s: starts at a neutral 50 and ends on the engine’s score', (name) => {
    const result = score(name);
    const { steps, still, total } = buildScore(result)!;
    expect(total).toBe(result.score);
    expect(steps[0].from).toBe(NEUTRAL);
    expect(steps[steps.length - 1].to).toBeCloseTo(result.score, 9);

    // Each step starts where the last one ended, give or take the engine rounding
    // the base score to one place and the steps too small to show.
    const slack = 0.05 * (still.length + 1) + 1e-9;
    for (let i = 1; i < steps.length; i++) expect(Math.abs(steps[i].from - steps[i - 1].to), steps[i].key).toBeLessThanOrEqual(slack);
    for (const s of steps) expect(s.change).toBeCloseTo(s.to - s.from, 9);
  });

  it('weighs each indicator the way the engine does', () => {
    const result = score('baseline');
    const effects = Object.values(indicatorEffects(result)).reduce((a, b) => a + b, 0);
    expect(NEUTRAL + effects).toBeCloseTo(result.breakdown.base_score as number, 1);
    // An indicator's score with its trend stays on the engine's 0 to 100 scale
    const one = { score: 95, trend_bonus: 10, weight: 5 } as IndicatorScore;
    const other = { score: 50, trend_bonus: 0, weight: 5 } as IndicatorScore;
    expect(indicatorEffects({ ...result, breakdown: { indicator_scores: { one, other } } })).toEqual({ one: 25, other: 0 });
  });

  it('gives a risk rule its own step, for what it changed', () => {
    const rule = buildScore(score('supply_squeeze'))!.steps.find((s) => s.key === 'rule')!;
    expect(rule.label).toBe('Opportunity: severe supply shortage + strong demand');
    expect(rule.change).toBeCloseTo(15, 0);
    // The crisis rule holds the score to 30 at most. It was already under that, so
    // the rule moved nothing and isn't a step.
    expect(score('crisis').breakdown.risk_warnings).toHaveLength(1);
    expect(buildScore(score('crisis'))!.steps.some((s) => s.key === 'rule')).toBe(false);
  });

  it('then takes off the swings, applies the cycle and keeps to the scale, in the engine’s order', () => {
    const last = buildScore(score('crisis'))!.steps.slice(-3);
    expect(last.map((s) => s.key)).toEqual(['volatility', 'cycle', 'limit']);
    expect(last[1].label).toBe('Late in the cycle');
    // Fifteen points off for swings leaves it below zero, where the scale stops
    expect(last[2]).toMatchObject({ label: 'Kept within 0 to 100', to: 0 });
  });

  it('says which indicator’s swings cost points when it’s only one', () => {
    const steps = (name: keyof typeof golden.scenarios) => buildScore(score(name))!.steps;
    const swings = steps('supply_squeeze').find((s) => s.key === 'volatility')!;
    expect(swings.change).toBeCloseTo(-2, 9);
    expect(swings.label).toMatch(/^Swings in (vacancy|the cash rate|household debt|mortgage stress|unemployment)$/);
    expect(steps('crisis').find((s) => s.key === 'volatility')!.label).toMatch(/^Swings in /);
  });

  it('has nothing to show without data', () => {
    expect(buildScore(score('empty'))).toBeNull();
  });
});
