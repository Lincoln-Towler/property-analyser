// "How it's made" has to end on the score the engine gives, or it explains some
// other number. Checked against every scenario the parity test uses.

import { describe, expect, it } from 'vitest';
import { NEUTRAL, buildNotes, buildScore, effectsOf, makeUpOf, tenth } from '../src/lib/score-build';
import { fmtSigned } from '../src/lib/format';
import type { IndicatorScore } from '../src/lib/scoring/engine';
import { scenarioNames, scoreScenario, type ScenarioName } from './golden';

describe('buildScore', () => {
  it.each(scenarioNames)('%s: runs from a neutral 50 to the engine’s score, and the figures shown add up', (name) => {
    const result = scoreScenario(name);
    const { steps, total } = buildScore(result)!;
    expect(total).toBe(result.score);
    expect(steps[0].from).toBe(NEUTRAL);
    expect(steps[steps.length - 1].to).toBe(tenth(result.score));
    for (let i = 1; i < steps.length; i++) expect(steps[i].from, steps[i].key).toBe(steps[i - 1].to);

    const shown = steps.map((s) => Number(fmtSigned(s.change).replace('−', '-')));
    expect(shown.every(Boolean), 'no step shows as nothing').toBe(true);
    expect(tenth(shown.reduce((sum, change) => sum + change, NEUTRAL)).toFixed(1)).toBe(total.toFixed(1));

    // Rounding the level, not each step, keeps every step within 0.1 of the real one.
    const effects = effectsOf(makeUpOf(result)!);
    for (const s of steps.filter((s) => s.key in effects)) expect(Math.abs(s.change - effects[s.key]), s.key).toBeLessThan(0.1);
  });

  it('weighs each indicator the way the engine does', () => {
    const result = scoreScenario('baseline');
    const effects = Object.values(effectsOf(makeUpOf(result)!)).reduce((a, b) => a + b, 0);
    expect(NEUTRAL + effects).toBeCloseTo(result.breakdown.base_score as number, 1);
    // An indicator's score with its trend stays on the engine's 0 to 100 scale
    const one = { score: 95, trend_bonus: 10, weight: 5 } as IndicatorScore;
    const other = { score: 50, trend_bonus: 0, weight: 5 } as IndicatorScore;
    expect(effectsOf({ indicator_scores: { one, other } })).toEqual({ one: 25, other: 0 });
  });

  it('gives a risk rule its own step, for what it changed', () => {
    const rule = buildScore(scoreScenario('supply_squeeze'))!.steps.find((s) => s.key === 'rule')!;
    expect(rule.label).toBe('Opportunity: severe supply shortage + strong demand');
    expect(rule.change).toBeCloseTo(15, 0);
    // The crisis rule holds the score to 30 at most. It was already under that, so
    // the rule moved nothing and isn't a step.
    expect(scoreScenario('crisis').breakdown.risk_warnings).toHaveLength(1);
    expect(buildScore(scoreScenario('crisis'))!.steps.some((s) => s.key === 'rule')).toBe(false);
  });

  it('then takes off the swings, applies the cycle and keeps to the scale, in the engine’s order', () => {
    const last = buildScore(scoreScenario('crisis'))!.steps.slice(-3);
    expect(last.map((s) => s.key)).toEqual(['volatility', 'cycle', 'limit']);
    expect(last[1].label).toBe('Late in the cycle');
    // Fifteen points off for swings leaves it below zero, where the scale stops
    expect(last[2]).toMatchObject({ label: 'Kept within 0 to 100', to: 0 });
  });

  it('says which indicator’s swings cost points when it’s only one', () => {
    const steps = (name: ScenarioName) => buildScore(scoreScenario(name))!.steps;
    const swings = steps('supply_squeeze').find((s) => s.key === 'volatility')!;
    expect(swings.change).toBeCloseTo(-2, 9);
    expect(swings.label).toMatch(/^Swings in (vacancy|the cash rate|household debt|mortgage stress|unemployment)$/);
    expect(steps('crisis').find((s) => s.key === 'volatility')!.label).toMatch(/^Swings in /);
  });

  it('has nothing to show without data', () => {
    expect(buildScore(scoreScenario('empty'))).toBeNull();
    expect(buildNotes(scoreScenario('empty'))).toEqual([]);
  });
});

describe('buildNotes', () => {
  it('explains the steps that aren’t readings, and names the readings with no step', () => {
    const notes = buildNotes(scoreScenario('supply_squeeze'));
    expect(notes[0]).toMatch(/^Big moves in .+ over six months cost 2 points\.$/);
    expect(notes[1]).toBe('The last years of the land cycle then take 10% off.');
    const steps = buildScore(scoreScenario('baseline'))!.steps.map((s) => s.key);
    const still = Object.entries(effectsOf(makeUpOf(scoreScenario('baseline'))!)).filter(([key]) => !steps.includes(key));
    expect(still.every(([, change]) => change === 0)).toBe(true);
    expect(buildNotes(scoreScenario('baseline')).some((n) => n.startsWith('Sitting at 50 today'))).toBe(still.length > 0);
  });
});
