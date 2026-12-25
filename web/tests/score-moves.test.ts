// Why the score moved (lib/score-moves.ts): the causes have to add up to the change
// they sit under, and say what really happened.

import { describe, expect, it } from 'vitest';
import type { IndicatorScore } from '../src/lib/scoring/engine';
import { makeUpOf, type MakeUp } from '../src/lib/score-build';
import { causesOf, mainCause, movesOf, type ScoredDay } from '../src/lib/score-moves';
import { scenarioNames, scoreScenario } from './golden';

const tenth = (v: number) => (Math.sign(v) * Number(Math.abs(v).toFixed(1))).toFixed(1);
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

/** A day like the ones saved: vacancy and the cash rate as they were on 24 Nov 2026. */
function day(date: string, score: number, changes: { vacancy?: Partial<IndicatorScore>; cash?: Partial<IndicatorScore>; swings?: Record<string, number>; base?: number; cycle?: number } = {}): ScoredDay {
  const one = (o: Partial<IndicatorScore>): IndicatorScore => ({ value: 0, score: 50, trend: 'stable', trend_change: 0, trend_bonus: 0, weight: 20, description: '', ...o });
  const made: MakeUp = {
    base_score: changes.base ?? score,
    cycle_multiplier: changes.cycle ?? 1,
    risk_warnings: [],
    indicator_scores: {
      rental_vacancy_rate: one({ value: 1.45, score: 85, ...changes.vacancy }),
      interest_rate: one({ value: 4.85, score: 40, trend: 'rising', trend_bonus: -10, weight: 30, ...changes.cash }),
    },
    volatility_analysis: Object.fromEntries(Object.entries(changes.swings ?? {}).map(([key, penalty]) => [key, { penalty }])),
  };
  return { date, score, made };
}

describe('the causes of a change', () => {
  const scored = scenarioNames.map((name) => {
    const result = scoreScenario(name);
    return { name, score: result.score, made: makeUpOf(result)! };
  });

  it('add up to it, as shown, between any two of the golden scenarios', () => {
    expect(scored.length).toBeGreaterThan(5);
    for (const a of scored) {
      for (const b of scored) {
        const causes = causesOf(a, b);
        expect(tenth(sum(causes.map((c) => c.change))), `${a.name} to ${b.name}`).toBe(tenth(b.score - a.score));
        for (const c of causes) expect(c.how, `${a.name} to ${b.name}: ${c.name}`).not.toBe('');
      }
    }
  });

  it('only blame the ends of the scale when the score is at one', () => {
    for (const a of scored) {
      for (const b of scored) {
        const blamed = causesOf(a, b).some((c) => c.key === 'limit');
        if (blamed) expect([a.score, b.score].some((s) => s === 0 || s === 100), `${a.name} to ${b.name}`).toBe(true);
      }
    }
  });
});

describe('what happened to a reading', () => {
  const how = (a: ScoredDay, b: ScoredDay) => causesOf({ score: a.score, made: a.made! }, { score: b.score, made: b.made! })[0];

  it('names the reading, and counts its swings as its own doing', () => {
    const rose = { vacancy: { value: 1.62, trend: 'rising', trend_bonus: -10 }, swings: { rental_vacancy_rate: -2 } };
    // 10 off a weight of 20 in 50 is 4 points, and the swings take 2 more.
    expect(how(day('2026-12-12', 52, { base: 52 }), day('2026-12-13', 46, { ...rose, base: 48 }))).toEqual({
      key: 'rental_vacancy_rate',
      name: 'Rental vacancy',
      change: -6,
      how: 'Up from 1.45% to 1.62%, with bigger swings',
    });
  });

  it('says when only the swings changed, or only the trend', () => {
    expect(how(day('2026-08-29', 48, { swings: { rental_vacancy_rate: -2 }, base: 50 }), day('2026-08-30', 50)).how).toBe('Smaller swings over six months');
    expect(how(day('2026-10-24', 48), day('2026-10-25', 54, { cash: { trend: 'stable', trend_bonus: 0 } })).how).toBe('No longer counted as rising');
  });

  it('calls July’s cash rate of 0% what it was: a fault', () => {
    const zero = { cash: { value: 0, trend: 'falling', trend_bonus: 10 } };
    expect(how(day('2026-07-17', 50), day('2026-07-18', 62, zero)).how).toBe('A faulty reading of 0.00%');
    expect(how(day('2026-07-18', 62, zero), day('2026-07-19', 50)).how).toBe('Back to 4.85%, after a faulty 0.00%');
  });

  it('doesn’t mistake a monthly count turned into a yearly rate for a building boom', () => {
    const [before, after] = [day('2026-08-07', 38), day('2026-08-08', 40)];
    before.made!.indicator_scores = { building_approvals: { ...before.made!.indicator_scores.interest_rate, value: 17019, score: 35 } };
    after.made!.indicator_scores = { building_approvals: { ...after.made!.indicator_scores.interest_rate, value: 195693, score: 40 } };
    expect(how(before, after).how).toBe('Read as a yearly figure from this day');
  });

  it('puts a new stage of the land cycle down to the cycle', () => {
    expect(how(day('2026-12-31', 45, { base: 50, cycle: 0.9 }), day('2027-01-01', 55, { base: 50, cycle: 1.1 }))).toEqual({
      key: 'cycle',
      name: 'Land cycle',
      change: 10,
      how: 'Went from its late years to its early years',
    });
  });
});

describe('every day the score changed', () => {
  it('leaves out the days it didn’t', () => {
    const days = [day('2026-12-11', 52), day('2026-12-12', 52.04), day('2026-12-13', 48, { vacancy: { trend_bonus: -10 } }), day('2026-12-14', 48, { vacancy: { trend_bonus: -10 } })];
    expect(movesOf(days).map((m) => [m.date, m.from, m.to])).toEqual([['2026-12-13', 52.04, 48]]);
  });

  it('still shows a change when what caused it wasn’t saved', () => {
    expect(movesOf([day('2026-12-12', 52), { date: '2026-12-13', score: 48, made: null }])).toEqual([{ date: '2026-12-13', from: 52, to: 48, causes: [] }]);
  });
});

describe('the main cause in a few words', () => {
  const cause = (key: string, change: number) => ({ key, name: '', change, how: '' });
  it('names one, or two that are close', () => {
    expect(mainCause([cause('auction_clearance_rate', -0.7)], -0.7)).toBe('From auctions');
    expect(mainCause([cause('rental_vacancy_rate', -3.2), cause('auction_clearance_rate', -0.7)], -3.9)).toBe('Mostly rental vacancy');
    expect(mainCause([cause('interest_rate', -2), cause('unemployment_rate', -1.7)], -3.7)).toBe('From the cash rate and unemployment');
    expect(mainCause([cause('interest_rate', -2), cause('unemployment_rate', -1.7), cause('cycle', -0.5)], -4.2)).toBe('Mostly the cash rate and unemployment');
  });
  it('ignores what pulled the other way, and says nothing when nothing moved', () => {
    expect(mainCause([cause('interest_rate', -7), cause('unemployment_rate', 1.7)], -5.3)).toBe('Mostly the cash rate');
    expect(mainCause([], 0)).toBeNull();
    expect(mainCause([cause('interest_rate', 2), cause('unemployment_rate', -2)], 0)).toBeNull();
  });
});
