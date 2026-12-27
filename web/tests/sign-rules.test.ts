// When a sign of a cycle's end counts as showing (lib/sign-rules.ts): each rule at its
// edges, and the month-by-month count behind "has it been this high before?".

import { describe, expect, it } from 'vitest';
import { LINES, judge, peaksCovered, share, tallies, timesAsHigh, type Kind, type Tally } from '../src/lib/sign-rules';

type Pair = [date: string, value: number];
const pts = (...pairs: Pair[]) => pairs.map(([date, value]) => ({ date, value }));
const state = (kind: Kind, ...pairs: Pair[]) => judge(kind, pts(...pairs))?.state;

/** The 1st of every month, from one on. */
const months = (from: string, count: number): string[] =>
  Array.from({ length: count }, (_, i) => {
    const m = Number(from.slice(0, 4)) * 12 + Number(from.slice(5, 7)) - 1 + i;
    return `${Math.floor(m / 12)}-${String((m % 12) + 1).padStart(2, '0')}-01`;
  });
/** Monthly readings: 100 until told otherwise. */
const monthly = (from: string, count: number, changes: Record<string, number> = {}) => {
  let value = 100;
  return months(from, count).map((date) => ({ date, value: (value = changes[date.slice(0, 7)] ?? value) }));
};

describe('prices and building', () => {
  const below = (now: number) => state('price', ['2020-01-01', 100], ['2026-01-01', now]);

  it('are showing from 20% below their high, and partly from 10%', () => {
    expect([100, 91, 90, 81, 80, 50].map(below)).toEqual(['not', 'not', 'partly', 'partly', 'showing', 'showing']);
  });

  it('are judged on the figure the page shows, so “down 20%” is always red', () => {
    expect(judge('price', pts(['2020-01-01', 100], ['2026-01-01', 80.4]))).toMatchObject({ state: 'showing', by: 20 });
    expect(judge('price', pts(['2020-01-01', 100], ['2026-01-01', 80.6]))).toMatchObject({ state: 'partly', by: 19 });
  });

  it('count only partly once they have climbed 20% off their low, however far below they are', () => {
    const climbed = (now: number) => judge('price', pts(['2020-01-01', 100], ['2023-01-01', 50], ['2026-01-01', now]));
    expect(climbed(59)).toMatchObject({ state: 'showing', by: 41, low: null });
    expect(climbed(60)).toMatchObject({ state: 'partly', by: 40, low: { date: '2023-01-01', value: 50 } });
    // Back within 10% of the high, there's nothing left to show
    expect(climbed(95)?.state).toBe('not');
  });

  it('forget a high after ten years', () => {
    const rows = pts(['2016-11-01', 200], ['2016-12-01', 100], ['2026-11-01', 95], ['2026-12-01', 95]);
    expect(judge('price', rows, 2)).toMatchObject({ state: 'showing', from: { date: '2016-11-01' } });
    expect(judge('price', rows, 3)).toMatchObject({ state: 'not', from: { date: '2016-12-01' } });
  });
});

describe('loans', () => {
  it('are showing once yearly growth is a point below its high, and partly from half a point', () => {
    const below = (now: number) => state('loans', ['2026-01-01', 7.6], ['2026-11-01', now]);
    // 7.6 less 6.6 is 0.9999999999999996 to a computer
    expect([7.6, 7.2, 7.1, 6.7, 6.6].map(below)).toEqual(['not', 'not', 'partly', 'partly', 'showing']);
  });

  it('look back two years, and date a high reached twice by the later', () => {
    const rows = pts(['2024-10-01', 12], ['2026-04-01', 7.5], ['2026-07-01', 7.5], ['2026-11-01', 6.4]);
    expect(judge('loans', rows)).toMatchObject({ state: 'showing', by: 1.1, from: { date: '2026-07-01' } });
  });

  it('count only partly once growth has picked up by a point', () => {
    const now = (value: number) => judge('loans', pts(['2025-01-01', 10], ['2026-01-01', 5], ['2026-11-01', value]));
    expect(now(5.9)).toMatchObject({ state: 'showing', low: null });
    expect(now(6)).toMatchObject({ state: 'partly', low: { value: 5 } });
  });
});

describe('interest rates', () => {
  const risen = (now: number) => state('rates', ['2025-10-01', 1], ['2025-11-01', 3.65], ['2026-06-01', 9], ['2026-11-01', now]);

  it('are showing when they’re up a point on a year earlier, and partly from half a point', () => {
    expect([4.65, 4.64, 4.15, 4.14, 2].map(risen)).toEqual(['showing', 'partly', 'partly', 'not', 'not']);
  });

  it('can’t be judged on less than a year', () => {
    expect(judge('rates', pts(['2026-01-01', 1], ['2026-11-01', 5]))).toBeNull();
  });
});

describe('yield curves, land and jobs', () => {
  it('shows a curve only below zero, and partly within a quarter of a point', () => {
    const curve = (now: number) => state('curve', ['2026-01-01', 1], ['2026-11-01', now]);
    expect([-0.01, 0, 0.24, 0.25].map(curve)).toEqual(['showing', 'partly', 'partly', 'not']);
  });

  it('shows land when it’s worth less than a year earlier, and partly when it’s barely up', () => {
    const land = (now: number) => state('land', ['2025-06-01', 1000], ['2026-06-01', now]);
    expect([999, 1000, 1019, 1020].map(land)).toEqual(['showing', 'partly', 'partly', 'not']);
    expect(judge('land', pts(['2026-06-01', 1000]))).toBeNull();
  });

  it('goes by the Sahm rule’s own line, and partly from half of it', () => {
    expect([0.5, 0.49, 0.25, 0.24].map((v) => state('jobs', ['2026-11-01', v]))).toEqual(['showing', 'partly', 'partly', 'not']);
  });
});

describe('judging a past month', () => {
  it('uses only the readings up to then', () => {
    const rows = pts(['2010-01-01', 100], ['2011-01-01', 70], ['2012-01-01', 300]);
    expect(rows.map((_, i) => judge('price', rows, i)?.state)).toEqual(['not', 'showing', 'not']);
    expect(judge('price', rows, 9)).toBeNull();
    expect(judge('price', [])).toBeNull();
  });
});

describe('the count, month by month', () => {
  const price = (rows: ReturnType<typeof monthly>) => ({ kind: 'price' as const, rows });

  it('starts once 70% of the signs can be judged, each after its first two years', () => {
    const early = price(monthly('2000-01-01', 120));
    const all = tallies([early, early, early, price(monthly('2005-01-01', 60))]);
    expect(all[0]).toEqual({ date: '2002-01-01', showing: 0, partly: 0, of: 3 });
    expect(all.find((t) => t.of === 4)?.date).toBe('2007-01-01');
    // Two of three isn't enough, so it waits for the third
    expect(tallies([early, early, price(monthly('2005-01-01', 60))])[0]).toMatchObject({ date: '2007-01-01', of: 3 });
  });

  it('gives every month to the newest reading, and keeps a quarterly sign’s last one until its next', () => {
    const quarters = monthly('2000-01-01', 120, { '2009-03': 70, '2009-09': 100 }).filter((_, i) => i % 3 === 2);
    const all = tallies([price(monthly('2000-01-01', 120)), price(quarters)]);
    expect(all).toHaveLength(94); // Mar 2002 to Dec 2009
    expect(all.map((t) => t.date)).toEqual(months('2002-03-01', 94));
    expect(all.filter((t) => t.showing).map((t) => t.date)).toEqual(months('2009-03-01', 6));
  });

  it('never changes what it said of a month because of what came later', () => {
    const rows = monthly('2000-01-01', 120, { '2005-01': 75, '2006-01': 300, '2008-01': 200 });
    const whole = tallies([price(rows)]);
    const then = tallies([price(rows.filter((p) => p.date < '2007-01-01'))]);
    expect(whole.slice(0, then.length)).toEqual(then);
    expect(whole.at(-1)?.showing).toBe(1);
  });

  it('leaves out a sign with nothing to judge, and says nothing when none can be read', () => {
    expect(tallies([price([]), price(monthly('2000-01-01', 30))]).at(-1)?.of).toBe(1);
    expect(tallies([price([]), price([])])).toEqual([]);
    expect(share({ date: '2026-01-01', showing: 0, partly: 0, of: 0 })).toBe(0);
  });
});

describe('the times it has been this high', () => {
  /** Ten signs a month from 1986 to 2026, five showing now, and the given months. */
  const history = (high: Record<string, number>): Tally[] =>
    months('1986-01-01', 492).map((date) => ({ date, showing: high[date.slice(0, 7)] ?? (date === '2026-12-01' ? 5 : 1), partly: 0, of: 10 }));

  it('places each one in its cycle: the end, the slowdown in the middle, or neither', () => {
    const all = history({ '1987-02': 5, '1990-06': 8, '2001-01': 6, '2008-12': 5, '2020-03': 5, '2023-01': 7, '2016-01': 4 });
    expect(timesAsHigh(all).map((t) => [t.from.slice(0, 7), t.at])).toEqual([
      ['1987-02', 'neither'],
      ['1990-06', 'end'],
      ['2001-01', 'middle'],
      ['2008-12', 'end'],
      ['2020-03', 'middle'],
      ['2023-01', 'neither'],
    ]);
  });

  it('joins months up to a year apart, and names the highest', () => {
    const [one, two, ...rest] = timesAsHigh(history({ '1990-01': 5, '1990-06': 8, '1991-06': 6, '1992-07': 5 }));
    expect(one).toMatchObject({ from: '1990-01-01', to: '1991-06-01', top: { date: '1990-06-01', showing: 8 } });
    expect(two).toMatchObject({ from: '1992-07-01', to: '1992-07-01' });
    expect(rest).toEqual([]);
  });

  it('leaves out the stretch we’re in, and compares shares, not counts', () => {
    expect(timesAsHigh(history({ '2026-06': 6 }))).toEqual([]);
    const fewer = history({}).map((t) => (t.date === '1990-01-01' ? { ...t, showing: 4, of: 8 } : t));
    expect(timesAsHigh(fewer).map((t) => t.from)).toEqual(['1990-01-01']);
    expect(timesAsHigh([])).toEqual([]);
  });

  it('knows which peaks the count reaches back to', () => {
    const from = (date: string) => peaksCovered([{ date, showing: 0, partly: 0, of: 1 }]).map((p) => p.label);
    expect(from('1986-09-01')).toEqual(['1988–89', '2007–08']);
    expect(from('2010-01-01')).toEqual([]);
    expect(peaksCovered([])).toEqual([]);
  });
});

it('keeps every partly line short of its showing line', () => {
  expect(LINES.price.partly).toBeLessThan(LINES.price.showing);
  expect(LINES.loans.partly).toBeLessThan(LINES.loans.showing);
  expect(LINES.rates.partly).toBeLessThan(LINES.rates.showing);
  expect(LINES.curve.partly).toBeGreaterThan(LINES.curve.showing);
  expect(LINES.land.partly).toBeGreaterThan(LINES.land.showing);
  expect(LINES.jobs.partly).toBeLessThan(LINES.jobs.showing);
});
