// The late-cycle signs as the Cycle page words them (lib/sign-view.ts).

import { describe, expect, it } from 'vitest';
import type { CycleSigns } from '../src/lib/cycle-signs';
import { dayOf } from '../src/lib/chart';
import { SIGN_GROUPS, buildingWentFirst, isCurve, orderOfTops, signViews, topsTitle } from '../src/lib/sign-view';

const pts = (...pairs: Array<[string, number]>) => pairs.map(([date, value]) => ({ date, value }));

const EMPTY: CycleSigns = {
  xhb: [],
  approvals: [],
  commenced: [],
  houses: [],
  copper: [],
  gold: [],
  silver: [],
  brent: [],
  housingCredit: [],
  investorCredit: [],
  bills: [],
  billsLeftOut: [],
  tenYear: [],
  auCurve: [],
  usCurve: [],
  usCurveDaily: [],
  landValue: [],
  landShare: [],
  unemployment: [],
};

const sign = (key: string, s: Partial<CycleSigns>, saved: Parameters<typeof signViews>[1] = []) =>
  signViews({ ...EMPTY, ...s }, saved).find((v) => v.key === key)!;

/** Every top, with its high in the given month and a fall since. */
const topped = (highs: Record<string, string>): Partial<CycleSigns> =>
  Object.fromEntries(Object.entries(highs).map(([key, month]) => [key, pts(['2010-01-01', 50], [month, 100], ['2026-12-01', 80])]));

describe('signViews', () => {
  it('gives every sign a group, a source and what happened last time', () => {
    const views = signViews(EMPTY);
    expect(new Set(views.map((v) => v.key)).size).toBe(views.length);
    // In the page's order, so a group's signs sit together
    const groups = views.map((v) => v.group);
    expect([...new Set(groups)]).toEqual([...SIGN_GROUPS]);
    expect(groups).toEqual([...groups].sort((a, b) => SIGN_GROUPS.indexOf(a) - SIGN_GROUPS.indexOf(b)));
    for (const v of views) {
      expect(v.about.length, v.key).toBeGreaterThan(20);
      expect(v.last.length, v.key).toBeGreaterThan(20);
      expect(v.source.some((part) => typeof part !== 'string' && part[1].startsWith('https://')), v.key).toBe(true);
    }
  });

  it('says a sign wasn’t read, and claims nothing about it', () => {
    for (const v of signViews(EMPTY)) {
      expect(v).toMatchObject({ points: [], reading: 'No reading', stands: 'Not read today', tone: 'steel', high: null, facts: [], saved: false });
    }
  });

  it('measures the fall from this cycle’s high, so 2008’s oil record doesn’t count', () => {
    const oil = sign('brent', { brent: pts(['2008-07-01', 133.9], ['2025-11-01', 65], ['2026-10-01', 125], ['2026-11-01', 95.3]) });
    expect(oil).toMatchObject({ tone: 'reduce', stands: '−23.8%', standsMore: 'from its high', high: [dayOf('2026-10-01'), 125] });
    expect(oil.facts).toEqual([
      ['High this cycle', '$125.00', 'Oct 2026'],
      ['Record', '$133.90', 'Jul 2008'],
      ['A year earlier', '$65.00', 'Nov 2025'],
    ]);
  });

  it('counts a sign within 2% of its high as still there', () => {
    const copper = sign('copper', { copper: pts(['2011-02-01', 9868], ['2026-10-01', 14508], ['2026-11-01', 14400]) });
    expect(copper).toMatchObject({ tone: 'steel', stands: 'At its high', high: null });
    expect(copper.standsMore).toBeUndefined();
  });

  it('measures credit growth in points, not percent of a percent', () => {
    expect(sign('housingCredit', { housingCredit: pts(['2010-03-01', 8.2], ['2026-07-01', 7.5], ['2026-11-01', 6.4]) }).stands).toBe('−1.8 points');
  });

  it('calls a yield curve inverted only below zero', () => {
    const curve = (value: number) => sign('usCurve', { usCurve: pts(['2026-10-01', 0.4], ['2026-11-01', value]) });
    expect(curve(0.31)).toMatchObject({ tone: 'steel', stands: 'Not inverted' });
    expect(curve(0)).toMatchObject({ tone: 'steel', stands: 'Not inverted' });
    expect(curve(-0.02)).toMatchObject({ tone: 'danger', stands: 'Inverted' });
    expect(signViews(EMPTY).filter(isCurve).map((v) => v.key)).toEqual(['auCurve', 'usCurve']);
  });

  it('dates the US curve by the last day in its average', () => {
    const us = sign('usCurve', { usCurve: pts(['2026-11-01', 0.3], ['2026-12-01', 0.31]), usCurveDaily: pts(['2026-12-23', 0.33]) });
    expect(us.when).toBe('average to 23 Dec 2026');
  });

  it('turns the Sahm rule red at 0.5, and shows the unemployment behind it', () => {
    // Flat at 4%, then up: the 3-month average less the lowest of the 12 before it
    const rates = (last: number) => [...Array.from({ length: 24 }, (_, i) => ({ date: `${2024 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, value: 4 })), ...pts(['2026-01-01', last], ['2026-02-01', last], ['2026-03-01', last])];
    expect(sign('sahm', { unemployment: rates(4.8) })).toMatchObject({ reading: '0.80', tone: 'danger', stands: 'Above 0.5' });
    expect(sign('sahm', { unemployment: rates(4.5) })).toMatchObject({ reading: '0.50', tone: 'danger', stands: 'At 0.5' });
    expect(sign('sahm', { unemployment: rates(4.2) })).toMatchObject({ tone: 'steel', stands: 'Below 0.5' });
    expect(sign('sahm', { unemployment: rates(4.8) }).facts).toEqual([
      ['Unemployment', '4.8%', 'Mar 2026'],
      ['Up from', '4.0%', 'Dec 2025'], // the last month at the year's low
      ['Recession line', '0.5', 'or more'],
    ]);
  });

  it('says which way bank bills went over a year, and what was left out', () => {
    const bills = pts(['2025-11-01', 3.65], ['2026-06-01', 4.46], ['2026-11-01', 4.93]);
    expect(sign('bills', { bills })).toMatchObject({ stands: 'Rising', tone: 'steel', remark: null });
    expect(sign('bills', { bills: [...bills].reverse().map((p, i) => ({ ...p, date: bills[i].date })) }).stands).toBe('Falling');
    expect(sign('bills', { bills: bills.map((p) => ({ ...p, value: 4 })) }).stands).toBe('Steady');
    expect(sign('bills', { bills, billsLeftOut: pts(['1969-11-01', 0]) }).remark).toMatch(/^Left out: Nov 1969, .*That’s a placeholder, not a rate\.$/);
  });

  it('says when land stops rising', () => {
    const land = (last: number) => sign('landValue', { landValue: pts(['2024-06-30', 9000], ['2025-06-30', 10000], ['2026-06-30', last]) });
    expect(land(11000)).toMatchObject({ tone: 'steel', stands: 'Still rising', reading: '$11.0T' });
    expect(land(11000).changes.map(([, v]) => v)).toEqual([11.1, 10]);
    expect(land(9900)).toMatchObject({ tone: 'reduce', stands: 'Falling' });
  });

  it('marks only the signs drawn from the saved copy', () => {
    const unemployment = Array.from({ length: 30 }, (_, i) => ({ date: `${2024 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, value: 4 }));
    const gold = pts(['2026-10-01', 4000], ['2026-11-01', 4100]);
    const views = signViews({ ...EMPTY, unemployment, gold }, ['unemployment']);
    expect(views.filter((v) => v.saved).map((v) => v.key)).toEqual(['sahm']);
  });
});

describe('the order of tops', () => {
  it('runs from the earliest top to those still at their highs, then the unread', () => {
    const s = { ...EMPTY, ...topped({ gold: '2026-02-01', approvals: '2017-11-01', brent: '2026-10-01' }), copper: pts(['2010-01-01', 50], ['2026-12-01', 100]) };
    const keys = orderOfTops(signViews(s)).map((v) => v.key);
    expect(keys.slice(0, 4)).toEqual(['approvals', 'gold', 'brent', 'copper']);
    expect(keys).toHaveLength(9);
  });

  it('leaves out the signs that have no top to speak of', () => {
    const keys = orderOfTops(signViews(EMPTY)).map((v) => v.key);
    for (const key of ['auCurve', 'usCurve', 'bills', 'landValue', 'landShare', 'sahm']) expect(keys).not.toContain(key);
  });

  it('counts how many have come off their highs', () => {
    const title = (s: Partial<CycleSigns>) => topsTitle(orderOfTops(signViews({ ...EMPTY, ...s })));
    const atHigh = pts(['2010-01-01', 50], ['2026-12-01', 100]);
    expect(title({})).toBe('None of the signs could be read today');
    expect(title(topped({ gold: '2026-02-01', silver: '2026-02-01' }))).toBe('All two have come off their highs');
    expect(title({ ...topped({ gold: '2026-02-01', silver: '2026-02-01' }), copper: atHigh })).toBe('Two of three have come off their highs');
    expect(title({ ...topped({ gold: '2026-02-01' }), copper: atHigh })).toBe('One of two has come off its high');
    expect(title({ copper: atHigh, gold: atHigh })).toBe('All two are still at their highs');
    expect(title({ copper: atHigh })).toBe('The one sign we could read is at its high');
    expect(title(topped({ gold: '2026-02-01' }))).toBe('The one sign we could read has come off its high');
  });

  it('says building went first only when every building sign topped before any commodity', () => {
    const early = { approvals: '2017-11-01', commenced: '2015-12-01', xhb: '2024-10-01' };
    const late = { copper: '2026-09-01', gold: '2026-02-01', silver: '2026-02-01', brent: '2026-10-01' };
    const first = (s: Partial<CycleSigns>) => buildingWentFirst(orderOfTops(signViews({ ...EMPTY, ...s })));
    expect(first(topped({ ...early, ...late }))).toBe(true);
    expect(first(topped({ ...early, ...late, silver: '2011-04-01' }))).toBe(false);
    // One that's still at its high, or unread, leaves it open
    expect(first({ ...topped({ ...early, ...late }), copper: pts(['2010-01-01', 50], ['2026-12-01', 100]) })).toBe(false);
    expect(first(topped(early))).toBe(false);
    expect(first({})).toBe(false);
  });
});
