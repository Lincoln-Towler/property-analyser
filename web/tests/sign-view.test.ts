// The signs of a cycle's end as the Cycle page words them (lib/sign-view.ts). When a
// sign counts as showing is tested in sign-rules.test.ts.

import { describe, expect, it } from 'vitest';
import { ABS_SAVED, PAST_PEAKS, changeOnPrevious, sahmRule, type CycleSigns } from '../src/lib/cycle-signs';
import { dayOf, isoOfDay } from '../src/lib/chart';
import { WAVE_TOP } from '../src/lib/cycle-view';
import { countWord, fmtMonth } from '../src/lib/format';
import { LINES, type SignState, type Tally } from '../src/lib/sign-rules';
import {
  RULE_WORDS,
  STEPS,
  beforeSays,
  countStates,
  isCurve,
  keepDates,
  lastTimeOf,
  signViews,
  signsTitle,
  stepFromPeak,
  stepSpan,
  stretchYears,
  yearAgoSays,
  type SignView,
} from '../src/lib/sign-view';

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
/** Dates are kept on one line with spaces that don't break. */
const plain = (text: string | null) => text?.replace(/\u00a0/g, ' ').replace(/\u2060/g, '');
const says = (key: string, s: Partial<CycleSigns>) => {
  const v = sign(key, s);
  return [v.state, plain(v.says)];
};
const views = signViews(EMPTY);
const inStep = (key: string) => views.filter((v) => v.step === key);

describe('every sign', () => {
  it('has a step, a source, and what happened last time', () => {
    expect(views).toHaveLength(14);
    expect(new Set(views.map((v) => v.key)).size).toBe(views.length);
    // In the page's order, so a step's signs sit together
    expect([...new Set(views.map((v) => v.step))]).toEqual(STEPS.map((s) => s.key));
    expect(views.map((v) => v.step)).toEqual(STEPS.flatMap((s) => inStep(s.key).map(() => s.key)));
    expect(STEPS.map((s) => s.n)).toEqual([1, 2, 3, 4]);
    for (const v of views) {
      expect(v.about.length, v.key).toBeGreaterThan(20);
      expect(v.last.length, v.key).toBeGreaterThan(20);
      expect(v.source.some((part) => typeof part !== 'string' && part[1].startsWith('https://')), v.key).toBe(true);
    }
  });

  it('claims nothing when it wasn’t read', () => {
    for (const v of views) {
      expect(v).toMatchObject({ state: null, tone: 'steel', points: [], reading: 'No reading', says: 'Not read today', turned: null, judged: [], facts: [], also: null, saved: false });
    }
  });
});

describe('what a sign says it’s doing', () => {
  it('a price: how far it’s down, since when, and whether it’s recovering', () => {
    const gold = (...rows: Array<[string, number]>) => says('gold', { gold: pts(['2020-01-01', 1000], ['2026-02-01', 5000], ...rows) });
    expect(gold(['2026-11-01', 3800])).toEqual(['showing', 'Down 24% since Feb 2026']);
    expect(gold(['2026-11-01', 4500])).toEqual(['partly', 'Down 10% since Feb 2026']);
    expect(gold(['2026-11-01', 4900])).toEqual(['not', 'Down 2% since Feb 2026']);
    expect(gold(['2026-06-01', 2500], ['2026-11-01', 3750])).toEqual(['partly', '25% below Feb 2026, but recovering']);
    expect(gold(['2026-11-01', 5100])).toEqual(['not', 'At its highest in ten years']);
    expect(gold(['2026-11-01', 4990])).toEqual(['not', 'Within 1% of its highest in ten years']);
  });

  it('colours a line only while there’s something to show', () => {
    const turned = (now: number) => sign('gold', { gold: pts(['2020-01-01', 1000], ['2026-02-01', 5000], ['2026-11-01', now]) }).turned;
    expect([3800, 4500, 4900].map(turned)).toEqual([dayOf('2026-02-01'), dayOf('2026-02-01'), null]);
  });

  it('goes by the last ten years, so 2008’s oil record is only a fact in the panel', () => {
    const oil = sign('brent', { brent: pts(['2008-07-01', 133.9], ['2025-11-01', 65], ['2026-10-01', 125], ['2026-11-01', 95.3]) });
    expect(oil).toMatchObject({ state: 'showing', tone: 'danger', turned: dayOf('2026-10-01') });
    expect(plain(oil.says)).toBe('Down 24% since Oct 2026');
    expect(oil.facts).toEqual([
      ['Highest in ten years', '$125.00', 'Oct 2026'],
      ['Record', '$133.90', 'Jul 2008'],
      ['A year earlier', '$65.00', 'Nov 2025'],
    ]);
  });

  it('loans: growth, in percent a year', () => {
    const loans = (...rows: Array<[string, number]>) => says('housingCredit', { housingCredit: pts(['2025-06-01', 5], ...rows) });
    expect(loans(['2026-07-01', 7.5], ['2026-11-01', 6.4])).toEqual(['showing', 'Growth down from 7.5% to 6.4% since Jul 2026']);
    expect(loans(['2026-07-01', 7.5], ['2026-11-01', 7.4])).toEqual(['not', 'Growing 7.4% a year']);
    expect(loans(['2026-11-01', 7.5])).toEqual(['not', 'Growth at a two-year high, 7.5%']);
    expect(loans(['2025-07-01', 9], ['2026-01-01', 4], ['2026-11-01', 6])).toEqual(['partly', 'Growth picking up, from 4.0% to 6.0%']);
  });

  it('interest rates: where they were a year ago', () => {
    const bills = (now: number) => says('bills', { bills: pts(['2025-11-01', 3.65], ['2026-11-01', now]) });
    expect(bills(4.93)).toEqual(['showing', 'Up from 3.65% to 4.93% in a year']);
    expect(bills(4.2)).toEqual(['partly', 'Up from 3.65% to 4.20% in a year']);
    expect(bills(3.9)).toEqual(['not', 'Little changed in a year, at 3.90%']);
    expect(bills(2.65)).toEqual(['not', 'Down from 3.65% to 2.65% in a year']);
    const left = sign('bills', { bills: pts(['2025-11-01', 3.65], ['2026-11-01', 4]), billsLeftOut: pts(['1969-11-01', 0]) });
    expect(left.remark).toMatch(/^Left out: Nov 1969, .*That’s a placeholder, not a rate\.$/);
  });

  it('a yield curve: long-term rates against short-term', () => {
    const curve = (value: number) => says('usCurve', { usCurve: pts(['2026-10-01', 0.4], ['2026-11-01', value]) });
    expect(curve(0.31)).toEqual(['not', 'Long-term rates 0.31 points above short-term']);
    expect(curve(0.18)).toEqual(['partly', 'Long-term rates only 0.18 points above short-term']);
    expect(curve(0)).toEqual(['partly', 'Long-term and short-term rates are level']);
    expect(curve(-0.38)).toEqual(['showing', 'Long-term rates 0.38 points below short-term']);
    expect(views.filter(isCurve).map((v) => v.key)).toEqual(['auCurve', 'usCurve']);
    const daily = sign('usCurve', { usCurve: pts(['2026-11-01', 0.3], ['2026-12-01', 0.31]), usCurveDaily: pts(['2026-12-23', 0.33]) });
    expect(daily.when).toBe('average to 23 Dec 2026');
  });

  it('land: its change over the year', () => {
    const land = (now: number) => says('landValue', { landValue: pts(['2024-06-01', 9000], ['2025-06-01', 10000], ['2026-06-01', now]) });
    expect(land(11000)).toEqual(['not', 'Up 10.0% in the year to June 2026']);
    expect(land(10150)).toEqual(['partly', 'Up only 1.5% in the year to June 2026']);
    expect(land(10000)).toEqual(['partly', 'No change in the year to June 2026']);
    expect(land(9740)).toEqual(['showing', 'Down 2.6% in the year to June 2026']);
    expect(sign('landValue', { landValue: pts(['2024-06-01', 9000], ['2025-06-01', 10000], ['2026-06-01', 11000]) }).changes.map(([, v]) => v)).toEqual([11.1, 10]);
  });

  it('unemployment: judged by the Sahm rule, but said in the rate itself', () => {
    // Two years at 4%, then three more months
    const rates = (...last: number[]) => pts(...Array.from({ length: 24 }, (_, i): [string, number] => [`${2024 + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`, 4]), ...last.map((v, i): [string, number] => [`2026-0${i + 1}-01`, v]));
    const jobs = (...last: number[]) => says('unemployment', { unemployment: rates(...last) });
    expect(jobs(4.8, 4.8, 4.8)).toEqual(['showing', 'Up from 4.0% to 4.8% since Dec 2025']);
    expect(jobs(4.3, 4.3, 4.3)).toEqual(['partly', 'Up from 4.0% to 4.3% since Dec 2025']);
    expect(jobs(4, 4, 4)).toEqual(['not', 'Steady at 4.0%']);
    expect(jobs(3.6, 3.6, 3.6)).toEqual(['not', 'Down from 4.0% to 3.6% since Dec 2025']);
    expect(jobs(5, 5, 4)).toEqual(['showing', 'Its 3-month average is 0.67 points off its low']);
    const v = sign('unemployment', { unemployment: rates(4.8, 4.8, 4.8) });
    expect(v).toMatchObject({ reading: '4.8%', tone: 'danger', turned: dayOf('2025-12-01'), also: { title: 'The Sahm rule' } });
    expect(v.facts).toEqual([
      ['Sahm reading', '0.80', '0.5 or more marks a downturn'],
      ['Lowest in a year', '4.0%', 'Dec 2025'], // the last month at the year's low
    ]);
  });
});

describe('the ABS’s saved copy', () => {
  it('marks only the signs drawn from it', () => {
    const s = { ...EMPTY, unemployment: ABS_SAVED.unemployment, gold: pts(['2026-10-01', 4000], ['2026-11-01', 4100]) };
    expect(signViews(s, ['unemployment']).filter((v) => v.saved).map((v) => v.key)).toEqual(['unemployment']);
  });
});

describe('last time', () => {
  const years = (key: string) => inStep(key).map((v) => Number(v.lastTime.from.slice(0, 4)));
  const [peak] = PAST_PEAKS.slice(-1);

  it('is summed up on each card from its signs’ own dates', () => {
    const last = Object.fromEntries(STEPS.map((s) => [s.key, s.last]));
    for (const key of ['building', 'money']) expect(last[key], key).toMatch(`${Math.min(...years(key))} to ${Math.max(...years(key))},`);
    expect(new Set(years('land'))).toEqual(new Set([2009]));
    expect(last.land).toMatch(/^2009,/);
    const metals = inStep('metals').map((v) => v.lastTime.from).sort();
    expect([metals[0], metals.at(-1)].map((d) => fmtMonth(d!))).toEqual(['Mar 2008', 'Jul 2008']);
    expect(last.metals).toMatch(/^March to July 2008,/);
  });

  it('says rightly whether each step came before, at or after the peak', () => {
    const [building, money, metals, land] = STEPS.map((s) => stepSpan(inStep(s.key)));
    expect(isoOfDay(building.to) < '2006-01-01').toBe(true); // years before it
    expect(money.from < dayOf(peak.from) && money.to > dayOf(peak.to)).toBe(true); // right up to it
    expect(metals.from > dayOf(peak.from) && metals.to <= dayOf(peak.to) + 1).toBe(true); // at it
    expect(land.from > dayOf(peak.to)).toBe(true); // after it
  });

  it('puts the steps on the wave in order, either side of its top', () => {
    const at = STEPS.map((s) => stepFromPeak(inStep(s.key)));
    expect(at).toEqual([...at].sort((a, b) => a - b));
    expect(at.map((v) => v > 0)).toEqual([false, false, true, true]);
    expect(WAVE_TOP + at[0]).toBeGreaterThan(8.5); // past the slowdown in the middle
    expect(WAVE_TOP + at[3]).toBeLessThan(18.6);
  });

  it('gives a month, or a stretch of them, on lines that can’t break in the wrong place', () => {
    expect(plain(lastTimeOf({ lastTime: { from: '2002-10-01', note: '' } }).says)).toBe('Oct 2002');
    const curve = lastTimeOf({ lastTime: { from: '2004-09-01', to: '2008-10-31', note: '' } });
    expect(plain(curve.says)).toBe('Sep 2004 to Oct 2008');
    expect(curve.says.split(' ')).toHaveLength(2);
  });

  it('matches the ABS’s own figures', () => {
    const between = (rows: typeof ABS_SAVED.approvals) => rows.filter((p) => p.date >= '1999-01-01' && p.date < '2009-01-01').reduce((a, b) => (b.value > a.value ? b : a));
    const last = (key: string) => views.find((v) => v.key === key)!.lastTime;
    expect(between(ABS_SAVED.approvals)).toEqual({ date: last('approvals').from, value: 18243 });
    expect(last('approvals').note).toBe('peaked at 18,243');
    expect(between(ABS_SAVED.houses).date).toBe(last('commenced').from);
    const fell = changeOnPrevious(ABS_SAVED.landValue).find((p) => p.date.startsWith('2009'))!;
    expect(last('landValue').note).toBe(`down ${Math.abs(fell.value).toFixed(1)}% in a year`);
    expect(last('landValue').from.slice(0, 7)).toBe(fell.date.slice(0, 7));
    const past = sahmRule(ABS_SAVED.unemployment).filter((p) => p.value >= LINES.jobs.showing && p.date > '2008-01-01' && p.date < '2012-01-01');
    expect([past[0].date.slice(0, 7), past.at(-1)!.date.slice(0, 7)]).toEqual([last('unemployment').from.slice(0, 7), last('unemployment').to!.slice(0, 7)]);
    expect(past).toHaveLength(13); // without a break
  });
});

describe('the page’s own sentences', () => {
  /** Views in the given states, and nothing else about them. */
  const inStates = (...states: Array<SignState | null>) => states.map((state) => ({ state }) as SignView);
  const months = (from: number, to: number, showing: (iso: string) => number): Tally[] =>
    Array.from({ length: (to - from + 1) * 12 }, (_, i) => `${from + Math.floor(i / 12)}-${String((i % 12) + 1).padStart(2, '0')}-01`).map((date) => ({ date, showing: showing(date), partly: 0, of: 10 }));

  it('counts the lights', () => {
    const some = inStates('showing', 'showing', 'partly', 'not', null);
    expect(countStates(some)).toEqual({ showing: 2, partly: 1, not: 1, read: 4, unread: 1 });
    expect(signsTitle(some)).toBe('2 of 4 signs of a cycle’s end are showing');
    expect(signsTitle(inStates('showing', 'partly'))).toBe('1 of 2 signs of a cycle’s end is showing');
    expect(signsTitle(inStates('showing', 'showing'))).toBe('All 2 signs of a cycle’s end are showing');
    expect(signsTitle(inStates('partly', 'not'))).toBe('None of the 2 signs of a cycle’s end is showing');
    expect(signsTitle(inStates(null, null))).toBe('None of the signs could be read today');
  });

  it('compares the count with a year ago', () => {
    const yearAgo = (then: number, now: number) => yearAgoSays(months(2025, 2026, (d) => (d < '2026-12' ? then : now)));
    expect(yearAgo(1, 8)).toBe('A year ago, one was showing.');
    expect(yearAgo(3, 8)).toBe('A year ago, three were showing.');
    expect(yearAgo(0, 8)).toBe('A year ago, none were showing.');
    expect(yearAgo(8, 8)).toBe('It was the same a year ago.');
    expect(yearAgoSays([])).toBeNull();
    expect(yearAgoSays(months(2026, 2026, () => 1))).toBeNull();
  });

  it('answers whether it has been this high before, and never leaves out the false alarms', () => {
    const history = (...high: string[]) => plain(beforeSays(months(1986, 2026, (d) => (d === '2026-12-01' || high.includes(d.slice(0, 4)) ? 5 : 1))));
    expect(history('1990', '2008', '2001', '2023')).toBe('Yes, around each of the last two cycle ends, in 1990 and 2008. But also in 2001 and 2023, so a high count isn’t proof of an end.');
    expect(history('1990', '2008')).toBe('Yes, around each of the last two cycle ends, in 1990 and 2008, and at no other time since 1986.');
    expect(history('2008', '2023')).toBe('Yes, around the end of a cycle, in 2008. But also in 2023, so a high count isn’t proof of an end.');
    expect(history('2001', '2023')).toBe('Yes, but not at the end of a cycle: in 2001 and 2023.');
    expect(history()).toBe('No. This is the most since 1986, as far back as these figures go.');
    expect(plain(beforeSays(months(1986, 2026, () => 1)))).toBe('Often: in 100% of months since 1986.');
    expect(plain(beforeSays(months(1986, 2026, (d) => (d >= '2026-10' ? 5 : 1))))).toBe('Not before this stretch.');
    expect(beforeSays([])).toBe('There aren’t enough figures today to say.');
  });

  it('never splits a date or a span of years over two lines', () => {
    expect(keepDates('Below it from 27 Dec 2005 to Oct 2007, and in 2020–21: 3 times.')).toBe(
      'Below it from 27\u00a0Dec\u00a02005 to Oct\u00a02007, and in 2020–\u206021: 3 times.',
    );
    expect(keepDates('It may be up 20% in 2008, or 10 in March 2008.')).toBe('It may be up 20% in 2008, or 10 in March 2008.');
  });

  it('writes a stretch of years short', () => {
    const years = (from: string, to: string) => plain(stretchYears({ from, to }));
    expect([years('2020-02-01', '2020-04-01'), years('2022-11-01', '2024-01-01'), years('1999-05-01', '2001-06-01')]).toEqual(['2020', '2022–24', '1999–2001']);
  });
});

describe('the rules in words', () => {
  it('give the lines the lights go by', () => {
    expect(RULE_WORDS.price.showing).toBe(`it’s 20% or more below its highest in ${countWord(LINES.price.years)} years`);
    expect(RULE_WORDS.price.partly).toBe('it’s 10% to 20% below, or further down but 20% up from its low');
    expect(RULE_WORDS.loans.showing).toBe(`yearly growth is a point or more below its highest in ${countWord(LINES.loans.years)} years`);
    expect(RULE_WORDS.loans.partly).toBe('it’s half a point below, or further down but a point up from its low');
    expect(RULE_WORDS.rates).toMatchObject({ showing: 'they’re up a point or more in a year', partly: 'they’re up half a point' });
    expect(RULE_WORDS.curve.partly).toBe('they’re less than a quarter of a point above');
    expect(RULE_WORDS.land.partly).toBe('it’s up by less than 2%');
    expect(RULE_WORDS.jobs.showing).toBe('its 3-month average is half a point or more above its lowest in a year, the Sahm rule');
    // Written out in the words, so they'd need to change together
    expect([LINES.curve.showing, LINES.land.showing]).toEqual([0, 0]);
  });
});
