// What the health light in the header says, and the panel behind it
// (lib/health-view.ts).

import { describe, expect, it } from 'vitest';
import type { FeedHealth, JobHealth, SourceHealth } from '../src/lib/feed-health';
import { daysAgo, healthIssues, healthLight, healthView, joinDates, placesView, type CopyInUse } from '../src/lib/health-view';
import { auditPropertyData } from '../src/lib/property-audit';
import type { IndicatorAudit } from '../src/lib/scoring/engine';

const NOW = new Date('2026-12-25T02:00:00Z');

const job = (name: string, ok = true, latest: string | null = '2026-12-24'): JobHealth => ({ name, schedule: 'Daily', latest, ageDays: 1, ok });
const source = (publisher: string, name: string, latest: string | null = '2026-11-01', ok = latest !== null): SourceHealth => ({ publisher, name, latest, ageDays: 1, ok });

const GOOD: FeedHealth = {
  jobs: [job('Economic indicators'), job('Location data (SQM)'), job('Daily score')],
  sources: [source('The ABS', 'building approvals'), source('The ABS', 'labour force'), source('The RBA', 'bank bills')],
  late: [],
  failedVideos: [],
  failedChanges: [],
};

const ABS_OFF: FeedHealth = { ...GOOD, sources: [source('The ABS', 'building approvals', null), source('The ABS', 'labour force', null), source('The RBA', 'bank bills')] };
const COPY: CopyInUse = { publisher: 'The ABS', savedOn: '2026-12-23', complete: true };
const STRESS_DUE = { indicator: 'mortgage_stress_rate', latest: '2026-10-01', ageDays: 120, manual: true };

/** Several automations fill each of these tables, so they go unread together. */
const unread = (table: NonNullable<JobHealth['unread']>, ...names: string[]): JobHealth[] => names.map((name) => ({ ...job(name, false, null), unread: table }));
const FACTS_DOWN: FeedHealth = { ...GOOD, jobs: [...GOOD.jobs, ...unread('locations', 'Location pages: SQM history', 'Location pages: ABS and DEWR')] };
const BITCOIN_DOWN: FeedHealth = { ...GOOD, jobs: [...GOOD.jobs, ...unread('bitcoin', 'Bitcoin signal', 'Bitcoin price levels', 'Cowen’s videos to Bitcoin flags')] };

const says = (h: FeedHealth, more?: Parameters<typeof healthIssues>[1]) => healthIssues(h, more).map((i) => i.text);
/** The light as it reads in the header: "1 source offline". */
const light = (h: FeedHealth, more?: Parameters<typeof healthIssues>[1]) => {
  const { tone, count, noun, state } = healthLight(h, healthIssues(h, more));
  return [tone, [count || '', noun, state].filter(Boolean).join(' ')];
};

describe('the light', () => {
  it('is green when nothing is wrong', () => {
    expect(light(GOOD)).toEqual(['go', 'All good']);
  });

  it('is amber for what sorts itself out, and says which', () => {
    expect(light(ABS_OFF)).toEqual(['caution', '1 source offline']);
    expect(light({ ...ABS_OFF, sources: ABS_OFF.sources.map((s) => ({ ...s, latest: null, ok: false })) })).toEqual(['caution', '2 sources offline']);
    expect(light({ ...GOOD, sources: [source('The World Bank', 'metal and oil prices', '2026-08-01', false)] })).toEqual(['caution', '1 source late']);
    expect(light({ ...GOOD, late: [STRESS_DUE] })).toEqual(['caution', '1 figure due']);
    expect(light({ ...ABS_OFF, late: [STRESS_DUE] })).toEqual(['caution', '2 things to check']);
  });

  it('is red when something needs a person', () => {
    expect(light({ ...GOOD, jobs: [job('Economic indicators', false, '2026-12-10')] })).toEqual(['danger', '1 thing to check']);
    expect(light({ ...ABS_OFF, failedVideos: [{ title: 'Risk', attempts: 3 }] })).toEqual(['danger', '2 things to check']);
    expect(light(FACTS_DOWN)).toEqual(['danger', '1 thing to check']);
    expect(light(BITCOIN_DOWN)).toEqual(['danger', '1 thing to check']);
  });
});

describe('what it says is wrong', () => {
  it('names a stopped workflow and when it last ran, worst first', () => {
    const h = { ...ABS_OFF, jobs: [job('Daily score', false, '2026-12-20'), job('Bitcoin signal', false, null)] };
    expect(says(h)).toEqual([
      'Daily score: nothing new since 20 Dec 2026, so it may have stopped.',
      'Bitcoin signal: nothing saved, so it may have stopped.',
      'The ABS can’t be reached right now. Its figures are missing from the Cycle page until it’s back.',
    ]);
  });

  it('says a publisher is offline once, and whether the Cycle page has a copy', () => {
    expect(says(ABS_OFF, { copy: COPY })).toEqual(['The ABS can’t be reached right now. Its figures on the Cycle page come from a copy saved on 23 Dec.']);
    expect(says(ABS_OFF, { copy: { ...COPY, complete: false } })[0]).toMatch(/Some of its figures on the Cycle page come from a copy/);
    // The copy is the ABS's, so it says nothing about anyone else
    const rbaOff = { ...GOOD, sources: [source('The RBA', 'bank bills', null)] };
    expect(says(rbaOff, { copy: COPY })[0]).toMatch(/^The RBA can’t be reached right now\. Its figures are missing/);
  });

  it('names the file when only one of a publisher’s is unreadable', () => {
    const h = { ...GOOD, sources: [source('The ABS', 'building approvals', null), source('The ABS', 'labour force')] };
    expect(says(h)[0]).toMatch(/^The ABS’s building approvals can’t be read right now/);
  });

  it('reminds about a figure entered by hand, but calls a silent feed stopped', () => {
    expect(says({ ...GOOD, late: [STRESS_DUE] })).toEqual(['Mortgage stress is entered by hand, and the last figure is from 1 Oct 2026. A newer one should be out.']);
    const feed = { indicator: 'credit_growth', latest: '2026-07-01', ageDays: 170, manual: false };
    expect(says({ ...GOOD, late: [feed] })).toEqual(['Credit growth: the newest reading is from 1 Jul 2026, so its feed may have stopped.']);
  });

  it('blames the workflow, not each indicator, when the whole run has stopped', () => {
    const late = ['credit_growth', 'wage_growth'].map((indicator) => ({ indicator, latest: '2026-07-01', ageDays: 170, manual: false }));
    expect(says({ ...GOOD, jobs: [job('Economic indicators', false, '2026-12-01')], late })).toHaveLength(1);
  });

  it('counts a table it can’t read as one fault, and doesn’t say its automations stopped', () => {
    expect(says(FACTS_DOWN, { factsError: 'permission denied' })).toEqual([
      'The location pages’ figures couldn’t be read, so their two automations can’t be checked (permission denied).',
    ]);
    expect(says(BITCOIN_DOWN)).toEqual(['Bitcoin’s tables couldn’t be read, so its three automations can’t be checked.']);
  });

  it('lists videos and flag changes that failed', () => {
    const h = { ...GOOD, failedVideos: [{ title: 'Risk', attempts: 3 }], failedChanges: [{ flag: 'Rate cuts', note: 'No flag called x' }, { flag: 'M2', note: null }] };
    expect(says(h)).toEqual([
      'The video “Risk” couldn’t be analysed (3 of 3 tries).',
      'A change to the flag “Rate cuts” didn’t apply: No flag called x',
      'A change to the flag “M2” didn’t apply.',
    ]);
  });
});

describe('days', () => {
  it('counts them in Adelaide, where the readings arrive', () => {
    // 2 am UTC on the 25th is midday there; 6 pm UTC on the 24th is already the 25th
    expect(daysAgo('2026-12-25', NOW)).toBe('today');
    expect(daysAgo('2026-12-24T18:00:00Z', NOW)).toBe('today');
    expect(daysAgo('2026-12-24', NOW)).toBe('yesterday');
    expect(daysAgo('2026-10-01', NOW)).toBe('85 days ago');
  });

  it('gives the year once when every date shares it', () => {
    expect(joinDates(['2026-02-15', '2026-02-27'])).toBe('15 Feb and 27 Feb 2026');
    expect(joinDates(['2025-12-30', '2026-01-02'])).toBe('30 Dec 2025 and 2 Jan 2026');
  });
});

describe('odd location readings', () => {
  const p = (location: string, metric_name: string, date: string, value: number) => ({ location, metric_name, date, value, source: null });

  it('shows each with its date and what’s odd about it', () => {
    const view = placesView(auditPropertyData([p('Tamworth NSW', 'annual_growth', '2026-02-15', 43.34), p('Tamworth NSW', 'annual_growth', '2026-08-01', 21.5)]));
    expect(view.odd).toEqual([
      { name: 'Tamworth, growth', value: '43.34%', note: '15 Feb 2026. Above 25%. Plausible for a narrow sub-market sample, not for a whole city.' },
    ]);
  });

  it('shows a value flagged on two dates once', () => {
    const view = placesView(auditPropertyData([p('Albany WA', 'vacancy_rate', '2026-02-15', 0), p('Albany WA', 'vacancy_rate', '2026-02-17', 0)]));
    expect(view.odd).toHaveLength(1);
    expect(view.odd[0].note).toMatch(/^15 Feb and 17 Feb 2026\. Exactly 0\./);
  });

  it('counts the readings saved twice, and groups them by location', () => {
    const twice = (metric: string, value: number) => [p('Adelaide SA', metric, '2026-02-15', value), p('Adelaide SA', metric, '2026-02-27', value)];
    const view = placesView(auditPropertyData([...twice('median_price', 1020000), ...twice('days_on_market', 24), p('Adelaide SA', 'median_price', '2026-08-01', 955000)]));
    expect(view.repeated).toBe(2);
    expect(view.repeats).toEqual([{ name: 'Adelaide', dates: '15 Feb and 27 Feb 2026', count: 2 }]);
    expect(view.missing).toBe('Not in the newest set, from 1 Aug 2026: days on market. The pages carry those over from an older one.');
  });
});

describe('the panel', () => {
  const audit = (indicator: string, more: Partial<IndicatorAudit>): IndicatorAudit =>
    ({ indicator, weight: 10, weight_pct: 10, can_trend: true, cadence_blocks_trend: false, expected_frequency: 'monthly', point_count: 3, latest_date: '2026-11-01', sources: { history: 3 }, ...more }) as IndicatorAudit;
  const view = (health: FeedHealth, audits: IndicatorAudit[] = []) =>
    healthView({
      health,
      audit: audits,
      places: auditPropertyData([]),
      adjustments: { annualized: ['building_approvals'], changesOnly: ['interest_rate'], dropped: [{ indicator: 'credit_growth', date: '2026-08-01', value: 86 }] } as Parameters<typeof healthView>[0]['adjustments'],
      now: NOW,
    });

  it('sums up the automations in a sentence', () => {
    expect(view(GOOD).lead).toBe('Every automation has run on schedule, and every source is up to date.');
    expect(view(ABS_OFF).lead).toBe('Every automation has run on schedule.');
    expect(view({ ...GOOD, jobs: [job('A', false), job('B'), job('C')] }).lead).toBe('One of the three automations is late.');
    // It never says more than it checked
    expect(view(BITCOIN_DOWN).lead).toBe('Every automation that could be checked has run on schedule.');
  });

  it('shows each automation as on time, late or not checked', () => {
    const { automations } = view({ ...BITCOIN_DOWN, jobs: [job('Daily score'), job('Location data (SQM)', false, '2026-11-27'), BITCOIN_DOWN.jobs[3]] });
    expect(automations.map((r) => [r.tone, r.figure])).toEqual([
      ['go', '24 Dec'],
      ['danger', 'Late, 27 Nov'],
      ['steel', 'Not checked'],
    ]);
  });

  it('has a row for each publisher, those with something wrong first', () => {
    const h = { ...GOOD, sources: [source('State Street', 'US home builders’ share prices', '2026-12-23'), source('The ABS', 'building approvals', null)] };
    expect(view(h).sources).toEqual([
      { name: 'The ABS', note: 'Building approvals', tone: 'caution', figure: 'Offline' },
      // Only the first letter changes, so "US" keeps its capitals
      { name: 'State Street', note: 'US home builders’ share prices', tone: 'go', figure: '23 Dec' },
    ]);
  });

  it('says how much of the score can’t show a trend, and why', () => {
    const { trendless } = view(GOOD, [
      audit('household_debt_gdp', { weight_pct: 21.7, can_trend: false, cadence_blocks_trend: true, expected_frequency: 'quarterly' }),
      audit('credit_growth', { weight_pct: 6.5, can_trend: false }),
      audit('interest_rate', { weight_pct: 21.7 }),
    ]);
    expect(trendless.share).toBe(28);
    expect(trendless.rows.map((r) => [r.name, r.why])).toEqual([
      ['Household debt', 'Quarterly figures come too far apart for the three months it looks at.'],
      ['Credit growth', 'Fewer than two readings in the last three months.'],
    ]);
  });

  it('says what the site changes in the data before it uses it', () => {
    const { adjustments } = view(GOOD);
    expect(adjustments).toHaveLength(3);
    expect(adjustments[0]).toMatch(/^Building approvals arrive monthly\. /);
    expect(adjustments[2]).toBe('Credit growth: 86 on 1 Aug 2026 was left out as impossible, which usually means a broken feed.');
  });

  it('says where each indicator’s readings came from', () => {
    const { readings } = view(GOOD, [audit('credit_growth', { point_count: 4, sources: { history: 3, 'RBA D1': 1 } }), audit('wage_growth', { point_count: 0, latest_date: null, sources: {} })]);
    expect(readings[0]).toEqual({ name: 'Credit growth', from: '4 readings, 3 from the daily feed and 1 from the RBA', date: '1 Nov 2026', age: '54 days ago' });
    expect(readings[1]).toMatchObject({ from: 'No readings', date: '—', age: '' });
  });
});
