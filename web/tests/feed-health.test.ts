import { describe, it, expect } from 'vitest';
import { buildFeedHealth, MAX_AGE_DAYS, type FeedHealth } from '../src/lib/feed-health';
import { healthIssues, healthLight } from '../src/lib/health-view';
import { INDICATORS_CONFIG } from '../src/lib/scoring/config';
import type { SeriesMap } from '../src/lib/scoring/engine';

const NOW = new Date('2026-11-02T12:00:00Z');

// Everything on schedule: dated the way the feeds date them today
const pt = (date: string) => ({ date, value: 1, source: 'history' });
const series: SeriesMap = {
  interest_rate: [pt('2026-11-02')],
  auction_clearance_rate: [pt('2026-10-31')],
  rental_vacancy_rate: [pt('2026-09-01')],
  building_approvals: [pt('2026-09-01')],
  unemployment_rate: [pt('2026-09-01')],
  credit_growth: [pt('2026-09-01')],
  mortgage_stress_rate: [pt('2026-09-01')],
  wage_growth: [pt('2026-06-01')],
  household_debt_gdp: [pt('2026-06-01')],
};
const propertyData = [{ date: '2026-10-23', location: 'Perth WA', metric_name: 'median_price', value: 1 }];
const scoreHistory = [{ score_date: '2026-11-01' }];
const log = { logged_at: '2026-11-01T19:31:08+00:00' } as NonNullable<Parameters<typeof buildFeedHealth>[0]['btc']>['latest'];
const video = { video_id: 'a', title: 'A', published_at: '2026-11-01T10:00:00+00:00', url: null, summary: null, stance: null, key_levels: null, status: 'analysed', attempts: 1 };
const average = { week_ending: '2026-10-25', average_usd: 67400, checked_at: '2026-11-01T21:00:09+00:00' };
const btc = { average, latest: log, videos: [video], changes: [] };
// location_facts: the Monday run's newest SQM week, and DEWR's newest quarter (out in October)
const locationFacts = { sqm: '2026-10-30', dewr: '2026-06-30' };
const base = { series, propertyData, scoreHistory, btc, locationFacts, now: NOW };

/** What the light in the header would show. */
const light = (h: FeedHealth) => healthLight(h, healthIssues(h)).tone;

/** Is this indicator late `days` after `date`, when its newest reading is dated `reading`? */
function isLate(indicator: string, reading: string, date: string, days = 0): boolean {
  const now = new Date(Date.parse(`${date}T12:00:00Z`) + days * 86_400_000);
  return buildFeedHealth({ ...base, now, series: { ...series, [indicator]: [pt(reading)] } }).late.some((l) => l.indicator === indicator);
}

describe('buildFeedHealth', () => {
  it('is healthy when every feed is on schedule, allowing for publication lag', () => {
    const h = buildFeedHealth(base);
    expect(h.jobs.map((j) => j.ok)).toEqual([true, true, true, true, true, true, true, true]);
    expect(h.late).toEqual([]);
    expect(light(h)).toBe('go');
  });

  it('flags a workflow that stopped running', () => {
    const h = buildFeedHealth({ ...base, series: { ...series, interest_rate: [pt('2026-10-12')] } });
    expect(h.jobs.find((j) => j.name === 'Economic indicators')?.ok).toBe(false);
    expect(light(h)).toBe('danger');
  });

  it('flags the Bitcoin signal after three days without a reading', () => {
    const stale = { ...log!, logged_at: '2026-10-29T19:31:08+00:00' };
    const h = buildFeedHealth({ ...base, btc: { ...btc, latest: stale } });
    expect(h.jobs.find((j) => j.name === 'Bitcoin signal')?.ok).toBe(false);
  });

  it('lets the Bitcoin levels miss a few days, but not more than a week', () => {
    const levels = (checked_at: string) =>
      buildFeedHealth({ ...base, btc: { ...btc, average: { ...average, checked_at } } }).jobs.find((j) => j.name === 'Bitcoin price levels')?.ok;
    expect(levels('2026-10-26T21:00:09+00:00')).toBe(true);
    expect(levels('2026-10-24T21:00:09+00:00')).toBe(false);
    // Nothing saved yet, or the table was emptied
    expect(buildFeedHealth({ ...base, btc: { ...btc, average: null } }).jobs.filter((j) => !j.ok).map((j) => j.name)).toEqual(['Bitcoin price levels']);
  });

  it('a late automatic feed is a fault; a late manual indicator is only a reminder', () => {
    const feed = buildFeedHealth({ ...base, series: { ...series, credit_growth: [pt('2026-07-01')] } });
    expect(feed.late.map((l) => l.indicator)).toEqual(['credit_growth']);
    expect(feed.late[0].manual).toBe(false);
    expect(light(feed)).toBe('danger');

    const manual = buildFeedHealth({ ...base, series: { ...series, mortgage_stress_rate: [pt('2026-06-01')] } });
    expect(manual.late.map((l) => l.indicator)).toEqual(['mortgage_stress_rate']);
    expect(manual.late[0].manual).toBe(true);
    expect(light(manual)).toBe('caution');
  });

  it('household debt has a feed now, so a late reading of it is a fault', () => {
    const h = buildFeedHealth({ ...base, series: { ...series, household_debt_gdp: [pt('2025-12-01')] } });
    expect(h.late.map((l) => l.indicator)).toEqual(['household_debt_gdp']);
    expect(h.late[0].manual).toBe(false);
    expect(light(h)).toBe('danger');
  });

  it('counts an indicator with no data at all as late', () => {
    const { wage_growth: _gone, ...rest } = series;
    const h = buildFeedHealth({ ...base, series: rest });
    expect(h.late.find((l) => l.indicator === 'wage_growth')?.ageDays).toBeNull();
  });

  it('has a limit for every indicator it checks', () => {
    const checked = Object.entries(INDICATORS_CONFIG).filter(([, c]) => c.expected_frequency).map(([name]) => name);
    expect(Object.keys(MAX_AGE_DAYS).sort()).toEqual(checked.sort());
  });

  // The longest normal wait for each indicator: its newest reading, and the day the next one came out (or is due)
  it.each([
    ['unemployment_rate', '2026-07-01', '2026-09-24'],
    ['building_approvals', '2026-10-01', '2027-01-11'],
    ['credit_growth', '2026-03-01', '2026-06-03'],
    ['rental_vacancy_rate', '2025-07-01', '2025-09-16'],
    ['wage_growth', '2026-09-01', '2027-02-23'],
    ['auction_clearance_rate', '2024-09-28', '2024-10-12'], // no report on the long weekend
    ['auction_clearance_rate', '2025-12-13', '2026-02-07'], // none over summer
    ['mortgage_stress_rate', '2025-12-01', '2026-03-10'],
    ['household_debt_gdp', '2026-06-01', '2027-03-15'],
  ])('%s: the %s reading is on schedule until the next on %s, then late if that never arrives', (indicator, reading, nextOut) => {
    expect(isLate(indicator, reading, nextOut, 1)).toBe(false); // the daily run saves it the next morning
    expect(isLate(indicator, reading, nextOut, 28)).toBe(true);
  });

  it('only gives the auction report the long limit for its last one before summer', () => {
    expect(isLate('auction_clearance_rate', '2026-12-12', '2027-01-20')).toBe(false);
    expect(isLate('auction_clearance_rate', '2026-12-05', '2026-12-28')).toBe(true); // stopped before the break
    expect(isLate('auction_clearance_rate', '2027-02-06', '2027-03-01')).toBe(true);
  });

  it('reports failed videos and flag changes that did not apply', () => {
    const h = buildFeedHealth({
      ...base,
      btc: {
        ...btc,
        videos: [video, { ...video, video_id: 'b', title: 'B', status: 'failed', attempts: 3 }],
        changes: [{ action: 'update', flag_key: 'x', flag_label: null, score_modifier: null, reason: null, status: 'failed', apply_note: 'No flag called x', created_at: '2026-11-02' }],
      },
    });
    expect(h.failedVideos).toEqual([{ title: 'B', attempts: 3 }]);
    expect(h.failedChanges).toEqual([{ flag: 'x', note: 'No flag called x' }]);
    expect(light(h)).toBe('danger');
  });

  it('says Bitcoin’s automations went unchecked when its tables can’t be read', () => {
    const h = buildFeedHealth({ ...base, btc: null });
    expect(h.jobs.filter((j) => j.unread).map((j) => [j.name, j.unread])).toEqual([
      ['Bitcoin signal', 'bitcoin'],
      ['Bitcoin price levels', 'bitcoin'],
      ['Cowen’s videos to Bitcoin flags', 'bitcoin'],
    ]);
    expect(h.jobs.filter((j) => j.ok)).toHaveLength(5);
    expect(light(h)).toBe('danger');
  });

  it('flags the location pages\' SQM history when the Monday run stops saving it', () => {
    const h = buildFeedHealth({ ...base, locationFacts: { ...locationFacts, sqm: '2026-10-09' } });
    expect(h.jobs.find((j) => j.name === 'Location pages: SQM history')).toMatchObject({ ok: false, ageDays: 24 });
    expect(h.jobs.find((j) => j.name === 'Location data (SQM)')?.ok).toBe(true);
    expect(light(h)).toBe('danger');
  });

  it('allows for DEWR publishing months after a quarter ends, then flags the monthly feed', () => {
    // March's quarter still newest in early November: DEWR's June release is late, not the feed
    const waiting = buildFeedHealth({ ...base, locationFacts: { ...locationFacts, dewr: '2026-03-31' } });
    expect(waiting.jobs.find((j) => j.name === 'Location pages: ABS and DEWR')).toMatchObject({ ok: true, ageDays: 216 });

    const stopped = buildFeedHealth({ ...base, locationFacts: { ...locationFacts, dewr: '2025-12-31' } });
    expect(stopped.jobs.find((j) => j.name === 'Location pages: ABS and DEWR')?.ok).toBe(false);
    expect(light(stopped)).toBe('danger');
  });

  it('tells location_facts with nothing in it from location_facts it couldn’t read', () => {
    const pages = (error?: string) => {
      const h = buildFeedHealth({ ...base, locationFacts: { sqm: null, dewr: null, error } });
      expect(light(h)).toBe('danger');
      return h.jobs.filter((j) => j.name.startsWith('Location pages')).map((j) => [j.ok, j.unread]);
    };
    expect(pages()).toEqual([[false, undefined], [false, undefined]]);
    expect(pages('permission denied')).toEqual([[false, 'locations'], [false, 'locations']]);
  });

  it('leaves the location-page feeds out when they can\'t be read at all', () => {
    const h = buildFeedHealth({ ...base, locationFacts: null });
    expect(h.jobs.some((j) => j.name.startsWith('Location pages'))).toBe(false);
    expect(light(h)).toBe('go');
  });

  it('checks the publishers\' files behind /cycle by their own limits', () => {
    const onTime = { publisher: 'The World Bank', name: 'metal and oil prices', latest: '2026-10-01', limitDays: 80 };
    const h = buildFeedHealth({ ...base, siteSources: [onTime] });
    expect(h.sources).toEqual([{ publisher: 'The World Bank', name: 'metal and oil prices', latest: '2026-10-01', ageDays: 32, ok: true }]);
    expect(light(h)).toBe('go');
    // A file the site couldn't read has no newest figure, which is late. It comes
    // back by itself, so it's worth knowing rather than something to fix.
    const unread = buildFeedHealth({ ...base, siteSources: [onTime, { publisher: 'State Street', name: 'US home builders’ share prices', latest: null, limitDays: 10 }] });
    expect(unread.sources[1]).toMatchObject({ latest: null, ok: false });
    expect(light(unread)).toBe('caution');
  });
});
