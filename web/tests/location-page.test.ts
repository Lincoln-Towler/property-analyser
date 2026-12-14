// A location's own page (/locations/[slug]): the score breakdown, its address
// and rank, the long-run summaries and the EMPIRICAL checklist.

import { describe, it, expect } from 'vitest';
import type { PropertyPoint } from '../src/lib/scoring/engine';
import { locationScore, locationScoreParts, type LocationMetrics, type ScoredLocation } from '../src/lib/scoring/location';
import {
  absAreaKind,
  belowPeak,
  financialYear,
  industryMix,
  lastPerMonth,
  listingMonths,
  listingsSummary,
  populationSummary,
  unemploymentSummary,
  worstFall,
  type LocationFact,
  type LocationProject,
} from '../src/lib/location-facts';
import { checklistSummary, empiricalChecklist, fmtMonthLong, fmtMonthRange } from '../src/lib/location-checklist';
import { areaLabel, joinNames, locationFromSlug, locationSlug, ordinal, rankText, shortName, verdictSentence } from '../src/lib/location-page';

// The rules as they were written before the breakdown existed, kept here so the
// refactor can be checked against them.
function scoreBeforeBreakdown(m: LocationMetrics): number {
  const ok = (v: number | undefined): v is number => v !== undefined && !Number.isNaN(v);
  let score = 50;
  const g = m.annual_growth?.value;
  if (ok(g) && g > 10) score += 15;
  else if (ok(g) && g > 5) score += 10;
  else if (ok(g) && g > 0) score += 5;
  else if (ok(g) && g < 0) score -= 10;
  const y = m.rental_yield?.value;
  if (ok(y) && y > 4) score += 10;
  else if (ok(y) && y > 3) score += 5;
  const v = m.vacancy_rate?.value;
  if (ok(v) && v < 1) score += 15;
  else if (ok(v) && v < 2) score += 10;
  else if (ok(v) && v > 3) score -= 10;
  const d = m.days_on_market?.value;
  if (ok(d) && d < 30) score += 10;
  else if (ok(d) && d > 60) score -= 5;
  return Math.max(0, Math.min(100, score));
}

const reading = (value: number | undefined) => (value === undefined ? undefined : { value, date: '2026-12-04' });

describe('locationScoreParts', () => {
  it('adds up to exactly what the rules gave before, edges and gaps included', () => {
    const growth = [undefined, NaN, -3, -0.01, 0, 0.01, 5, 5.01, 10, 10.01, 25];
    const yields = [undefined, 0, 3, 3.01, 4, 4.01, 7];
    const vacancy = [undefined, 0, 0.99, 1, 1.99, 2, 3, 3.01, 6];
    const days = [undefined, 0, 29, 30, 60, 61, 120];
    let checked = 0;
    for (const g of growth)
      for (const y of yields)
        for (const v of vacancy)
          for (const d of days) {
            const m: LocationMetrics = {
              annual_growth: reading(g),
              rental_yield: reading(y),
              vacancy_rate: reading(v),
              days_on_market: reading(d),
            };
            expect(locationScore(m)).toBe(scoreBeforeBreakdown(m));
            checked++;
          }
    expect(checked).toBe(11 * 7 * 9 * 7);
  });

  it("breaks Wodonga's 80 into its four readings", () => {
    const parts = locationScoreParts({
      annual_growth: reading(4.8),
      rental_yield: reading(4.24),
      vacancy_rate: reading(0.92),
      days_on_market: reading(33),
    });
    expect(parts.map((p) => [p.metric, p.points, p.nextStep])).toEqual([
      ['annual_growth', 5, 'over 5% gives +10'],
      ['rental_yield', 10, null],
      ['vacancy_rate', 15, null],
      ['days_on_market', 0, 'under 30 gives +10'],
    ]);
  });

  it('names the next band up from a loss, and treats a missing reading as no points', () => {
    const [growth, , vacancy, days] = locationScoreParts({ annual_growth: reading(-0.6), vacancy_rate: reading(3.5) });
    expect(growth).toMatchObject({ points: -10, nextStep: 'any rise gives +5' });
    expect(vacancy).toMatchObject({ points: -10, nextStep: 'under 2% gives +10' });
    expect(days).toMatchObject({ points: 0, reading: undefined });
  });
});

const NAMES = [
  'Sydney NSW',
  'Brisbane QLD',
  'Perth WA',
  'Adelaide SA',
  'Tamworth NSW',
  'Newcastle NSW',
  'Albany WA',
  'Geelong VIC',
  'Sale VIC',
  'Port-Adelaide SA',
  'Wodonga VIC',
];

describe('a location page address', () => {
  it('gives each location its own slug, and finds the location from it', () => {
    expect(locationSlug('Wodonga VIC')).toBe('wodonga-vic');
    expect(locationSlug('Port-Adelaide SA')).toBe('port-adelaide-sa');
    expect(new Set(NAMES.map(locationSlug)).size).toBe(NAMES.length);
    for (const name of NAMES) expect(locationFromSlug(NAMES, locationSlug(name))).toBe(name);
    expect(locationFromSlug(NAMES, 'nowhere-vic')).toBeNull();
  });

  it('drops the state for names in a sentence', () => {
    expect(shortName('Newcastle NSW')).toBe('Newcastle');
    expect(shortName('Port-Adelaide SA')).toBe('Port-Adelaide');
  });
});

describe('rankText', () => {
  // The live scores on 14 Dec 2026.
  const scores: Array<[string, number]> = [
    ['Perth WA', 90],
    ['Port-Adelaide SA', 90],
    ['Albany WA', 85],
    ['Newcastle NSW', 80],
    ['Sale VIC', 80],
    ['Wodonga VIC', 80],
    ['Adelaide SA', 75],
    ['Tamworth NSW', 75],
    ['Brisbane QLD', 55],
    ['Geelong VIC', 55],
    ['Sydney NSW', 45],
  ];
  const scored = scores.map(([location, score]) => ({ location, score, metrics: {}, latestDate: null }) as ScoredLocation);

  it('shares a place between ties, and names who it shares with', () => {
    expect(rankText(scored, 'Wodonga VIC')).toBe('Joint 4th of 11, level with Newcastle and Sale');
    expect(rankText(scored, 'Perth WA')).toBe('Joint 1st of 11, level with Port-Adelaide');
    expect(rankText(scored, 'Albany WA')).toBe('3rd of 11');
    expect(rankText(scored, 'Sydney NSW')).toBe('11th of 11');
  });

  it('spells ordinals and lists the way a person would', () => {
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 101].map(ordinal)).toEqual(['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '22nd', '101st']);
    expect(joinNames(['A'])).toBe('A');
    expect(joinNames(['A', 'B'])).toBe('A and B');
    expect(joinNames(['A', 'B', 'C'])).toBe('A, B and C');
  });
});

// ---- Wodonga's figures, a few of each ----

const fact = (metric_name: string, as_of: string, value: number, detail = ''): LocationFact => ({
  metric_name,
  detail,
  as_of,
  value,
  source: 'test',
  source_url: null,
});

const AGES = ['under 30 days', '30 to 60 days', '60 to 90 days', '90 to 180 days', 'over 180 days'];
const listing = (as_of: string, counts: number[]) => counts.map((n, i) => fact('listings', as_of, n, AGES[i]));

// 30 months of asking prices: up to 100, a fall to 88.2, then a recovery to 95.
const prices: LocationFact[] = Array.from({ length: 30 }, (_, i) => {
  const value = i < 10 ? 91 + i : i < 20 ? 100 - (i - 9) * 1.18 : 88.2 + (i - 19) * 0.62;
  const month = String((i % 12) + 1).padStart(2, '0');
  return fact('asking_price', `${2017 + Math.floor(i / 12)}-${month}-20`, Math.round(value * 1000) / 1000, '3-bed houses');
});

const WODONGA: LocationFact[] = [
  ...[42666, 43207, 43357, 43803, 44203, 44717].map((v, i) => fact('population', `${2020 + i}-06-30`, v)),
  fact('net_overseas_migration', '2025-06-30', 176),
  fact('net_internal_migration', '2025-06-30', 68),
  fact('industry_share', '2021-08-10', 16.9, 'Health care and social assistance'),
  fact('industry_share', '2021-08-10', 11.6, 'Public administration and safety'),
  fact('industry_share', '2021-08-10', 3.5, 'Inadequately described or not stated'),
  fact('industry_share', '2016-08-09', 14.7, 'Health care and social assistance'),
  fact('labour_force', '2025-06-30', 23806),
  fact('unemployed', '2025-06-30', 1323),
  fact('unemployment_rate', '2025-06-30', 5.6),
  fact('labour_force', '2026-06-30', 23749),
  fact('unemployed', '2026-06-30', 1030),
  fact('unemployment_rate', '2026-06-30', 4.3),
  ...listing('2025-11-30', [70, 50, 30, 36, 30]),
  ...listing('2026-11-30', [87, 64, 38, 53, 43]),
  ...listing('2026-10-31', [90, 60, 40, 50]), // one age missing: not a full month
  ...prices,
];

const project = (name: string, status: LocationProject['status'], value_m: number | null, distance_km: number | null): LocationProject => ({
  name,
  category: 'test',
  status,
  value_m,
  start_year: null,
  finish_year: null,
  distance_km,
  summary: '',
  source_name: 'Owner',
  source_url: 'https://example.org',
  checked_on: '2026-12-14',
});

const PROJECTS = [
  project('Hospital', 'under_construction', 558, 6.5),
  project('Wastewater', 'under_construction', 73, 6),
  project('Battery', 'committed', null, 9),
  project('Far away', 'under_construction', 900, 80),
  project('Factory', 'complete', null, 1.7),
  project('Hydrogen', 'cancelled', null, 6),
];

const row = (metric_name: string, date: string, value: number, source: string): PropertyPoint => ({
  location: 'Wodonga VIC',
  metric_name,
  date,
  value,
  source,
});

const ROWS: PropertyPoint[] = [
  row('vacancy_rate', '2026-11-01', 0.92, 'SQM vacancy rate (monthly)'),
  row('rental_yield', '2026-12-04', 4.24, 'SQM gross yield (asking rent / asking price), 3-bed houses, 13-wk avg'),
  row('annual_growth', '2026-04-18', 16.4, 'Hotspotting'),
  row('annual_growth', '2026-10-23', 7.3, 'SQM asking price change vs year earlier, 3-bed houses, 13-wk avg'),
  row('annual_growth', '2026-12-04', 4.8, 'SQM asking price change vs year earlier, 3-bed houses, 13-wk avg'),
  row('days_on_market', '2026-11-01', 33, 'Hotspotting Nov 2026: median selling time (snapshot 30 Nov)'),
];

describe('long-run summaries', () => {
  it('finds the deepest fall from a high to a later low, and the distance from the peak', () => {
    const points = [100, 120, 90, 130, 117, 125].map((value, i) => ({ date: `2020-0${i + 1}-01`, value }));
    expect(worstFall(points)).toMatchObject({ peak: { value: 120 }, trough: { value: 90 }, pct: 25 });
    expect(belowPeak(points)).toMatchObject({ peak: { value: 130 }, latest: { value: 125 } });
    expect(belowPeak(points)!.pct).toBeCloseTo(3.85, 2);
    expect(worstFall([1, 2, 3].map((value, i) => ({ date: `2020-0${i + 1}-01`, value })))).toBeNull();
  });

  it('keeps one asking price a month, the latest', () => {
    const p = lastPerMonth([
      { date: '2026-11-27', value: 2 },
      { date: '2026-12-04', value: 3 },
      { date: '2026-11-20', value: 1 },
      { date: '2026-12-11', value: 4 },
    ]);
    expect(p).toEqual([
      { date: '2026-11-27', value: 2 },
      { date: '2026-12-11', value: 4 },
    ]);
  });

  it('totals homes for sale only from complete months, against the same month a year earlier', () => {
    const months = listingMonths(WODONGA);
    expect(months.map((m) => [m.date, m.total])).toEqual([
      ['2025-11-30', 216],
      ['2026-11-30', 285],
    ]);
    const s = listingsSummary(months)!;
    expect(Math.round(s.changePct!)).toBe(32);
    expect(Math.round(s.over90Pct)).toBe(34);
  });

  it('compares unemployment with the same quarter a year earlier', () => {
    const u = unemploymentSummary(WODONGA)!;
    expect(u.latest).toEqual({ date: '2026-06-30', value: 4.3 });
    expect(u.yearAgo).toEqual({ date: '2025-06-30', value: 5.6 });
    expect(unemploymentSummary([fact('unemployment_rate', '2026-06-30', 4.3)])!.yearAgo).toBeNull();
    expect(unemploymentSummary([fact('labour_force', '2026-06-30', 23749)])).toBeNull();
  });

  it('summarises population and migration for the latest year', () => {
    const p = populationSummary(WODONGA)!;
    expect(p.latest.value).toBe(44717);
    expect(p.yearGrowthPct).toBeCloseTo(1.16, 2);
    expect(p.sinceFirstPct).toBeCloseTo(4.81, 2);
    expect([p.netOverseas, p.netInternal]).toEqual([176, 68]);
  });

  it('ranks industries from the latest Census and leaves out "not stated"', () => {
    const mix = industryMix(WODONGA)!;
    expect(mix.date).toBe('2021-08-10');
    expect(mix.shares.map((s) => s.industry)).toEqual(['Health care and social assistance', 'Public administration and safety']);
  });

  it('labels financial years and months', () => {
    expect(financialYear('2025-06-30')).toBe('2024–25');
    expect(fmtMonthLong('2026-06-30')).toBe('June 2026');
  });
});

describe('the EMPIRICAL checklist', () => {
  const checks = empiricalChecklist({ facts: WODONGA, projects: PROJECTS, propertyRows: ROWS });

  it("keeps Hotspotting's nine names, word for word and in order", () => {
    expect(checks.map((c) => c.letter).join('')).toBe('EMPIRICAL');
    expect(checks.map((c) => c.name)).toEqual([
      'Economy',
      'Market size',
      'Population',
      'Infrastructure',
      'Rental market',
      'Increasing employment',
      'Capital growth',
      'Acceleration',
      'Low risk',
    ]);
  });

  it("runs each test on Wodonga's own figures", () => {
    const by = Object.fromEntries(checks.map((c) => [c.name, c]));
    expect(by.Economy).toMatchObject({ status: 'pass', finding: 'Health care and social assistance employs 16.9% of working residents', source: 'ABS Census, 2021' });
    expect(by.Population).toMatchObject({ status: 'pass', finding: '44,717 people in June 2025, up 4.8% since 2020', source: 'ABS, June 2025' });
    expect(by.Infrastructure).toMatchObject({
      status: 'pass',
      finding: '3 projects committed or being built, worth $631m where a value is published',
      source: 'Project owners, checked December 2026',
    });
    expect(by['Rental market']).toMatchObject({ status: 'pass', finding: 'Vacancy 0.9%, yield 4.2%', source: "SQM, Nov '26 and Dec '26" });
    expect(by['Increasing employment']).toMatchObject({ status: 'pass', finding: 'Unemployment 4.3%, down from 5.6% a year earlier', source: 'DEWR, June 2026' });
    expect(by['Low risk']).toMatchObject({ status: 'pass', finding: 'Fell 11.8%, October 2017 to August 2018', source: 'SQM, since 2017' });
    expect(fmtMonthRange('2019-02-28', '2019-10-31')).toBe('February to October 2019');
    for (const name of ['Market size', 'Capital growth', 'Acceleration']) expect(by[name].status).toBe('waiting');
    expect(checklistSummary(checks)).toBe('6 of the 6 with data pass; 3 are waiting for data.');
  });

  it('fails what the figures fail, and waits when a location has none', () => {
    const tooSmall = empiricalChecklist({ facts: [fact('population', '2025-06-30', 15000)], projects: [project('Far', 'committed', 10, 50)], propertyRows: [] });
    expect(tooSmall.find((c) => c.name === 'Population')!.status).toBe('fail');
    expect(tooSmall.find((c) => c.name === 'Infrastructure')).toMatchObject({ status: 'fail', finding: 'None committed or being built within 35 km' });
    expect(tooSmall.find((c) => c.name === 'Rental market')!.status).toBe('waiting');
    expect(checklistSummary(tooSmall)).toBe('0 of the 2 with data pass; 7 are waiting for data.');

    const rentalsOnly = empiricalChecklist({ facts: [], projects: [], propertyRows: ROWS });
    expect(checklistSummary(rentalsOnly)).toBe('The one test with data passes; 8 are waiting for data.');

    const nothing = empiricalChecklist({ facts: [], projects: [], propertyRows: [] });
    expect(nothing.every((c) => c.status === 'waiting')).toBe(true);
    expect(checklistSummary(nothing)).toBe('All nine are waiting for data.');
  });

  it('names a capital city’s area, and says why DEWR has nothing for it', () => {
    const sydney = empiricalChecklist({
      facts: [{ ...fact('population', '2020-06-30', 5_400_000), source: CITY }, { ...fact('population', '2025-06-30', 5_638_830), source: CITY }],
      projects: [],
      propertyRows: [{ ...ROWS[0], location: 'Sydney NSW' }],
    });
    expect(sydney.find((c) => c.name === 'Population')).toMatchObject({ status: 'pass', finding: '5,638,830 people in Greater Sydney in June 2025, up 4.4% since 2020' });
    expect(sydney.find((c) => c.name === 'Increasing employment')).toMatchObject({
      status: 'waiting',
      finding: 'DEWR’s local unemployment figures cover council areas, not whole cities',
    });
    // a town with no DEWR figures yet is still just waiting for them
    const town = empiricalChecklist({ facts: [{ ...fact('population', '2025-06-30', 44_717), source: COUNCIL }], projects: [], propertyRows: ROWS });
    expect(town.find((c) => c.name === 'Increasing employment')!.finding).toBe('Needs a year of local unemployment figures');
  });

  it('passes Increasing employment only when unemployment fell', () => {
    const check = (then: number, now: number) =>
      empiricalChecklist({ facts: [fact('unemployment_rate', '2025-06-30', then), fact('unemployment_rate', '2026-06-30', now)], projects: [], propertyRows: [] }).find(
        (c) => c.name === 'Increasing employment',
      )!;
    expect(check(5.6, 4.3)).toMatchObject({ status: 'pass', finding: 'Unemployment 4.3%, down from 5.6% a year earlier' });
    expect(check(4.3, 4.9)).toMatchObject({ status: 'fail', finding: 'Unemployment 4.9%, up from 4.3% a year earlier' });
    expect(check(4.3, 4.3)).toMatchObject({ status: 'fail', finding: 'Unemployment 4.3%, the same as a year earlier' });
    // compared as published, to one decimal place
    expect(check(4.31, 4.29)).toMatchObject({ status: 'fail', finding: 'Unemployment 4.3%, the same as a year earlier' });
    // a quarter with no match a year earlier waits
    const noYearAgo = empiricalChecklist({ facts: [fact('unemployment_rate', '2026-06-30', 4.3)], projects: [], propertyRows: [] });
    expect(noYearAgo.find((c) => c.name === 'Increasing employment')).toMatchObject({ status: 'waiting', finding: 'Needs a year of local unemployment figures' });
  });
});

// The ABS datasets n8n's Location Facts workflow names as the source
const COUNCIL = 'ABS Data by Region (ABS_REGIONAL_LGA2021)';
const CITY = 'ABS Data by Region (ABS_REGIONAL_ASGS2021)';

describe('the area the ABS and DEWR figures cover', () => {
  it('is the council area for a town, the whole city for a capital', () => {
    expect(absAreaKind([{ ...fact('population', '2025-06-30', 44717), source: COUNCIL }])).toBe('council');
    expect(absAreaKind([{ ...fact('population', '2025-06-30', 5638830), source: CITY }])).toBe('city');
    expect(absAreaKind([fact('unemployment_rate', '2026-06-30', 4.3)])).toBeNull();
    expect(areaLabel('Sydney NSW', 'city')).toBe('Greater Sydney');
    expect(areaLabel('Port-Adelaide SA', 'council')).toBe('Council area');
    expect(areaLabel('Wodonga VIC', null)).toBe('Council area');
  });
});

describe('verdictSentence', () => {
  it('says how rentals, growth and supply stand, from the readings it has', () => {
    const metrics: LocationMetrics = { vacancy_rate: reading(0.92), rental_yield: reading(4.24) };
    expect(verdictSentence(metrics, ROWS, 31.9)).toBe(
      'Tight rentals and a good yield. Asking-price growth has slowed from 7.3% on 23 Oct to 4.8%, and 32% more homes are for sale than a year ago.',
    );
    expect(verdictSentence(metrics, ROWS, null)).toBe('Tight rentals and a good yield. Asking-price growth has slowed from 7.3% on 23 Oct to 4.8%.');
    expect(verdictSentence({}, [], -12.4)).toBe('12% fewer homes are for sale than a year ago.');

    // Sydney on 4 Dec: from a rise to a fall is more than a slowdown.
    const sydney = [
      row('annual_growth', '2026-10-23', 1.7, 'SQM asking price change vs year earlier, 3-bed houses, 13-wk avg'),
      row('annual_growth', '2026-12-04', -0.6, 'SQM asking price change vs year earlier, 3-bed houses, 13-wk avg'),
    ];
    expect(verdictSentence({}, sydney, null)).toBe('Asking prices were 1.7% up on a year earlier on 23 Oct; now they’re 0.6% down.');
  });
});
