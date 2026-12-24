import { afterEach, describe, expect, it, vi } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import {
  FILE_PATTERNS,
  LAST_CYCLE_TOPS,
  absSeries,
  cycleSignSources,
  fetchCycleSigns,
  findLink,
  gapBelow,
  highSince,
  logScale,
  monthlyWithExtremes,
  navSeries,
  thisCycleTops,
  worldBankSeries,
  type CycleSigns,
} from '../src/lib/cycle-signs';
import { MAX_AGE_DAYS } from '../src/lib/feed-health';
import type { Cell, Workbook } from '../src/lib/xlsx';

const book = (sheets: Record<string, Cell[][]>): Workbook => ({ sheetNames: Object.keys(sheets), rows: (name) => sheets[name] ?? [] });
/** An ISO date → the Excel day number the ABS writes. */
const serial = (iso: string) => (Date.parse(iso) - Date.UTC(1899, 11, 30)) / 86_400_000;
const pts = (...pairs: Array<[string, number]>) => pairs.map(([date, value]) => ({ date, value }));

const EMPTY: CycleSigns = { xhb: [], approvals: [], commenced: [], houses: [], copper: [], gold: [], silver: [], brent: [] };

describe('absSeries', () => {
  // An ABS time-series sheet: nine rows of headings, then the series IDs, then data
  const heading = (label: string, ...cells: Cell[]): Cell[] => [label, ...cells];
  const sheet = (ids: string[], rows: Cell[][]): Cell[][] => [
    ...Array.from({ length: 9 }, (_, i) => heading(i === 0 ? 'Unit' : '', ...ids.map(() => 'x'))),
    heading('Series ID', ...ids),
    ...rows,
  ];

  it('reads a series by its ID, dated the 1st of the month', () => {
    const b = book({
      Index: [['Time Series Workbook']],
      Data1: sheet(['A1', 'A422070J'], [
        [serial('1983-07-01'), 1, 10803],
        [serial('1983-08-01'), 2, ''],
        [serial('1983-09-01'), 3, 11000],
        ['Note: blank values are not published', null, null],
      ]),
    });
    expect(absSeries(b, 'A422070J')).toEqual(pts(['1983-07-01', 10803], ['1983-09-01', 11000]));
  });

  it('looks in every Data sheet, and normalises quarter-end dates', () => {
    const b = book({
      Data1: sheet(['A1'], [[serial('2026-06-01'), 1]]),
      Data2: sheet(['A83801544L'], [[serial('2026-06-30'), 52201]]),
    });
    expect(absSeries(b, 'A83801544L')).toEqual(pts(['2026-06-01', 52201]));
  });

  it('is empty when the ID is missing', () => {
    expect(absSeries(book({ Data1: sheet(['A1'], [[serial('2026-06-01'), 1]]) }), 'A422070J')).toEqual([]);
  });
});

describe('worldBankSeries', () => {
  const b = book({
    'Monthly Prices': [
      ['World Bank Commodity Price Data (The Pink Sheet)'],
      [],
      ['Updated on December 02, 2026'],
      [],
      [null, 'Crude oil, average', 'Crude oil, Brent', 'Copper'],
      [null, '($/bbl)', '($/bbl)', '($/mt)'],
      ['1960M01', 1.63, 1.63, 715.4],
      ['1960M02', '…', 1.6, 716],
      ['2026M11', 92, 95.3, 13109],
    ],
  });

  it('reads one column by its exact heading', () => {
    expect(worldBankSeries(b, 'Crude oil, Brent')).toEqual(pts(['1960-01-01', 1.63], ['1960-02-01', 1.6], ['2026-11-01', 95.3]));
    expect(worldBankSeries(b, 'Copper').at(-1)).toEqual({ date: '2026-11-01', value: 13109 });
  });

  it('skips months marked missing', () => {
    expect(worldBankSeries(b, 'Crude oil, average').map((p) => p.date)).toEqual(['1960-01-01', '2026-11-01']);
  });

  it('is empty for a heading that is not there', () => {
    expect(worldBankSeries(b, 'Crude oil')).toEqual([]);
  });
});

describe('navSeries', () => {
  it('reads text and day-number dates, oldest first', () => {
    const b = book({
      navhist: [
        ['Fund Name:', 'SPDR S&P Homebuilders ETF'],
        ['Ticker Symbol:', 'XHB'],
        [],
        ['Date', 'NAV', 'Shares Outstanding', 'Total Net Assets'],
        ['22-Dec-2026', 94.801163, 1, 2],
        ['19-dec-2026', 95.1],
        [serial('2026-12-18'), 96],
        ['', ''],
        ['18-Foo-2026', 1],
      ],
    });
    expect(navSeries(b)).toEqual(pts(['2026-12-18', 96], ['2026-12-19', 95.1], ['2026-12-22', 94.801163]));
  });

  it('is empty without its heading row', () => {
    expect(navSeries(book({ navhist: [['Date', 'Price']] }))).toEqual([]);
  });
});

describe('findLink', () => {
  const page = 'https://www.abs.gov.au/statistics/industry/building-and-construction/building-approvals-australia/latest-release';

  it('finds the file on its publisher’s page and resolves the address', () => {
    const html = `<a href="/statistics/x/oct-2026/98731006.xlsx">decoy</a>
      <a href="/statistics/x/oct-2026/8731006.xlsx?v=2&amp;x=1">Table 6</a>`;
    expect(findLink(html, FILE_PATTERNS.approvals, page)).toBe('https://www.abs.gov.au/statistics/x/oct-2026/8731006.xlsx?v=2&x=1');
  });

  it('accepts a full address on another host', () => {
    const html = '<a href="https://thedocs.worldbank.org/en/doc/abc-0050012026/related/CMO-Historical-Data-Monthly.xlsx">Monthly</a>';
    expect(findLink(html, FILE_PATTERNS.worldBank, 'https://www.worldbank.org/en/research/commodity-markets')).toBe(
      'https://thedocs.worldbank.org/en/doc/abc-0050012026/related/CMO-Historical-Data-Monthly.xlsx',
    );
  });

  it('is null when the page has no such file', () => {
    expect(findLink('<a href="/87520033.xlsx.zip">zip</a>', FILE_PATTERNS.activity, page)).toBeNull();
  });
});

describe('derived figures', () => {
  it('finds the highest point since a date, the earliest if it repeats', () => {
    const s = pts(['2007-06-01', 200], ['2010-01-01', 120], ['2012-01-01', 150], ['2015-01-01', 150], ['2026-11-01', 100]);
    expect(highSince(s, '2009-01-01')).toEqual({ high: { date: '2012-01-01', value: 150 }, latest: { date: '2026-11-01', value: 100 } });
    expect(highSince(s, '1900-01-01')?.high.date).toBe('2007-06-01');
    expect(highSince(s, '2027-01-01')).toBeNull();
    expect(highSince([], '2009-01-01')).toBeNull();
  });

  it('says how far below the high, or nothing when within 2% or 0.2 points', () => {
    expect(gapBelow(125.493348, 94.801163, 'pct')).toBe('−24.5%');
    expect(gapBelow(100, 98.5, 'pct')).toBeNull();
    expect(gapBelow(8.2, 6.4, 'pts')).toBe('−1.8 pts');
    expect(gapBelow(8.2, 8.05, 'pts')).toBeNull();
  });

  it('cuts a daily series to month-ends without losing its extremes', () => {
    // XHB's low was a mid-month day, 6 Mar 2009: it stays, beside the month-ends
    const daily = pts(['2009-02-27', 12], ['2009-03-02', 9], ['2009-03-06', 8.24], ['2009-03-31', 10], ['2009-04-01', 10.5], ['2009-04-30', 12.5]);
    expect(monthlyWithExtremes(daily).map((p) => p.date)).toEqual(['2009-02-27', '2009-03-06', '2009-03-31', '2009-04-30']);
    const quiet = pts(['2010-01-04', 5], ['2010-01-05', 6], ['2010-01-29', 5.5], ['2010-02-01', 5.2], ['2010-02-26', 5.4], ['2010-03-01', 5.3]);
    // The first and last days, each month's last, and the high (6): not 2010-02-01
    expect(monthlyWithExtremes(quiet).map((p) => p.date)).toEqual(['2010-01-04', '2010-01-05', '2010-01-29', '2010-02-26', '2010-03-01']);
  });

  it('builds a log axis: 1-2-5 ticks over two decades or less, powers of ten beyond', () => {
    expect(logScale(pts(['1960-01-01', 715.4], ['2026-10-01', 14508]))).toEqual({ domain: [500, 20000], ticks: [500, 1000, 2000, 5000, 10000, 20000] });
    expect(logScale(pts(['1960-01-01', 35.27], ['2026-02-01', 5020]))).toEqual({ domain: [20, 10000], ticks: [100, 1000, 10000] });
    expect(logScale(pts(['1960-01-01', 0.91], ['2026-01-01', 92.1]))).toEqual({ domain: [0.5, 100], ticks: [1, 10, 100] });
  });
});

describe('order of tops', () => {
  it('runs last time’s tops in date order, for the cascade', () => {
    const dates = LAST_CYCLE_TOPS.map((t) => t.date);
    expect(dates).toEqual([...dates].sort());
    expect(LAST_CYCLE_TOPS.every((t) => t.source.length > 0)).toBe(true);
  });

  it('names the publisher of a sign that could not be read', () => {
    const rows = thisCycleTops(EMPTY);
    expect(rows.map((r) => r.sign)).toEqual([
      'US builders’ shares',
      'Dwelling approvals',
      'Dwellings commenced',
      'Gold',
      'Silver',
      'Copper',
      'Oil (Brent)',
    ]);
    expect(rows.every((r) => r.high === null && r.latest === null && r.gap === null)).toBe(true);
    expect(rows[0].publisher).toBe('State Street');
  });

  it('measures this cycle from 2009, so 2008’s oil record doesn’t count', () => {
    const brent = pts(['2008-07-01', 133.9], ['2026-10-01', 125], ['2026-11-01', 95.3]);
    const oil = thisCycleTops({ ...EMPTY, brent }).find((r) => r.sign === 'Oil (Brent)');
    expect(oil).toMatchObject({ high: { date: '2026-10-01', value: 125 }, gap: '−23.8%' });
  });
});

describe('cycleSignSources', () => {
  it('gives /audit each source’s newest reading and limit', () => {
    const sources = cycleSignSources({
      ...EMPTY,
      xhb: pts(['2026-12-22', 94.8]),
      commenced: pts(['2026-03-01', 1], ['2026-06-01', 2]),
      houses: pts(['2026-06-01', 3]),
      gold: pts(['2026-10-01', 1]),
      copper: pts(['2026-11-01', 1]),
    });
    expect(sources).toEqual([
      { name: 'Cycle signs: State Street (XHB)', latest: '2026-12-22', limitDays: 10 },
      { name: 'Cycle signs: ABS building approvals', latest: null, limitDays: MAX_AGE_DAYS.building_approvals },
      { name: 'Cycle signs: ABS building activity', latest: '2026-06-01', limitDays: 250 },
      { name: 'Cycle signs: World Bank prices', latest: '2026-11-01', limitDays: 80 },
    ]);
  });
});

describe('fetchCycleSigns', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('comes back empty, not broken, when every source is down', async () => {
    vi.stubGlobal('fetch', () => Promise.reject(new Error('offline')));
    expect(await fetchCycleSigns()).toEqual(EMPTY);
  });

  it('comes back empty when a page no longer links its file', async () => {
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('<html><a href="/moved.html">Moved</a></html>')));
    expect(await fetchCycleSigns()).toEqual(EMPTY);
  });
});

describe('display only', () => {
  it('stays out of the scoring engine', () => {
    const files = (dir: string): string[] =>
      readdirSync(dir).flatMap((f) => (statSync(join(dir, f)).isDirectory() ? files(join(dir, f)) : [join(dir, f)]));
    const scoring = files(join(__dirname, '../src/lib/scoring'));
    expect(scoring.length).toBeGreaterThan(0);
    for (const f of scoring) expect(readFileSync(f, 'utf8'), f).not.toMatch(/cycle-signs|xlsx/);
  });
});
