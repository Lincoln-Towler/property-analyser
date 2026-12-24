import { afterEach, describe, expect, it, vi } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import {
  ABS_SAVED,
  ABS_SAVED_ON,
  ABS_SIGNS,
  FILE_PATTERNS,
  LAST_CYCLE_TOPS,
  SOURCE_PAGES,
  TEN_YEAR_HISTORY,
  US_CURVE_HISTORY,
  absSeries,
  changeOnPrevious,
  continueHistory,
  csvCells,
  cycleSignSources,
  difference,
  fetchCycleSigns,
  findLink,
  gapBelow,
  highSince,
  liveTreasuryYears,
  logScale,
  monthlyAverage,
  monthlyWithExtremes,
  navSeries,
  pastYear,
  placeholderZeros,
  rbaSeries,
  sahmRule,
  shareOf,
  thisCycleTops,
  treasurySpread,
  withSavedCopy,
  worldBankSeries,
  type CycleSigns,
} from '../src/lib/cycle-signs';
import { MAX_AGE_DAYS } from '../src/lib/feed-health';
import type { Cell, Workbook } from '../src/lib/xlsx';

const book = (sheets: Record<string, Cell[][]>): Workbook => ({ sheetNames: Object.keys(sheets), rows: (name) => sheets[name] ?? [] });
/** An ISO date → the Excel day number the ABS writes. */
const serial = (iso: string) => (Date.parse(iso) - Date.UTC(1899, 11, 30)) / 86_400_000;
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

  it('finds Labour Force Table 1, and not a file that only ends the same way', () => {
    const lf = '<a href="/x/162020001.xlsx">no</a><a href="/statistics/labour/employment-and-unemployment/labour-force-australia/nov-2026/62020001.xlsx">1</a>';
    expect(findLink(lf, FILE_PATTERNS.labourForce, SOURCE_PAGES.labourForce)).toBe(
      'https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia/nov-2026/62020001.xlsx',
    );
  });

  it('tells the two balance sheets apart on the national accounts page', () => {
    const asna = [
      '<a href="/statistics/economy/national-accounts/australian-system-national-accounts/2025-26/5204010_National_Balance_Sheet.xlsx">10</a>',
      '<a href="/statistics/economy/national-accounts/australian-system-national-accounts/2025-26/5204041_Household_Balance_Sheet.xlsx">41</a>',
    ].join('');
    expect(findLink(asna, FILE_PATTERNS.householdBalanceSheet, SOURCE_PAGES.asna)).toBe(
      'https://www.abs.gov.au/statistics/economy/national-accounts/australian-system-national-accounts/2025-26/5204041_Household_Balance_Sheet.xlsx',
    );
    expect(findLink(asna, FILE_PATTERNS.nationalBalanceSheet, SOURCE_PAGES.asna)).toMatch(/\/2025-26\/5204010_National_Balance_Sheet\.xlsx$/);
  });
});

describe('rbaSeries', () => {
  // The RBA's layout: a title, rows of headings (some quoted, with commas), then the IDs and data
  const csv = [
    '\uFEFFD1 GROWTH IN SELECTED FINANCIAL AGGREGATES',
    'Title,"Credit; Housing, all",Credit; Investor housing',
    'Frequency,Monthly,Monthly',
    '',
    'Series ID,DGFACH12,DGFACIH12',
    '30/09/1976,1.6,',
    '31/08/1977,21.6,',
    '31/01/1991,19.5,40.2',
    '30/11/2026,6.4,7.5',
    '',
  ].join('\r\n');

  it('reads a series by its ID, dated the 1st of the month', () => {
    expect(rbaSeries(csv, 'DGFACIH12')).toEqual(pts(['1991-01-01', 40.2], ['2026-11-01', 7.5]));
    expect(rbaSeries(csv, 'DGFACH12')[0]).toEqual({ date: '1976-09-01', value: 1.6 });
  });

  it('reads F2.1’s other date style', () => {
    expect(rbaSeries('Series ID,FCMYGBAG2,FCMYGBAG10\n31-May-2013,,3.324\n30-Jun-2013,2.8,3.555', 'FCMYGBAG10')).toEqual(
      pts(['2013-05-01', 3.324], ['2013-06-01', 3.555]),
    );
  });

  it('is empty when the ID or the layout is missing', () => {
    expect(rbaSeries(csv, 'FIRMMBAB90')).toEqual([]);
    expect(rbaSeries('<html>Moved</html>', 'DGFACH12')).toEqual([]);
  });

  it('splits CSV lines with quoted fields', () => {
    expect(csvCells('a,"say ""hi"" now","b, c",')).toEqual(['a', 'say "hi" now', 'b, c', '']);
  });
});

describe('the US yield curve', () => {
  // Columns vary by year, so the reader finds them by heading
  const csv2005 = 'Date,"3 Mo","2 Yr","10 Yr"\n12/30/2005,4.08,4.41,4.39\n12/27/2005,4.0,4.36,4.35\n01/03/2005,2.32,3.10,4.23\n';
  const csv2026 = 'Date,"1 Mo","1.5 Month","2 Yr","10 Yr","30 Yr"\n12/22/2026,4.34,4.41,4.85,5.02,5.41\n12/21/2026,4.3,,4.8,,5.4\n';

  it('takes the 10-year less the 2-year each day, oldest first', () => {
    expect(treasurySpread(csv2005)).toEqual(pts(['2005-01-03', 1.13], ['2005-12-27', -0.01], ['2005-12-30', -0.02]));
    // A day missing either yield is skipped
    expect(treasurySpread(csv2026)).toEqual(pts(['2026-12-22', 0.17]));
    expect(treasurySpread('Date,"3 Mo"\n12/22/2026,4.45')).toEqual([]);
  });

  it('averages each month', () => {
    expect(monthlyAverage(pts(['2006-01-03', 0.1], ['2006-01-31', -0.05], ['2006-02-01', 0.333]))).toEqual(
      pts(['2006-01-01', 0.03], ['2006-02-01', 0.33]),
    );
  });

  it('reads live only the years after its history', () => {
    expect(US_CURVE_HISTORY.at(-1)?.date).toBe('2025-12-01');
    expect(liveTreasuryYears(new Date('2026-12-24T00:00:00Z'))).toEqual([2026]);
    expect(liveTreasuryYears(new Date('2028-01-02T00:00:00Z'))).toEqual([2026, 2027, 2028]);
  });
});

describe('the committed histories', () => {
  const consecutive = (s: { date: string }[]) =>
    s.every((p, i) => {
      if (i === 0) return true;
      const [y0, m0] = s[i - 1].date.split('-').map(Number);
      const [y1, m1] = p.date.split('-').map(Number);
      return y1 * 12 + m1 - (y0 * 12 + m0) === 1 && p.date.endsWith('-01');
    });

  it('holds the RBA’s 10-year yield from Jul 1969 to May 2013, every month', () => {
    expect(TEN_YEAR_HISTORY).toHaveLength(527);
    expect(TEN_YEAR_HISTORY[0]).toEqual({ date: '1969-07-01', value: 5.8 });
    expect(TEN_YEAR_HISTORY.at(-1)).toEqual({ date: '2013-05-01', value: 3.225 });
    expect(consecutive(TEN_YEAR_HISTORY)).toBe(true);
  });

  it('holds the US curve from 1990 to 2025, every month', () => {
    expect(US_CURVE_HISTORY).toHaveLength(432);
    expect(US_CURVE_HISTORY[0].date).toBe('1990-01-01');
    expect(consecutive(US_CURVE_HISTORY)).toBe(true);
  });

  it('lets the history win where it overlaps the live table', () => {
    const live = pts(['2013-05-01', 3.324], ['2013-06-01', 3.555]);
    expect(continueHistory(TEN_YEAR_HISTORY, live).slice(-2)).toEqual(pts(['2013-05-01', 3.225], ['2013-06-01', 3.555]));
  });

  it('leaves out a zero that is a placeholder, not a rate', () => {
    const bills = pts(['1969-10-01', 5.6], ['1969-11-01', 0], ['1969-12-01', 5.65], ['2021-01-01', 0.02], ['2021-02-01', 0], ['2021-03-01', 0.01]);
    expect(placeholderZeros(bills)).toEqual(pts(['1969-11-01', 0]));
  });

  it('reads the Sahm rule: the 3-month average less the lowest of the previous 12', () => {
    const steady = Array.from({ length: 12 }, (_, i): [string, number] => [`2025-${String(i + 1).padStart(2, '0')}-01`, 4]);
    const rates = pts(...steady, ['2026-01-01', 4.5], ['2026-02-01', 5], ['2026-03-01', 5.5], ['2026-04-01', 5.5]);
    // Mar 2026: (4.5 + 5 + 5.5) / 3 = 5, less 4; Apr: (5 + 5.5 + 5.5) / 3 = 5.33, less 4
    expect(sahmRule(rates)).toEqual(pts(['2026-03-01', 1], ['2026-04-01', 1.33]));
    // The first reading needs 15 months: 3 for an average, then 12 before it
    expect(sahmRule(rates.slice(0, 14))).toEqual([]);
    // A fall below the year's low reads negative: 3.7 less Feb's (4 + 3.7 + 3.7) / 3 = 3.8
    expect(sahmRule(pts(...steady, ['2026-01-01', 3.7], ['2026-02-01', 3.7], ['2026-03-01', 3.7]))).toEqual(pts(['2026-03-01', -0.1]));
  });

  it('works out land’s share of land and dwellings, where both have a year', () => {
    const land = pts(['1989-06-01', 472.2], ['2026-06-01', 9606.5]);
    const dwellings = pts(['1989-06-01', 345.4], ['2025-06-01', 3200], ['2026-06-01', 3300.4]);
    expect(shareOf(land, dwellings)).toEqual(pts(['1989-06-01', 57.8], ['2026-06-01', 74.4]));
  });

  it('gives each year’s change on the year before', () => {
    expect(changeOnPrevious(pts(['2007-06-01', 3168.4], ['2008-06-01', 3371.3], ['2009-06-01', 3284.5]))).toEqual(
      pts(['2008-06-01', 6.4], ['2009-06-01', -2.6]),
    );
    expect(changeOnPrevious(pts(['2026-06-01', 1]))).toEqual([]);
    // Rounded once, to the shown place: 8.9512% shows as 9.0%, not 8.9%
    expect(changeOnPrevious(pts(['2025-06-01', 100], ['2026-06-01', 108.9512]))[0].value.toFixed(1)).toBe('9.0');
  });

  it('subtracts month by month where both have a reading', () => {
    expect(difference(pts(['1974-05-01', 8.45], ['1974-06-01', 8.5]), pts(['1974-05-01', 21.75]))).toEqual(pts(['1974-05-01', -13.3]));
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

  it('compares the latest reading with the year before it', () => {
    const credit = pts(['2025-11-01', 6.9], ['2026-04-01', 7.5], ['2026-07-01', 7.5], ['2026-09-01', 7.0], ['2026-11-01', 6.4]);
    expect(pastYear(credit, 0.2)).toEqual({ dir: 'down', from: { date: '2026-07-01', value: 7.5 } });
    const bills = pts(['2025-10-01', 3.5], ['2025-11-01', 3.65], ['2026-06-01', 4.46], ['2026-11-01', 4.93]);
    expect(pastYear(bills, 0.2)).toEqual({ dir: 'up', from: { date: '2025-11-01', value: 3.65 } });
    expect(pastYear(pts(['2026-01-01', 1], ['2026-11-01', 1.1]), 0.2)).toBeNull();
    expect(pastYear(pts(['2026-11-01', 1]), 0.2)).toBeNull();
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
      'Housing credit growth',
      'Investor credit growth',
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

  it('measures credit growth’s fall in points', () => {
    const housingCredit = pts(['2010-03-01', 8.2], ['2026-07-01', 7.5], ['2026-11-01', 6.4]);
    expect(thisCycleTops({ ...EMPTY, housingCredit }).find((r) => r.sign === 'Housing credit growth')?.gap).toBe('−1.8 pts');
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
      { name: 'Cycle signs: RBA credit (D1)', latest: null, limitDays: MAX_AGE_DAYS.credit_growth },
      { name: 'Cycle signs: RBA bank bills (F1.1)', latest: null, limitDays: 75 },
      { name: 'Cycle signs: RBA bond yields (F2.1)', latest: null, limitDays: 80 },
      { name: 'Cycle signs: US Treasury yields', latest: null, limitDays: 10 },
      { name: 'Cycle signs: ABS national balance sheet', latest: null, limitDays: 575 },
      { name: 'Cycle signs: ABS household balance sheet', latest: null, limitDays: 575 },
      { name: 'Cycle signs: ABS labour force', latest: null, limitDays: MAX_AGE_DAYS.unemployment_rate },
    ]);
  });
});

describe('the saved copy of the ABS figures', () => {
  const at = (iso: string) => new Date(`${iso}T12:00:00Z`);

  it('holds each ABS sign as the live read gave it before the ABS went offline', () => {
    expect(ABS_SAVED_ON).toBe('2026-12-23');
    const ends = Object.fromEntries(ABS_SIGNS.map((k) => [k, [ABS_SAVED[k].length, ABS_SAVED[k][ABS_SAVED[k].length - 1]]]));
    expect(ends).toEqual({
      approvals: [520, { date: '2026-10-01', value: 17336 }],
      commenced: [168, { date: '2026-06-01', value: 52201 }],
      houses: [284, { date: '2026-06-01', value: 32457 }],
      landValue: [38, { date: '2026-06-01', value: 11396.7 }],
      landShare: [38, { date: '2026-06-01', value: 74.4 }],
      unemployment: [586, { date: '2026-11-01', value: 4.8308319 }],
    });
    const sahm = sahmRule(ABS_SAVED.unemployment);
    expect(sahm[sahm.length - 1]).toEqual({ date: '2026-11-01', value: 0.65 });
  });

  it('fills only an ABS sign that came back empty, and names it', () => {
    const live = { ...EMPTY, approvals: pts(['2026-11-01', 17000], ['2026-12-01', 17100]) };
    const { signs, saved } = withSavedCopy(live, at('2026-12-24'));
    expect(saved).toEqual(['commenced', 'houses', 'landValue', 'landShare', 'unemployment']);
    expect(signs.approvals).toBe(live.approvals);
    expect(signs.unemployment).toBe(ABS_SAVED.unemployment);
    expect(signs.copper).toEqual([]);
    // The live read it was given is left as it was, for /audit
    expect(live.unemployment).toEqual([]);
  });

  it('stops using a series once the copy is older than /audit allows the live file to be', () => {
    // The copy ends in Oct 2026 for approvals (a 110-day limit), Nov 2026 for the
    // labour force (95), and Jun 2026 for building activity (250) and the balance sheets (575)
    expect(withSavedCopy(EMPTY, at('2027-01-19')).saved).toEqual([...ABS_SIGNS]);
    expect(withSavedCopy(EMPTY, at('2027-01-20')).saved).not.toContain('approvals');
    expect(withSavedCopy(EMPTY, at('2027-02-05')).saved).toEqual(['commenced', 'houses', 'landValue', 'landShare']);
    expect(withSavedCopy(EMPTY, at('2027-02-07')).saved).toEqual(['landValue', 'landShare']);
    expect(withSavedCopy(EMPTY, at('2027-12-29')).saved).toEqual([]);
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
