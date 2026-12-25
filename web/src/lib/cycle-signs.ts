// The late-cycle signs on /cycle: the leading indicators Phillip Anderson and
// Akhil Patel watch near a land-cycle peak. The research behind them, with a
// source for every figure, is in obsidian-vault/"Research 2026-12-23 (Cycle
// leading indicators).md".
//
// Display only. Nothing in scoring/ imports this file, and a test keeps it that
// way, so the market score can't change because of it.
//
// Each sign comes straight from its publisher's own file. The server fetches
// each at most once a day, like the BTC page's live figures. A file that can't
// be read leaves its sign empty, and the page says so: no gap is ever filled,
// and no series mixes sources.
//
// Two closed histories are committed in history/, each with its source: the
// RBA's archived 10-year yield before June 2013, and the US Treasury's yield
// curve before 2026. The site reads everything after them live.
//
// history/ also holds a copy of the ABS's figures, saved on 23 Dec 2026, the day
// before the ABS took its website offline. /cycle draws an ABS sign from it only
// when the live read comes back empty, and says so beside the sign. The health
// check is still given the live read (withSavedCopy).
//
// No server-only import, so the parsing is unit-testable. fetchCycleSigns is
// only called on the server, by /cycle and by the health check on every page.

import { cache } from 'react';
import { MAX_AGE_DAYS, type SiteSource } from './feed-health';
import type { DatedValue } from './location-facts';
import { decodeXml, excelDate, readXlsx, type Cell, type Workbook } from './xlsx';
import RBA_10_YEAR from './history/rba-10-year-1969-2013.json';
import US_CURVE from './history/us-10y-2y-1990-2025.json';
import ABS_COPY from './history/abs-saved-copy.json';

export interface CycleSigns {
  /** XHB, State Street's US homebuilders fund: net asset value a unit, daily. */
  xhb: DatedValue[];
  /** ABS dwelling approvals, all dwellings, seasonally adjusted, monthly from Jul 1983. */
  approvals: DatedValue[];
  /** ABS dwellings commenced, all dwellings, seasonally adjusted, quarterly from 1984. */
  commenced: DatedValue[];
  /** ABS new houses commenced, not seasonally adjusted, quarterly from 1955. */
  houses: DatedValue[];
  /** World Bank monthly average prices in US$, from 1960. */
  copper: DatedValue[];
  gold: DatedValue[];
  silver: DatedValue[];
  brent: DatedValue[];
  /** RBA D1: housing credit, growth over 12 months, %, monthly from Aug 1977. */
  housingCredit: DatedValue[];
  /** RBA D1: investor housing credit, growth over 12 months, %, monthly from Jan 1991. */
  investorCredit: DatedValue[];
  /** RBA F1.1: 90-day bank bills, the month's average, %, from Jun 1969. */
  bills: DatedValue[];
  /** Readings left out of `bills` as placeholders (placeholderZeros), so the page can say so. */
  billsLeftOut: DatedValue[];
  /** The RBA's 10-year government bond yield, %, monthly from Jul 1969: the
   *  archive to May 2013, then F2.1. Empty when F2.1 can't be read. */
  tenYear: DatedValue[];
  /** Australia's yield curve: the 10-year yield less 90-day bills, in points. */
  auCurve: DatedValue[];
  /** The US Treasury's 10-year less 2-year yield, monthly averages from 1990, in points. */
  usCurve: DatedValue[];
  /** The same each trading day, for the years read live. */
  usCurveDaily: DatedValue[];
  /** ABS national accounts, Table 10: the value of all land in Australia, $ billions, at 30 June each year, from 1989. */
  landValue: DatedValue[];
  /** ABS national accounts, Table 41: households' land as a % of their land and dwellings, at 30 June, from 1989. */
  landShare: DatedValue[];
  /** ABS Labour Force, Table 1: the unemployment rate, %, seasonally adjusted, monthly from Feb 1978. */
  unemployment: DatedValue[];
}

export type SignKey = keyof CycleSigns;

// ---------- where each sign comes from ----------

const ABS = 'https://www.abs.gov.au/statistics';

/** The publishers' pages, for the source lines. The ABS and World Bank pages are
 *  also where the loader reads each file's current address: the file names stay
 *  the same, but their folders change with every release. */
export const SOURCE_PAGES = {
  approvals: `${ABS}/industry/building-and-construction/building-approvals-australia/latest-release`,
  activity: `${ABS}/industry/building-and-construction/building-activity-australia/latest-release`,
  asna: `${ABS}/economy/national-accounts/australian-system-national-accounts/latest-release`,
  labourForce: `${ABS}/labour/employment-and-unemployment/labour-force-australia/latest-release`,
  worldBank: 'https://www.worldbank.org/en/research/commodity-markets',
  xhb: 'https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xhb.xlsx',
  rbaCredit: 'https://www.rba.gov.au/statistics/tables/csv/d1-data.csv',
  rbaMoneyMarket: 'https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv',
  rbaBonds: 'https://www.rba.gov.au/statistics/tables/csv/f2.1-data.csv',
  rbaBondsArchive: 'https://www.rba.gov.au/statistics/tables/xls-hist/f02histhist.xls',
  treasury: 'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve',
} as const;

/** One year of the US Treasury's daily par yield curve, as a CSV file. */
export const treasuryCsv = (year: number) =>
  `https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/${year}/all?type=daily_treasury_yield_curve&field_tdr_date_value=${year}&page&_format=csv`;

export const SERIES_IDS = {
  approvals: 'A422070J', // Building Approvals, Table 6: total dwellings, seasonally adjusted
  commenced: 'A83801544L', // Building Activity, Table 33: all dwellings, seasonally adjusted
  houses: 'A83794272C', // Building Activity, Table 33: new houses, original
  housingCredit: 'DGFACH12', // D1: housing credit, 12-month growth, seasonally adjusted
  investorCredit: 'DGFACIH12', // D1: investor housing credit, 12-month growth, seasonally adjusted
  bills: 'FIRMMBAB90', // F1.1: 90-day bank accepted bills, monthly average
  tenYear: 'FCMYGBAG10', // F2.1, and the archived F2: 10-year government bond yield
  land: 'A2421132A', // National accounts, Table 10: land, $ billions, current prices
  householdLand: 'A2422080C', // National accounts, Table 41: households' land, $ billions
  householdDwellings: 'A2422069R', // National accounts, Table 41: households' dwellings, $ billions
  unemployment: 'A84423050A', // Labour Force, Table 1: unemployment rate, persons, seasonally adjusted
} as const;

/** The files' names, which stay the same from release to release. Anchored to
 *  the start of a path segment, so 98731006.xlsx can't pass for 8731006.xlsx. */
export const FILE_PATTERNS = {
  approvals: /(?:^|\/)8731006\.xlsx$/i, // Building Approvals, Table 6
  activity: /(?:^|\/)87520033\.xlsx$/i, // Building Activity, Table 33
  worldBank: /(?:^|\/)CMO-Historical-Data-Monthly\.xlsx$/i, // the Pink Sheet's monthly prices
  nationalBalanceSheet: /(?:^|\/)5204010_National_Balance_Sheet\.xlsx$/i, // National accounts, Table 10
  householdBalanceSheet: /(?:^|\/)5204041_Household_Balance_Sheet\.xlsx$/i, // National accounts, Table 41
  labourForce: /(?:^|\/)62020001\.xlsx$/i, // Labour Force, Table 1
} as const;

/** The Pink Sheet's column headings. */
export const WORLD_BANK_COLUMNS = { copper: 'Copper', gold: 'Gold', silver: 'Silver', brent: 'Crude oil, Brent' } as const;

/** Past land-cycle peaks in Australia, as Prosper Australia's Cashmore dates
 *  them: shaded on the long-run charts. */
export const PAST_PEAKS = [
  { from: '1973-01-01', to: '1974-12-31', label: '1973–74' },
  { from: '1988-01-01', to: '1989-12-31', label: '1988–89' },
  { from: '2007-01-01', to: '2008-06-30', label: '2007–08' },
] as const;

/** "Highest since 2009": the site counts this cycle from the 2008 bottom. */
export const CYCLE_FROM = '2009-01-01';

// ---------- reading the files ----------

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const firstOfMonth = (iso: string) => `${iso.slice(0, 7)}-01`;

/** '22-Dec-2026' → '2026-12-22' */
function dayMonthYear(text: string): string | null {
  const m = /^(\d{1,2})-([A-Za-z]{3})-(\d{4})$/.exec(text.trim());
  const month = m ? MONTHS.indexOf(m[2][0].toUpperCase() + m[2].slice(1, 3).toLowerCase()) : -1;
  return m && month >= 0 ? `${m[3]}-${String(month + 1).padStart(2, '0')}-${m[1].padStart(2, '0')}` : null;
}

const num = (c: Cell): number | null => {
  const n = typeof c === 'number' ? c : typeof c === 'string' && c.trim() !== '' ? Number(c) : Number.NaN;
  return Number.isFinite(n) ? n : null;
};

/** The current address of a file, from the links on its publisher's page. */
export function findLink(html: string, file: RegExp, page: string): string | null {
  for (const m of html.matchAll(/href="([^"]+)"/g)) {
    const href = decodeXml(m[1]);
    if (file.test(href.split(/[?#]/)[0])) return new URL(href, page).toString();
  }
  return null;
}

/** One series from an ABS time-series spreadsheet, by its series ID, from any
 *  Data sheet. Dated as the ABS dates it: the 1st of the month, and a quarter
 *  or a year by the month it ends. */
export function absSeries(book: Workbook, id: string): DatedValue[] {
  for (const sheet of book.sheetNames.filter((n) => /^Data\d+$/.test(n))) {
    const rows = book.rows(sheet);
    const idRow = rows.findIndex((r) => r[0] === 'Series ID');
    const col = idRow < 0 ? -1 : rows[idRow].indexOf(id);
    if (col < 1) continue;
    const out: DatedValue[] = [];
    for (const r of rows.slice(idRow + 1)) {
      const value = num(r[col]);
      if (typeof r[0] === 'number' && value !== null) out.push({ date: firstOfMonth(excelDate(r[0])), value });
    }
    return out;
  }
  return [];
}

/** One commodity from the World Bank's Pink Sheet ("Monthly Prices"), found by
 *  its column heading. Rows are labelled 1960M01; a missing month is "…". */
export function worldBankSeries(book: Workbook, heading: string): DatedValue[] {
  const rows = book.rows('Monthly Prices');
  const headRow = rows.findIndex((r) => r.some((c) => typeof c === 'string' && c.trim() === heading));
  if (headRow < 0) return [];
  const col = rows[headRow].findIndex((c) => typeof c === 'string' && c.trim() === heading);
  const out: DatedValue[] = [];
  for (const r of rows.slice(headRow + 1)) {
    const m = typeof r[0] === 'string' ? /^(\d{4})M(\d{2})$/.exec(r[0].trim()) : null;
    const value = num(r[col]);
    if (m && value !== null) out.push({ date: `${m[1]}-${m[2]}-01`, value });
  }
  return out;
}

/** State Street's daily NAV history. The file runs newest first; this returns
 *  oldest first. Dates come as text ('22-Dec-2026') or Excel day numbers. */
export function navSeries(book: Workbook): DatedValue[] {
  const rows = book.rows(book.sheetNames[0] ?? '');
  const head = rows.findIndex((r) => r[0] === 'Date' && r[1] === 'NAV');
  if (head < 0) return [];
  const out: DatedValue[] = [];
  for (const r of rows.slice(head + 1)) {
    const date = typeof r[0] === 'number' ? excelDate(r[0]) : typeof r[0] === 'string' ? dayMonthYear(r[0]) : null;
    const value = num(r[1]);
    if (date && value !== null && value > 0) out.push({ date, value });
  }
  return out.sort((a, b) => a.date.localeCompare(b.date));
}

/** One line of a CSV file. Fields may be quoted, with "" for a quote inside. */
export function csvCells(line: string): string[] {
  const cells: string[] = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted && ch === '"' && line[i + 1] === '"') {
      cell += '"';
      i++;
    } else if (ch === '"') {
      quoted = !quoted;
    } else if (ch === ',' && !quoted) {
      cells.push(cell);
      cell = '';
    } else {
      cell += ch;
    }
  }
  cells.push(cell);
  return cells;
}

const csvLines = (text: string) => text.replace(/^\uFEFF/, '').split(/\r?\n/);
const round2 = (v: number) => Math.round(v * 100) / 100;
/** For figures shown to one decimal place: rounding once, to what's shown,
 *  avoids 8.9512 → 8.95 → "8.9" (8.95 is stored as 8.9499…). */
const round1 = (v: number) => Math.round(v * 10) / 10;

/** '30/09/1976' or '31-May-2013' → '1976-09-30' */
function rbaDate(text: string): string | null {
  const m = /^(\d{1,2})\/(\d{1,2})\/(\d{4})$/.exec(text.trim());
  return m ? `${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}` : dayMonthYear(text);
}

/** One series from an RBA statistical table's CSV, by its series ID. Dated the
 *  1st of the month, as the ABS figures are. */
export function rbaSeries(csv: string, id: string): DatedValue[] {
  const lines = csvLines(csv);
  const head = lines.findIndex((l) => l.startsWith('Series ID,'));
  const col = head < 0 ? -1 : csvCells(lines[head]).indexOf(id);
  if (col < 1) return [];
  const out: DatedValue[] = [];
  for (const line of lines.slice(head + 1)) {
    const cells = csvCells(line);
    const date = rbaDate(cells[0] ?? '');
    const value = num(cells[col] ?? null);
    if (date && value !== null) out.push({ date: firstOfMonth(date), value });
  }
  return out;
}

/** The 10-year less the 2-year yield on each day of one of the Treasury's
 *  yearly yield-curve CSVs, oldest first. The columns vary from year to year,
 *  so they're found by their headings. */
export function treasurySpread(csv: string): DatedValue[] {
  const lines = csvLines(csv).filter((l) => l.trim() !== '');
  const head = csvCells(lines[0] ?? '').map((h) => h.trim());
  const [two, ten] = [head.indexOf('2 Yr'), head.indexOf('10 Yr')];
  if (head[0] !== 'Date' || two < 0 || ten < 0) return [];
  const out: DatedValue[] = [];
  for (const line of lines.slice(1)) {
    const cells = csvCells(line);
    const m = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(cells[0]?.trim() ?? '');
    const [short, long] = [num(cells[two] ?? null), num(cells[ten] ?? null)];
    if (m && short !== null && long !== null) out.push({ date: `${m[3]}-${m[1]}-${m[2]}`, value: round2(long - short) });
  }
  return out.sort((a, b) => a.date.localeCompare(b.date));
}

/** Daily readings → each month's average, dated the 1st, to 2 decimal places. */
export function monthlyAverage(points: DatedValue[]): DatedValue[] {
  const months = new Map<string, number[]>();
  for (const p of points) {
    const key = firstOfMonth(p.date);
    const list = months.get(key) ?? [];
    list.push(p.value);
    months.set(key, list);
  }
  return [...months]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([date, values]) => ({ date, value: round2(values.reduce((sum, v) => sum + v, 0) / values.length) }));
}

/** One series less another, month by month, where both have a reading. */
export function difference(a: DatedValue[], b: DatedValue[]): DatedValue[] {
  const other = new Map(b.map((p) => [p.date, p.value]));
  return a.flatMap((p) => {
    const v = other.get(p.date);
    return v === undefined ? [] : [{ date: p.date, value: round2(p.value - v) }];
  });
}

/** Readings of exactly 0 between two months above 1%. F1.1 shows one for
 *  Nov 1969, between 5.60 and 5.65: a placeholder for a month with no figure,
 *  not a rate. Drawn, it would show bills falling to nothing for a month, and
 *  a spike in the yield curve. The lowest real reading, 0.01 in 2021, came
 *  between others near zero, so it isn't caught. */
export function placeholderZeros(points: DatedValue[]): DatedValue[] {
  return points.filter((p, i) => p.value === 0 && (points[i - 1]?.value ?? 0) > 1 && (points[i + 1]?.value ?? 0) > 1);
}

/** One part's share of a whole made of two parts, in % to one decimal place,
 *  for each date both have: households' land as a share of their land and
 *  dwellings. */
export function shareOf(part: DatedValue[], rest: DatedValue[]): DatedValue[] {
  const others = new Map(rest.map((p) => [p.date, p.value]));
  return part.flatMap((p) => {
    const other = others.get(p.date);
    return other === undefined || p.value + other === 0 ? [] : [{ date: p.date, value: round1((p.value / (p.value + other)) * 100) }];
  });
}

/** Each reading's change on the one before it, in % to one decimal place:
 *  for yearly figures, the change on a year earlier. */
export function changeOnPrevious(points: DatedValue[]): DatedValue[] {
  return points.slice(1).flatMap((p, i) => {
    const before = points[i].value;
    return before ? [{ date: p.date, value: round1(((p.value - before) / before) * 100) }] : [];
  });
}

/** The Sahm rule, each month: the 3-month average unemployment rate less the
 *  lowest 3-month average of the previous 12 months, in points, to 2 decimal
 *  places. A monthly series with no gaps; the first reading needs 15 months. */
export function sahmRule(rates: DatedValue[]): DatedValue[] {
  const avg = rates.slice(2).map((p, i) => ({ date: p.date, value: (rates[i].value + rates[i + 1].value + p.value) / 3 }));
  return avg.slice(12).map((p, i) => ({ date: p.date, value: round2(p.value - Math.min(...avg.slice(i, i + 12).map((a) => a.value))) }));
}

/** A closed history, then the live figures from after it ends. */
export function continueHistory(history: DatedValue[], live: DatedValue[]): DatedValue[] {
  const end = history[history.length - 1]?.date ?? '';
  return [...history, ...live.filter((p) => p.date > end)];
}

/** A committed history file's rows, [date, value]. */
function historyRows(data: unknown): DatedValue[] {
  if (!Array.isArray(data)) return [];
  return data.flatMap((row) =>
    Array.isArray(row) && typeof row[0] === 'string' && typeof row[1] === 'number' ? [{ date: row[0], value: row[1] }] : [],
  );
}

/** The RBA's archived 10-year yield, Jul 1969 to May 2013 (history/, with its source). */
export const TEN_YEAR_HISTORY = historyRows(RBA_10_YEAR.data);
/** The US 10-year less 2-year, monthly averages, 1990 to 2025 (history/, with its source). */
export const US_CURVE_HISTORY = historyRows(US_CURVE.data);

/** The years after the US history ends, each read live from its own file.
 *  The list grows by one a year; the history can be extended to shorten it. */
export function liveTreasuryYears(now: Date): number[] {
  const first = Number((US_CURVE_HISTORY[US_CURVE_HISTORY.length - 1]?.date ?? '1989').slice(0, 4)) + 1;
  const years: number[] = [];
  for (let y = first; y <= now.getUTCFullYear(); y++) years.push(y);
  return years;
}

// ---------- the saved copy of the ABS figures ----------

/** The signs drawn from the ABS's spreadsheets. */
export const ABS_SIGNS = ['approvals', 'commenced', 'houses', 'landValue', 'landShare', 'unemployment'] as const;
export type AbsSign = (typeof ABS_SIGNS)[number];

/** The day the saved copy was downloaded from the ABS (history/, with each file's address). */
export const ABS_SAVED_ON: string = ABS_COPY.saved;

/** Each ABS sign as the saved copy holds it: what the live read gave before the outage. */
export const ABS_SAVED: Record<AbsSign, DatedValue[]> = {
  approvals: historyRows(ABS_COPY.series.approvals.data),
  commenced: historyRows(ABS_COPY.series.commenced.data),
  houses: historyRows(ABS_COPY.series.houses.data),
  landValue: historyRows(ABS_COPY.series.landValue.data),
  landShare: historyRows(ABS_COPY.series.landShare.data),
  unemployment: historyRows(ABS_COPY.series.unemployment.data),
};

/** The signs /cycle draws: today's reading of each, except that an ABS sign
 *  whose spreadsheet couldn't be read today comes from the saved copy, while
 *  the copy is no older than the health check allows the live file to be. `saved`
 *  names the signs drawn from the copy, so the page can say so. The health check
 *  is given the live read, not this, so it still shows the file as late. */
export function withSavedCopy(live: CycleSigns, now = new Date()): { signs: CycleSigns; saved: AbsSign[] } {
  const signs = { ...live };
  const saved: AbsSign[] = [];
  for (const key of ABS_SIGNS) {
    const copy = ABS_SAVED[key];
    const newest = copy[copy.length - 1]?.date;
    if (live[key].length || !newest) continue;
    // Counted the way the health check counts a reading's age (feed-health.ts)
    const ageDays = Math.floor((now.getTime() - Date.parse(newest)) / 86_400_000);
    if (ageDays > ABS_LIMIT_DAYS[key]) continue;
    signs[key] = copy;
    saved.push(key);
  }
  return { signs, saved };
}

// ---------- what the page shows ----------

/** The highest point on or after `from` (the earliest, if it was reached more
 *  than once), and the latest point. Null when nothing is that recent. */
export function highSince(points: DatedValue[], from: string): { high: DatedValue; latest: DatedValue } | null {
  let high: DatedValue | null = null;
  for (const p of points) if (p.date >= from && (!high || p.value > high.value)) high = p;
  return high ? { high, latest: points[points.length - 1] } : null;
}

/** How far the latest reading is below the high: a percentage for levels, points
 *  for growth rates. Within 2%, or 0.2 points, it counts as at the high. */
export function gapBelow(high: number, latest: number, unit: 'pct' | 'pts'): string | null {
  if (unit === 'pts') return latest - high > -0.2 ? null : `−${(high - latest).toFixed(1)} pts`;
  const pct = (latest / high - 1) * 100;
  return pct > -2 ? null : `−${Math.abs(pct).toFixed(1)}%`;
}

/** How the latest reading compares with the year before it: up from that
 *  year's low or down from its high (the later, if it was reached twice),
 *  whichever it has moved further from. Null when it has moved less than
 *  `steady` either way. */
export function pastYear(points: DatedValue[], steady: number): { dir: 'up' | 'down'; from: DatedValue } | null {
  const latest = points[points.length - 1];
  if (!latest) return null;
  const yearBefore = `${Number(latest.date.slice(0, 4)) - 1}${latest.date.slice(4)}`;
  const year = points.filter((p) => p.date >= yearBefore && p.date < latest.date);
  if (!year.length) return null;
  let [lo, hi] = [year[0], year[0]];
  for (const p of year) {
    if (p.value <= lo.value) lo = p;
    if (p.value >= hi.value) hi = p;
  }
  const [rise, fall] = [latest.value - lo.value, hi.value - latest.value];
  if (Math.max(rise, fall) < steady) return null;
  return rise >= fall ? { dir: 'up', from: lo } : { dir: 'down', from: hi };
}

/** A long daily series cut to one reading a month (each month's last), keeping
 *  its highest and lowest days so the chart loses neither extreme. */
export function monthlyWithExtremes(points: DatedValue[]): DatedValue[] {
  if (points.length < 3) return points;
  const keep = new Set<DatedValue>([points[0], points[points.length - 1]]);
  let hi = points[0];
  let lo = points[0];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (i === points.length - 1 || points[i + 1].date.slice(0, 7) !== p.date.slice(0, 7)) keep.add(p);
    if (p.value > hi.value) hi = p;
    if (p.value < lo.value) lo = p;
  }
  keep.add(hi).add(lo);
  return points.filter((p) => keep.has(p));
}

/** A log axis for prices over decades. The range runs between steps of 1, 2
 *  and 5; ticks sit on those steps when it spans two decades or less, and on
 *  powers of ten beyond that, so they stay evenly spaced and few. */
export function logScale(points: DatedValue[]): { domain: [number, number]; ticks: number[] } {
  const values = points.map((p) => p.value).filter((v) => v > 0);
  const [lo, hi] = [Math.min(...values), Math.max(...values)];
  const steps: number[] = [];
  for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)) + 1; e++) {
    for (const m of [1, 2, 5]) steps.push(Number((m * 10 ** e).toPrecision(6)));
  }
  const floor = steps.filter((s) => s <= lo).pop() ?? lo;
  const ceiling = steps.find((s) => s >= hi) ?? hi;
  const inRange = steps.filter((s) => s >= floor && s <= ceiling);
  const wide = Math.log10(ceiling / floor) > 2;
  return { domain: [floor, ceiling], ticks: wide ? inRange.filter((s) => Number.isInteger(Math.log10(s))) : inRange };
}

/** The last cycle's order of tops, United States, 2005–08. Fixed history, each
 *  date sourced in the research note. */
export const LAST_CYCLE_TOPS: Array<{ sign: string; date: string; source: string }> = [
  { sign: 'Builders’ shares', date: '2005-07-01', source: 'First Trust: the S&P Homebuilding index’s record close, 20 Jul 2005' },
  { sign: 'Building permits', date: '2005-09-01', source: 'US Census Bureau: 2.26 million a year' },
  { sign: 'Yield curve inverts', date: '2005-12-01', source: 'US Treasury: 10-year first below 2-year, 27 Dec 2005' },
  { sign: 'Housing starts', date: '2006-01-01', source: 'US Census Bureau: 2.27 million a year' },
  { sign: 'House prices', date: '2006-07-01', source: 'S&P CoreLogic Case-Shiller US National index' },
  { sign: 'S&P 500', date: '2007-10-01', source: 'Prosper Australia' },
  { sign: 'Gold, silver', date: '2008-03-01', source: 'World Bank' },
  { sign: 'Copper', date: '2008-04-01', source: 'World Bank' },
  { sign: 'Oil', date: '2008-07-01', source: 'World Bank: $133.90 a barrel, still the record' },
];

export interface TopRow {
  sign: string;
  /** Highest since 2009; null when the source couldn't be read. */
  high: DatedValue | null;
  latest: DatedValue | null;
  /** '−24.5%', or null when it's at its high (or unknown). */
  gap: string | null;
  /** Who to name when it's missing. */
  publisher: string;
}

/** This cycle's rows for the order of tops, in the research note's order. */
export function thisCycleTops(s: CycleSigns): TopRow[] {
  const rows: Array<[string, DatedValue[], 'pct' | 'pts', string]> = [
    ['US builders’ shares', s.xhb, 'pct', 'State Street'],
    ['Dwelling approvals', s.approvals, 'pct', 'ABS'],
    ['Dwellings commenced', s.commenced, 'pct', 'ABS'],
    ['Housing credit growth', s.housingCredit, 'pts', 'RBA'],
    ['Investor credit growth', s.investorCredit, 'pts', 'RBA'],
    ['Gold', s.gold, 'pct', 'World Bank'],
    ['Silver', s.silver, 'pct', 'World Bank'],
    ['Copper', s.copper, 'pct', 'World Bank'],
    ['Oil (Brent)', s.brent, 'pct', 'World Bank'],
  ];
  return rows.map(([sign, points, unit, publisher]) => {
    const h = highSince(points, CYCLE_FROM);
    return { sign, publisher, high: h?.high ?? null, latest: h?.latest ?? null, gap: h ? gapBelow(h.high.value, h.latest.value, unit) : null };
  });
}

/** The newest of several series' last readings; null when all are empty. */
function newestOf(...series: DatedValue[][]): string | null {
  const ends = series.map((p) => p[p.length - 1]?.date).filter((d): d is string => Boolean(d));
  return ends.length ? ends.sort()[ends.length - 1] : null;
}

/** How old each ABS sign's newest figure may be before the health check calls its
 *  file late, by the rule below. The saved copy keeps to the same limits. */
const ABS_LIMIT_DAYS: Record<AbsSign, number> = {
  // The same release as the score's building approvals
  approvals: MAX_AGE_DAYS.building_approvals,
  // Quarterly, dated by the quarter's last month and out about 3.5 months
  // after it ends, so 230 days old just before the next one
  commenced: 250,
  houses: 250,
  // Yearly at 30 June (dated the 1st), out around November. The next comes a
  // year later, so a figure is up to about 547 days old just before it
  landValue: 575,
  landShare: 575,
  // The same monthly release as the score's unemployment rate
  unemployment: MAX_AGE_DAYS.unemployment_rate,
};

/** Each file's newest reading, for the health check. Each limit is the longest
 *  normal wait for the next release plus a week or more, the rule MAX_AGE_DAYS
 *  follows; where the same release feeds the score, its limit is reused. The ABS
 *  files' limits are in ABS_LIMIT_DAYS, above. */
export function cycleSignSources(s: CycleSigns): SiteSource[] {
  const [abs, rba, treasury] = ['The ABS', 'The RBA', 'The US Treasury'];
  return [
    { publisher: abs, name: 'building approvals', latest: newestOf(s.approvals), limitDays: ABS_LIMIT_DAYS.approvals },
    { publisher: abs, name: 'building activity', latest: newestOf(s.commenced, s.houses), limitDays: ABS_LIMIT_DAYS.commenced },
    { publisher: abs, name: 'national balance sheet', latest: newestOf(s.landValue), limitDays: ABS_LIMIT_DAYS.landValue },
    { publisher: abs, name: 'household balance sheet', latest: newestOf(s.landShare), limitDays: ABS_LIMIT_DAYS.landShare },
    { publisher: abs, name: 'labour force', latest: newestOf(s.unemployment), limitDays: ABS_LIMIT_DAYS.unemployment },
    // The same monthly release as the score's credit growth
    { publisher: rba, name: 'credit growth', latest: newestOf(s.housingCredit, s.investorCredit), limitDays: MAX_AGE_DAYS.credit_growth },
    // A month's average, out on the first working day of the next: 62 days at most
    { publisher: rba, name: 'bank bills', latest: newestOf(s.bills), limitDays: 75 },
    // Month-end yields, out in the first week of the next month: 66 days at most
    { publisher: rba, name: 'bond yields', latest: newestOf(s.tenYear), limitDays: 80 },
    // Monthly, out in the first days of the month after next: 65 days at most
    { publisher: 'The World Bank', name: 'metal and oil prices', latest: newestOf(s.copper, s.gold, s.silver, s.brent), limitDays: 80 },
    // A trading day's figure, out the same evening: 10 days covers US holidays
    { publisher: 'State Street', name: 'US home builders’ share prices', latest: newestOf(s.xhb), limitDays: 10 },
    { publisher: treasury, name: 'bond yields', latest: newestOf(s.usCurveDaily), limitDays: 10 },
  ];
}

// ---------- fetching ----------

/** The name the n8n feeds use: the ABS refuses requests that give none. */
const USER_AGENT = 'Mozilla/5.0 (property-analyser feed)';

async function download(url: string): Promise<Response | null> {
  try {
    const res = await fetch(url, {
      headers: { 'User-Agent': USER_AGENT },
      next: { revalidate: 86_400 },
      signal: AbortSignal.timeout(8_000),
    });
    return res.ok ? res : null;
  } catch {
    return null;
  }
}

async function workbook(url: string | null): Promise<Workbook | null> {
  const res = url ? await download(url) : null;
  if (!res) return null;
  try {
    return readXlsx(new Uint8Array(await res.arrayBuffer()));
  } catch {
    return null;
  }
}

async function text(url: string): Promise<string | null> {
  const res = await download(url);
  if (!res) return null;
  try {
    return await res.text();
  } catch {
    return null;
  }
}

async function linkFrom(page: string, file: RegExp): Promise<string | null> {
  const res = await download(page);
  return res ? findLink(await res.text(), file, page) : null;
}

/** A sign that fails to parse is left empty, like one that failed to download. */
function read<T>(source: T | null, parse: (s: T) => DatedValue[]): DatedValue[] {
  if (source === null) return [];
  try {
    return parse(source);
  } catch {
    return [];
  }
}

/** Every sign, each straight from its publisher. Never throws: a source that
 *  can't be reached or read comes back empty. Read once per page, however many
 *  parts of the page ask. */
export const fetchCycleSigns = cache(async (now = new Date()): Promise<CycleSigns> => {
  const [approvals, activity, prices, nav, credit, moneyMarket, bonds, national, household, labourForce, ...treasury] = await Promise.all([
    linkFrom(SOURCE_PAGES.approvals, FILE_PATTERNS.approvals).then(workbook),
    linkFrom(SOURCE_PAGES.activity, FILE_PATTERNS.activity).then(workbook),
    linkFrom(SOURCE_PAGES.worldBank, FILE_PATTERNS.worldBank).then(workbook),
    workbook(SOURCE_PAGES.xhb),
    text(SOURCE_PAGES.rbaCredit),
    text(SOURCE_PAGES.rbaMoneyMarket),
    text(SOURCE_PAGES.rbaBonds),
    linkFrom(SOURCE_PAGES.asna, FILE_PATTERNS.nationalBalanceSheet).then(workbook),
    linkFrom(SOURCE_PAGES.asna, FILE_PATTERNS.householdBalanceSheet).then(workbook),
    linkFrom(SOURCE_PAGES.labourForce, FILE_PATTERNS.labourForce).then(workbook),
    ...liveTreasuryYears(now).map((year) => text(treasuryCsv(year))),
  ]);
  const billsRead = read(moneyMarket, (t) => rbaSeries(t, SERIES_IDS.bills));
  const billsLeftOut = placeholderZeros(billsRead);
  const bills = billsRead.filter((p) => !billsLeftOut.includes(p));
  // The archive stops in May 2013, so without F2.1 the curve would have no
  // recent end, and it's left out rather than shown ending in 2013
  const bondsLive = read(bonds, (t) => rbaSeries(t, SERIES_IDS.tenYear));
  const tenYear = bondsLive.length ? continueHistory(TEN_YEAR_HISTORY, bondsLive) : [];
  const usCurveDaily = treasury.flatMap((t) => read(t, treasurySpread));
  return {
    xhb: read(nav, navSeries),
    approvals: read(approvals, (b) => absSeries(b, SERIES_IDS.approvals)),
    commenced: read(activity, (b) => absSeries(b, SERIES_IDS.commenced)),
    houses: read(activity, (b) => absSeries(b, SERIES_IDS.houses)),
    copper: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.copper)),
    gold: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.gold)),
    silver: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.silver)),
    brent: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.brent)),
    housingCredit: read(credit, (t) => rbaSeries(t, SERIES_IDS.housingCredit)),
    investorCredit: read(credit, (t) => rbaSeries(t, SERIES_IDS.investorCredit)),
    bills,
    billsLeftOut,
    tenYear,
    auCurve: difference(tenYear, bills),
    usCurve: usCurveDaily.length ? continueHistory(US_CURVE_HISTORY, monthlyAverage(usCurveDaily)) : [],
    usCurveDaily,
    landValue: read(national, (b) => absSeries(b, SERIES_IDS.land)),
    landShare: read(household, (b) => shareOf(absSeries(b, SERIES_IDS.householdLand), absSeries(b, SERIES_IDS.householdDwellings))),
    unemployment: read(labourForce, (b) => absSeries(b, SERIES_IDS.unemployment)),
  };
});
