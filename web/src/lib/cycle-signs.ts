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
// No server-only import, so the parsing is unit-testable. fetchCycleSigns is
// only called from server pages.

import { MAX_AGE_DAYS, type SiteSource } from './feed-health';
import type { DatedValue } from './location-facts';
import { decodeXml, excelDate, readXlsx, type Cell, type Workbook } from './xlsx';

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
  worldBank: 'https://www.worldbank.org/en/research/commodity-markets',
  xhb: 'https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-xhb.xlsx',
} as const;

export const SERIES_IDS = {
  approvals: 'A422070J', // Building Approvals, Table 6: total dwellings, seasonally adjusted
  commenced: 'A83801544L', // Building Activity, Table 33: all dwellings, seasonally adjusted
  houses: 'A83794272C', // Building Activity, Table 33: new houses, original
} as const;

/** The files' names, which stay the same from release to release. Anchored to
 *  the start of a path segment, so 98731006.xlsx can't pass for 8731006.xlsx. */
export const FILE_PATTERNS = {
  approvals: /(?:^|\/)8731006\.xlsx$/i, // Building Approvals, Table 6
  activity: /(?:^|\/)87520033\.xlsx$/i, // Building Activity, Table 33
  worldBank: /(?:^|\/)CMO-Historical-Data-Monthly\.xlsx$/i, // the Pink Sheet's monthly prices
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

/** Each source's newest reading, for the health panel on /audit. Each limit is
 *  the longest normal wait for the next release plus a week or more, the rule
 *  MAX_AGE_DAYS follows; where the same release feeds the score, its limit is
 *  reused. */
export function cycleSignSources(s: CycleSigns): SiteSource[] {
  return [
    // A trading day's figure, out the same evening: 10 days covers US holidays
    { name: 'Cycle signs: State Street (XHB)', latest: newestOf(s.xhb), limitDays: 10 },
    // The same release as the score's building approvals
    { name: 'Cycle signs: ABS building approvals', latest: newestOf(s.approvals), limitDays: MAX_AGE_DAYS.building_approvals },
    // Quarterly, dated by the quarter's last month and out about 3.5 months
    // after it ends, so 230 days old just before the next one
    { name: 'Cycle signs: ABS building activity', latest: newestOf(s.commenced, s.houses), limitDays: 250 },
    // Monthly, out in the first days of the month after next: 65 days at most
    { name: 'Cycle signs: World Bank prices', latest: newestOf(s.copper, s.gold, s.silver, s.brent), limitDays: 80 },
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

async function linkFrom(page: string, file: RegExp): Promise<string | null> {
  const res = await download(page);
  return res ? findLink(await res.text(), file, page) : null;
}

/** A sign that fails to parse is left empty, like one that failed to download. */
function read(book: Workbook | null, parse: (b: Workbook) => DatedValue[]): DatedValue[] {
  if (!book) return [];
  try {
    return parse(book);
  } catch {
    return [];
  }
}

/** Every sign, each straight from its publisher. Never throws: a source that
 *  can't be reached or read comes back empty. */
export async function fetchCycleSigns(): Promise<CycleSigns> {
  const [approvals, activity, prices, nav] = await Promise.all([
    linkFrom(SOURCE_PAGES.approvals, FILE_PATTERNS.approvals).then(workbook),
    linkFrom(SOURCE_PAGES.activity, FILE_PATTERNS.activity).then(workbook),
    linkFrom(SOURCE_PAGES.worldBank, FILE_PATTERNS.worldBank).then(workbook),
    workbook(SOURCE_PAGES.xhb),
  ]);
  return {
    xhb: read(nav, navSeries),
    approvals: read(approvals, (b) => absSeries(b, SERIES_IDS.approvals)),
    commenced: read(activity, (b) => absSeries(b, SERIES_IDS.commenced)),
    houses: read(activity, (b) => absSeries(b, SERIES_IDS.houses)),
    copper: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.copper)),
    gold: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.gold)),
    silver: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.silver)),
    brent: read(prices, (b) => worldBankSeries(b, WORLD_BANK_COLUMNS.brent)),
  };
}
