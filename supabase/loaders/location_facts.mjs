// Loads the slower figures behind a location page into location_facts:
// - ABS: population, migration, building approvals, and the Census industry mix
// - DEWR's Small Area Labour Markets: unemployment and the labour force
// - SQM: the long asking-price and listings history
//
// It prints SQL and writes nothing itself: run the output in Supabase (the SQL
// editor, or the MCP). Rows upsert on (location, metric_name, detail, as_of), so
// a rerun only refreshes values. Every source is public, so no keys are needed.
//
//   node supabase/loaders/location_facts.mjs "Wodonga VIC" > wodonga.sql
//   node supabase/loaders/location_facts.mjs "Wodonga VIC" --summary
//
// n8n now loads all 11 locations (n8n/README.md, "The location pages' figures"),
// with code ported from this file. This stays as the hand loader that put
// Wodonga in (0024): n8n/src/test_location_facts.js checks the two still agree.
// The as_of rules are in supabase/migrations/0023_location_pages_tables.sql.

const LOCATIONS = {
  // sqm: the query SQM's pages take (as in n8n/src/code/locations_list.js)
  // lga: the council area's ABS code and the name DEWR's file uses
  'Wodonga VIC': { sqm: 'postcode=3690', lga: { code: '27170', name: 'Wodonga' } },
};

const ABS_URL = (lga) =>
  `https://data.api.abs.gov.au/rest/data/ABS,ABS_REGIONAL_LGA2021,1.7.0/.LGA2021.${lga}.A?format=jsondata&dimensionAtObservation=AllDimensions`;
const ABS_PAGE = (lga) => `https://dbr.abs.gov.au/region.html?lyr=lga&rgn=${lga}`;
const SALM_CSV =
  'https://www.dewr.gov.au/download/17069/salm-smoothed-lga-datafiles-asgs-2025-june-quarter-2026/43878/salm-smoothed-lga-datafiles-asgs-2025-june-quarter-2026/csv';
const SALM_PAGE = 'https://www.dewr.gov.au/employment-research/resources/salm-smoothed-lga-datafiles-asgs-2025';
const SQM_URL = (page, query) => `https://sqmresearch.com.au/property/${page}?${query}&t=1`;
const SQM_PAGE = (page, query) => `https://sqmresearch.com.au/property/${page}?${query}`;

const DAY = 86400000;
const CENSUS_NIGHT = { 2011: '2011-08-09', 2016: '2016-08-09', 2021: '2021-08-10' };
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** The last day of a month (month is 1–12), as YYYY-MM-DD. */
export function monthEnd(year, month) {
  return new Date(Date.UTC(year, month, 0)).toISOString().slice(0, 10);
}

async function getText(url) {
  const res = await fetch(url, { headers: { 'User-Agent': 'Mozilla/5.0 (property-analyser loader)' } });
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return res.text();
}

// ---- SQM ----

export function sqmData(html) {
  const match = String(html).match(/var data = (\[.*?\]);/s);
  if (!match) throw new Error('SQM page has no data list (layout changed?)');
  return JSON.parse(match[1]);
}

// The n8n feed's own average (n8n/src/code/location_metrics.js): one column over
// the 13 weeks up to `end`, ignoring blanks, with at least 4 readings.
export function avg13(series, field, end) {
  const to = end.getTime();
  const from = to - 13 * 7 * DAY;
  const vals = series
    .filter((r) => {
      const t = Date.parse(r.date);
      return t > from && t <= to;
    })
    .map((r) => Number(r[field]))
    .filter((v) => v > 0);
  return vals.length >= 4 ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
}

/** One asking price a month: the 13-week average at the month's last weekly reading. */
export function askingPriceRows(prices) {
  const sorted = prices.slice().sort((a, b) => a.date.localeCompare(b.date));
  if (!sorted.length) return [];
  const latest = new Date(sorted.at(-1).date);
  // Like the feed: 3-bed houses, or all houses for markets too small to price them.
  const field = avg13(sorted, 'houses_3', latest) ? 'houses_3' : 'houses_all';
  const lastInMonth = new Map();
  for (const r of sorted) lastInMonth.set(r.date.slice(0, 7), r.date);
  const rows = [];
  for (const date of lastInMonth.values()) {
    const v = avg13(sorted, field, new Date(date));
    if (v !== null) rows.push({ metric_name: 'asking_price', detail: field === 'houses_3' ? '3-bed houses' : 'all houses', as_of: date, value: Math.round(v) });
  }
  return rows;
}

const LISTING_AGES = [
  ['r30', 'under 30 days'],
  ['r60', '30 to 60 days'],
  ['r90', '60 to 90 days'],
  ['r180', '90 to 180 days'],
  ['r180p', 'over 180 days'],
];

/** Homes for sale each month, split by how long they had been listed. */
export function listingRows(listings) {
  const rows = [];
  for (const r of listings) {
    const as_of = monthEnd(Number(r.year), Number(r.month));
    for (const [field, detail] of LISTING_AGES) {
      const v = Number(r[field]);
      if (r[field] === null || r[field] === undefined || Number.isNaN(v)) continue;
      rows.push({ metric_name: 'listings', detail, as_of, value: v });
    }
  }
  return rows;
}

// ---- ABS ----

const ABS_MEASURES = {
  ERP_P_20: 'population',
  MIGRATION_4: 'net_internal_migration',
  MIGRATION_7: 'net_overseas_migration',
  BUILDING_8: 'residential_approvals_m',
  BUILDING_9: 'non_residential_approvals_m',
  EMP_IND_21: 'employed_residents',
};

/** The ABS Data API's jsondata, with every measure for one council area. */
export function absRows(raw) {
  let root = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (root.data && root.data.dataSets) root = root.data;
  const dims = root.structure.dimensions.observation;
  const pos = (id) => dims.findIndex((d) => d.id === id);
  const [m, t] = [pos('MEASURE'), pos('TIME_PERIOD')];
  const rows = [];
  for (const [key, obs] of Object.entries(root.dataSets[0].observations)) {
    if (obs[0] === null || Number.isNaN(Number(obs[0]))) continue;
    const idx = key.split(':').map(Number);
    const measure = dims[m].values[idx[m]];
    const year = Number(dims[t].values[idx[t]].id);
    const value = Number(obs[0]);
    if (ABS_MEASURES[measure.id]) {
      const census = measure.id === 'EMP_IND_21';
      const as_of = census ? CENSUS_NIGHT[year] : `${year}-06-30`;
      if (as_of) rows.push({ metric_name: ABS_MEASURES[measure.id], detail: '', as_of, value });
    } else if (/^EMP_IND_\d+$/.test(measure.id) && CENSUS_NIGHT[year]) {
      // "Industry of employment:Health care and social assistance (%)"
      const industry = measure.name.replace(/^Industry of employment:\s*/, '').replace(/\s*\(%\)$/, '');
      rows.push({ metric_name: 'industry_share', detail: industry, as_of: CENSUS_NIGHT[year], value });
    }
  }
  return rows;
}

// ---- DEWR Small Area Labour Markets ----

export function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); rows.push(row); row = []; cell = '';
    } else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

const SALM_SERIES = {
  'Smoothed unemployment rate (%)': 'unemployment_rate',
  'Smoothed unemployment (persons)': 'unemployed',
  'Smoothed labour force (persons)': 'labour_force',
};

/** Quarterly figures for one council area; each quarter dated its last day. */
export function salmRows(csvText, lgaCode) {
  const rows = parseCsv(csvText.replace(/^﻿/, ''));
  const header = rows.find((r) => r[0] === 'Data Item');
  if (!header) throw new Error('DEWR file has no header row (layout changed?)');
  const out = [];
  for (const r of rows) {
    const metric = SALM_SERIES[r[0]];
    if (!metric || r[2] !== lgaCode) continue;
    for (let i = 3; i < header.length; i++) {
      const q = header[i].match(/^([A-Z][a-z]{2})-(\d{2})$/);
      const raw = (r[i] ?? '').replace(/,/g, '').trim();
      if (!q || raw === '' || raw === '-') continue;
      out.push({ metric_name: metric, detail: '', as_of: monthEnd(2000 + Number(q[2]), MONTHS.indexOf(q[1]) + 1), value: Number(raw) });
    }
  }
  return out;
}

// ---- SQL ----

const sqlText = (s) => (s === null || s === undefined ? 'NULL' : `'${String(s).replace(/'/g, "''")}'`);

/**
 * One upsert for all the rows. Each series is sent as two arrays (dates and
 * values), which keeps the SQL small enough to paste into the SQL editor.
 */
export function toSql(location, rows) {
  const groups = new Map();
  for (const r of rows) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(r.as_of) || !Number.isFinite(r.value)) throw new Error(`Bad row: ${JSON.stringify(r)}`);
    const key = JSON.stringify([r.metric_name, r.detail, r.source, r.source_url]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  const selects = [...groups].map(([key, list]) => {
    const [metric, detail, source, url] = JSON.parse(key);
    const dates = list.map((r) => r.as_of).join(',');
    const values = list.map((r) => r.value).join(',');
    return `SELECT ${sqlText(metric)}, ${sqlText(detail)}, d, v, ${sqlText(source)}, ${sqlText(url)} FROM unnest('{${dates}}'::date[], '{${values}}'::numeric[]) AS t(d, v)`;
  });
  return (
    'INSERT INTO public.location_facts (location, metric_name, detail, as_of, value, source, source_url)\n' +
    `SELECT ${sqlText(location)}, s.* FROM (\n${selects.join('\nUNION ALL\n')}\n) AS s\n` +
    'ON CONFLICT (location, metric_name, detail, as_of) DO UPDATE SET value = EXCLUDED.value, source = EXCLUDED.source, source_url = EXCLUDED.source_url;'
  );
}

async function main() {
  const [location, flag] = process.argv.slice(2);
  const cfg = LOCATIONS[location];
  if (!cfg) throw new Error(`Unknown location "${location}". Known: ${Object.keys(LOCATIONS).join(', ')}`);

  const [prices, listings, abs, salm] = await Promise.all([
    getText(SQM_URL('asking-property-prices', cfg.sqm)).then(sqmData),
    getText(SQM_URL('total-property-listings', cfg.sqm)).then(sqmData),
    getText(ABS_URL(cfg.lga.code)),
    getText(SALM_CSV),
  ]);

  const tag = (rows, source, source_url) => rows.map((r) => ({ ...r, source, source_url }));
  const rows = [
    ...tag(askingPriceRows(prices), 'SQM asking price, 13-wk avg', SQM_PAGE('asking-property-prices', cfg.sqm)),
    ...tag(listingRows(listings), 'SQM total listings by days on market', SQM_PAGE('total-property-listings', cfg.sqm)),
    ...tag(absRows(abs), 'ABS Data by Region (ABS_REGIONAL_LGA2021)', ABS_PAGE(cfg.lga.code)),
    ...tag(salmRows(salm, cfg.lga.code), 'DEWR Small Area Labour Markets, smoothed', SALM_PAGE),
  ];

  if (flag === '--summary') {
    const groups = new Map();
    for (const r of rows) {
      const k = `${r.metric_name}${r.detail ? ` / ${r.detail}` : ''}`;
      const g = groups.get(k) ?? { n: 0, from: r.as_of, to: r.as_of, last: r.value };
      g.n++;
      if (r.as_of < g.from) g.from = r.as_of;
      if (r.as_of >= g.to) { g.to = r.as_of; g.last = r.value; }
      groups.set(k, g);
    }
    console.log(`${location}: ${rows.length} rows`);
    for (const [k, g] of [...groups].sort()) console.log(`  ${k}: ${g.n} rows, ${g.from} to ${g.to}, latest ${g.last}`);
    return;
  }
  console.log(`-- location_facts for ${location}, built ${new Date().toISOString().slice(0, 10)}: ${rows.length} rows`);
  console.log(toSql(location, rows));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((e) => {
    console.error(e.message);
    process.exit(1);
  });
}
