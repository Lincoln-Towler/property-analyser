// ---- Helpers for the location_facts steps (the same in each of them) ----
// Ported from supabase/loaders/location_facts.mjs, which loaded Wodonga by hand
// on 14 Dec 2026. n8n/src/test_location_facts.js checks the two still agree.
// as_of is the date a figure applies to (supabase/migrations/0023_location_pages_tables.sql):
// the month's or quarter's last day, 30 June for a financial year, Census night,
// and for SQM's asking price the weekly reading its 13-week average ends on.

const FACTS_DAY = 86400000;
const CENSUS_NIGHT = { 2011: '2011-08-09', 2016: '2016-08-09', 2021: '2021-08-10' };
const MONTH_ABBR = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** The last day of a month (month is 1-12), as YYYY-MM-DD. */
function monthEnd(year, month) {
  return new Date(Date.UTC(year, month, 0)).toISOString().slice(0, 10);
}

// ---- SQM ----

/** SQM's pages keep their figures in `var data = [...]`. */
function sqmData(html) {
  const match = String(html).match(/var data = (\[.*?\]);/s);
  if (!match) throw new Error('SQM page has no data list (layout changed?)');
  return JSON.parse(match[1]);
}

/** The weekly feed's own average: one column over the 13 weeks up to `end`,
 *  ignoring blanks, with at least 4 readings. */
function avg13(series, field, end) {
  const to = end.getTime();
  const from = to - 13 * 7 * FACTS_DAY;
  const vals = series
    .filter(r => { const t = Date.parse(r.date); return t > from && t <= to; })
    .map(r => Number(r[field]))
    .filter(v => v > 0);
  return vals.length >= 4 ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
}

/** One asking price a month: the 13-week average at the month's last weekly reading. */
function askingPriceRows(prices) {
  const sorted = prices.slice().sort((a, b) => a.date.localeCompare(b.date));
  if (!sorted.length) return [];
  const latest = new Date(sorted.at(-1).date);
  // Like the weekly feed: 3-bed houses, or all houses for markets too small to price them.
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
function listingRows(listings) {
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

// ---- ABS Data by Region (council areas, or a capital city's GCCSA) ----

const ABS_MEASURES = {
  ERP_P_20: 'population',
  MIGRATION_4: 'net_internal_migration',
  MIGRATION_7: 'net_overseas_migration',
  BUILDING_8: 'residential_approvals_m',
  BUILDING_9: 'non_residential_approvals_m',
  EMP_IND_21: 'employed_residents',
};

/** The ABS Data API's jsondata, as text or already parsed. */
function absRoot(raw) {
  let root = typeof raw === 'string' ? JSON.parse(raw) : raw;
  if (root && root.data && root.data.dataSets) root = root.data; // the current format wraps everything in "data"
  if (!root || !root.structure || !root.dataSets) throw new Error('not an ABS data response');
  return root;
}

/** The area an ABS response is for: { code, name }. */
function absArea(raw) {
  const dims = absRoot(raw).structure.dimensions.observation;
  const area = dims.find(d => !['MEASURE', 'REGIONTYPE', 'FREQUENCY', 'TIME_PERIOD'].includes(d.id));
  const v = area && area.values.length === 1 ? area.values[0] : null;
  return v ? { code: v.id, name: v.name } : null;
}

/** Every measure we keep, for the one area in the response. */
function absRows(raw) {
  const root = absRoot(raw);
  const dims = root.structure.dimensions.observation;
  const pos = id => dims.findIndex(d => d.id === id);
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

function parseCsv(text) {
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

/** Every council area's quarterly figures, read once: Map(code -> { name, rows }).
 *  Each quarter is dated its last day; a dash means DEWR has no estimate. */
function salmByCode(csvText) {
  const rows = parseCsv(String(csvText).replace(/^﻿/, ''));
  const header = rows.find(r => r[0] === 'Data Item');
  if (!header) throw new Error('DEWR file has no header row (layout changed?)');
  const byCode = new Map();
  for (const r of rows) {
    const metric = SALM_SERIES[r[0]];
    if (!metric) continue;
    if (!byCode.has(r[2])) byCode.set(r[2], { name: r[1], rows: [] });
    const out = byCode.get(r[2]).rows;
    for (let i = 3; i < header.length; i++) {
      const q = header[i].match(/^([A-Z][a-z]{2})-(\d{2})$/);
      const raw = (r[i] ?? '').replace(/,/g, '').trim();
      if (!q || raw === '' || raw === '-') continue;
      out.push({ metric_name: metric, detail: '', as_of: monthEnd(2000 + Number(q[2]), MONTH_ABBR.indexOf(q[1]) + 1), value: Number(raw) });
    }
  }
  return byCode;
}

/** Quarterly figures for one council area. */
function salmRows(csvText, code) {
  const area = salmByCode(csvText).get(code);
  return area ? area.rows : [];
}

const SALM_QUARTERS = { march: 3, june: 6, september: 9, december: 12 };

/** The newest CSV linked from DEWR's "SALM Smoothed LGA Datafiles" page. Its
 *  address changes each quarter, so it's read from the page, never pinned.
 *  Returns { url, label, quarterEnd } or null. */
function newestSalmCsv(html, base) {
  const links = [];
  const re = /href="([^"]*\/download\/[^"]*?smoothed-lga[^"]*?-(march|june|september|december)-quarter-(\d{4})\/[^"]*\/csv)"/gi;
  for (const m of String(html).matchAll(re)) {
    const month = SALM_QUARTERS[m[2].toLowerCase()];
    const year = Number(m[3]);
    links.push({
      url: m[1].startsWith('http') ? m[1] : base + m[1],
      label: `${m[2][0].toUpperCase()}${m[2].slice(1).toLowerCase()} quarter ${year}`,
      quarterEnd: monthEnd(year, month),
    });
  }
  links.sort((a, b) => a.quarterEnd.localeCompare(b.quarterEnd));
  return links.length ? links.at(-1) : null;
}

// ---- Rows for location_facts ----

/** Adds the location and source to each row, drops any that aren't a dated number,
 *  and keeps one row per (metric_name, detail, as_of): one upsert can't touch a row twice. */
function factRows(location, parts) {
  const byKey = new Map();
  let dropped = 0;
  for (const { rows, source, source_url } of parts) {
    for (const r of rows) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(r.as_of) || !Number.isFinite(r.value)) { dropped++; continue; }
      const row = { location, metric_name: r.metric_name, detail: r.detail, as_of: r.as_of, value: r.value, source, source_url };
      byKey.set(`${r.metric_name}|${r.detail}|${r.as_of}`, row);
    }
  }
  return { rows: [...byKey.values()], dropped };
}
