// Tests the location_facts steps in both location workflows, with sources shaped
// like the live ones (SQM, the ABS Data API, DEWR's page and CSV, December 2026).
// Also checks the port still agrees with supabase/loaders/location_facts.mjs,
// the loader that put Wodonga's 1,504 facts in by hand (migration 0024).
const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const read = f => fs.readFileSync(path.join(__dirname, 'code', f), 'utf8').trim();

// Each step is its files joined the way the builders join them.
async function runNode(files, inputItems, nodeOutputs = {}) {
  const $input = { first: () => inputItems[0], all: () => inputItems };
  const $ = name => ({ all: () => nodeOutputs[name], first: () => nodeOutputs[name][0] });
  const logs = [];
  const origLog = console.log; console.log = (...m) => logs.push(m.join(' '));
  try { return { out: await new AsyncFunction('$input', '$', files.map(read).join('\n\n'))($input, $), logs }; }
  finally { console.log = origLog; }
}
const H = new Function(`${read('location_facts_helpers.js')}
return { monthEnd, sqmData, avg13, askingPriceRows, listingRows, absRows, absArea, parseCsv, salmRows, salmByCode, newestSalmCsv, factRows };`)();

let failures = 0;
const check = (name, ok, detail = '') => { if (!ok) failures++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : '  ' + detail}`); };
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

// ---- SQM-style pages ----
const iso = d => d.toISOString().slice(0, 10);
const page = data => `<html><script>\nvar data = ${JSON.stringify(data)};\nrender(data);</script></html>`;
function weekly(endDate, weeks, fn) {
  const out = [];
  for (let w = weeks - 1; w >= 0; w--) out.push({ date: iso(new Date(Date.parse(endDate) - w * 7 * 86400000)), ...fn(w) });
  return out;
}
// Weekly asking prices from 2 Jan 2009 to 4 Dec 2026 (Fridays). 3-bed starts in 2009 with blanks, like SQM's.
const prices = weekly('2026-12-04', 935, w => ({ houses_all: 500000 + w * 10, houses_3: w > 930 ? 0 : 400000 + (935 - w) * 300, units_all: 0 }));
const pricesNo3Bed = prices.map(r => ({ ...r, houses_3: 0 }));
const listings = [];
for (let y = 2010; y <= 2026; y++) for (let m = 1; m <= 12; m++) if (y < 2026 || m <= 11) listings.push({ year: y, month: m, r30: 30, r60: 20, r90: 10, r180: 15, r180p: m === 2 ? null : 25 });

// ---- ABS Data API (jsondata), one area ----
function absResponse({ dim, regionType, code, name }) {
  const measures = [
    ['ERP_P_20', 'Estimated resident population: Persons (no.)', { 2020: 42666, 2024: 44250, 2025: 44717 }],
    ['MIGRATION_4', 'Net internal migration (no.)', { 2024: -60, 2025: 68 }],
    ['MIGRATION_7', 'Net overseas migration (no.)', { 2025: 176 }],
    ['BUILDING_8', 'Building approvals:Value of residential building ($m)', { 2025: 152 }],
    ['BUILDING_9', 'Building approvals:Value of non-residential building ($m)', { 2024: 130, 2025: 537 }],
    ['EMP_IND_21', 'Industry of employment:Total persons employed aged 15 years and over (no.)', { 2016: 18000, 2021: 20689 }],
    ['EMP_IND_14', 'Industry of employment:Health care and social assistance (%)', { 2016: 15.2, 2021: 16.9 }],
    ['EMP_IND_22', 'Industry of employment:Inadequately described or not stated (%)', { 2021: 3.5 }],
    ['ERP_F_20', 'Estimated resident population: Females (no.)', { 2025: 22800 }], // not kept
  ];
  const years = ['2011', '2016', '2020', '2021', '2024', '2025'];
  const observations = {};
  measures.forEach(([, , vals], mi) => Object.entries(vals).forEach(([y, v]) => { observations[`${mi}:0:0:0:${years.indexOf(y)}`] = [v, 0, null]; }));
  observations[`0:0:0:0:${years.indexOf('2011')}`] = [null, 0, null]; // a blank cell
  return JSON.stringify({
    meta: {},
    data: {
      dataSets: [{ observations }],
      structure: {
        dimensions: {
          observation: [
            { id: 'MEASURE', values: measures.map(([id, mname]) => ({ id, name: mname })) },
            { id: 'REGIONTYPE', values: [{ id: regionType }] },
            { id: dim, values: [{ id: code, name }] },
            { id: 'FREQUENCY', values: [{ id: 'A', name: 'Annual' }] },
            { id: 'TIME_PERIOD', values: years.map(id => ({ id })) },
          ],
        },
      },
    },
  });
}
const lgaAnswer = (code, name) => absResponse({ dim: 'LGA_2021', regionType: 'LGA2021', code, name });
const cityAnswer = (code, name) => absResponse({ dim: 'ASGS_2021', regionType: 'GCCSA', code, name });

// ---- DEWR: the resource page, and the CSV ----
const dl = (q, id, fmt, kind = 'lga') => `/download/17069/salm-smoothed-${kind}-datafiles-asgs-2025-${q}/${id}/salm-smoothed-${kind}-datafiles-asgs-2025-${q}/${fmt}`;
const dewrPage = `<html><a href="${dl('march-quarter-2026', 43001, 'csv')}">old</a>
  <a href="${dl('june-quarter-2026', 43877, 'xlsx')}">XLSX</a> <a href="${dl('june-quarter-2026', 43878, 'csv')}">CSV</a>
  <a href="${dl('september-quarter-2026', 44000, 'csv', 'sa2')}">another series</a>
  <script>{"${dl('december-quarter-2026', 1, 'csv').replace(/\//g, '\\/')}":"CSV"}</script></html>`;
const quarters = ['Dec-10', 'Mar-11', 'Jun-11', 'Mar-26', 'Jun-26'];
const salmLine = (item, name, code, vals) => [item, name, code, ...vals.map(v => (/,/.test(v) ? `"${v}"` : v))].join(',');
const csv = '﻿"Note: Cells containing a dash (-) indicate that data are unavailable."' + ',,,\n,,,,\n' +
  ['Data Item', 'Local Government Area (LGA) (2025 ASGS)', 'LGA Code (2025 ASGS)', ...quarters].join(',') + '\r\n' + [
    salmLine('Smoothed unemployment (persons)', 'Wodonga', '27170', ['946', '950', '1,063', '835', '849']),
    salmLine('Smoothed unemployment (persons)', 'Tamworth', '17310', ['-', '-', '1,828', '1,500', '1,450']),
    salmLine('Smoothed labour force (persons)', 'Wodonga', '27170', ['17,261', '17,186', '17,499', '21,000', '21,240']),
    salmLine('Smoothed labour force (persons)', 'Tamworth', '17310', ['-', '-', '29,003', '30,000', '30,100']),
    salmLine('Smoothed unemployment rate (%)', 'Wodonga', '27170', ['5.5', '5.5', '6.1', '4.0', '4.0']),
    salmLine('Smoothed unemployment rate (%)', 'Tamworth', '17310', ['-', '-', '6.3', '5.0', '4.8']),
  ].join('\r\n') + '\r\n';

(async () => {
  // ---------- the port agrees with the loader ----------
  const loader = await import(pathToFileURL(path.join(__dirname, '../../supabase/loaders/location_facts.mjs')).href);
  check('same as loader: asking prices, 3-bed', same(H.askingPriceRows(prices), loader.askingPriceRows(prices)));
  check('same as loader: asking prices, all-houses fallback', same(H.askingPriceRows(pricesNo3Bed), loader.askingPriceRows(pricesNo3Bed)));
  check('same as loader: listings', same(H.listingRows(listings), loader.listingRows(listings)));
  check('same as loader: ABS council area', same(H.absRows(lgaAnswer('27170', 'Wodonga')), loader.absRows(lgaAnswer('27170', 'Wodonga'))));
  check('same as loader: DEWR quarters', same(H.salmRows(csv, '27170'), loader.salmRows(csv, '27170')));
  check('same as loader: month ends', ['2024-02', '2026-06', '2026-12'].every(m => H.monthEnd(+m.slice(0, 4), +m.slice(5)) === loader.monthEnd(+m.slice(0, 4), +m.slice(5))));

  // ---------- helpers ----------
  const ask = H.askingPriceRows(prices);
  check('asking price: one a month, dated its last weekly reading', ask.length === 215 && ask.at(-1).as_of === '2026-12-04' && ask.some(r => r.as_of === '2026-11-27') && new Set(ask.map(r => r.as_of.slice(0, 7))).size === ask.length, `${ask.length} ${ask.at(-1).as_of}`);
  check('asking price: no figure until 4 readings, no gap filled', ask[0].as_of === '2009-02-27' && ask.every(r => r.detail === '3-bed houses'), ask[0].as_of);
  check('asking price: all houses when 3-bed has no figures', H.askingPriceRows(pricesNo3Bed).every(r => r.detail === 'all houses'));
  const lst = H.listingRows(listings);
  check('listings: five ages a month, dated the month end', lst.length === 203 * 5 - 17 && lst.some(r => r.as_of === '2024-02-29' && r.detail === 'under 30 days') && lst.some(r => r.as_of === '2026-11-30' && r.detail === 'under 30 days' && r.value === 30), lst.length);
  check('listings: a blank age is left out, not zero', !lst.some(r => r.as_of === '2024-02-29' && r.detail === 'over 180 days'));

  const abs = H.absRows(lgaAnswer('27170', 'Wodonga'));
  const absGet = (m, d, a) => abs.find(r => r.metric_name === m && r.detail === d && r.as_of === a);
  check('ABS: population at 30 June', absGet('population', '', '2025-06-30')?.value === 44717 && !abs.some(r => r.as_of === '2011-06-30'));
  check('ABS: a financial year dated 30 June', absGet('non_residential_approvals_m', '', '2025-06-30')?.value === 537 && absGet('net_internal_migration', '', '2024-06-30')?.value === -60);
  check('ABS: Census figures dated Census night', absGet('employed_residents', '', '2021-08-10')?.value === 20689 && absGet('industry_share', 'Health care and social assistance', '2016-08-09')?.value === 15.2);
  check('ABS: other measures left out', !abs.some(r => r.value === 22800) && abs.length === 14, abs.length);
  check('ABS: the area a response is for', same(H.absArea(cityAnswer('1GSYD', 'Greater Sydney')), { code: '1GSYD', name: 'Greater Sydney' }));
  check('ABS: a capital city reads the same way', same(H.absRows(cityAnswer('1GSYD', 'Greater Sydney')), abs));

  const salm = H.salmRows(csv, '27170');
  check('DEWR: quarters dated their last day', salm.find(r => r.metric_name === 'unemployment_rate' && r.as_of === '2026-06-30')?.value === 4 && salm.some(r => r.as_of === '2010-12-31'));
  check('DEWR: thousands separators read', salm.find(r => r.metric_name === 'labour_force' && r.as_of === '2026-06-30')?.value === 21240);
  check('DEWR: a dash is no figure, not zero', H.salmRows(csv, '17310').filter(r => r.metric_name === 'unemployed').length === 3);
  check('DEWR: unknown code gives nothing', H.salmRows(csv, '99999').length === 0);
  let threw = false; try { H.salmByCode('<html>not found</html>'); } catch (e) { threw = true; }
  check('DEWR: a page that isn\'t the file is refused', threw);

  const newest = H.newestSalmCsv(dewrPage, 'https://www.dewr.gov.au');
  check('DEWR file: newest council-area CSV on the page', newest && newest.url === `https://www.dewr.gov.au${dl('june-quarter-2026', 43878, 'csv')}` && newest.quarterEnd === '2026-06-30' && newest.label === 'June quarter 2026', JSON.stringify(newest));
  check('DEWR file: a later quarter wins once it\'s posted', H.newestSalmCsv(dewrPage + `<a href="${dl('september-quarter-2026', 45001, 'csv')}">`, 'https://x').quarterEnd === '2026-09-30');
  check('DEWR file: none on the page', H.newestSalmCsv('<html>Page not found</html>', 'https://x') === null);

  const fr = H.factRows('Wodonga VIC', [
    { rows: [{ metric_name: 'm', detail: '', as_of: '2026-06-30', value: 1 }, { metric_name: 'm', detail: '', as_of: '2026-06-30', value: 2 }], source: 'S', source_url: 'U' },
    { rows: [{ metric_name: 'm', detail: '', as_of: '30/06/2026', value: 3 }, { metric_name: 'n', detail: '', as_of: '2026-06-30', value: NaN }], source: 'T', source_url: null },
  ]);
  check('rows: one per key (the last wins), with location and source', same(fr.rows, [{ location: 'Wodonga VIC', metric_name: 'm', detail: '', as_of: '2026-06-30', value: 2, source: 'S', source_url: 'U' }]));
  check('rows: undated or non-numbers dropped and counted', fr.dropped === 2);

  // ---------- Location Data (SQM): Locations -> fetched pages -> Build location facts (SQM) ----------
  const { out: reqs } = await runNode(['locations.js', 'locations_list.js'], [{ json: {} }]);
  const fetched = reqs.map(r => {
    const { location, page: p } = r.json;
    if (location === 'Albany WA') return { json: { data: '<html>Access denied</html>' } };              // whole location blocked
    if (location === 'Sale VIC' && p === 'total-property-listings') return { json: { error: { message: 'timeout' } } };
    if (p === 'asking-property-prices') return { json: { data: page(location === 'Port-Adelaide SA' ? pricesNo3Bed : prices) } };
    if (p === 'total-property-listings') return { json: { data: page(listings) } };
    return { json: { data: page([]) } };
  });
  const { out: sqm } = await runNode(['location_facts_helpers.js', 'location_facts_sqm.js'], fetched, { Locations: reqs });
  const sqmFor = loc => sqm.find(i => i.json.location === loc)?.json;
  const w = sqmFor('Wodonga VIC');
  check('SQM step: one item per location that has figures', sqm.length === 10 && !sqmFor('Albany WA'), sqm.length);
  check('SQM step: asking prices and listings together', w.saved === ask.length + lst.length && w.rows.length === w.saved && w.missing.length === 0, `${w.saved}`);
  check('SQM step: source and page link, without &t=1', w.rows[0].source === 'SQM asking price, 13-wk avg' && w.rows[0].source_url === 'https://sqmresearch.com.au/property/asking-property-prices?postcode=3690'
    && w.rows.at(-1).source_url === 'https://sqmresearch.com.au/property/total-property-listings?postcode=3690', w.rows[0].source_url);
  check('SQM step: a capital city uses its region page', sqmFor('Sydney NSW').rows[0].source_url === 'https://sqmresearch.com.au/property/asking-property-prices?region=nsw-Sydney&type=c');
  check('SQM step: rows look like location_facts', same(Object.keys(w.rows[0]), ['location', 'metric_name', 'detail', 'as_of', 'value', 'source', 'source_url']));
  check('SQM step: a failed page only skips that series', sqmFor('Sale VIC').missing.join() === 'listings' && sqmFor('Sale VIC').rows.every(r => r.metric_name === 'asking_price'));
  check('SQM step: small market falls back to all houses', sqmFor('Port-Adelaide SA').rows.filter(r => r.metric_name === 'asking_price').every(r => r.detail === 'all houses'));
  check('SQM step: the rows match the loader\'s', same(w.rows.map(({ location, source, source_url, ...r }) => r), [...loader.askingPriceRows(prices), ...loader.listingRows(listings)]));
  const { out: none } = await runNode(['location_facts_helpers.js', 'location_facts_sqm.js'], reqs.map(() => ({ json: { error: {} } })), { Locations: reqs });
  check('SQM step: every page failed -> no output, nothing saved', Array.isArray(none) && none.length === 0);

  // ---------- Location Facts (ABS, DEWR) ----------
  const { out: areas } = await runNode(['locations.js', 'location_facts_areas.js'], [{ json: {} }]);
  const areaFor = loc => areas.find(a => a.json.location === loc).json;
  check('areas: one ABS request per location', areas.length === 11);
  check('areas: towns ask for their council area, with no version pinned', areaFor('Wodonga VIC').url === 'https://data.api.abs.gov.au/rest/data/ABS,ABS_REGIONAL_LGA2021/.LGA2021.27170.A?format=jsondata&dimensionAtObservation=AllDimensions', areaFor('Wodonga VIC').url);
  check('areas: capital cities ask for the whole city (GCCSA)', areaFor('Sydney NSW').url === 'https://data.api.abs.gov.au/rest/data/ABS,ABS_REGIONAL_ASGS2021/.GCCSA.1GSYD.A?format=jsondata&dimensionAtObservation=AllDimensions', areaFor('Sydney NSW').url);
  check('areas: Port Adelaide is in Port Adelaide Enfield (45890)', areaFor('Port-Adelaide SA').abs.code === '45890' && areaFor('Port-Adelaide SA').dewr === '45890');
  check('areas: capital cities have no DEWR area; towns do', areas.filter(a => a.json.dewr === null).map(a => a.json.location).join() === 'Sydney NSW,Brisbane QLD,Perth WA,Adelaide SA' && areas.filter(a => a.json.dewr).length === 7);

  const { out: file } = await runNode(['location_facts_helpers.js', 'salm_find_file.js'], [{ json: { data: dewrPage } }]);
  check('find DEWR file: the newest CSV', file.length === 1 && file[0].json.url.endsWith('/43878/salm-smoothed-lga-datafiles-asgs-2025-june-quarter-2026/csv'), JSON.stringify(file));
  const { out: noFile } = await runNode(['location_facts_helpers.js', 'salm_find_file.js'], [{ json: { error: { message: '503' } } }]);
  check('find DEWR file: page failed -> no address, a reason', noFile.length === 1 && noFile[0].json.url === '' && /No SALM CSV link/.test(noFile[0].json.problem));

  const answers = areas.map(({ json: a }) => {
    if (a.location === 'Perth WA') return { json: { error: { message: 'The service is receiving too many requests' } } };
    if (a.location === 'Albany WA') return { json: { data: lgaAnswer('50090', 'Somewhere else') } };   // wrong area
    return { json: { data: a.abs.type === 'GCCSA' ? cityAnswer(a.abs.code, a.abs.name) : lgaAnswer(a.abs.code, a.abs.name) } };
  });
  const build = (csvItem, fileItem = file[0]) => runNode(['location_facts_helpers.js', 'location_facts_abs_dewr.js'], [csvItem],
    { Areas: areas, 'Fetch ABS figures': answers, 'Find newest DEWR file': [fileItem] });
  const { out: facts, logs: buildLogs } = await build({ json: { data: csv } });
  const factsFor = loc => facts.find(i => i.json.location === loc)?.json;
  const wf = factsFor('Wodonga VIC');
  check('build: ABS and DEWR rows for a town', wf.saved === 14 + 15 && wf.missing.length === 0 && wf.dewrFile === 'June quarter 2026', JSON.stringify({ saved: wf.saved, missing: wf.missing }));
  check('build: ABS source and page for a council area', wf.rows.find(r => r.metric_name === 'population').source === 'ABS Data by Region (ABS_REGIONAL_LGA2021)'
    && wf.rows.find(r => r.metric_name === 'population').source_url === 'https://dbr.abs.gov.au/region.html?lyr=lga&rgn=27170');
  check('build: DEWR source is its page, not the quarter\'s file', wf.rows.find(r => r.metric_name === 'unemployed').source_url === 'https://www.dewr.gov.au/employment-research/resources/salm-smoothed-lga-datafiles-asgs-2025');
  const syd = factsFor('Sydney NSW');
  check('build: a capital city gets the whole city\'s ABS figures and no DEWR', syd.saved === 14 && syd.missing.length === 0 && !syd.rows.some(r => r.source.startsWith('DEWR'))
    && syd.rows[0].source === 'ABS Data by Region (ABS_REGIONAL_ASGS2021)' && syd.rows[0].source_url === 'https://dbr.abs.gov.au/region.html?lyr=gccsa&rgn=1GSYD');
  check('build: a failed ABS request skips that location, and says why', !factsFor('Perth WA') && buildLogs.some(l => /Perth WA \(ABS: request failed\)/.test(l)) && facts.length === 9, buildLogs.join(' | '));
  check('build: an answer for the wrong area is refused', !factsFor('Albany WA') && buildLogs.some(l => /Albany WA \(ABS: answered for Somewhere else \(50090\), expected Albany \(50080\)/.test(l)), buildLogs.join(' | '));
  check('build: a council area missing from DEWR\'s file is named', /DEWR: no figures for code 22750/.test(factsFor('Geelong VIC').missing.join()));
  check('build: rows look like location_facts, one per key', facts.every(i => i.json.rows.every(r => same(Object.keys(r), ['location', 'metric_name', 'detail', 'as_of', 'value', 'source', 'source_url'])))
    && facts.every(i => new Set(i.json.rows.map(r => `${r.metric_name}|${r.detail}|${r.as_of}`)).size === i.json.rows.length));
  check('build: the rows match the loader\'s', same(wf.rows.map(({ location, source, source_url, ...r }) => r), [...loader.absRows(lgaAnswer('27170', 'Wodonga')), ...loader.salmRows(csv, '27170')]));

  const { out: noDewr } = await build({ json: { error: { message: 'Invalid URL' } } }, noFile[0]);
  const wNoDewr = noDewr.find(i => i.json.location === 'Wodonga VIC').json;
  check('build: no DEWR file -> the ABS figures still save', wNoDewr.saved === 14 && wNoDewr.rows.every(r => r.source.startsWith('ABS')) && /No SALM CSV link/.test(wNoDewr.missing.join()));
  const { out: noCsv } = await build({ json: { error: { message: 'timeout of 300000ms exceeded' } } });
  check('build: a DEWR download that failed is named', /DEWR file didn't download \(timeout/.test(noCsv.find(i => i.json.location === 'Tamworth NSW').json.missing.join()));
  const { out: badCsv } = await build({ json: { data: '<html>Sorry</html>' } });
  check('build: an unreadable DEWR file is named', /DEWR file unreadable/.test(badCsv.find(i => i.json.location === 'Tamworth NSW').json.missing.join()));
  const allFailed = await runNode(['location_facts_helpers.js', 'location_facts_abs_dewr.js'], [{ json: { error: {} } }],
    { Areas: areas, 'Fetch ABS figures': areas.map(() => ({ json: { error: {} } })), 'Find newest DEWR file': [noFile[0]] });
  check('build: every source failed -> no output, nothing saved', allFailed.out.length === 0 && allFailed.logs.some(l => /nothing to save/.test(l)));

  console.log(failures ? `\n${failures} FAILED` : '\nAll tests passed');
  process.exit(failures ? 1 : 0);
})();
