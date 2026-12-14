// Builds the slower figures behind each location's page, for location_facts:
// - ABS: population, net migration, building approvals, and the Census industry mix
//   (council areas for towns, the Greater Capital City area for capital cities)
// - DEWR's Small Area Labour Markets: unemployment rate, unemployed and labour force,
//   each quarter (council areas only, so capital cities have none)
// Every year and quarter goes each time: both publishers revise earlier figures,
// and DEWR asks users to take its latest release for every period.
// The helpers above this line are in n8n/src/code/location_facts_helpers.js.

const areas = $('Areas').all();                      // one per location
const absPages = $('Fetch ABS figures').all();       // the ABS's answers, in the same order
const dewrFile = $('Find newest DEWR file').first().json;
const download = $input.first().json || {};          // the CSV, or the download's error
const csv = String(download.data || '');

const DEWR_PAGE = 'https://www.dewr.gov.au/employment-research/resources/salm-smoothed-lga-datafiles-asgs-2025';
const absSource = a => a.type === 'GCCSA'
  ? { source: 'ABS Data by Region (ABS_REGIONAL_ASGS2021)', source_url: `https://dbr.abs.gov.au/region.html?lyr=gccsa&rgn=${a.code}` }
  : { source: 'ABS Data by Region (ABS_REGIONAL_LGA2021)', source_url: `https://dbr.abs.gov.au/region.html?lyr=lga&rgn=${a.code}` };

let salm = null;
let salmProblem = dewrFile.problem || (download.error ? `DEWR file didn't download (${download.error.message || 'error'})` : '');
if (!salmProblem) {
  try { salm = salmByCode(csv); }
  catch (e) { salmProblem = `DEWR file unreadable: ${e.message}`; }
}

const out = [];
const nothing = [];

areas.forEach((item, i) => {
  const { location, abs, dewr } = item.json;
  const parts = [];
  const missing = [];

  // ABS
  const page = absPages[i] && absPages[i].json;
  try {
    if (!page || page.error) throw new Error('request failed');
    const found = absArea(page.data);
    if (!found || found.code !== abs.code || found.name !== abs.name) {
      throw new Error(`answered for ${found ? `${found.name} (${found.code})` : 'no area'}, expected ${abs.name} (${abs.code})`);
    }
    parts.push({ rows: absRows(page.data), ...absSource(abs) });
  } catch (e) {
    missing.push(`ABS: ${e.message}`);
  }

  // DEWR (council areas only)
  if (dewr) {
    const area = salm && salm.get(dewr);
    if (area && area.rows.length) parts.push({ rows: area.rows, source: 'DEWR Small Area Labour Markets, smoothed', source_url: DEWR_PAGE });
    else missing.push(`DEWR: ${salmProblem || `no figures for code ${dewr}`}`);
  }

  const { rows, dropped } = factRows(location, parts);
  if (dropped) missing.push(`${dropped} unreadable figures`);
  // One item per location: the next step saves each one as its own request.
  if (rows.length) out.push({ json: { location, saved: rows.length, dewrFile: dewrFile.label || null, missing, rows } });
  else nothing.push(`${location} (${missing.join('; ')})`);
});

if (nothing.length) console.log(`Location facts (ABS, DEWR): nothing to save for ${nothing.join(', ')}`);
return out; // empty when every source failed, so the save step doesn't run
