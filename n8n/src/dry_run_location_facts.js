// A dry run of the two location_facts feeds against the live public sources,
// without n8n and without writing anything. It runs the exact Code-step scripts
// inside the built workflow files (n8n/workflows/*.json), fetching what each
// HTTP step would fetch, and prints what the save steps would send.
//
//   node dry_run_location_facts.js                       # every location
//   node dry_run_location_facts.js "Wodonga VIC"         # one location
//   node dry_run_location_facts.js "Wodonga VIC" --rows out.json   # also write the rows
//
// The summary has the same layout as the hand loader's, so they can be compared:
//   node ../../supabase/loaders/location_facts.mjs "Wodonga VIC" --summary
const fs = require('fs');
const path = require('path');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;

const args = process.argv.slice(2);
const only = args.find(a => !a.startsWith('--') && args[args.indexOf(a) - 1] !== '--rows');
const rowsFile = args.includes('--rows') ? args[args.indexOf('--rows') + 1] : null;

const workflow = name => JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'workflows', `${name}.json`), 'utf8'));
const sqmFlow = workflow('Location Data (SQM)');
const slowFlow = workflow('Location Facts (ABS, DEWR)');
const node = (wf, name) => {
  const n = wf.nodes.find(x => x.name === name);
  if (!n) throw new Error(`No "${name}" step in ${wf.name}`);
  return n;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

// A Code step, with $input and $('Step') as n8n gives them.
async function runCode(wf, name, input, outputs = {}) {
  const $input = { first: () => input[0], all: () => input };
  const $ = step => ({ all: () => outputs[step], first: () => outputs[step][0] });
  return new AsyncFunction('$input', '$', node(wf, name).parameters.jsCode)($input, $);
}

// An HTTP step (GET, text response, On Error: Continue): { data } or { error }.
async function httpStep(wf, name, items) {
  const n = node(wf, name);
  const p = n.parameters;
  const headers = {};
  for (const h of (p.headerParameters && p.headerParameters.parameters) || []) headers[h.name] = h.value;
  const gap = (((p.options || {}).batching || {}).batch || {}).batchInterval || 0;
  const list = n.executeOnce ? items.slice(0, 1) : items;
  const out = [];
  for (const [i, item] of list.entries()) {
    const url = p.url === '={{ $json.url }}' ? item.json.url : p.url;
    if (i && gap) await sleep(gap);
    try {
      if (!url) throw new Error('Invalid URL');
      const res = await fetch(url, { headers, signal: AbortSignal.timeout(60000) });
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      out.push({ json: { data: await res.text() } });
    } catch (e) {
      out.push({ json: { error: { message: e.message } } });
    }
  }
  return out;
}

function summary(location, rows) {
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
}

(async () => {
  // Location Data (SQM): only the two pages the location_facts step reads are fetched
  // (and, for one location, only that location's).
  const requests = (await runCode(sqmFlow, 'Locations', [{ json: {} }])).filter(r => !only || r.json.location === only);
  const wanted = r => ['asking-property-prices', 'total-property-listings'].includes(r.json.page);
  const got = await httpStep(sqmFlow, 'Fetch SQM pages', requests.filter(wanted)); // one page every 1.5 seconds, as in n8n
  const fetched = requests.map(r => (wanted(r) ? got.shift() : { json: { error: { message: 'not fetched in this dry run' } } }));
  const sqm = await runCode(sqmFlow, 'Build location facts (SQM)', fetched, { Locations: requests });

  // Location Facts (ABS, DEWR)
  const allAreas = await runCode(slowFlow, 'Areas', [{ json: {} }]);
  const areas = only ? allAreas.filter(a => a.json.location === only) : allAreas;
  const abs = await httpStep(slowFlow, 'Fetch ABS figures', areas);
  const page = await httpStep(slowFlow, 'Fetch DEWR page', abs);
  const file = await runCode(slowFlow, 'Find newest DEWR file', page);
  const csv = await httpStep(slowFlow, 'Fetch DEWR file', file);
  const facts = await runCode(slowFlow, 'Build location facts', csv, { Areas: areas, 'Fetch ABS figures': abs, 'Find newest DEWR file': file });

  console.log(`DEWR file: ${file[0].json.label || file[0].json.problem} ${file[0].json.url || ''}`);
  const all = [];
  for (const { json: a } of areas) {
    const s = sqm.find(i => i.json.location === a.location);
    const f = facts.find(i => i.json.location === a.location);
    const rows = [...(s ? s.json.rows : []), ...(f ? f.json.rows : [])];
    const missing = [...(s ? s.json.missing : ['SQM: nothing']), ...(f ? f.json.missing : ['ABS/DEWR: nothing'])];
    console.log('');
    summary(a.location, rows);
    if (missing.length) console.log(`  missing: ${missing.join('; ')}`);
    all.push(...rows);
  }
  if (rowsFile) {
    fs.writeFileSync(rowsFile, JSON.stringify(all));
    console.log(`\nwrote ${all.length} rows to ${rowsFile}`);
  }
})().catch(e => { console.error(e); process.exit(1); });
