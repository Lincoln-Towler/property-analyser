// Builds the long-run SQM history behind each location's page, for location_facts:
// - asking_price: one a month since 2009, the 13-week average of 3-bed houses
//   (all houses where 3-bed can't be priced), dated the weekly reading it ends on
// - listings: homes for sale at each month's end, split by how long they'd been listed
// It reads the pages the previous step fetched, the same ones the metrics step uses.
// The whole history goes every week, so SQM's corrections reach the site too.
// The helpers above this line are in n8n/src/code/location_facts_helpers.js.

const requests = $('Locations').all(); // what was asked for, in the same order as the pages
const pages = {};                      // pages[location][page] = { data, url }

$input.all().forEach((item, i) => {
  const req = requests[i] && requests[i].json;
  if (!req) return;
  try {
    (pages[req.location] = pages[req.location] || {})[req.page] = { data: sqmData(item.json.data), url: req.url.replace(/&t=1$/, '') };
  } catch (e) { /* page failed or its layout changed: skip it */ }
});

const out = [];
const nothing = [];
const locations = [...new Set(requests.map(r => r.json.location))];

for (const location of locations) {
  const p = pages[location] || {};
  const parts = [];
  const missing = [];
  const prices = p['asking-property-prices'];
  const listings = p['total-property-listings'];
  if (prices) parts.push({ rows: askingPriceRows(prices.data), source: 'SQM asking price, 13-wk avg', source_url: prices.url });
  else missing.push('asking prices');
  if (listings) parts.push({ rows: listingRows(listings.data), source: 'SQM total listings by days on market', source_url: listings.url });
  else missing.push('listings');

  const { rows, dropped } = factRows(location, parts);
  if (dropped) missing.push(`${dropped} unreadable figures`);
  // One item per location: the next step saves each one as its own request.
  if (rows.length) out.push({ json: { location, saved: rows.length, missing, rows } });
  else nothing.push(`${location} (${missing.join('; ')})`);
}

if (nothing.length) console.log(`Location facts (SQM): nothing to save for ${nothing.join(', ')}`);
return out; // empty when every page failed, so the save step doesn't run
