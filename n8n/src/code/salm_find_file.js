// Finds the newest Small Area Labour Markets file on DEWR's page. Its address
// changes every quarter (e.g. ...-june-quarter-2026/43878/.../csv), so it's
// read from the page each time instead of being pinned.
// The helpers above this line are in n8n/src/code/location_facts_helpers.js.

const html = String(($input.first().json || {}).data || '');
const file = newestSalmCsv(html, 'https://www.dewr.gov.au');
if (!file) return [{ json: { url: '', problem: 'No SALM CSV link on DEWR’s page (it failed, or its layout changed)' } }];
return [{ json: file }];
