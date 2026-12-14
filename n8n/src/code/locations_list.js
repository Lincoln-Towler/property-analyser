// The SQM pages to fetch for each location. The list of locations (LOCATIONS) is
// in n8n/src/code/locations.js, which the builder puts above this script.

// Four SQM pages per location: vacancy (monthly), asking rents and asking prices (weekly),
// and homes for sale by how long they've been listed (monthly, for the location pages).
const PAGES = ['vacancy-rates', 'weekly-rents', 'asking-property-prices', 'total-property-listings'];

return LOCATIONS.flatMap(l => PAGES.map(page => ({
  json: { location: l.location, page, url: `https://sqmresearch.com.au/property/${page}?${l.sqm}&t=1` },
})));
