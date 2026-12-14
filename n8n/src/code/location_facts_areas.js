// One ABS request per location. The list of locations (LOCATIONS) is in
// n8n/src/code/locations.js, which the builder puts above this script.
// No version in the address, so the ABS's newest release is the one read.
// Towns: the council area (ABS_REGIONAL_LGA2021).
// Capital cities: the whole Greater Capital City area (ABS_REGIONAL_ASGS2021).

const ABS = 'https://data.api.abs.gov.au/rest/data/ABS,';
const QUERY = '.A?format=jsondata&dimensionAtObservation=AllDimensions';

return LOCATIONS.map(l => ({
  json: {
    location: l.location,
    abs: l.abs,
    dewr: l.dewr,
    url: l.abs.type === 'GCCSA'
      ? `${ABS}ABS_REGIONAL_ASGS2021/.GCCSA.${l.abs.code}${QUERY}`
      : `${ABS}ABS_REGIONAL_LGA2021/.LGA2021.${l.abs.code}${QUERY}`,
  },
}));
