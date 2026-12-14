// Your locations, shared by both location workflows.
// - location: the name exactly as it appears on your site.
// - sqm: how SQM Research identifies it. Capital cities use a region code; towns use their postcode.
// - abs: the area the ABS figures cover. Towns use their council area (LGA, 2021 codes).
//   Capital cities use the ABS's Greater Capital City area (GCCSA), the whole city, like SQM's city figures.
//   `name` is the ABS's own name for the area; a step skips the area if the ABS answers with a different one.
// - dewr: the council area's code in DEWR's Small Area Labour Markets file (2025 codes).
//   DEWR covers council areas only, so capital cities have none.
// To add a town: copy a line, then change the name, the postcode and both codes.
const LOCATIONS = [
  { location: 'Sydney NSW',       sqm: 'region=nsw-Sydney&type=c',   abs: { type: 'GCCSA', code: '1GSYD', name: 'Greater Sydney' },        dewr: null },
  { location: 'Brisbane QLD',     sqm: 'region=qld-Brisbane&type=c', abs: { type: 'GCCSA', code: '3GBRI', name: 'Greater Brisbane' },      dewr: null },
  { location: 'Perth WA',         sqm: 'region=wa-Perth&type=c',     abs: { type: 'GCCSA', code: '5GPER', name: 'Greater Perth' },         dewr: null },
  { location: 'Adelaide SA',      sqm: 'region=sa-Adelaide&type=c',  abs: { type: 'GCCSA', code: '4GADE', name: 'Greater Adelaide' },      dewr: null },
  { location: 'Tamworth NSW',     sqm: 'postcode=2340',              abs: { type: 'LGA',   code: '17310', name: 'Tamworth Regional' },     dewr: '17310' },
  { location: 'Newcastle NSW',    sqm: 'postcode=2300',              abs: { type: 'LGA',   code: '15900', name: 'Newcastle' },             dewr: '15900' },
  { location: 'Albany WA',        sqm: 'postcode=6330',              abs: { type: 'LGA',   code: '50080', name: 'Albany' },                dewr: '50080' },
  { location: 'Geelong VIC',      sqm: 'postcode=3220',              abs: { type: 'LGA',   code: '22750', name: 'Greater Geelong' },       dewr: '22750' },
  { location: 'Sale VIC',         sqm: 'postcode=3850',              abs: { type: 'LGA',   code: '26810', name: 'Wellington' },            dewr: '26810' },
  { location: 'Port-Adelaide SA', sqm: 'postcode=5015',              abs: { type: 'LGA',   code: '45890', name: 'Port Adelaide Enfield' }, dewr: '45890' },
  { location: 'Wodonga VIC',      sqm: 'postcode=3690',              abs: { type: 'LGA',   code: '27170', name: 'Wodonga' },               dewr: '27170' },
];
