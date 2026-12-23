// Household debt to GDP: the Bank for International Settlements' (BIS) total
// credit to households, market value, % of GDP, adjusted for breaks
// (Q.AU.H.A.M.770.A). Each quarter comes out 5 to 6 months after it ends, and
// each release revises the last few by 0.1 or 0.2, so every run saves the
// newest 8 quarters (the site's two years), not just the latest.
const SERIES = { FREQ: 'Q', BORROWERS_CTY: 'AU', TC_BORROWERS: 'H', TC_LENDERS: 'A', VALUATION: 'M', UNIT_TYPE: '770', TC_ADJUST: 'A' };
try {
  const raw = $input.first().json;
  if (!raw || raw.error || typeof raw.data !== 'string') throw new Error('BIS request failed');
  const [header, ...lines] = raw.data.trim().split(/\r?\n/).map(line => line.split(','));
  const column = name => {
    const i = header.indexOf(name);
    if (i < 0) throw new Error('no ' + name + ' column (not the BIS CSV?)');
    return i;
  };
  const period = column('TIME_PERIOD');
  const obs = column('OBS_VALUE');
  const key = Object.entries(SERIES).map(([name, wanted]) => [column(name), wanted]);
  const rows = [];
  for (const cells of lines) {
    if (key.some(([i, wanted]) => cells[i] !== wanted)) throw new Error('another series in the reply: ' + cells.slice(0, period).join(','));
    if (!/^\d{4}-Q[1-4]$/.test(cells[period]) || cells[obs] === '') continue;
    const value = Math.round(Number(cells[obs]) * 10) / 10;
    if (!(value > 80 && value < 160)) throw new Error('unexpected value ' + cells[obs] + ' for ' + cells[period]);
    rows.push({ value, date: periodToDate(cells[period]) });
  }
  if (!rows.length) throw new Error('no figures');
  rows.sort((a, b) => a.date.localeCompare(b.date));
  return rows.slice(-8).map(json => ({ json }));
} catch (e) {
  console.log('Household debt skipped: ' + e.message);
  return [];
}
