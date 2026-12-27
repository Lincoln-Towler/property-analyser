// Bitcoin's 200-week average and realized price, from Coin Metrics' free community
// API (no key needed). The BTC page draws both on its chart. The average also sets
// the price levels, through the daily job (btc-levels.ts). The realized price is
// display only.
//
// No server-only import, so the maths is unit-testable. fetchBtcIndicators is
// only called from the server.

export interface BtcIndicatorDay {
  /** The UTC day the close belongs to: Coin Metrics labels a day by its start, and the close is at its end. */
  date: string;
  price: number;
  /** Market value over realized value. Null when Coin Metrics has no reading that day. */
  mvrv: number | null;
}

export interface BtcIndicatorPoint {
  date: string;
  avg200w: number | null;
  realized: number | null;
}

export interface BtcIndicators {
  /** Day of the latest close used. */
  asOf: string;
  avg200w: number | null;
  /** The Sunday the average runs to. */
  week: string | null;
  realized: number | null;
  /** One point per day from the chart's first day. */
  series: BtcIndicatorPoint[];
}

const WEEKS = 200;
const DAY_MS = 86_400_000;

/** Coin Metrics rows → days with a price, oldest first. Values arrive as strings. */
export function parseCoinMetrics(rows: unknown[]): BtcIndicatorDay[] {
  const days: BtcIndicatorDay[] = [];
  for (const row of rows) {
    if (!row || typeof row !== 'object') continue;
    const r = row as Record<string, unknown>;
    const date = typeof r.time === 'string' ? r.time.slice(0, 10) : '';
    const price = Number(r.PriceUSD);
    const mvrv = r.CapMVRVCur == null ? Number.NaN : Number(r.CapMVRVCur);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !(price > 0)) continue;
    days.push({ date, price, mvrv: mvrv > 0 ? mvrv : null });
  }
  return days.sort((a, b) => a.date.localeCompare(b.date));
}

const isSunday = (date: string) => new Date(`${date}T00:00:00Z`).getUTCDay() === 0;

/**
 * The 200-week average is the mean of the last 200 weekly closes. A week ends
 * with Sunday (UTC), so each Sunday's close counts, and the average holds
 * between Sundays. The realized price is the price over MVRV; it carries
 * forward over a day with no MVRV reading. Each is null until there's enough
 * history.
 */
export function computeIndicators(days: BtcIndicatorDay[], from: string): BtcIndicators | null {
  if (!days.length) return null;
  const closes: number[] = [];
  let sum = 0;
  let avg200w: number | null = null;
  let week: string | null = null;
  let realized: number | null = null;
  const series: BtcIndicatorPoint[] = [];
  for (const day of days) {
    if (isSunday(day.date)) {
      closes.push(day.price);
      sum += day.price;
      if (closes.length > WEEKS) sum -= closes[closes.length - 1 - WEEKS];
      if (closes.length >= WEEKS) [avg200w, week] = [sum / WEEKS, day.date];
    }
    if (day.mvrv !== null) realized = day.price / day.mvrv;
    if (day.date >= from) series.push({ date: day.date, avg200w, realized });
  }
  return { asOf: days[days.length - 1].date, avg200w, week, realized, series };
}

/** The values on each of `dates` (ascending): that day's, or the latest before it. */
export function indicatorsOnDates(series: BtcIndicatorPoint[], dates: string[]): Array<Omit<BtcIndicatorPoint, 'date'>> {
  let i = 0;
  let current: BtcIndicatorPoint | null = null;
  return dates.map((date) => {
    while (i < series.length && series[i].date <= date) current = series[i++];
    return { avg200w: current?.avg200w ?? null, realized: current?.realized ?? null };
  });
}

/**
 * The latest figures, and a daily series from `from` for the chart. Returns
 * null when Coin Metrics can't be reached; the page then leaves them out.
 * Coin Metrics publishes once a day, so the response is cached for 6 hours.
 */
export async function fetchBtcIndicators(from: string): Promise<BtcIndicators | null> {
  // Enough history for a 200-week average on the first day, plus a fortnight spare
  const start = new Date(Date.parse(`${from}T00:00:00Z`) - (WEEKS * 7 + 14) * DAY_MS).toISOString().slice(0, 10);
  const url =
    'https://community-api.coinmetrics.io/v4/timeseries/asset-metrics' +
    `?assets=btc&metrics=PriceUSD,CapMVRVCur&frequency=1d&page_size=10000&start_time=${start}`;
  try {
    const res = await fetch(url, { next: { revalidate: 21_600 }, signal: AbortSignal.timeout(8_000) });
    if (!res.ok) return null;
    const body = (await res.json()) as { data?: unknown[] };
    return computeIndicators(parseCoinMetrics(body.data ?? []), from);
  } catch {
    return null;
  }
}
