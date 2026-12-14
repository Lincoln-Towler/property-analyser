// The slower figures behind a location's page, read from location_facts and
// location_projects (migration 0023), and the summaries the page shows. Pure
// functions, so they're tested without a database.
//
// as_of is the date a figure applies to: 30 June for a financial year, the
// quarter's or month's last day for SALM and listings, Census night for the
// industry mix, and the weekly reading SQM's 13-week average ends on.

export interface LocationFact {
  metric_name: string;
  detail: string;
  as_of: string;
  value: number;
  source: string;
  source_url: string | null;
}

export type ProjectStatus = 'proposed' | 'committed' | 'under_construction' | 'complete' | 'cancelled';

export interface LocationProject {
  name: string;
  category: string;
  status: ProjectStatus;
  value_m: number | null;
  start_year: number | null;
  finish_year: number | null;
  distance_km: number | null;
  summary: string;
  source_name: string;
  source_url: string;
  checked_on: string;
}

export interface DatedValue {
  date: string;
  value: number;
}

/** One series, oldest first. */
export function factSeries(facts: LocationFact[], metric: string, detail = ''): DatedValue[] {
  return facts
    .filter((f) => f.metric_name === metric && f.detail === detail)
    .map((f) => ({ date: f.as_of, value: f.value }))
    .sort((a, b) => a.date.localeCompare(b.date));
}

/** The latest reading in each calendar month. The loader samples SQM's weekly
 *  average once a month, but a rerun mid-month adds that week too. */
export function lastPerMonth(points: DatedValue[]): DatedValue[] {
  const byMonth = new Map<string, DatedValue>();
  for (const p of [...points].sort((a, b) => a.date.localeCompare(b.date))) byMonth.set(p.date.slice(0, 7), p);
  return [...byMonth.values()];
}

/** Monthly asking prices (SQM's 13-week average). */
export function askingPriceHistory(facts: LocationFact[]): DatedValue[] {
  const detail = facts.find((f) => f.metric_name === 'asking_price')?.detail ?? '';
  return lastPerMonth(factSeries(facts, 'asking_price', detail));
}

export interface Fall {
  peak: DatedValue;
  trough: DatedValue;
  /** How far it fell, in percent of the peak (a positive number). */
  pct: number;
}

/** The deepest fall from a high to any later low. Null if it never fell. */
export function worstFall(points: DatedValue[]): Fall | null {
  if (!points.length) return null;
  let peak = points[0];
  let worst: Fall | null = null;
  for (const p of points) {
    if (p.value > peak.value) peak = p;
    const pct = ((peak.value - p.value) / peak.value) * 100;
    if (pct > 0 && (!worst || pct > worst.pct)) worst = { peak, trough: p, pct };
  }
  return worst;
}

/** The highest reading, and how far the latest sits below it (0 at a new high). */
export function belowPeak(points: DatedValue[]): { peak: DatedValue; latest: DatedValue; pct: number } | null {
  if (!points.length) return null;
  const peak = points.reduce((a, b) => (b.value > a.value ? b : a));
  const latest = points[points.length - 1];
  return { peak, latest, pct: ((peak.value - latest.value) / peak.value) * 100 };
}

export const LISTING_AGES = ['under 30 days', '30 to 60 days', '60 to 90 days', '90 to 180 days', 'over 180 days'] as const;

export interface ListingMonth {
  date: string;
  /** One count per listing age, in LISTING_AGES order. */
  counts: number[];
  total: number;
}

/** Homes for sale each month, split by how long they'd been listed. Only months
 *  with all five ages count, so a total is never a partial sum. */
export function listingMonths(facts: LocationFact[]): ListingMonth[] {
  const byDate = new Map<string, Map<string, number>>();
  for (const f of facts) {
    if (f.metric_name !== 'listings') continue;
    if (!byDate.has(f.as_of)) byDate.set(f.as_of, new Map());
    byDate.get(f.as_of)!.set(f.detail, f.value);
  }
  return [...byDate]
    .filter(([, ages]) => LISTING_AGES.every((a) => ages.has(a)))
    .map(([date, ages]) => {
      const counts = LISTING_AGES.map((a) => ages.get(a)!);
      return { date, counts, total: counts.reduce((s, n) => s + n, 0) };
    })
    .sort((a, b) => a.date.localeCompare(b.date));
}

/** The same month a year earlier, matched on year and month. */
function yearEarlier<T extends { date: string }>(rows: T[], latest: T): T | null {
  const y = Number(latest.date.slice(0, 4)) - 1;
  const key = `${y}${latest.date.slice(4, 7)}`;
  return rows.find((r) => r.date.slice(0, 7) === key) ?? null;
}

export function listingsSummary(months: ListingMonth[]) {
  if (!months.length) return null;
  const latest = months[months.length - 1];
  const yearAgo = yearEarlier(months, latest);
  const over90 = latest.counts[3] + latest.counts[4];
  return {
    latest,
    yearAgo,
    /** Change in homes for sale on the same month a year earlier, in percent. */
    changePct: yearAgo && yearAgo.total > 0 ? ((latest.total - yearAgo.total) / yearAgo.total) * 100 : null,
    /** Share listed for more than 90 days, in percent. */
    over90Pct: latest.total > 0 ? (over90 / latest.total) * 100 : 0,
  };
}

/** People in work: DEWR's labour force less the unemployed, each quarter. */
export function employedSeries(facts: LocationFact[]): DatedValue[] {
  const unemployed = new Map(factSeries(facts, 'unemployed').map((p) => [p.date, p.value]));
  return factSeries(facts, 'labour_force')
    .filter((p) => unemployed.has(p.date))
    .map((p) => ({ date: p.date, value: p.value - unemployed.get(p.date)! }));
}

export function employmentSummary(facts: LocationFact[]) {
  const employed = employedSeries(facts);
  if (!employed.length) return null;
  const latest = employed[employed.length - 1];
  const yearAgo = yearEarlier(employed, latest);
  const rate = factSeries(facts, 'unemployment_rate').find((p) => p.date === latest.date)?.value ?? null;
  return {
    latest,
    yearAgo,
    changePct: yearAgo ? ((latest.value - yearAgo.value) / yearAgo.value) * 100 : null,
    unemploymentRate: rate,
  };
}

/** The area the ABS figures cover. Towns are read for their council area;
 *  capital cities for the ABS's Greater Capital City area, the whole city, as
 *  SQM's city figures are. Told apart by the dataset the population came from
 *  (n8n's Location Facts workflow). Null until any are loaded. */
export function absAreaKind(facts: LocationFact[]): 'council' | 'city' | null {
  const p = facts.find((f) => f.metric_name === 'population');
  if (!p) return null;
  return /ABS_REGIONAL_ASGS2021/.test(p.source) ? 'city' : 'council';
}

export function populationSummary(facts: LocationFact[]) {
  const people = factSeries(facts, 'population');
  if (!people.length) return null;
  const latest = people[people.length - 1];
  const previous = people.length > 1 ? people[people.length - 2] : null;
  const first = people[0];
  const at = (metric: string) => factSeries(facts, metric).find((p) => p.date === latest.date)?.value ?? null;
  return {
    latest,
    first,
    yearGrowthPct: previous ? ((latest.value - previous.value) / previous.value) * 100 : null,
    sinceFirstPct: ((latest.value - first.value) / first.value) * 100,
    netOverseas: at('net_overseas_migration'),
    netInternal: at('net_internal_migration'),
  };
}

/** ABS's catch-all for answers it couldn't code. Not an industry. */
const NOT_AN_INDUSTRY = 'Inadequately described or not stated';

/** The latest Census's share of working residents in each industry, largest first. */
export function industryMix(facts: LocationFact[]) {
  const rows = facts.filter((f) => f.metric_name === 'industry_share' && f.detail !== NOT_AN_INDUSTRY);
  if (!rows.length) return null;
  const date = rows.reduce((d, f) => (f.as_of > d ? f.as_of : d), '');
  return {
    date,
    shares: rows
      .filter((f) => f.as_of === date)
      .map((f) => ({ industry: f.detail, share: f.value }))
      .sort((a, b) => b.share - a.share),
  };
}

/** '2025-06-30' → '2024–25'. */
export function financialYear(iso: string): string {
  const y = Number(iso.slice(0, 4));
  return `${y - 1}–${String(y).slice(2)}`;
}

/** Building approvals by financial year, $m. */
export function approvalsByYear(facts: LocationFact[], metric = 'non_residential_approvals_m') {
  return factSeries(facts, metric).map((p) => ({ year: financialYear(p.date), date: p.date, value: p.value }));
}

/** Being built or funded to start: what the EMPIRICAL Infrastructure test counts. */
export const PROJECT_UNDER_WAY: ProjectStatus[] = ['committed', 'under_construction'];

export const PROJECT_STATUS_LABELS: Record<ProjectStatus, string> = {
  under_construction: 'Being built',
  committed: 'Committed',
  proposed: 'Proposed',
  complete: 'Finished',
  cancelled: 'Cancelled',
};

/** The order the page lists them in: what's coming first, then the record. */
export const PROJECT_STATUS_ORDER: ProjectStatus[] = ['under_construction', 'committed', 'proposed', 'complete', 'cancelled'];

/** How long ago a project was checked, in days, as of `today`. */
export function daysSinceChecked(project: LocationProject, today: Date): number {
  return Math.floor((today.getTime() - Date.parse(`${project.checked_on}T00:00:00Z`)) / 86_400_000);
}
