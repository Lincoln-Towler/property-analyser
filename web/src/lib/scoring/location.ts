// Per-location investment scoring, ported from calculate_location_score()
// in property_analysis_dashboard.py (inside show_location_analysis).
//
// DELIBERATE DIVERGENCE FROM THE PYTHON (Aug 2026):
// The Python guards read `if growth and growth > 10`, so a value of exactly
// 0 is falsy and skips its whole branch. That idiom was meant as a
// None-check, not a decision about zero — and it made this function
// disagree with calculateRegionalDivergence (engine.ts:401-403), which uses
// explicit `in` checks and so treats 0 as a real reading. Two scoring paths
// returned different answers for identical input.
//
// Resolved in favour of the explicit check: 0 is a value, not an absence.
// An audit of the live data found 0.00 vacancy rates for Albany and
// Tamworth — markets reporting 22 and 4 sales, where a genuinely empty
// rental sample is credible, so treating it as "missing" was the weaker
// reading. Missing metrics are still skipped, because they are absent from
// the map entirely rather than present as 0.
//
// No score changes today: both locations' latest vacancy readings are
// non-zero (0.5 and 0.80), and latestMetrics only ever reads the newest.
// calculateRegionalDivergence is untouched, so the golden-master parity
// suite is unaffected.

import type { PropertyPoint } from './engine';
import { fmtPriceCompact } from '../format';

export const LOCATION_METRICS = [
  'median_price',
  'annual_growth',
  'rental_yield',
  'vacancy_rate',
  'days_on_market',
  'sales_volume',
] as const;

export type LocationMetric = (typeof LOCATION_METRICS)[number];

export interface MetricReading {
  value: number;
  date: string;
  source?: string | null;
}

export type LocationMetrics = Partial<Record<string, MetricReading>>;

/** Latest reading per metric for one location. */
export function latestMetrics(rows: PropertyPoint[], location: string): LocationMetrics {
  const out: LocationMetrics = {};
  for (const row of rows) {
    if (row.location !== location) continue;
    const current = out[row.metric_name];
    if (!current || row.date > current.date) {
      out[row.metric_name] = { value: row.value, date: row.date };
    }
  }
  return out;
}

/** Present and numeric. A reading of 0 counts; only absence is skipped. */
function present(v: number | undefined): v is number {
  return v !== undefined && !Number.isNaN(v);
}

/** Every location starts here, and each reading adds or takes points away. */
export const LOCATION_SCORE_START = 50;

interface ScoreBand {
  test: (v: number) => boolean;
  points: number;
  /** Plain words for the band, as in "over 5% gives +10". */
  words: string;
}

// The rules, in the order they're checked: the first band that matches sets the
// points, and a reading no band matches scores 0. The bands are the source of
// truth for both locationScore and the breakdown on a location's page.
const SCORE_RULES: Array<{ metric: ScoredMetric; bands: ScoreBand[] }> = [
  {
    metric: 'annual_growth',
    bands: [
      { test: (v) => v > 10, points: 15, words: 'over 10%' },
      { test: (v) => v > 5, points: 10, words: 'over 5%' },
      { test: (v) => v > 0, points: 5, words: 'any rise' },
      { test: (v) => v < 0, points: -10, words: 'a fall' },
    ],
  },
  {
    metric: 'rental_yield',
    bands: [
      { test: (v) => v > 4, points: 10, words: 'over 4%' },
      { test: (v) => v > 3, points: 5, words: 'over 3%' },
    ],
  },
  {
    metric: 'vacancy_rate',
    bands: [
      { test: (v) => v < 1, points: 15, words: 'under 1%' },
      { test: (v) => v < 2, points: 10, words: 'under 2%' },
      { test: (v) => v > 3, points: -10, words: 'over 3%' },
    ],
  },
  {
    metric: 'days_on_market',
    bands: [
      { test: (v) => v < 30, points: 10, words: 'under 30' },
      { test: (v) => v > 60, points: -5, words: 'over 60' },
    ],
  },
];

export type ScoredMetric = 'annual_growth' | 'rental_yield' | 'vacancy_rate' | 'days_on_market';

export interface ScorePart {
  metric: ScoredMetric;
  /** The reading used, or undefined when there isn't one (it then scores 0). */
  reading: MetricReading | undefined;
  points: number;
  /** The nearest band that would score more, as in "over 5% gives +10".
   *  Null when the reading already earns the most this metric can give. */
  nextStep: string | null;
}

/** What each reading adds to or takes from the starting 50. */
export function locationScoreParts(metrics: LocationMetrics): ScorePart[] {
  return SCORE_RULES.map(({ metric, bands }) => {
    const reading = metrics[metric];
    const value = reading?.value;
    const points = present(value) ? (bands.find((b) => b.test(value))?.points ?? 0) : 0;
    const better = bands.filter((b) => b.points > points).sort((a, b) => a.points - b.points)[0];
    const sign = (p: number) => (p > 0 ? `+${p}` : `${p}`);
    return {
      metric,
      reading: present(value) ? reading : undefined,
      points,
      nextStep: better ? `${better.words} gives ${sign(better.points)}` : null,
    };
  });
}

export function locationScore(metrics: LocationMetrics): number {
  const score = LOCATION_SCORE_START + locationScoreParts(metrics).reduce((sum, p) => sum + p.points, 0);
  return Math.max(0, Math.min(100, score));
}

export interface ScoredLocation {
  location: string;
  score: number;
  metrics: LocationMetrics;
  /** Newest reading date across all metrics — the location's freshness. */
  latestDate: string | null;
}

export function scoreAllLocations(rows: PropertyPoint[]): ScoredLocation[] {
  const locations = [...new Set(rows.map((r) => r.location))].sort();
  return locations
    .map((location) => {
      const metrics = latestMetrics(rows, location);
      const dates = Object.values(metrics)
        .map((m) => m?.date)
        .filter((d): d is string => Boolean(d))
        .sort();
      return {
        location,
        score: locationScore(metrics),
        metrics,
        latestDate: dates.length ? dates[dates.length - 1] : null,
      };
    })
    .sort((a, b) => b.score - a.score || a.location.localeCompare(b.location));
}

/** Can this reading sit on the asking-price trend line? median_price holds SQM's
 *  asking price since October 2026, and sold medians from other publishers before
 *  that. Joining them draws moves that never happened: Sydney "rose" 39% from
 *  August to October just by changing measure. The old rows stay in the table. */
export function isAskingPriceReading(p: PropertyPoint): boolean {
  return p.metric_name === 'median_price' && /^SQM asking price/.test(p.source ?? '');
}

export const METRIC_LABELS: Record<string, string> = {
  median_price: 'Asking price (3-bed)',
  annual_growth: '12-month growth',
  rental_yield: 'Rental yield',
  vacancy_rate: 'Vacancy rate',
  days_on_market: 'Days on market',
  sales_volume: 'Sales volume',
};

export function formatMetric(metric: string, value: number | undefined): string {
  if (value === undefined) return 'No data';
  switch (metric) {
    case 'median_price':
      return fmtPriceCompact(value);
    case 'annual_growth':
      return `${value >= 0 ? '+' : ''}${value.toFixed(1)}%`;
    case 'rental_yield':
    case 'vacancy_rate':
      return `${value.toFixed(1)}%`;
    case 'days_on_market':
      return value.toFixed(0);
    case 'sales_volume':
      return value.toFixed(0);
    default:
      return String(value);
  }
}

/** Higher is better? Used to colour the better value in a head-to-head.
 *  A metric absent from this map is NOT comparable across locations and
 *  must never get a winner highlight — sales_volume is the case in point:
 *  the readings mix geographic scope and period (Wodonga 446 and Sale 379
 *  against Sydney 13 and Tamworth 4), so "higher" is meaningless. */
export const METRIC_HIGHER_IS_BETTER: Record<string, boolean> = {
  median_price: false, // cheaper entry is "better" for a buyer
  annual_growth: true,
  rental_yield: true,
  vacancy_rate: false,
  days_on_market: false,
};

export function isComparableMetric(metric: string): boolean {
  return metric in METRIC_HIGHER_IS_BETTER;
}
