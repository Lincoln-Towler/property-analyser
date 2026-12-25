// The data layer. One query per table per revalidation window — replacing
// the old app's ~40 sequential round-trips per render. Pages call getSiteData()
// (deduped per request via React.cache) and derive everything in memory.

import 'server-only';
import { cache } from 'react';
import { supabaseClient } from './supabase';
import type { SeriesMap, PropertyPoint } from './scoring/engine';
import type { MakeUp } from './score-build';
import { prepareSeries, type SeriesAdjustments } from './transforms';
import type { LocationFact, LocationProject } from './location-facts';
import type { LocationFactsDates } from './feed-health';

export interface ScoreHistoryRow {
  score_date: string;
  final_score: number;
  signal: string;
  /** What the score was made of that day, for saying why it moved. */
  made: MakeUp | null;
}

export interface SiteData {
  /** Every usable reading, for charts and the audit. */
  series: SeriesMap;
  /** What the scoring engine reads: see prepareSeries. */
  scoring: SeriesMap;
  propertyData: PropertyPoint[];
  scoreHistory: ScoreHistoryRow[];
  adjustments: SeriesAdjustments;
  fetchedAt: string;
  /** Query failures for the optional tables. An empty result and a denied
   *  query look identical downstream, so record the difference: "no rows"
   *  and "you cannot read this table" need very different fixes. */
  errors: { propertyData?: string; scoreHistory?: string };
}

function monthsAgoISO(months: number): string {
  const d = new Date();
  d.setUTCMonth(d.getUTCMonth() - months);
  return d.toISOString().slice(0, 10);
}

/** The parts of a saved day's breakdown that explain its score. The whole thing is
 *  three times the size. */
const MADE = ['base_score', 'cycle_multiplier', 'risk_warnings', 'indicator_scores', 'volatility_analysis'] as const satisfies ReadonlyArray<keyof MakeUp>;
const MADE_COLUMNS = MADE.map((part) => `${part}:breakdown->${part}`).join(', ');

/** Returns null when Supabase env vars are absent (e.g. CI builds). */
export const getSiteData = cache(async (): Promise<SiteData | null> => {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  if (!url || !anonKey) return null;

  const supabase = supabaseClient(url, anonKey);

  const [indicators, property, history] = await Promise.all([
    supabase
      .from('economic_indicators_combined')
      .select('date, indicator_name, value, source')
      .gte('date', monthsAgoISO(24))
      .order('date', { ascending: true }),
    supabase
      .from('property_data')
      .select('date, location, metric_name, value, source')
      .gte('date', monthsAgoISO(12))
      .order('date', { ascending: true }),
    supabase
      .from('market_score_history')
      .select(`score_date, final_score, signal, ${MADE_COLUMNS}`)
      .order('score_date', { ascending: false })
      .limit(180),
  ]);

  if (indicators.error) throw new Error(`indicators query failed: ${indicators.error.message}`);

  // property_data and market_score_history are optional — a missing table
  // must not take the whole site down. But record WHY they are empty: a
  // denied read (RLS) and a genuinely empty table are indistinguishable
  // once the rows are gone, and they need opposite fixes.
  const errors: SiteData['errors'] = {};
  if (property.error) errors.propertyData = property.error.message;
  if (history.error) errors.scoreHistory = history.error.message;

  const rawSeries: SeriesMap = {};
  for (const row of indicators.data ?? []) {
    (rawSeries[row.indicator_name] ??= []).push({
      date: row.date,
      value: Number(row.value),
      source: row.source,
    });
  }
  // Drop implausible values and annualise monthly building approvals before
  // anything downstream (engine, charts) sees the data.
  const { series, scoring, adjustments } = prepareSeries(rawSeries);

  const propertyData: PropertyPoint[] = (property.data ?? []).map((row) => ({
    date: row.date,
    location: row.location,
    metric_name: row.metric_name,
    value: Number(row.value),
    source: row.source,
  }));

  const scoreHistory: ScoreHistoryRow[] = ((history.data ?? []) as unknown as Array<ScoreHistoryRow & Partial<MakeUp>>)
    .map(({ score_date, final_score, signal, ...parts }) => ({
      score_date,
      final_score: Number(final_score),
      signal,
      made: MADE.every((part) => parts[part] != null) ? (parts as MakeUp) : null,
    }))
    .reverse();

  return {
    series,
    scoring,
    propertyData,
    scoreHistory,
    adjustments,
    errors,
    fetchedAt: new Date().toISOString(),
  };
});

export interface LocationDetail {
  facts: LocationFact[];
  projects: LocationProject[];
  /** As for SiteData: a failed read is recorded, not shown as "no data". */
  errors: { facts?: string; projects?: string };
}

/** Supabase returns at most 1,000 rows a request, and one location's facts run
 *  past that (Wodonga's listings alone are 1,015 rows), so read them in pages. */
const PAGE = 1000;

type Page<T> = PromiseLike<{ data: T[] | null; error: { message: string } | null }>;

async function readPages<T>(page: (from: number, to: number) => Page<T>): Promise<{ rows: T[]; error?: string }> {
  const rows: T[] = [];
  for (let from = 0; ; from += PAGE) {
    const { data, error } = await page(from, from + PAGE - 1);
    if (error) return { rows, error: error.message };
    rows.push(...(data ?? []));
    if ((data ?? []).length < PAGE) return { rows };
  }
}

const FACT_COLUMNS = 'location, metric_name, detail, as_of, value, source, source_url';
const PROJECT_COLUMNS =
  'location, name, category, status, value_m, start_year, finish_year, distance_km, summary, source_name, source_url, checked_on';

type At = { location: string };
const fact = ({ location: _, ...row }: LocationFact & At): LocationFact => ({ ...row, value: Number(row.value) });
const numOrNull = (v: unknown) => (v === null || v === undefined ? null : Number(v));
const project = ({ location: _, ...p }: LocationProject & At): LocationProject => ({
  ...p,
  value_m: numOrNull(p.value_m),
  distance_km: numOrNull(p.distance_km),
  start_year: numOrNull(p.start_year),
  finish_year: numOrNull(p.finish_year),
});

/** The slower figures and the checked projects behind one location's page.
 *  Returns null when Supabase env vars are absent. */
export const getLocationDetail = cache(async (location: string): Promise<LocationDetail | null> => {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  if (!url || !anonKey) return null;

  const supabase = supabaseClient(url, anonKey);
  const [facts, projects] = await Promise.all([
    readPages<LocationFact & At>((from, to) =>
      supabase.from('location_facts').select(FACT_COLUMNS).eq('location', location).order('id', { ascending: true }).range(from, to),
    ),
    supabase.from('location_projects').select(PROJECT_COLUMNS).eq('location', location).order('distance_km', { ascending: true }),
  ]);
  return {
    facts: facts.rows.map(fact),
    projects: ((projects.data ?? []) as Array<LocationProject & At>).map(project),
    errors: {
      ...(facts.error ? { facts: facts.error } : {}),
      ...(projects.error ? { projects: projects.error.message } : {}),
    },
  };
});

export interface LocationsOverview {
  byLocation: Record<string, { facts: LocationFact[]; projects: LocationProject[] }>;
  errors: LocationDetail['errors'];
}

/** The same for every location at once, for the panels and the comparison graph.
 *  Homes for sale are left out: they're most of the table, and only a location's
 *  own page draws them. */
export const getLocationsOverview = cache(async (): Promise<LocationsOverview | null> => {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  if (!url || !anonKey) return null;

  const supabase = supabaseClient(url, anonKey);
  const [facts, projects] = await Promise.all([
    readPages<LocationFact & At>((from, to) =>
      supabase.from('location_facts').select(FACT_COLUMNS).neq('metric_name', 'listings').order('id', { ascending: true }).range(from, to),
    ),
    supabase.from('location_projects').select(PROJECT_COLUMNS).order('distance_km', { ascending: true }),
  ]);
  const byLocation: LocationsOverview['byLocation'] = {};
  const at = (location: string) => (byLocation[location] ??= { facts: [], projects: [] });
  for (const row of facts.rows) at(row.location).facts.push(fact(row));
  for (const row of (projects.data ?? []) as Array<LocationProject & At>) at(row.location).projects.push(project(row));
  return {
    byLocation,
    errors: {
      ...(facts.error ? { facts: facts.error } : {}),
      ...(projects.error ? { projects: projects.error.message } : {}),
    },
  };
});

/** The newest figure from each feed into location_facts, for the health check: SQM's
 *  asking-price history (Mondays) and DEWR's labour figures (monthly). One row
 *  each, so the 1,000-row limit doesn't apply. Null when Supabase isn't set up. */
export const getLocationFactsDates = cache(async (): Promise<LocationFactsDates | null> => {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const anonKey = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
  if (!url || !anonKey) return null;

  const supabase = supabaseClient(url, anonKey);
  const newest = (metric: string) =>
    supabase.from('location_facts').select('as_of').eq('metric_name', metric).order('as_of', { ascending: false }).limit(1);
  const [sqm, dewr] = await Promise.all([newest('asking_price'), newest('unemployment_rate')]);
  const error = sqm.error?.message ?? dewr.error?.message;
  return {
    sqm: sqm.data?.[0]?.as_of ?? null,
    dewr: dewr.data?.[0]?.as_of ?? null,
    ...(error ? { error } : {}),
  };
});
