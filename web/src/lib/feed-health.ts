// Pure logic behind the health light in the header and the panel it opens. Nothing
// checks the feeds by hand any more, and they once died unnoticed for months, so
// the site has to say when one stops. health-view.ts puts what's found here into
// words. Display only: nothing here touches the score.

import { INDICATORS_CONFIG } from './scoring/config';
import type { PropertyPoint, SeriesMap } from './scoring/engine';
import type { BtcData } from './btc';

/** How old each indicator's newest reading can get before its feed counts as
 *  late. Monthly and quarterly readings are dated the first day of the period
 *  and published weeks later, so a healthy feed's newest one is often 70 to 100
 *  days old. A single 75-day limit for the monthly ones called them stopped
 *  most months, when the next figure just wasn't out yet.
 *
 *  Each comment gives the longest normal wait for the next reading, from the
 *  publishers' release dates. The limit is at least a week more. */
export const MAX_AGE_DAYS: Record<string, number> = {
  interest_rate: 14, // 1 day: saved on every run
  auction_clearance_rate: 21, // 14 days: the odd weekend has no report (summer is below)
  rental_vacancy_rate: 90, // 77 days
  unemployment_rate: 95, // 85 days
  credit_growth: 105, // 94 days
  building_approvals: 110, // 102 days: November's waits until January
  wage_growth: 200, // 175 days
  household_debt_gdp: 300, // 287 days: the BIS publishes a quarter 5 to 6 months after it ends
  // Entered by hand, so for this one it's when the reminder shows
  mortgage_stress_rate: 110, // 99 days
};

/** The weekly auction report stops for summer. Archived copies show its last one
 *  dated 13 to 18 December (2021, 2023, 2024 and 2025), and a new one up within
 *  56 days (by 12 February 2022 and 7 February 2026). */
export const AUCTION_SUMMER_MAX_AGE_DAYS = 65;

function maxAgeDays(indicator: string, latest: string): number {
  const lastBeforeSummer = indicator === 'auction_clearance_rate' && latest.slice(5) >= '12-10';
  return lastBeforeSummer ? AUCTION_SUMMER_MAX_AGE_DAYS : MAX_AGE_DAYS[indicator];
}

/** Scored indicators with no feed. They're entered by hand, so a late one
 *  needs a manual update rather than a workflow fix. Household debt has had a
 *  feed since December 2026, so a late reading of it is a fault like any other. */
export const MANUAL_INDICATORS = new Set(['mortgage_stress_rate']);

/** DEWR publishes each quarter's Small Area Labour Markets 3 to 4 months after
 *  it ends (June 2026 came out on 9 October), and the next quarter ends 3 months
 *  later. The monthly workflow can take up to a month to pick a release up. So
 *  the newest quarter can be about 250 days old before anything is wrong. */
export const DEWR_MAX_AGE_DAYS = 250;

/** The newest figure from each feed into location_facts (see data.ts). */
export interface LocationFactsDates {
  /** SQM's asking-price history, saved by the Monday workflow. */
  sqm: string | null;
  /** DEWR's quarterly figures, saved by the monthly ABS and DEWR workflow. */
  dewr: string | null;
  /** Set when location_facts couldn't be read, so "no data" isn't mistaken for a stopped feed. */
  error?: string;
}

/** A file the site reads from its publisher itself, rather than through an n8n
 *  feed: the late-cycle signs on /cycle (lib/cycle-signs.ts). */
export interface SiteSource {
  /** As a sentence starts: 'The ABS'. */
  publisher: string;
  name: string;
  /** The newest reading in the publisher's file; null when it couldn't be read. */
  latest: string | null;
  /** How old that can be before something's wrong, by the same rule as MAX_AGE_DAYS. */
  limitDays: number;
}

export interface JobHealth {
  name: string;
  schedule: string;
  latest: string | null;
  ageDays: number | null;
  ok: boolean;
  /** The table that couldn't be read, so there's no telling whether this ran. */
  unread?: 'locations' | 'bitcoin';
}

export type SourceHealth = Omit<JobHealth, 'schedule' | 'unread'> & { publisher: string };

export interface LateIndicator {
  indicator: string;
  latest: string | null;
  ageDays: number | null;
  manual: boolean;
}

export interface FeedHealth {
  /** The n8n workflows, and the site's own daily score. */
  jobs: JobHealth[];
  /** The files the site reads from their publishers. */
  sources: SourceHealth[];
  late: LateIndicator[];
  failedVideos: { title: string; attempts: number }[];
  failedChanges: { flag: string; note: string | null }[];
}

function ageInDays(iso: string | null | undefined, now: Date): number | null {
  if (!iso) return null;
  const then = Date.parse(iso);
  if (Number.isNaN(then)) return null;
  return Math.floor((now.getTime() - then) / 86_400_000);
}

function newest(dates: (string | null | undefined)[]): string | null {
  const known = dates.filter((d): d is string => Boolean(d)).sort();
  return known.length ? known[known.length - 1] : null;
}

function check(name: string, latest: string | null, limitDays: number, now: Date): Omit<JobHealth, 'schedule' | 'unread'> {
  const ageDays = ageInDays(latest, now);
  return { name, latest, ageDays, ok: ageDays !== null && ageDays <= limitDays };
}

export function buildFeedHealth(input: {
  series: SeriesMap;
  propertyData: PropertyPoint[];
  scoreHistory: { score_date: string }[];
  /** Null when Bitcoin's tables couldn't be read. They need the server's own key. */
  btc: Pick<BtcData, 'average' | 'latest' | 'videos' | 'changes'> | null;
  /** Null when Supabase isn't set up; the two location-page feeds are left out. */
  locationFacts?: LocationFactsDates | null;
  /** The publishers' files behind /cycle's late-cycle signs. */
  siteSources?: SiteSource[];
  now: Date;
}): FeedHealth {
  const { series, propertyData, scoreHistory, btc, locationFacts, siteSources = [], now } = input;
  const latestOf = (name: string) => newest((series[name] ?? []).map((p) => p.date));

  const job = (name: string, schedule: string, latest: string | null, limitDays: number, unread?: JobHealth['unread']): JobHealth => ({
    ...check(name, latest, limitDays, now),
    schedule,
    ...(unread && { unread }),
  });
  // SQM's newest week has always ended on the Friday ten days before the run (every
  // Monday from 2 Nov to 21 Dec 2026), so without a word about it both look late.
  const sqmRun = 'Mondays at 7:15 am. The date is SQM’s newest week, about ten days old by then.';
  // The cash rate is saved with the date of each run, so it shows the workflow itself ran
  const jobs: JobHealth[] = [
    job('Economic indicators', 'Daily at 7 am', latestOf('interest_rate'), 9),
    job('Location data (SQM)', sqmRun, newest(propertyData.filter((p) => p.metric_name === 'median_price').map((p) => p.date)), 21),
  ];
  if (locationFacts) {
    // The location pages' long-run figures (location_facts). The Monday run saves
    // a new week of SQM asking prices each time, which shows it's still saving;
    // the monthly run is only as fresh as DEWR's latest quarter.
    const unread = locationFacts.error ? 'locations' : undefined;
    jobs.push(job('Location pages: SQM history', sqmRun, locationFacts.sqm, 21, unread));
    jobs.push(job('Location pages: ABS and DEWR', '1st of each month. The date is DEWR’s newest quarter, which comes out months later.', locationFacts.dewr, DEWR_MAX_AGE_DAYS, unread));
  }
  jobs.push(job('Daily score', 'Each morning', newest(scoreHistory.map((s) => s.score_date)), 2));
  const unread = btc ? undefined : 'bitcoin';
  jobs.push(job('Bitcoin signal', 'Each morning', btc?.latest?.logged_at ?? null, 2, unread));
  // The average changes by about 0.2% a week, so a few missed days don't matter
  jobs.push(job('Bitcoin price levels', 'Each morning, with the daily score. They move once a week.', btc?.average?.checked_at ?? null, 7, unread));
  jobs.push(job('Cowen’s videos to Bitcoin flags', 'Daily at 5:30 am. The date is his newest video.', newest((btc?.videos ?? []).map((v) => v.published_at)), 10, unread));
  const sources = siteSources.map((s) => ({ ...check(s.name, s.latest, s.limitDays, now), publisher: s.publisher }));

  const late: LateIndicator[] = [];
  for (const [indicator, config] of Object.entries(INDICATORS_CONFIG)) {
    if (!config.expected_frequency) continue;
    const latest = latestOf(indicator);
    const ageDays = ageInDays(latest, now);
    if (latest === null || ageDays === null || ageDays > maxAgeDays(indicator, latest)) {
      late.push({ indicator, latest, ageDays, manual: MANUAL_INDICATORS.has(indicator) });
    }
  }

  const failedVideos = (btc?.videos ?? [])
    .filter((v) => v.status === 'failed')
    .map((v) => ({ title: v.title, attempts: v.attempts }));
  const failedChanges = (btc?.changes ?? [])
    .filter((c) => c.status === 'failed')
    .map((c) => ({ flag: c.flag_label ?? c.flag_key, note: c.apply_note }));

  return { jobs, sources, late, failedVideos, failedChanges };
}
