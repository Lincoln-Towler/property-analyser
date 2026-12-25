// Small helpers for a location's own page (/locations/[slug]): its address,
// its rank among the others, and the sentence under its score. Pure, so they're
// tested without a database.

import type { PropertyPoint } from './scoring/engine';
import type { LocationMetrics, ScoredLocation } from './scoring/location';
import { fmtDayMonth } from './format';

/** 'Wodonga VIC' → 'wodonga-vic', 'Port-Adelaide SA' → 'port-adelaide-sa'. */
export function locationSlug(location: string): string {
  return location
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
}

export function locationFromSlug(locations: string[], slug: string): string | null {
  return locations.find((l) => locationSlug(l) === slug) ?? null;
}

/** 'Newcastle NSW' → 'Newcastle': the state is clear from the rest of the page. */
export function shortName(location: string): string {
  return location.replace(/\s+(NSW|VIC|QLD|SA|WA|TAS|NT|ACT)$/, '');
}

/** 'Newcastle NSW' → 'NSW'. */
export function stateOf(location: string): string {
  return location.slice(shortName(location).length).trim();
}

/** 'Newcastle NSW' → 'Newcastle, NSW', for a heading. */
export function fullName(location: string): string {
  return [shortName(location), stateOf(location)].filter(Boolean).join(', ');
}

/** A location's place among the others. A tie shares the higher place. */
export function placeOf(scored: ScoredLocation[], me: ScoredLocation): number {
  return scored.filter((s) => s.score > me.score).length + 1;
}

/** What to call the area the ABS and DEWR figures cover: 'Council area' for a
 *  town, 'Greater Sydney' for a capital city (the ABS's own name for it). */
export function areaLabel(location: string, kind: 'council' | 'city' | null): string {
  return kind === 'city' ? `Greater ${shortName(location)}` : 'Council area';
}

export function ordinal(n: number): string {
  const tens = n % 100;
  if (tens >= 11 && tens <= 13) return `${n}th`;
  return `${n}${{ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] ?? 'th'}`;
}

/** ['A'] → 'A', ['A', 'B'] → 'A and B', ['A', 'B', 'C'] → 'A, B and C'. */
export function joinNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? '';
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** Where a location ranks. A tie shares the higher place: three locations on
 *  80, behind three on 85 or more, are all joint 4th. */
export function rankText(scored: ScoredLocation[], location: string): string | null {
  const me = scored.find((s) => s.location === location);
  if (!me) return null;
  const place = scored.filter((s) => s.score > me.score).length + 1;
  const tied = scored.filter((s) => s.score === me.score && s.location !== location).map((s) => shortName(s.location));
  const of = `${ordinal(place)} of ${scored.length}`;
  return tied.length ? `Joint ${of}, level with ${joinNames(tied)}` : of;
}

const pct1 = (n: number) => `${n < 0 ? '−' : ''}${Math.abs(n).toFixed(1)}%`;

function rentalWords(metrics: LocationMetrics): string | null {
  const vacancy = metrics.vacancy_rate?.value;
  const yld = metrics.rental_yield?.value;
  if (vacancy === undefined || yld === undefined) return null;
  // The same cut-offs the score uses.
  const rentals = vacancy < 1 ? 'Tight rentals' : vacancy < 2 ? 'Fairly tight rentals' : vacancy <= 3 ? 'Rentals in balance' : 'Plenty of rentals';
  const yieldWords = yld > 4 ? 'a good yield' : yld > 3 ? 'a fair yield' : 'a low yield';
  return `${rentals} and ${yieldWords}.`;
}

/** How SQM's 12-month asking-price growth has moved since the feed began. */
function growthWords(rows: PropertyPoint[]): string | null {
  const sqm = rows
    .filter((r) => r.metric_name === 'annual_growth' && /^SQM/.test(r.source ?? ''))
    .sort((a, b) => a.date.localeCompare(b.date));
  if (sqm.length < 2) return null;
  const first = sqm[0];
  const last = sqm[sqm.length - 1];
  const change = last.value - first.value;
  // Across zero, "slowed" undersells it: say it went from a rise to a fall (or back).
  if (first.value * last.value < 0) {
    const way = (v: number) => `${Math.abs(v).toFixed(1)}% ${v < 0 ? 'down' : 'up'}`;
    return `Asking prices were ${way(first.value)} on a year earlier on ${fmtDayMonth(first.date)}; now they’re ${way(last.value)}`;
  }
  const since = `${pct1(first.value)} on ${fmtDayMonth(first.date)}`;
  if (change <= -0.5) return `Asking-price growth has slowed from ${since} to ${pct1(last.value)}`;
  if (change >= 0.5) return `Asking-price growth has picked up from ${since} to ${pct1(last.value)}`;
  return `Asking-price growth has held near ${pct1(last.value)} since ${fmtDayMonth(first.date)}`;
}

function listingWords(changePct: number | null): string | null {
  if (changePct === null || Math.round(changePct) === 0) return null;
  const n = Math.round(Math.abs(changePct));
  return `${n}% ${changePct > 0 ? 'more' : 'fewer'} homes are for sale than a year ago`;
}

/** The sentences under the score: rentals, growth and supply, from whatever
 *  this location has. Say "Tight rentals and a good yield. Asking-price growth
 *  has slowed from 7.3% on 23 Oct to 4.8%, and 32% more homes are for sale
 *  than a year ago." */
export function verdictSentence(metrics: LocationMetrics, rows: PropertyPoint[], listingChangePct: number | null): string {
  const first = rentalWords(metrics);
  const growth = growthWords(rows);
  const supply = listingWords(listingChangePct);
  const second = growth && supply ? `${growth}, and ${supply}.` : growth ? `${growth}.` : supply ? `${supply[0].toUpperCase()}${supply.slice(1)}.` : null;
  return [first, second].filter(Boolean).join(' ');
}
