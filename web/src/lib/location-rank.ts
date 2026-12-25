// Ranking the locations: by score or by any one reading, and the sentence that
// sums the ranking up. Pure, so it's tested without a browser.

import type { Point } from './chart';
import { fmtPriceCompact, fmtSigned } from './format';
import { joinNames } from './location-page';

export type Measure = 'score' | 'growth' | 'yield' | 'vacancy' | 'days' | 'price';

export interface PlaceReading {
  value: number;
  date: string;
}

export interface Place {
  slug: string;
  name: string;
  state: string;
  score: number;
  readings: Partial<Record<Exclude<Measure, 'score'>, PlaceReading>>;
  /** The newest reading of any kind, to tell when one of them is old. */
  latest: string | null;
  /** Monthly asking prices since SQM's records begin. */
  points: Point[];
}

/** What each measure is called, which way is better for a buyer, and how it reads.
 *  Homes sold isn't one of them, and must never get a winner: its readings mix areas
 *  and periods (Wodonga 446 and Sale 379 against Sydney 13), so more isn't better. */
export const MEASURES: Record<Measure, { name: string; best: 'high' | 'low'; show: (v: number) => string }> = {
  score: { name: 'Score', best: 'high', show: (v) => String(v) },
  growth: { name: 'Growth', best: 'high', show: (v) => `${fmtSigned(v)}%` },
  yield: { name: 'Yield', best: 'high', show: (v) => `${v.toFixed(1)}%` },
  vacancy: { name: 'Vacancy', best: 'low', show: (v) => `${v.toFixed(1)}%` },
  days: { name: 'Days to sell', best: 'low', show: (v) => v.toFixed(0) },
  price: { name: 'Price', best: 'low', show: fmtPriceCompact },
};

export const valueOf = (place: Place, by: Measure): number | undefined => (by === 'score' ? place.score : place.readings[by]?.value);

/** Which of two values is better, or null when they read the same. */
export function betterOf(by: Measure, a: number | undefined, b: number | undefined): 'a' | 'b' | null {
  const { best, show } = MEASURES[by];
  if (a === undefined || b === undefined || show(a) === show(b)) return null;
  return a > b === (best === 'high') ? 'a' : 'b';
}

export interface Ranked {
  place: Place;
  /** Shared by places that read the same. Null without a reading, and listed last. */
  rank: number | null;
}

/** Best first. Places that read the same are level, and the higher score leads. */
export function rankPlaces(places: readonly Place[], by: Measure): Ranked[] {
  const byScore = (a: Place, b: Place) => b.score - a.score || a.name.localeCompare(b.name);
  const known = places
    .filter((p) => valueOf(p, by) !== undefined)
    .sort((a, b) => ({ a: -1, b: 1, none: byScore(a, b) })[betterOf(by, valueOf(a, by), valueOf(b, by)) ?? 'none']);
  const missing = places.filter((p) => valueOf(p, by) === undefined).sort(byScore);
  let rank = 0;
  const ranked = known.map((place, i) => {
    if (!i || betterOf(by, valueOf(known[i - 1], by), valueOf(place, by))) rank = i + 1;
    return { place, rank };
  });
  return [...ranked, ...missing.map((place) => ({ place, rank: null }))];
}

/** The gap between the strongest and weakest score at which the choice of place
 *  matters most. The engine draws the same line (calculateRegionalDivergence). */
export const WIDE_GAP = 30;

/** The ranking in a sentence or two. */
export function rankingSentence(places: readonly Place[], by: Measure): string {
  const ranked = rankPlaces(places, by).filter((r) => r.rank !== null);
  if (!ranked.length) return 'None of the locations has this reading yet.';
  const leaders = ranked.filter((r) => r.rank === 1).map((r) => r.place);
  const names = joinNames(leaders.map((p) => p.name));
  const several = leaders.length > 1;
  const top = valueOf(leaders[0], by)!;
  const text = MEASURES[by].show(top);

  switch (by) {
    case 'score': {
      const last = ranked[ranked.length - 1].place;
      const gap = top - last.score;
      if (leaders.length === ranked.length) return `Every location scores ${text}.`;
      return gap > WIDE_GAP
        ? `${names} ${several ? 'lead' : 'leads'} on ${text}, ${gap} points ahead of ${last.name}. With a gap that wide, where you buy matters more than when.`
        : `${names} ${several ? 'lead' : 'leads'} on ${text}, ${gap} points ahead of ${last.name}. They’re close, so no one place stands far apart.`;
    }
    case 'growth':
      return top > 0
        ? `${names} ${several ? 'are' : 'is'} rising fastest, up ${top.toFixed(1)}% in a year.`
        : `No location is up on a year ago. ${names} ${several ? 'have' : 'has'} held best, at ${text}.`;
    case 'yield':
      return `${names} ${several ? 'pay the most rent for their' : 'pays the most rent for its'} price, at ${text}.`;
    case 'vacancy':
      return `${names} ${several ? 'have' : 'has'} the fewest empty rentals, at ${text}.`;
    case 'days':
      return `${names} ${several ? 'sell' : 'sells'} fastest, in ${text} days.`;
    case 'price':
      return `${names} ${several ? 'are' : 'is'} the cheapest, at ${text}.`;
  }
}
