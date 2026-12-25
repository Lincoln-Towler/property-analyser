// Ranking the locations, on /locations and in the head to head.

import { describe, expect, it } from 'vitest';
import { MEASURES, betterOf, rankPlaces, rankingSentence, type Measure, type Place } from '../src/lib/location-rank';

const place = (name: string, score: number, readings: Partial<Record<Exclude<Measure, 'score'>, number>> = {}): Place => ({
  slug: name.toLowerCase(),
  name,
  state: 'SA',
  score,
  readings: Object.fromEntries(Object.entries(readings).map(([k, value]) => [k, { value, date: '2026-12-18' }])),
  latest: '2026-12-18',
  points: [],
});

const PLACES = [
  place('Sydney', 45, { growth: -0.6, yield: 2.8, vacancy: 1.5, days: 38, price: 1752000 }),
  place('Perth', 90, { growth: 14.2, yield: 3.9, vacancy: 0.6, days: 11, price: 1010000 }),
  place('Albany', 85, { growth: 14.24, yield: 4.1, vacancy: 0.4, price: 720000 }),
  place('Adelaide', 90, { growth: 8.1, yield: 3.5, vacancy: 0.8, days: 24, price: 955000 }),
];

const order = (by: Measure) => rankPlaces(PLACES, by).map((r) => [r.place.name, r.rank]);

describe('rankPlaces', () => {
  it('shares a rank between ties, and skips the ones they used up', () => {
    expect(order('score')).toEqual([
      ['Adelaide', 1],
      ['Perth', 1],
      ['Albany', 3],
      ['Sydney', 4],
    ]);
  });

  it('calls two readings level when they read the same on the page', () => {
    // 14.2 and 14.24 both show as +14.2%, so the higher score goes first
    expect(order('growth').slice(0, 2)).toEqual([
      ['Perth', 1],
      ['Albany', 1],
    ]);
  });

  it('puts the lowest first where low is better, and a missing reading last', () => {
    expect(order('vacancy')[0]).toEqual(['Albany', 1]);
    expect(order('price')[0]).toEqual(['Albany', 1]);
    expect(order('days')).toEqual([
      ['Perth', 1],
      ['Adelaide', 2],
      ['Sydney', 3],
      ['Albany', null],
    ]);
  });

  it('never ranks homes sold, whose readings cover different areas', () => {
    expect(Object.keys(MEASURES)).toEqual(['score', 'growth', 'yield', 'vacancy', 'days', 'price']);
  });
});

describe('betterOf', () => {
  it('knows which way is better, and when it can’t say', () => {
    expect(betterOf('growth', 5, 3)).toBe('a');
    expect(betterOf('vacancy', 0.4, 1.5)).toBe('a');
    expect(betterOf('price', 900000, 800000)).toBe('b');
    expect(betterOf('growth', 14.2, 14.24)).toBeNull();
    expect(betterOf('days', undefined, 30)).toBeNull();
    // A zero is a reading, not a gap
    expect(betterOf('vacancy', 0, 0.5)).toBe('a');
  });
});

describe('rankingSentence', () => {
  it('names the leaders and says when the gap matters', () => {
    expect(rankingSentence(PLACES, 'score')).toBe(
      'Adelaide and Perth lead on 90, 45 points ahead of Sydney. With a gap that wide, where you buy matters more than when.',
    );
    expect(rankingSentence([place('A', 80), place('B', 60)], 'score')).toBe('A leads on 80, 20 points ahead of B. They’re close, so no one place stands far apart.');
    expect(rankingSentence([place('A', 80), place('B', 80)], 'score')).toBe('Every location scores 80.');
  });

  it('has a sentence for each measure', () => {
    expect(rankingSentence(PLACES, 'growth')).toBe('Perth and Albany are rising fastest, up 14.2% in a year.');
    expect(rankingSentence(PLACES, 'yield')).toBe('Albany pays the most rent for its price, at 4.1%.');
    expect(rankingSentence(PLACES, 'vacancy')).toBe('Albany has the fewest empty rentals, at 0.4%.');
    expect(rankingSentence(PLACES, 'days')).toBe('Perth sells fastest, in 11 days.');
    expect(rankingSentence(PLACES, 'price')).toBe('Albany is the cheapest, at $720K.');
  });

  it('doesn’t call a smaller fall a rise', () => {
    const falling = [place('A', 50, { growth: -1.2 }), place('B', 50, { growth: -4 })];
    expect(rankingSentence(falling, 'growth')).toBe('No location is up on a year ago. A has held best, at −1.2%.');
  });

  it('says so when nowhere has the reading', () => {
    expect(rankingSentence([place('A', 50)], 'days')).toBe('None of the locations has this reading yet.');
    expect(rankingSentence([], 'score')).toBe('None of the locations has this reading yet.');
  });
});
