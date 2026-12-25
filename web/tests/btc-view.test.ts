// The Bitcoin page's own logic (lib/btc-view.ts). The score's rules mirror the SQL
// in Supabase: get_btc_signal() and btc_band_for_price().

import { describe, expect, it } from 'vitest';
import {
  BTC_BAND_BUFFER,
  BTC_DRIFT_WARN_PCT,
  BTC_MODIFIER_CAP,
  BTC_SIGNALS,
  bandHoldText,
  bandMoves,
  btcSignalForScore,
  buildLadder,
  capModifiers,
  changeName,
  effectiveScore,
  flagsSentence,
  groupFlags,
  holdPosition,
  levelDrift,
  levelZones,
  scorePosition,
  shortLabel,
  signalAtEveryPrice,
  signalBuild,
  signalName,
  signalNotes,
  signalSteps,
  signalTone,
  stanceTone,
  tidyLabel,
} from '../src/lib/btc-view';
import type { BtcContextFlag, BtcFlagChange, BtcKeyLevel, BtcLogEntry } from '../src/lib/btc';

const level = (level_usd: number, base_score: number, label = `L${level_usd}`, tracks: BtcKeyLevel['tracks'] = null): BtcKeyLevel => ({
  level_usd,
  label,
  signal: 'BUY',
  base_score,
  emoji: null,
  source: null,
  notes: null,
  tracks,
});
const flag = (flag_key: string, category: string, score_modifier: number, is_active = true): BtcContextFlag => ({
  flag_key,
  flag_label: flag_key,
  category,
  score_modifier,
  current_value: null,
  is_active,
  updated_at: '2026-09-18',
});

describe('the score and its bands', () => {
  it('uses get_btc_signal() thresholds', () => {
    expect(btcSignalForScore(9)).toBe('MAX BUY');
    expect(btcSignalForScore(4)).toBe('HOLD');
    expect(btcSignalForScore(2.49)).toBe('SELL / TAKE PROFIT');
    // Each one starts exactly where the list says, and the one below ends there
    for (const { from, signal } of BTC_SIGNALS) expect(btcSignalForScore(from)).toBe(signal);
    for (let i = 1; i < BTC_SIGNALS.length; i++) expect(btcSignalForScore(BTC_SIGNALS[i - 1].from - 0.1)).toBe(BTC_SIGNALS[i].signal);
  });

  it('caps the flags at ±2 like get_btc_signal()', () => {
    expect(BTC_MODIFIER_CAP).toBe(2);
    expect(capModifiers(-6.7)).toBe(-2);
    expect(capModifiers(2.4)).toBe(2);
    expect(capModifiers(-1.3)).toBe(-1.3);
    // $77.7K sits in the $75K band (base 3.5): 3.5 - 2 = 1.5, not 3.5 - 6.7
    expect(effectiveScore(3.5, -6.7)).toBe(1.5);
    expect(effectiveScore(2, -6.7)).toBe(1); // clamped at 1
    expect(effectiveScore(9.8, 3)).toBe(10); // clamped at 10
  });

  it('says the price no longer matters only when every band gives the same signal', () => {
    const ladder = [level(31750, 9.8), level(45000, 9.2), level(75000, 3.5), level(83000, 2)];
    // 14 Dec: Strong buy now and at best (8.2), but a rally into $75K would read Caution
    expect(signalAtEveryPrice(ladder, -1.6)).toBeNull();
    // Flags strong enough to squash the whole ladder into one signal
    expect(signalAtEveryPrice([level(40000, 3.2), level(83000, 2.6)], -2)).toBe('SELL / TAKE PROFIT');
    expect(signalAtEveryPrice([], 0)).toBeNull();
  });

  it('slots the current price into the ladder', () => {
    const rows = buildLadder([level(75000, 3.5, 'Caution'), level(83000, 2), level(69000, 5.5)], 77705, 'Caution');
    expect(rows.map((r) => (r.kind === 'level' ? r.level.level_usd : r.kind))).toEqual([83000, 'price', 75000, 69000]);
    const caution = rows.find((r) => r.kind === 'level' && r.level.level_usd === 75000);
    expect(caution && caution.kind === 'level' && caution.isCurrentBand).toBe(true);
    expect(caution && caution.kind === 'level' && caution.distancePct).toBe(-3.5);
  });

  it('slots live markers into the ladder by value, without making them bands', () => {
    const rows = buildLadder([level(75000, 3.5), level(60000, 7.5), level(50000, 8.8)], 47414, null, [
      { key: '200w_avg', label: '200-week average', value: 68455 },
      { key: 'realized_price', label: 'Realized price', value: 51310 },
    ]);
    const order = rows.map((r) => (r.kind === 'price' ? 'price' : r.kind === 'marker' ? r.marker.key : r.level.level_usd));
    expect(order).toEqual([75000, '200w_avg', 60000, 'realized_price', 50000, 'price']);
    const avg = rows.find((r) => r.kind === 'marker' && r.marker.key === '200w_avg');
    expect(avg && avg.kind === 'marker' && avg.distancePct).toBe(44.4);
    // On a tie the price comes first, then a marker, then the level
    const tie = buildLadder([level(60000, 7.5)], 60000, null, [{ key: '200w_avg', label: 'x', value: 60000 }]);
    expect(tie.map((r) => r.kind)).toEqual(['price', 'marker', 'level']);
  });

  it('moves a band only once the price is 2.5% past a level, like btc_band_for_price()', () => {
    expect(BTC_BAND_BUFFER).toBe(0.025);
    const ladder = [level(42000, 9.3), level(45000, 9.2), level(50000, 8.8)];
    // Held in the $45K band: drops below $43,875 (2.5% under $45K), rises at $51,250 (2.5% over $50K)
    expect(bandMoves(ladder, 45000)).toEqual({ floor: 45000, ceiling: 50000, downBelow: 43875, upAt: 51250 });
    expect(bandHoldText(bandMoves(ladder, 45000))).toBe('$43,875–$51,250');
    // Top band: it can only drop
    expect(bandMoves(ladder, 50000)).toEqual({ floor: 50000, ceiling: null, downBelow: 48750, upAt: null });
    expect(bandHoldText(bandMoves(ladder, 50000))).toBe('above $48,750');
    // Below every level: it can only rise, into the lowest band
    expect(bandMoves(ladder, null)).toEqual({ floor: null, ceiling: 42000, downBelow: null, upAt: 43050 });
    expect(bandHoldText(bandMoves(ladder, null))).toBe('below $43,050');
    // A level that has since moved maps to the band it now sits in
    expect(bandMoves(ladder, 47000).floor).toBe(45000);
    expect(bandHoldText(bandMoves([], null))).toBeNull();
  });

  it('measures how far a level named after an indicator has drifted from it', () => {
    const live = { '200w_avg': 68455, realized_price: 51310 };
    expect(levelDrift(level(60000, 7.5, '200W MA', '200w_avg'), live)).toEqual({ key: '200w_avg', live: 68455, pct: 14.1 });
    // Providers measure the realized price differently, so it isn't checked
    expect(levelDrift(level(54000, 8.6, 'Realized', 'realized_price'), live)).toBeNull();
    expect(levelDrift(level(55000, 8.5), live)).toBeNull(); // not named after an indicator
    expect(levelDrift(level(60000, 7.5, '200W MA', '200w_avg'), null)).toBeNull(); // Coin Metrics didn't answer
    expect(levelDrift(level(60000, 7.5, '200W MA', '200w_avg'), { '200w_avg': null, realized_price: 1 })).toBeNull();
  });

  it('names logged flag changes even when the row has no label', () => {
    const change = (flag_key: string, flag_label: string | null): BtcFlagChange => ({
      action: 'retire', flag_key, flag_label, score_modifier: null, reason: null, status: 'applied', apply_note: null, created_at: '2026-11-02',
    });
    const flags = [{ ...flag('known_flag', 'MACRO', -0.2), flag_label: 'A known flag' }];
    expect(changeName(change('x', 'Own label'), flags)).toBe('Own label');
    expect(changeName(change('known_flag', null), flags)).toBe('A known flag');
    expect(changeName(change('gone_flag', null), flags)).toBe('gone flag');
  });

  it('groups active flags by category with signed sums', () => {
    const groups = groupFlags([
      flag('a', 'MACRO', -0.5),
      flag('b', 'MACRO', 0.3),
      flag('c', 'CYCLE', -0.2),
      flag('d', 'MACRO', -0.4, false),
    ]);
    expect(groups.map((g) => g.category)).toEqual(['MACRO', 'CYCLE']);
    expect(groups[0]).toMatchObject({ net: -0.2, bearishSum: -0.5, bullishSum: 0.3, bearishCount: 1, bullishCount: 1 });
  });

  it('colours every band of the chart by what it scores with today’s flags', () => {
    const zones = levelZones([level(50000, 8.8), level(45000, 9.2), level(83000, 2.0), level(72000, 5.5)], -1.6);
    // Contiguous from below the lowest level to above the top one
    expect(zones.map((z) => [z.from, z.to])).toEqual([
      [null, 45000],
      [45000, 50000],
      [50000, 72000],
      [72000, 83000],
      [83000, null],
    ]);
    // Below every level the deepest band's score applies, as in get_btc_signal()
    expect(zones[0].score).toBe(zones[1].score);
    expect(zones.map((z) => z.score)).toEqual([7.6, 7.6, 7.2, 3.9, 1]);
    expect(zones.map((z) => signalName(z.signal))).toEqual(['Strong buy', 'Strong buy', 'Buy', 'Caution', 'Sell']);
    expect(zones[2].tone).toBe('buy');
    expect(levelZones([], 0)).toEqual([]);
  });
});

describe('names and colours', () => {
  it('gives a signal its colour, whichever way it’s stored', () => {
    expect(signalTone('CAUTION / REDUCE')).toBe('reduce');
    expect(signalTone('SELL / TAKE PROFIT')).toBe(signalTone('SELL'));
    expect(signalTone('LIGHT_BUY')).toBe(signalTone('LIGHT BUY'));
    expect(signalTone('AGGRESSIVE_BUY')).toBe('max-buy');
    // Seven signals, seven colours
    expect(new Set(BTC_SIGNALS.map((s) => signalTone(s.signal))).size).toBe(7);
  });

  it('leaves a signal it doesn’t know grey, rather than calling it the best one', () => {
    expect(signalTone('NOT YET INVENTED')).toBe('steel');
    expect(signalTone('')).toBe('steel');
  });

  it('writes signals and stored names as plain words', () => {
    expect(signalName('CAUTION / REDUCE')).toBe('Caution');
    expect(signalName('STRONG_BUY')).toBe('Strong buy');
    expect(tidyLabel('Extreme Value Zone')).toBe('Extreme value zone');
    // Anything that might be a name keeps its capitals
    expect(tidyLabel('200W MA — core zone')).toBe('200W MA, core zone');
    expect(tidyLabel('Realized Price — Cowen')).toBe('Realized price, Cowen');
    expect(shortLabel('200W MA — core zone')).toBe('200W MA');
  });

  it('colours a video by its stance, and anything unexpected stays neutral', () => {
    expect([stanceTone('bearish'), stanceTone('bullish'), stanceTone('mixed'), stanceTone('neutral')]).toEqual(['danger', 'go', 'steel', 'steel']);
  });
});

describe('what the graphs show', () => {
  it('joins neighbouring bands that give the same signal', () => {
    const zones = levelZones([level(45000, 9.2), level(50000, 8.8), level(60000, 8), level(83000, 2)], -1.6);
    expect(zones.map((z) => z.score)).toEqual([7.6, 7.6, 7.2, 6.4, 1]);
    expect(signalSteps(zones)).toEqual([
      { from: null, to: 50000, tone: 'go', label: 'Strong buy' },
      { from: 50000, to: 83000, tone: 'buy', label: 'Buy' },
      { from: 83000, to: null, tone: 'danger', label: 'Sell' },
    ]);
    expect(signalSteps([])).toEqual([]);
  });

  it('places the price in the range its band holds in', () => {
    const ladder = [level(45000, 9.2), level(50000, 8.8)];
    const moves = bandMoves(ladder, 45000); // holds from $43,875 to $51,250
    expect(holdPosition(moves, 43875)).toBe(0);
    expect(holdPosition(moves, 51250)).toBe(1);
    expect(holdPosition(moves, (43875 + 51250) / 2)).toBeCloseTo(0.5, 9);
    expect([holdPosition(moves, 10), holdPosition(moves, 1e6)]).toEqual([0, 1]);
    // No far edge at either end of the ladder
    expect(holdPosition(bandMoves(ladder, 50000), 52000)).toBeNull();
    expect(holdPosition(bandMoves(ladder, null), 40000)).toBeNull();
  });

  it('places a score on its own 1 to 10 scale', () => {
    expect([1, 5.5, 10].map(scorePosition)).toEqual([0, 50, 100]);
    expect([0.2, 11].map(scorePosition)).toEqual([0, 100]);
  });
});

describe('how the score was made', () => {
  const flags = [flag('a', 'MACRO', -1.3), flag('b', 'ON_CHAIN', 0.1), flag('c', 'CYCLE', -0.7)];

  it('takes each group of flags in turn, and ends on the score', () => {
    expect(signalBuild(9.2, -1.9, 7.3, groupFlags(flags))).toEqual([
      { key: 'MACRO', label: 'Macro flags', from: 9.2, to: 7.9 },
      { key: 'ON_CHAIN', label: 'On-chain flags', from: 7.9, to: 8 },
      { key: 'CYCLE', label: 'Cycle flags', from: 8, to: 7.3 },
    ]);
  });

  it('shows the limit when the flags add up to more than they can count for', () => {
    const steps = signalBuild(9.2, -2, 7.2, groupFlags([flag('a', 'MACRO', -1.9), flag('b', 'CYCLE', -0.8)]));
    expect(steps.map((s) => s.label)).toEqual(['Macro flags', 'Cycle flags', 'Limit on flags']);
    expect(steps[steps.length - 1]).toMatchObject({ from: 6.5, to: 7.2 });
  });

  it('is one step when the flags have changed since the reading', () => {
    // Today's groups come to −1.9, but this reading was made with −0.5
    expect(signalBuild(9.2, -0.5, 8.7, groupFlags(flags))).toEqual([{ key: 'flags', label: 'Flags', from: 9.2, to: 8.7 }]);
  });

  it('stops at the end of the scale', () => {
    const steps = signalBuild(2, -1.9, 1, groupFlags(flags));
    expect(steps[steps.length - 1]).toEqual({ key: 'scale', label: 'End of the scale', from: 0.1, to: 1 });
  });

  it('says what the flags did in a sentence', () => {
    expect(flagsSentence(-2)).toBe('The flags take off 2.0, the most they can.');
    expect(flagsSentence(0.4)).toBe('The flags add 0.4.');
    expect(flagsSentence(0)).toBe('The flags cancel out.');
  });
});

describe('notes on today’s reading', () => {
  const LEVELS = [level(45000, 9.2), level(50000, 8.8), level(68500, 6.5, '200W MA', '200w_avg'), level(83000, 2)];
  const reading: BtcLogEntry = {
    logged_at: '2026-12-24T19:31:08+00:00', // 6:01 am on the 25th in Adelaide
    price_usd: 48348,
    signal: 'BUY',
    intensity: null,
    score: 7.2,
    base_score: 9.2,
    modifier_total: -2,
    current_band: null,
    band_level: 45000,
    resistance_level: 50000,
    support_level: 45000,
    pct_to_resistance: null,
    pct_to_support: null,
  };
  const live = { '200w_avg': 68695, realized_price: 49444 };
  const notes = (over: Partial<Parameters<typeof signalNotes>[0]> = {}) =>
    signalNotes({ latest: reading, levels: LEVELS, flagTotal: -2, live, now: new Date('2026-12-25T02:00:00Z'), ...over });

  it('has nothing to say on a normal day', () => {
    expect(notes()).toEqual([]);
  });

  it('flags a price that’s out of date, but not the wait for today’s', () => {
    const on = (now: string) => notes({ now: new Date(now) });
    expect(on('2026-12-25T18:00:00Z')).toEqual([]); // early on the 26th, before that morning's reading
    expect(on('2026-12-26T14:00:00Z')).toEqual(['This price is from 25 Dec. No reading has arrived since.']); // the 27th
  });

  it('flags a level its own average has left behind', () => {
    const levels = [level(45000, 9.2), level(58000, 6.5, '200W MA', '200w_avg'), level(83000, 2)];
    expect(notes({ levels })).toEqual([
      'The 200-week average is now $68,695, 18.4% above the $58,000 level named after it, so that level needs moving.',
    ]);
    // Exactly at the limit is still close enough
    const at = { ...live, '200w_avg': 100 + BTC_DRIFT_WARN_PCT };
    expect(signalNotes({ latest: { ...reading, price_usd: 50 }, levels: [level(100, 5, 'x', '200w_avg'), level(500, 1)], flagTotal: -2, live: at, now: new Date('2026-12-25T02:00:00Z') })).toEqual([]);
  });

  it('says when the flags have changed since, and what the next reading would score', () => {
    expect(notes({ flagTotal: -1.4 })).toEqual([
      'Flags have changed since this reading. They now add up to −1.4, so the next one at this price would score 7.8, Strong buy.',
    ]);
    expect(notes({ flagTotal: 2.6 })[0]).toBe(
      'Flags have changed since this reading. They now add up to +2.6, which counts as +2.0, so the next one at this price would score 10.0, Max buy.',
    );
    // More of the same past the limit changes nothing, so it's not worth saying
    expect(notes({ flagTotal: -3.1 })).toEqual([]);
  });

  it('says when the price no longer matters', () => {
    expect(notes({ levels: [level(40000, 3.2), level(83000, 2.6)] })).toEqual(['With the flags counting as −2.0, the signal is Sell at every price.']);
  });

  it('gives the cue to plan a selling side once the price is back above the average', () => {
    const [cue] = notes({ latest: { ...reading, price_usd: 70000 } });
    expect(cue).toMatch(/^Bitcoin is back above its 200-week average, \$68,695\. .*no plan for selling/);
  });

  it('claims nothing about the averages when Coin Metrics can’t be reached', () => {
    expect(notes({ live: null, latest: { ...reading, price_usd: 70000 } })).toEqual([]);
  });
});
