// What the site writes: dates, money, statuses and the words for each threshold.
// The Bitcoin page's own logic is in btc-view.test.ts.

import { describe, it, expect } from 'vitest';
import {
  adelaideDay,
  countWord,
  fmtAdelaideTime,
  fmtDate,
  fmtDayMonth,
  fmtMonth,
  fmtMonthYear,
  fmtPriceCompact,
  fmtSigned,
  fmtUsd,
  isoToTs,
  sentenceCase,
  stripLeadingEmoji,
  tsToIso,
} from '../src/lib/format';
import { SIGNAL_BANDS, STATUS_META, bandDistances, crossingBands, paint, paintFill, scoreTone, signalBand, vars } from '../src/lib/theme';
import { signalForScore } from '../src/lib/scoring/engine';
import { INDICATORS_CONFIG } from '../src/lib/scoring/config';
import { classifyIndicator } from '../src/lib/scoring/commentary';
import {
  indicatorLabel,
  indicatorTargetText,
  indicatorWords,
  readingStatus,
  riskNotice,
  scoreDaysAgo,
  targetBand,
  warningLine,
} from '../src/lib/scoring/ui-helpers';
import { groupByPublisher, sourcePublisher } from '../src/lib/sources';
import { isCurrentTab } from '../src/lib/tabs';
import { BTC_USEFUL_LINKS, linkHost } from '../src/lib/useful-links';

describe('format', () => {
  it('formats ISO dates without time-zone drift', () => {
    expect(fmtDate('2026-11-01')).toBe('1 Nov 2026');
    expect(fmtDate(null)).toBe('—');
    expect(fmtMonth('2026-03-24')).toBe('Mar 2026');
    expect(fmtMonthYear('2026-03-24')).toBe("Mar '26");
    expect(tsToIso(isoToTs('2026-11-01'))).toBe('2026-11-01');
    // Adelaide time with its zone, in both daylight saving and standard time
    expect(fmtAdelaideTime('2026-11-02T19:31:10Z')).toBe('6:01 am ACDT, 3 Nov');
    expect(fmtAdelaideTime('2026-07-01T03:00:00Z')).toBe('12:30 pm ACST, 1 Jul');
    expect(fmtAdelaideTime(null)).toBe('—');
    expect(sentenceCase('SELL / TAKE PROFIT')).toBe('Sell / take profit');
    expect(sentenceCase('Moderate Buy')).toBe('Moderate buy');
  });

  it('shows a timestamp as the day it was in Adelaide', () => {
    // The morning's Bitcoin reading is stored at 7:31 pm UTC, on the day before
    expect(adelaideDay('2026-12-24T19:31:08.966504+00:00')).toBe('2026-12-25');
    expect(fmtDate('2026-08-01T19:31:08.966504+00:00')).toBe('2 Aug 2026');
    expect(fmtDate('2026-08-01T03:00:00Z')).toBe('1 Aug 2026');
    // The clocks change the cut-off: 1:30 pm UTC is midnight in summer, 11 pm in winter
    expect(adelaideDay('2026-12-24T13:30:00Z')).toBe('2026-12-25');
    expect(adelaideDay('2026-07-01T13:30:00Z')).toBe('2026-07-01');
    // A plain date is already a day, and anything else is left as it was
    expect(adelaideDay('2026-12-24')).toBe('2026-12-24');
    expect(adelaideDay('not a date')).toBe('not a date');
  });

  it('signs a change with a real minus, and leaves zero alone', () => {
    expect([1.3, -4.41, 0, -0.04].map((v) => fmtSigned(v))).toEqual(['+1.3', '−4.4', '0.0', '0.0']);
    expect(fmtSigned(-0.314, 2)).toBe('−0.31');
    expect(fmtUsd(77704.64)).toBe('$77,705');
    expect([0, 1, 12, 13].map(countWord)).toEqual(['no', 'one', 'twelve', '13']);
  });

  it('formats property prices compactly', () => {
    expect(fmtPriceCompact(1150000)).toBe('$1.15M');
    expect(fmtPriceCompact(1752000)).toBe('$1.75M');
    expect(fmtPriceCompact(1000000)).toBe('$1M');
    expect(fmtPriceCompact(1050000)).toBe('$1.05M');
    expect(fmtPriceCompact(955000)).toBe('$955K');
  });

  it('strips the engine emoji from signal strings', () => {
    expect(stripLeadingEmoji('🟡 Hold')).toBe('Hold');
    expect(stripLeadingEmoji('⚠️ Late Cycle (Year 18/18.6) - Exercise Caution')).toBe(
      'Late Cycle (Year 18/18.6) - Exercise Caution',
    );
    expect(stripLeadingEmoji('Hold')).toBe('Hold');
  });
});

describe('signal bands', () => {
  it('match the engine thresholds exactly', () => {
    for (const band of SIGNAL_BANDS) {
      for (const score of [band.from, (band.from + band.to) / 2, band.to - 0.01]) {
        expect(stripLeadingEmoji(signalForScore(score))).toBe(band.label);
        expect(signalBand(score).label).toBe(band.label);
      }
    }
  });
});

describe('targets and warnings', () => {
  it('names the mortgage stress line for the value it is drawn at', () => {
    const cfg = INDICATORS_CONFIG.mortgage_stress_rate;
    expect(warningLine(cfg)).toEqual({ value: 30, name: 'Warning', words: 'above 30%' });
    expect(targetBand(cfg)).toEqual([null, 25]);
    expect(indicatorTargetText(cfg)).toBe('under 25%');
  });

  it('works them out from the config, whichever way is good', () => {
    expect(targetBand(INDICATORS_CONFIG.auction_clearance_rate)).toEqual([65, null]);
    expect(indicatorTargetText(INDICATORS_CONFIG.auction_clearance_rate)).toBe('65% or more');
    expect(warningLine(INDICATORS_CONFIG.auction_clearance_rate)).toEqual({ value: 55, name: 'Weak', words: 'below 55%' });
    expect(targetBand(INDICATORS_CONFIG.credit_growth)).toEqual([0.3, 0.8]);
    expect(warningLine(INDICATORS_CONFIG.building_approvals)).toEqual({ value: 180000, name: 'Deficit', words: 'below 180,000' });
    expect(targetBand(INDICATORS_CONFIG.interest_rate)).toEqual([2.5, 4]);
    expect(indicatorTargetText(INDICATORS_CONFIG.interest_rate)).toBe('2.5–4%');
  });

  it('shades a band for every indicator that states a target', () => {
    for (const cfg of Object.values(INDICATORS_CONFIG)) {
      expect(targetBand(cfg) !== null).toBe(indicatorTargetText(cfg) !== null);
    }
  });
});

describe('a reading’s status', () => {
  // Every page uses this one rule, and it's the engine's own, so none can disagree
  it('is the engine’s verdict on every indicator, at any value', () => {
    const kinds = { bullish: 'success', neutral: 'warning', bearish: 'danger' } as const;
    for (const [key, cfg] of Object.entries(INDICATORS_CONFIG)) {
      const near = [targetBand(cfg)?.[0], targetBand(cfg)?.[1], warningLine(cfg)?.value].filter((v): v is number => v != null);
      for (const at of near) {
        for (const value of [at * 0.5, at * 0.99, at, at * 1.01, at * 1.5]) {
          const status = readingStatus(value, cfg);
          expect(status.kind, `${key} at ${value}`).toBe(kinds[classifyIndicator(value, cfg)[0]]);
          expect(status.tone).toBe(STATUS_META[status.kind].tone);
        }
      }
    }
  });

  it('says where the reading stands in words', () => {
    const says = (key: string, value: number) => readingStatus(value, INDICATORS_CONFIG[key]).label;
    expect(says('rental_vacancy_rate', 1.4)).toBe('On target');
    expect(says('household_debt_gdp', 113.4)).toBe('Past warning');
    expect(says('interest_rate', 4.6)).toBe('Watch');
  });

  it('only says "past warning" once the reading is past the line that’s drawn', () => {
    for (const [key, cfg] of Object.entries(INDICATORS_CONFIG)) {
      const warn = warningLine(cfg);
      if (!warn) continue;
      for (const nudge of [-0.2, -0.01, 0, 0.01, 0.2]) {
        const value = warn.value * (1 + nudge);
        const { label } = readingStatus(value, cfg);
        const past = cfg.impact === 'inverse' ? value > warn.value : value < warn.value;
        if (label === 'Past warning') expect(past, `${key} at ${value}`).toBe(true);
        if (label === 'Below target') expect(past, `${key} at ${value}`).toBe(false);
      }
    }
  });
});

describe('source publishers', () => {
  it('rolls free-text labels up to the publisher', () => {
    expect(sourcePublisher('history')).toBe('n8n feed');
    expect(sourcePublisher('Roy Morgan Mortgage Stress Jun 2026')).toBe('Roy Morgan');
    expect(sourcePublisher('Cotality final, combined capitals wk ending 9 Aug 2026')).toBe('Cotality');
    expect(sourcePublisher('BIS via Trading Economics Q3 2025')).toBe('BIS');
    expect(sourcePublisher('ABS Labour Force Jul 2026 (SA)')).toBe('ABS');
    expect(sourcePublisher('Mayfield Analytics Oct 2026')).toBe('Mayfield Analytics');
  });

  it('sums counts per publisher', () => {
    expect(
      groupByPublisher({
        'Roy Morgan Mortgage Stress Jun 2026': 1,
        'Roy Morgan Mortgage Stress Jul 2026': 1,
        RBA: 1,
        history: 3,
      }),
    ).toEqual([
      ['n8n feed', 3],
      ['Roy Morgan', 2],
      ['RBA', 1],
    ]);
  });
});

describe('display wording', () => {
  it('names indicators in plain sentence case', () => {
    expect(indicatorLabel('interest_rate')).toBe('Cash rate');
    expect(indicatorLabel('some_new_thing')).toBe('Some new thing');
    // And inside a sentence
    expect(indicatorWords('interest_rate')).toBe('the cash rate');
    expect(indicatorWords('mortgage_stress_rate')).toBe('mortgage stress');
  });

  it('turns engine warnings into calm text with the right status', () => {
    expect(riskNotice('⚠️ PERFECT STORM: High debt + High rates + High stress')).toEqual({
      status: 'danger',
      text: 'Perfect storm: high debt + high rates + high stress',
    });
    expect(riskNotice('✨ OPPORTUNITY: Severe supply shortage + Strong demand').status).toBe('success');
    expect(riskNotice('⚠️ OVERSUPPLY: High vacancy + Excessive building').status).toBe('warning');
  });
});

describe('market meter', () => {
  it('measures the distance to the bands either side', () => {
    const near = bandDistances(41.04);
    expect(near.below?.label).toBe('Caution');
    expect(near.below?.distance).toBeCloseTo(1.04, 5);
    expect(near.above?.label).toBe('Moderate Buy');
    expect(near.above?.distance).toBeCloseTo(8.96, 5);
  });

  it('has no band below Wait or above Strong buy', () => {
    expect(bandDistances(12).below).toBeNull();
    expect(bandDistances(12).above).toEqual({ label: 'Caution', distance: 18, at: 30 });
    expect(bandDistances(100).above).toBeNull();
    expect(bandDistances(100).below).toEqual({ label: 'Buy', distance: 25, at: 75 });
  });

  it('starts the trail at the newest snapshot at least 30 days old', () => {
    const rows = [
      { score_date: '2026-11-17', final_score: 41.04 },
      { score_date: '2026-10-19', final_score: 43.02 },
      { score_date: '2026-10-18', final_score: 43.1 },
      { score_date: '2026-10-17', final_score: 44 },
    ];
    // 17 Nov minus 30 days is 18 Oct; 19 Oct is too recent.
    expect(scoreDaysAgo(rows)).toEqual({ score: 43.1, date: '2026-10-18' });
  });

  it('has no trail when the history is shorter than 30 days', () => {
    expect(scoreDaysAgo([{ score_date: '2026-11-17', final_score: 41 }])).toBeNull();
    expect(scoreDaysAgo([])).toBeNull();
  });

  it('writes short dates without the year', () => {
    expect(fmtDayMonth('2026-10-18')).toBe('18 Oct');
    expect(fmtDayMonth(null)).toBe('—');
  });
});

describe('colours', () => {
  it('come from the tokens, never as values of their own', () => {
    expect(paint('buy')).toBe('var(--color-buy)');
    expect(paintFill('danger')).toBe('var(--color-danger-fill)');
    expect(paintFill('go')).toBe('var(--color-go)');
    expect(vars({ c: 'red', p: 0, gone: null })).toEqual({ '--c': 'red', '--p': 0 });
  });

  it('start green higher for a location, whose score begins at 50', () => {
    expect([39, 40, 59, 60].map((v) => scoreTone(v))).toEqual(['danger', 'caution', 'caution', 'go']);
    expect([60, 70].map((v) => scoreTone(v, 70))).toEqual(['caution', 'go']);
  });

  it('turn a line red only past the value that matters', () => {
    expect(crossingBands({ at: 0, side: 'below' }).map((b) => b.tone)).toEqual(['danger', 'steel']); // a yield curve
    expect(crossingBands({ at: 0.5, side: 'above' }).map((b) => b.tone)).toEqual(['steel', 'danger']); // the Sahm rule
  });
});

describe('the tab bar', () => {
  const lit = (path: string) => ['/', '/locations', '/cycle', '/btc'].filter((href) => isCurrentTab(href, path));

  it('lights one tab on every page', () => {
    expect(['/', '/locations', '/locations/wodonga-vic', '/cycle', '/btc'].map(lit)).toEqual([['/'], ['/locations'], ['/locations'], ['/cycle'], ['/btc']]);
    expect(lit('/no-such-page')).toEqual([]);
  });

  it('lights Home under the name Vercel gives it when it rebuilds the page', () => {
    // If the server and the browser disagree here, the page is thrown away and redrawn on every visit
    expect(lit('/index')).toEqual(['/']);
  });
});

describe('useful links', () => {
  it('only links out to https addresses, each once, with a name', () => {
    for (const link of BTC_USEFUL_LINKS) {
      expect(link.name.trim(), link.href).not.toBe('');
      expect(new URL(link.href).protocol, link.name).toBe('https:');
    }
    expect(new Set(BTC_USEFUL_LINKS.map((l) => l.href)).size).toBe(BTC_USEFUL_LINKS.length);
  });

  it('shows the site a link goes to without the www', () => {
    expect(linkHost('https://www.blockchaincenter.net/bitcoin-rainbow-chart/')).toBe('blockchaincenter.net');
    expect(linkHost('https://studio.glassnode.com/charts')).toBe('studio.glassnode.com');
  });
});
