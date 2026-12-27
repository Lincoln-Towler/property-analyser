// Where the land cycle stands, in words: Home's card and the Cycle page.

import { describe, expect, it } from 'vitest';
import {
  calendarNote,
  currentCycle,
  currentPhase,
  cycleSentence,
  cycleTitle,
  cycleYear,
  phaseLabel,
  phaseNotes,
  phaseTone,
  phaseYears,
  theoryAdvice,
  whatComesNext,
  yearSpan,
} from '../src/lib/cycle-view';
import { andersonState } from '../src/lib/scoring/anderson';

const inYear = (year: number) => currentCycle(new Date(Date.UTC(year, 5, 15)));

/** A year from each of the five phases, in order. */
const PHASE_YEARS = [2010, 2016, 2019, 2023, 2026];

describe('where the cycle stands', () => {
  it('reads as year 18, the correction, in 2026', () => {
    const now = inYear(2026);
    expect(cycleYear(now)).toEqual({ year: 'Year 18', rest: 'of 18.6, the correction' });
    expect(cycleTitle(now)).toBe('Year 18 of 18.6');
    expect(cycleSentence(now)).toBe('By Phillip Anderson’s land cycle, this is the correction, and the next cycle starts about 2027.');
  });

  it('starts the next cycle in 2027, with its own dates rather than 2008’s', () => {
    const next = inYear(2027);
    expect(next.cycleStart).toBe(2027);
    expect(cycleTitle(next)).toBe('A new cycle');
    expect(cycleYear(next).rest).toBe('from about 2027, the recovery');
    expect(phaseYears(currentPhase(next))).toBe('2027–34');
    expect(cycleYear(inYear(2028)).year).toBe('Year 1');
  });

  it('colours only the correction, and never says by a colour that all is well', () => {
    const tone = (iso: string) => phaseTone(currentPhase(currentCycle(new Date(iso))));
    expect(tone('2026-12-31T12:00:00Z')).toBe('danger');
    for (const year of [2027, 2035, 2038, 2042]) expect(tone(`${year}-06-15T12:00:00Z`), String(year)).toBe('steel');
  });

  it('says so when the calendar has moved on and the signs haven’t', () => {
    const on = (iso: string) => calendarNote(currentCycle(new Date(iso)));
    expect(on('2026-12-31T12:00:00Z')).toBeNull();
    expect(on('2027-01-01T12:00:00Z')).toBe('The calendar has moved on to recovery, but these go by the figures, not the date.');
    expect(on('2036-06-15T12:00:00Z')).toBeNull();
  });

  it('always has a phase under way whose years include this one', () => {
    for (let year = 2008; year <= 2100; year++) {
      const phase = currentPhase(inYear(year));
      expect(phase.status, String(year)).toBe('in_progress');
      const [from, to] = phase.calendarRange.split('-').map(Number);
      expect(year, `${year} in ${phase.calendarRange}`).toBeGreaterThanOrEqual(from);
      expect(year, `${year} in ${phase.calendarRange}`).toBeLessThanOrEqual(to);
    }
  });
});

describe('the phases', () => {
  it('names each one in plain words, with its years', () => {
    const { phases } = inYear(2026);
    expect(phases.map(phaseLabel)).toEqual(['Recovery', 'Slowdown', 'Boom', 'Winner’s curse', 'Correction']);
    expect(phases.map(phaseYears)).toEqual(['2008–15', '2015–17', '2017–22', '2022–24', '2024–27']);
    expect(phases.map(phaseNotes).slice(1, 3)).toEqual(['Correction or recession, temporary pause', 'Explosive growth, credit expansion']);
    expect(yearSpan(2005, 2008)).toBe('2005–08');
  });

  it('says what would mark the next one, whichever is under way', () => {
    const titles = PHASE_YEARS.map((year) => whatComesNext(inYear(year)).title);
    expect(new Set(titles).size).toBe(5);
    expect(titles[4]).toBe('What would mark the bottom');
  });
});

describe('the theory’s advice', () => {
  it('turns the tracker’s shouting into sentences, with a dot for each light', () => {
    expect(theoryAdvice(inYear(2026))).toEqual([
      { tone: 'go', text: 'Best buying window: the model puts it at 2025–26, which is now.' },
      { tone: 'caution', text: 'Buy selectively once bottom signals confirm: stabilising prices, rate cuts, looser credit.' },
      { tone: 'caution', text: 'Keep a cash buffer: the exact bottom is only visible in hindsight.' },
      { tone: 'caution', text: 'Watch for stabilisation in vacancy rates and clearance rates.' },
    ]);
    expect(theoryAdvice(inYear(2024))[0]).toEqual({ tone: 'danger', text: 'Do not buy yet: crash phase in progress.' });
  });

  it('leaves no emoji, asterisks or capitals behind in any phase', () => {
    for (const year of PHASE_YEARS) {
      for (const { tone, text } of theoryAdvice(inYear(year))) {
        expect(['go', 'caution', 'danger'], `${year}: ${text}`).toContain(tone);
        expect(text).toMatch(/^[A-Z][^*\p{Extended_Pictographic}]+\.$/u);
        expect(text).not.toMatch(/[A-Z]{2}|\d-\d| - /);
      }
    }
  });

  it('does not say "do not buy" inside the predicted best-buying window', () => {
    const recs = andersonState(new Date(Date.UTC(2026, 10, 2))).recommendations.join(' ');
    expect(recs).not.toMatch(/DO NOT BUY/);
    expect(recs).toMatch(/BEST BUYING WINDOW/);
  });

  it('still says "do not buy" before the window opens', () => {
    const recs = andersonState(new Date(Date.UTC(2024, 5, 1))).recommendations.join(' ');
    expect(recs).toMatch(/DO NOT BUY/);
    expect(recs).not.toMatch(/🟢 \*\*HOLD CASH/);
  });
});
