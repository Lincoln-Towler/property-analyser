// The words the site uses for where we are in the land cycle, shared by Home and
// the Cycle page.

import { andersonState, type AndersonState, type CyclePhase } from './scoring/anderson';
import { CYCLE_LENGTH, CYCLE_START_YEAR } from './scoring/config';
import { sentenceCase } from './format';
import type { Tone } from './theme';

/** The tracker counts its dates from 2008. Once that cycle's 18.6 years are up
 *  (2027), its phases need dates from the next one, or 2027 would show as part of
 *  "2008 to 2015". */
export function currentCycle(now: Date): AndersonState {
  const finished = Math.floor((now.getUTCFullYear() - CYCLE_START_YEAR) / CYCLE_LENGTH);
  return andersonState(now, CYCLE_START_YEAR + Math.round(finished * CYCLE_LENGTH));
}

/** The name people use for each phase, from the tracker's two labels. */
export function phaseLabel(phase: CyclePhase): string {
  return phase.name === "Winner's Curse" ? 'Winner’s curse' : phase.descriptor;
}

export function currentPhase(state: AndersonState): CyclePhase {
  return state.phases.find((p) => p.status === 'in_progress') ?? state.phases[state.phases.length - 1];
}

/** Red in the correction and plain in every other phase. A calendar can say when
 *  trouble is due, but it can't say that all is well, so it's never green. */
export const phaseTone = (phase: CyclePhase): Tone => (phase.descriptor === 'Correction' ? 'danger' : 'steel');

/** "Year 18", then the words beside it: "of 18.6, the correction". The first year
 *  of a cycle has no number worth reading. */
export function cycleYear(state: AndersonState): { year: string; rest: string } {
  const year = Math.floor(state.cyclePosition);
  const phase = `the ${phaseLabel(currentPhase(state)).toLowerCase()}`;
  return year < 1
    ? { year: 'A new cycle', rest: `from about ${state.cycleStart}, ${phase}` }
    : { year: `Year ${year}`, rest: `of ${state.cycleLength}, ${phase}` };
}

export function cycleTitle(state: AndersonState): string {
  const { year } = cycleYear(state);
  return year.startsWith('Year') ? `${year} of ${state.cycleLength}` : year;
}

export function cycleSentence(state: AndersonState): string {
  return `By Phillip Anderson’s land cycle, this is the ${phaseLabel(currentPhase(state)).toLowerCase()}, and the next cycle starts about ${state.cycleEndYear}.`;
}

/** How many years into a cycle the wave peaks. It's an illustration's number, not data. */
export const WAVE_TOP = 15.1;

/** The signs go by what has happened, and the calendar only by the date. So on
 *  1 January 2027 the calendar starts a new cycle whatever the signs say. */
export function calendarNote(state: AndersonState): string | null {
  const phase = currentPhase(state);
  if (phase.descriptor !== 'Recovery') return null;
  return `The calendar has moved on to ${phaseLabel(phase).toLowerCase()}, but these go by the figures, not the date.`;
}

/** What would show the next phase has begun, from the tracker's own list. */
const NEXT: Record<string, { title: string; text: string }> = {
  Correction: {
    title: 'What would mark the bottom',
    text: 'Prices steadying, the Reserve Bank turning to rate cuts, and easier credit for first-home buyers.',
  },
  Recovery: {
    title: 'What a recovery looks like',
    text: 'The first rate cuts, credit loosening, prices steadying early, and investors coming back.',
  },
  Slowdown: {
    title: 'What would mark the end of the slowdown',
    text: 'Clearance rates recovering, prices steadying after the dip, and government support for building.',
  },
  Boom: {
    title: 'What would mark the end of the boom',
    text: 'Rate rises starting, credit tightening, more homes being built, and repayments taking more of each pay packet.',
  },
  Peak: {
    title: 'What would mark the turn',
    text: 'Prices falling in the leading markets, credit tightening faster, unemployment ticking up, and more forced sales.',
  },
};

export function whatComesNext(state: AndersonState): { title: string; text: string } {
  return NEXT[currentPhase(state).descriptor] ?? NEXT.Correction;
}

/** 2024 and 2027 → '2024–27'. */
export const yearSpan = (from: number, to: number): string => `${from}–${String(to).slice(-2)}`;

/** A phase's calendar years: '2024–27'. */
export const phaseYears = (phase: CyclePhase): string => phase.calendarRange.replace(/-\d{2}/, '–');

/** A phase's notes as one line: "Explosive growth, credit expansion". */
export const phaseNotes = (phase: CyclePhase): string =>
  phase.bullets.map((b, i) => (i ? b[0].toLowerCase() + b.slice(1) : b).replace('/', ' or ')).join(', ');

const LIGHTS: Record<string, Tone> = { '🟢': 'go', '🟡': 'caution', '🔴': 'danger' };

/** The tracker's advice with its traffic lights as the site's own dots, and its
 *  capitals as plain sentences: "Keep a cash buffer: the exact bottom is only
 *  visible in hindsight." */
export function theoryAdvice(state: AndersonState): Array<{ tone: Tone; text: string }> {
  return state.recommendations.map((line) => {
    const [light, ...words] = line.split(' ');
    const text = words
      .join(' ')
      .replace(/\*\*(.+?)\*\*/, (_, loud: string) => loud.toLowerCase())
      .replace(' - ', ': ')
      .replace(/(\d{4})-\d{2}(\d{2})/g, '$1–$2')
      .replace(/(\d)-(\d)/g, '$1–$2');
    return { tone: LIGHTS[light] ?? 'steel', text: `${sentenceCase(text)}.` };
  });
}
