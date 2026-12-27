// When a late-cycle sign counts as showing. There's one plain rule for each kind of
// figure, and it looks only at the readings up to a given day, so any month can be
// judged the way today is. That's what makes "a year ago, one was showing" and "has
// it been this high before?" fair questions.
//
// The lines are this site's own, picked in December 2026 to be simple and the same
// for every cycle. They aren't Anderson's or Patel's, and the page says so.
//
// Display only: nothing here reaches the market score.

import { PAST_PEAKS } from './cycle-signs';
import type { DatedValue } from './location-facts';

export const LINES = {
  /** Prices and building work: % below their highest in ten years. */
  price: { years: 10, showing: 20, partly: 10, recovered: 20 },
  /** Loans: points of yearly growth below their highest in two years. */
  loans: { years: 2, showing: 1, partly: 0.5, recovered: 1 },
  /** Short-term interest rates: points above a year earlier. */
  rates: { showing: 1, partly: 0.5 },
  /** Yield curves: below zero, or within this many points of it. */
  curve: { years: 2, showing: 0, partly: 0.25 },
  /** The value of all land: down on a year earlier, or up by less than this %. */
  land: { showing: 0, partly: 2 },
  /** Unemployment, by the Sahm rule: points above its lowest in a year. */
  jobs: { showing: 0.5, partly: 0.25 },
} as const;

export type Kind = keyof typeof LINES;
export type SignState = 'showing' | 'partly' | 'not';

/** A sign judged at one of its readings. */
export interface Judged {
  state: SignState;
  /** Where the move being judged began: the high it fell from, or a year earlier. */
  from: DatedValue;
  /** The size of the move, rounded the way the page writes it. What's shown is what's
   *  judged, so the page never says "down 20%" beside a light that disagrees. */
  by: number;
  /** Its lowest point since then, once it has climbed well off it. */
  low: DatedValue | null;
}

const round = (v: number, digits: number) => Number(v.toFixed(digits));
const yearsBefore = (iso: string, years: number) => `${Number(iso.slice(0, 4)) - years}${iso.slice(4)}`;
const grade = (showing: boolean, partly: boolean): SignState => (showing ? 'showing' : partly ? 'partly' : 'not');

/** The highest reading in the years up to this one. A high reached twice counts from the
 *  later: growth that sat at 7.5% from April to July turned down in July. */
function highest(rows: readonly DatedValue[], at: number, years: number): number {
  const from = yearsBefore(rows[at].date, years);
  let high = at;
  for (let i = at - 1; i >= 0 && rows[i].date >= from; i--) if (rows[i].value > rows[high].value) high = i;
  return high;
}

/** Below a recent high: prices and building in percent, loan growth in points. One that
 *  has climbed well off its low since counts only partly, however far below it still is. */
function belowHigh(line: typeof LINES.price | typeof LINES.loans, percent: boolean) {
  return (rows: readonly DatedValue[], at: number): Judged => {
    const high = highest(rows, at, line.years);
    let low = high;
    for (let i = high; i <= at; i++) if (rows[i].value < rows[low].value) low = i;
    const [top, now, floor] = [rows[high].value, rows[at].value, rows[low].value];
    const by = percent ? round((1 - now / top) * 100, 0) : round(top - now, 1);
    const recovering = (percent ? round((now / floor - 1) * 100, 0) : round(now - floor, 1)) >= line.recovered;
    return { state: grade(by >= line.showing && !recovering, by >= line.partly), from: rows[high], by, low: recovering ? rows[low] : null };
  };
}

const JUDGES: Record<Kind, (rows: readonly DatedValue[], at: number) => Judged | null> = {
  price: belowHigh(LINES.price, true),
  loans: belowHigh(LINES.loans, false),
  rates(rows, at) {
    const from = rows.slice(0, at).findLast((p) => p.date <= yearsBefore(rows[at].date, 1));
    if (!from) return null;
    const by = round(rows[at].value - from.value, 2);
    return { state: grade(by >= LINES.rates.showing, by >= LINES.rates.partly), from, by, low: null };
  },
  curve(rows, at) {
    const by = rows[at].value;
    return { state: grade(by < LINES.curve.showing, by < LINES.curve.partly), from: rows[highest(rows, at, LINES.curve.years)], by, low: null };
  },
  land(rows, at) {
    const from = rows[at - 1];
    if (!from) return null;
    const by = round((rows[at].value / from.value - 1) * 100, 1);
    return { state: grade(by < LINES.land.showing, by < LINES.land.partly), from, by, low: null };
  },
  jobs(rows, at) {
    const by = rows[at].value;
    return { state: grade(by >= LINES.jobs.showing, by >= LINES.jobs.partly), from: rows[at], by, low: null };
  },
};

/** How a sign stood at one of its readings: the latest, unless told otherwise. */
export function judge(kind: Kind, rows: readonly DatedValue[], at = rows.length - 1): Judged | null {
  return rows[at] ? JUDGES[kind](rows, at) : null;
}

// ---------- month by month ----------

export interface Tally {
  /** The 1st of the month. */
  date: string;
  showing: number;
  partly: number;
  /** How many could be judged that month. Some figures start later than others. */
  of: number;
}

/** A sign isn't judged on its first two years, when even a high is only a first look. */
const WARM_UP = 2;
/** The count starts once this share of the signs can be judged. */
const ENOUGH = 0.7;

/** How many signs were showing in each month, judged by the figures up to then. A sign
 *  keeps its last reading until the next, because some come out quarterly or yearly. */
export function tallies(signs: ReadonlyArray<{ kind: Kind; rows: readonly DatedValue[] }>): Tally[] {
  const known = signs.filter((s) => s.rows.length > 1);
  if (!known.length) return [];
  const month = (iso: string) => iso.slice(0, 7);
  const ends = known.map((s) => month(s.rows[s.rows.length - 1].date)).sort();
  const starts = known.map((s) => month(s.rows[0].date)).sort();

  const graded = known.map(({ kind, rows }) => {
    const from = yearsBefore(rows[0].date, -WARM_UP);
    return rows.map((p, i) => ({ month: month(p.date), state: p.date < from ? null : (judge(kind, rows, i)?.state ?? null) }));
  });
  const next = graded.map(() => 0);
  const out: Tally[] = [];
  for (let m = starts[0]; m <= ends[ends.length - 1]; ) {
    const states = graded.map((g, k) => {
      while (next[k] < g.length && g[next[k]].month <= m) next[k]++;
      return g[next[k] - 1]?.state ?? null;
    });
    const count = (state: SignState) => states.filter((s) => s === state).length;
    const of = states.filter(Boolean).length;
    if (out.length || of >= known.length * ENOUGH) out.push({ date: `${m}-01`, showing: count('showing'), partly: count('partly'), of });
    const [y, mm] = m.split('-').map(Number);
    m = mm === 12 ? `${y + 1}-01` : `${y}-${String(mm + 1).padStart(2, '0')}`;
  }
  return out;
}

/** The share of the signs that were showing, 0 to 1. Fairer than the count over a long
 *  stretch, because fewer signs could be judged in 1990. */
export const share = (t: Tally): number => (t.of ? t.showing / t.of : 0);

/** A stretch of months when at least as many were showing as now. */
export interface Stretch {
  from: string;
  to: string;
  /** Its highest month. */
  top: Tally;
  /** Where in a land cycle it came: around the end of one, around the slowdown in the
   *  middle, or neither. */
  at: 'end' | 'middle' | 'neither';
}

/** The mid-cycle slowdowns since the count starts, as Anderson dates them (the
 *  research note, source 2). */
const MIDDLES = ['2001', '2020'];

/** Months this far apart or closer are one stretch. */
const JOIN = 12;
/** The end of a cycle runs on for this many years after its peak. */
const AFTER_PEAK = 2;

const monthNumber = (iso: string) => Number(iso.slice(0, 4)) * 12 + Number(iso.slice(5, 7));

/** The peaks this count reaches back to. */
export const peaksCovered = (all: readonly Tally[]) => PAST_PEAKS.filter((p) => all.length > 0 && p.from >= all[0].date);

/** Every earlier time the share showing was at least what it is now. */
export function timesAsHigh(all: readonly Tally[]): Stretch[] {
  const now = all[all.length - 1];
  if (!now) return [];
  const runs: Array<Omit<Stretch, 'at'>> = [];
  for (const t of all) {
    if (share(t) < share(now) - 1e-9) continue;
    const run = runs[runs.length - 1];
    if (run && monthNumber(t.date) - monthNumber(run.to) <= JOIN) {
      run.to = t.date;
      if (share(t) > share(run.top)) run.top = t;
    } else {
      runs.push({ from: t.date, to: t.date, top: t });
    }
  }
  return runs.filter((r) => r.to !== now.date).map((r) => ({ ...r, at: placeOf(r) }));
}

function placeOf(r: { from: string; to: string }): Stretch['at'] {
  if (PAST_PEAKS.some((p) => r.from <= yearsBefore(p.to, -AFTER_PEAK) && r.to >= p.from)) return 'end';
  return MIDDLES.some((y) => r.from.slice(0, 4) <= y && r.to.slice(0, 4) >= y) ? 'middle' : 'neither';
}
