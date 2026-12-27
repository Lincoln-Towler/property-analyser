// Geometry for the site's own charts (components/charts). Everything comes out in
// percent of the drawing area, so a chart can be drawn on the server, fits any
// width and never shifts the page while it loads. Pure functions, tested in
// tests/chart.test.ts.

import { isoToTs, tsToIso } from './format';

const DAY = 86_400_000;
const YEAR = 365.25;

/** One reading: days since 1 January 1970, then its value. Two short numbers
 *  instead of a dated object keeps the pages small. */
export type Point = readonly [day: number, value: number];

export const dayOf = (iso: string): number => Math.round(isoToTs(iso) / DAY);
export const isoOfDay = (day: number): string => tsToIso(day * DAY);

export function toPoints(rows: Array<{ date: string; value: number }>): Point[] {
  return rows.map((r) => [dayOf(r.date), r.value] as const);
}

/** A line from a given day on, cut where it crosses that day, so lines that share a
 *  timeline all start at its edge. */
export function lineFrom(points: readonly Point[], day: number): Point[] {
  const i = points.findIndex(([d]) => d >= day);
  if (i < 1) return i ? [] : [...points];
  const [[d0, v0], [d1, v1]] = [points[i - 1], points[i]];
  return d1 === day ? points.slice(i) : [[day, v0 + ((v1 - v0) * (day - d0)) / (d1 - d0)], ...points.slice(i)];
}

export const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, v));
const round2 = (n: number): number => Math.round(n * 100) / 100;

/** A scale for some points: where a day and a value sit, in percent. y runs down
 *  from the top, as it does on screen. */
export interface Frame {
  from: number;
  to: number;
  /** The scale's ends, in the value's own units. */
  low: number;
  high: number;
  x(day: number): number;
  y(value: number): number;
}

export function frame(
  series: ReadonlyArray<readonly Point[]>,
  { include = [], pad = 0.06, log = false, days }: { include?: readonly number[]; pad?: number; log?: boolean; days?: readonly [from: number, to: number] } = {},
): Frame {
  const on = log ? Math.log10 : (v: number) => v;
  const off = log ? (v: number) => 10 ** v : (v: number) => v;
  // Its own first and last day, unless it shares a timeline with other graphs.
  let [from, to] = days ?? [Infinity, -Infinity];
  let a = Infinity;
  let b = -Infinity;
  const reach = (v: number) => {
    a = Math.min(a, on(v));
    b = Math.max(b, on(v));
  };
  for (const points of series) {
    for (const [day, value] of points) {
      if (!days) [from, to] = [Math.min(from, day), Math.max(to, day)];
      reach(value);
    }
  }
  include.forEach(reach);
  const room = (b - a || Math.abs(b) * 0.05 || 1) * pad;
  a -= room;
  b += room;
  return {
    from,
    to,
    low: off(a),
    high: off(b),
    x: (day) => round2(((day - from) / (to - from || 1)) * 100),
    y: (value) => round2(clamp(100 - ((on(value) - a) / (b - a)) * 100, 0, 100)),
  };
}

/** An SVG path through the points: straight between readings, or held flat until
 *  the next one for something that changes in steps, like the cash rate. */
export function linePath(points: readonly Point[], f: Frame, step = false): string {
  return points
    .map(([day, value], i) => {
      const x = f.x(day);
      const y = f.y(value);
      if (!i) return `M${x} ${y}`;
      return step ? `H${x}V${y}` : `L${x} ${y}`;
    })
    .join('');
}

/** The same path closed down (or up) to a level, for shading. */
export function areaPath(points: readonly Point[], f: Frame, toY: number, step = false): string {
  return points.length ? `${linePath(points, f, step)}V${toY}H${f.x(points[0][0])}Z` : '';
}

export type Range = readonly [number | null, number | null];

/** The edge of the target the line is measured from: the top of "under 2%", the
 *  bottom of "240,000 or more". A target with both ends uses the one the latest
 *  reading is past. */
export function gapEdge(zone: Range, latest: number): { at: number; side: 'above' | 'below' } | null {
  const [lo, hi] = zone;
  if (hi !== null && (lo === null || latest > hi)) return { at: hi, side: 'above' };
  return lo !== null ? { at: lo, side: 'below' } : null;
}

/** Round steps inside a range, at most about `count` of them. */
export function niceTicks(low: number, high: number, count = 4): number[] {
  if (!(high > low)) return [low];
  const unit = 10 ** Math.floor(Math.log10((high - low) / count));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * unit).find((s) => (high - low) / s <= count + 0.4) ?? 10 * unit;
  const ticks: number[] = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + 1e-9 * step; i++) ticks.push(Number((i * step).toPrecision(12)));
  return ticks;
}

/** Round values for a log scale: 1, 2 and 5 times each power of ten in range, or
 *  fewer steps when that many would crowd the axis. */
export function logTicks(low: number, high: number): number[] {
  const rungs = (steps: number[]) => {
    const all: number[] = [];
    for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++) {
      for (const m of steps) all.push(Number((m * 10 ** e).toPrecision(12)));
    }
    return all.filter((v) => v >= low && v <= high);
  };
  const [fine, middling, coarse] = [[1, 2, 5], [1, 3], [1]].map(rungs);
  return fine.length < 7 ? fine : middling.length < 7 ? middling : coarse;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export interface DateTick {
  day: number;
  label: string;
}

/** Dates along the bottom, on the first of a month or year, as many as fit in
 *  `width` pixels. A month that starts a year shows the year instead. */
export function dateTicks(from: number, to: number, width: number): DateTick[] {
  const span = (to - from) / YEAR;
  const most = Math.max(2, Math.floor(width / (width < 420 ? 56 : 74)));
  const first = new Date(from * DAY).getUTCFullYear();
  const last = new Date(to * DAY).getUTCFullYear();
  const ticks: DateTick[] = [];
  const add = (year: number, month: number, label: string) => {
    const day = Date.UTC(year, month, 1) / DAY;
    if (day >= from && day <= to) ticks.push({ day, label });
  };
  if (span > 2.4) {
    const step = [1, 2, 5, 10, 20].find((s) => span / s <= most) ?? 20;
    for (let y = Math.ceil(first / step) * step; y <= last; y += step) add(y, 0, String(y));
  } else {
    const step = [1, 2, 3, 4, 6].find((s) => (span * 12) / s <= most) ?? 6;
    for (let m = first * 12; m <= last * 12 + 11; m += step) {
      add(Math.floor(m / 12), m % 12, m % 12 ? MONTHS[m % 12] : String(m / 12));
    }
  }
  return ticks;
}

/** The index of the reading closest to a day. */
export function nearest(points: readonly Point[], day: number): number {
  let lo = 0;
  let hi = points.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (points[mid][0] < day) lo = mid;
    else hi = mid;
  }
  return day - points[lo][0] < points[hi][0] - day ? lo : hi;
}

/** Which line runs closest to a spot, given in percent like everything else. Closeness
 *  is measured in pixels, because on a phone two lines can be one pixel apart. The one
 *  that's lit stays lit until another is clearly closer, so the light doesn't flicker
 *  between two that run side by side. */
export function nearestLine(
  lines: ReadonlyArray<readonly Point[]>,
  f: Frame,
  spot: { x: number; y: number },
  size: { width: number; height: number },
  lit = -1,
): number {
  const across = size.width / 100;
  const down = size.height / 100;
  // From the spot to each stretch of the line between two readings.
  const gaps = lines.map((points) => {
    let least = Infinity;
    for (let i = 1; i < points.length; i++) {
      const ax = (f.x(points[i - 1][0]) - spot.x) * across;
      const ay = (f.y(points[i - 1][1]) - spot.y) * down;
      const dx = (f.x(points[i][0]) - spot.x) * across - ax;
      const dy = (f.y(points[i][1]) - spot.y) * down - ay;
      const along = clamp(-(ax * dx + ay * dy) / (dx * dx + dy * dy || 1), 0, 1);
      least = Math.min(least, Math.hypot(ax + along * dx, ay + along * dy));
    }
    return least;
  });
  const closest = gaps.indexOf(Math.min(...gaps));
  return lit >= 0 && gaps[closest] >= gaps[lit] * 0.75 ? lit : closest;
}

/** The next line above or below this one on a given day, for the arrow keys. The top and
 *  bottom ones stay where they are. */
export function lineBeside(lines: ReadonlyArray<readonly Point[]>, lit: number, day: number, up: boolean): number {
  const order = lines
    .flatMap((points, line) => (points.length ? [{ line, value: points[nearest(points, day)][1] }] : []))
    .sort((a, b) => a.value - b.value || a.line - b.line);
  return order[order.findIndex(({ line }) => line === lit) + (up ? 1 : -1)]?.line ?? lit;
}

export type Side = 'left' | 'middle' | 'right';

/** A spot a label could take: a height in percent, nudged by a few pixels. */
export interface Spot {
  at: number;
  nudge: number;
}

export interface Placed extends Spot {
  side: Side;
  /** The label's own line, in percent, for the next label to keep clear of. */
  box: ReadonlyArray<readonly [x: number, y: number]>;
}

type Trace = ReadonlyArray<readonly [x: number, y: number]>;

/** Where a label has the most room: of these heights, at the left, middle or
 *  right, the spot furthest from everything already drawn. Worked out for a phone,
 *  where space is tightest. A wider graph only gives the same spot more room. */
export function placeLabel(
  text: string,
  spots: readonly Spot[],
  drawn: readonly Trace[],
  { width = 250, height = 186 }: { width?: number; height?: number } = {},
): Placed {
  const w = text.length * 6.7;
  const traces = drawn.map((t) => t.map(([x, y]) => [(x / 100) * width, (y / 100) * height] as const));
  const starts: Array<{ side: Side; x: number; cost: number }> = [
    { side: 'left', x: 10, cost: 0 },
    { side: 'right', x: width - 2 - w, cost: 2 },
    { side: 'middle', x: (width - w) / 2, cost: 4 },
  ];
  let best: Placed | null = null;
  let bestScore = -Infinity;
  for (const spot of spots) {
    const y = (spot.at / 100) * height + spot.nudge;
    for (const { side, x, cost } of starts) {
      let gap = 99;
      for (const trace of traces) {
        for (let i = 0; i < trace.length; i++) {
          const [ax, ay] = trace[i];
          const [bx, by] = trace[i + 1] ?? trace[i];
          // The readings themselves, and points along the line between them.
          for (const k of [0, 0.25, 0.5, 0.75]) {
            const at = ax + (bx - ax) * k;
            if (at >= x - 8 && at <= x + w + 8) gap = Math.min(gap, Math.abs(ay + (by - ay) * k - y));
          }
        }
      }
      const score = Math.min(gap, 26) - cost;
      if (score > bestScore) {
        bestScore = score;
        const level = (y / height) * 100;
        best = { ...spot, side, box: [[(x / width) * 100, level], [((x + w) / width) * 100, level]] };
      }
    }
  }
  return best ?? { at: 0, nudge: 0, side: 'left', box: [] };
}
