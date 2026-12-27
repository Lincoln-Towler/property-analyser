// The geometry behind the site's own charts (lib/chart.ts), and the colours a line
// takes on (components/charts/BandedLine.tsx).

import { describe, expect, it } from 'vitest';
import {
  areaPath,
  dateTicks,
  dayOf,
  frame,
  gapEdge,
  isoOfDay,
  lineBeside,
  lineFrom,
  linePath,
  logTicks,
  nearest,
  nearestLine,
  niceTicks,
  placeLabel,
  toPoints,
  type Point,
} from '../src/lib/chart';
import { showDate, showValue } from '../src/lib/formats';

const day = dayOf;

describe('days', () => {
  it('counts whole days, there and back, on either side of daylight saving', () => {
    expect(day('1970-01-01')).toBe(0);
    for (const iso of ['1960-01-01', '2026-04-05', '2026-10-04', '2026-12-25']) expect(isoOfDay(day(iso))).toBe(iso);
    expect(toPoints([{ date: '1970-01-02', value: 3 }])).toEqual([[1, 3]]);
  });
});

describe('frame', () => {
  const points: Point[] = [
    [0, 10],
    [10, 20],
  ];

  it('puts the first day at the left, the last at the right, and more at the top', () => {
    const f = frame([points], { pad: 0 });
    expect([f.x(0), f.x(5), f.x(10)]).toEqual([0, 50, 100]);
    expect([f.y(20), f.y(15), f.y(10)]).toEqual([0, 50, 100]);
  });

  it('can share a timeline with other graphs', () => {
    const f = frame([points], { days: [-10, 30], pad: 0 });
    expect([f.from, f.to]).toEqual([-10, 30]);
    expect([f.x(0), f.x(10), f.x(30)]).toEqual([25, 50, 100]);
  });

  it('makes room for a target the readings never reach', () => {
    const f = frame([points], { include: [40], pad: 0 });
    expect([f.low, f.high]).toEqual([10, 40]);
    expect(f.y(40)).toBe(0);
  });

  it('keeps anything outside it on the edge', () => {
    const f = frame([points], { pad: 0 });
    expect([f.y(-100), f.y(900)]).toEqual([100, 0]);
  });

  it('makes equal steps of equal percentages on a log scale', () => {
    const f = frame([[[0, 1], [1, 100]]], { log: true, pad: 0 });
    expect([f.y(1), f.y(10), f.y(100)]).toEqual([100, 50, 0]);
    expect(f.high).toBeCloseTo(100, 6);
  });

  it('still draws a line that never moves, or has one reading', () => {
    const flat = frame([[[0, 5], [10, 5]]]);
    expect(flat.y(5)).toBe(50);
    expect(Number.isFinite(frame([[[3, 0]]]).y(0))).toBe(true);
  });
});

describe('paths', () => {
  const points: Point[] = [
    [0, 0],
    [5, 10],
    [10, 5],
  ];
  const f = frame([points], { pad: 0 });

  it('runs straight between readings, without rounding them off', () => {
    expect(linePath(points, f)).toBe('M0 100L50 0L100 50');
  });

  it('holds a value until the next change for something that moves in steps', () => {
    expect(linePath(points, f, true)).toBe('M0 100H50V0H100V50');
  });

  it('closes the shading down to a level', () => {
    expect(areaPath(points, f, 100)).toBe('M0 100L50 0L100 50V100H0Z');
    expect(areaPath([], f, 100)).toBe('');
  });
});

describe('gapEdge', () => {
  it('measures from the edge of the target the reading is past', () => {
    expect(gapEdge([null, 2], 1.4)).toEqual({ at: 2, side: 'above' }); // under 2%
    expect(gapEdge([240000, null], 206821)).toEqual({ at: 240000, side: 'below' }); // 240,000 or more
    expect(gapEdge([2.5, 4], 4.6)).toEqual({ at: 4, side: 'above' });
    expect(gapEdge([2.5, 4], 1)).toEqual({ at: 2.5, side: 'below' });
    expect(gapEdge([null, null], 1)).toBeNull();
  });
});

describe('ticks', () => {
  it('steps by round numbers, and stays inside the range', () => {
    expect(niceTicks(113.4, 121, 4)).toEqual([114, 116, 118, 120]);
    expect(niceTicks(1.04, 2.1, 4)).toEqual([1.25, 1.5, 1.75, 2]);
    expect(niceTicks(-1.2, 3.1, 4)).toEqual([-1, 0, 1, 2, 3]);
    expect(niceTicks(5, 5)).toEqual([5]);
  });

  it('never leaves a graph with fewer than two steps, or a crowd of them', () => {
    for (const [low, high] of [[0, 1], [0.3, 0.8], [37, 52], [180000, 252000], [0.02, 0.09], [1, 9999]]) {
      const ticks = niceTicks(low, high, 4);
      expect(ticks.length, `${low}–${high}`).toBeGreaterThanOrEqual(2);
      expect(ticks.length, `${low}–${high}`).toBeLessThanOrEqual(5);
      expect(ticks.every((t) => t >= low && t <= high)).toBe(true);
    }
  });

  it('steps 1, 2, 5 on a log scale, and thins out over many powers of ten', () => {
    expect(logTicks(700, 14600)).toEqual([1000, 2000, 5000, 10000]); // copper
    expect(logTicks(35, 5020)).toEqual([100, 300, 1000, 3000]); // gold: seven steps of 1, 2, 5 would crowd it
    expect(logTicks(0.9, 95)).toEqual([1, 2, 5, 10, 20, 50]); // oil
    expect(logTicks(1, 1e7).every((t) => Number.isInteger(Math.log10(t)))).toBe(true);
  });

  it('puts dates on the first of a month, and shows a year where one starts', () => {
    const ticks = dateTicks(day('2026-02-21'), day('2027-02-01'), 340);
    expect(ticks.length).toBeGreaterThanOrEqual(2);
    expect(ticks.length).toBeLessThanOrEqual(6);
    for (const t of ticks) expect(isoOfDay(t.day)).toMatch(/-01$/);
    expect(ticks.find((t) => isoOfDay(t.day) === '2027-01-01')?.label ?? '2027').toBe('2027');
    expect(ticks[0].label).toMatch(/^[A-Z][a-z]{2}$/);
  });

  it('shows whole years over a long span, and fewer of them on a phone', () => {
    const [from, to] = [day('1960-01-01'), day('2026-10-01')];
    const phone = dateTicks(from, to, 320);
    const desktop = dateTicks(from, to, 900);
    expect(phone.length).toBeLessThan(desktop.length);
    for (const t of [...phone, ...desktop]) {
      expect(t.label).toMatch(/^\d{4}$/);
      expect(isoOfDay(t.day)).toBe(`${t.label}-01-01`);
    }
  });
});

describe('nearest', () => {
  const points: Point[] = [
    [0, 1],
    [10, 2],
    [100, 3],
  ];

  it('finds the reading closest to where the finger is', () => {
    expect([-5, 0, 4, 6, 50, 60, 999].map((d) => nearest(points, d))).toEqual([0, 0, 0, 1, 1, 2, 2]);
    expect(nearest([[7, 1]], 3)).toBe(0);
  });
});

describe('lineFrom', () => {
  const points: Point[] = [
    [0, 1],
    [10, 2],
    [20, 4],
  ];

  it('cuts a line where it crosses the day, so lines on one timeline start level', () => {
    expect(lineFrom(points, 5)).toEqual([[5, 1.5], [10, 2], [20, 4]]);
    expect(lineFrom(points, 10)).toEqual([[10, 2], [20, 4]]);
  });

  it('leaves a line that starts later alone, and draws nothing of one that ended', () => {
    expect(lineFrom(points, -5)).toEqual(points);
    expect(lineFrom(points, 0)).toEqual(points);
    expect(lineFrom(points, 21)).toEqual([]);
    expect(lineFrom([], 5)).toEqual([]);
  });
});

describe('nearestLine', () => {
  const level = (v: number): Point[] => [
    [0, v],
    [100, v],
  ];
  // Three flat lines, at 10%, 50% and 52% of the way down
  const lines = [level(90), level(50), level(48)];
  const f = frame(lines, { include: [0, 100], pad: 0 });
  const size = { width: 300, height: 200 };
  const at = (x: number, y: number, lit?: number) => nearestLine(lines, f, { x, y }, size, lit);

  it('finds the line that looks closest', () => {
    expect([at(50, 0), at(50, 28), at(50, 32), at(50, 49), at(50, 53), at(50, 100)]).toEqual([0, 0, 1, 1, 2, 2]);
  });

  it('measures to the line itself, not to its readings, however steep it is', () => {
    const steep: Point[] = [
      [0, 0],
      [49, 0],
      [51, 100],
      [100, 100],
    ];
    // Halfway up the climb and a few pixels to its left, with a flat line just above
    expect(nearestLine([steep, level(56)], f, { x: 48.6, y: 50 }, size)).toBe(0);
  });

  it('keeps the lit line until another is clearly closer', () => {
    // Between lines 1 and 2, four pixels apart: whichever is lit stays lit
    expect([at(50, 51, 1), at(50, 51, 2)]).toEqual([1, 2]);
    // but every line can still be reached, even from its neighbour
    expect([at(50, 52, 1), at(50, 50, 2)]).toEqual([2, 1]);
  });

  it('skips a line with nothing drawn', () => {
    expect(nearestLine([[], [[50, 50]], level(90)], f, { x: 50, y: 50 }, size)).toBe(2);
  });
});

describe('lineBeside', () => {
  const lines: Point[][] = [
    [
      [0, 10],
      [10, 30],
    ],
    [
      [0, 20],
      [10, 20],
    ],
    [],
    [
      [0, 20],
      [10, 5],
    ],
  ];

  it('steps to the next line up or down on that day', () => {
    expect(lineBeside(lines, 0, 0, true)).toBe(1);
    expect(lineBeside(lines, 0, 10, false)).toBe(1);
    expect(lineBeside(lines, 1, 10, false)).toBe(3);
  });

  it('reaches both of two lines that meet, and stops at the ends', () => {
    expect([lineBeside(lines, 1, 0, true), lineBeside(lines, 3, 0, false)]).toEqual([3, 1]);
    expect([lineBeside(lines, 3, 0, true), lineBeside(lines, 0, 0, false)]).toEqual([3, 0]);
  });
});

describe('placeLabel', () => {
  const across = (y: number): Array<readonly [number, number]> => [
    [0, y],
    [100, y],
  ];

  it('takes the spot with the most room', () => {
    const spots = [
      { at: 20, nudge: 0 },
      { at: 80, nudge: 0 },
    ];
    expect(placeLabel('Warning', spots, [across(22)]).at).toBe(80);
    expect(placeLabel('Warning', spots, [across(78)]).at).toBe(20);
  });

  it('moves along a line to where the graph is out of the way', () => {
    const lowThenHigh: Array<readonly [number, number]> = [
      [0, 52],
      [40, 52],
      [60, 5],
      [100, 5],
    ];
    expect(placeLabel('Target', [{ at: 50, nudge: 0 }], [lowThenHigh]).side).toBe('right');
  });

  it('keeps clear of a label already placed', () => {
    const spots = [{ at: 50, nudge: 0 }];
    const first = placeLabel('Target', spots, []);
    const second = placeLabel('Warning', spots, [first.box]);
    expect(first.side).toBe('left');
    expect(second.side).not.toBe('left');
  });
});

describe('named formats', () => {
  it('writes each kind of reading the way the page reads it', () => {
    expect(showValue('count', 206821)).toBe('206,821');
    expect(showValue('percent2', 1.4)).toBe('1.40%');
    expect(showValue('percent', 2.5)).toBe('2.5%');
    expect(showValue('gap2', -0.31)).toBe('−0.31 pts');
    expect(showValue('usd', 48347.9)).toBe('$48,348');
    expect(showValue('price', 1150000)).toBe('$1.15M');
    expect(showValue('score', 37.17)).toBe('37.2, Caution');
  });

  it('keeps axis steps short, and changes unit once they pass a thousand', () => {
    expect([0, 180000, 2400000].map((v) => showValue('thousands', v))).toEqual(['0', '180K', '2.4M']);
    expect([0, 2.25, 537, 6300].map((v) => showValue('millions', v))).toEqual(['$0', '$2.3M', '$537M', '$6.3B']);
    expect(showValue('trillions', 11396.7)).toBe('$11.4T');
    expect([-1, 0, 0.5].map((v) => showValue('gap', v))).toEqual(['−1', '0', '+0.5']);
  });

  it('dates a reading by the period it covers', () => {
    expect(showDate('day', '2026-12-24')).toBe('24 Dec 2026');
    expect(showDate('week', '2026-12-12')).toBe('week to 12 Dec 2026');
    expect(showDate('month', '2026-10-01')).toBe('Oct 2026');
    expect(showDate('quarter', '2026-09-01')).toBe('Sep quarter 2026');
    expect(showDate('june', '2026-06-30')).toBe('June 2026');
  });
});
