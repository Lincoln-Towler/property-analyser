// One sign's line on the Cycle page's shared timeline: grey, with a dot at its high
// and an orange tail that fades over the next few years. Every top gets the same
// mark, so one from 2010 can't outshine one from this year. Drawn on the server,
// with no script.

import { useId } from 'react';
import { areaPath, frame, linePath, type Point } from '@/lib/chart';
import { paint, vars, type Tone } from '@/lib/theme';

/** How long the tail is: three years. */
const TAIL = 1096;

interface TopLineProps {
  points: readonly Point[];
  /** Its highest point, once it has come off it. Without one the dot marks today. */
  high: Point | null;
  /** The timeline's ends, the same for every line on it. */
  days: readonly [from: number, to: number];
  tone: Tone;
  log?: boolean;
}

export function TopLine({ points, high, days, tone, log = false }: TopLineProps) {
  const id = useId().replace(/[^\w-]/g, '');
  const f = frame([points], { days, log, pad: 0.12 });
  const [day, value] = high ?? points[points.length - 1];
  const tail = high ? points.filter(([d]) => d >= day && d <= day + TAIL) : [];

  const drawing = (part: readonly Point[], colour: string, strength: number, key: string) => (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none">
      <defs>
        <linearGradient id={id + key} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" style={{ stopColor: colour }} stopOpacity={strength} />
          <stop offset="1" style={{ stopColor: colour }} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={areaPath(part, f, 100)} fill={`url(#${id + key})`} />
      <path d={linePath(part, f)} fill="none" style={{ stroke: colour }} strokeWidth="2" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );

  return (
    <span className="top-line" style={vars({ at: `${f.x(day)}%`, gone: `${f.x(day + TAIL)}%`, c: paint(tone) })} aria-hidden>
      {drawing(points, 'color-mix(in srgb, var(--color-steel) 55%, transparent)', 0.3, 'l')}
      {tail.length > 1 && <span className="tail">{drawing(tail, 'var(--c)', 0.42, 't')}</span>}
      <span className="peak" style={{ top: `${f.y(value)}%` }} />
    </span>
  );
}
