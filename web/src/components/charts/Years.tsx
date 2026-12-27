// Years along a timeline that several things share, and the four steps of a cycle's
// end laid out along one. Drawn on the server.

import { dayOf } from '@/lib/chart';
import { vars } from '@/lib/theme';
import type { Step } from '@/lib/sign-view';
import { StepNumber } from './Lights';

export interface YearTrack {
  from: number;
  to: number;
  /** Where a day falls along it, in percent. */
  x(day: number): number;
}

/** A timeline from one day to another. */
export function dayTrack(from: number, to: number): YearTrack {
  return { from, to, x: (day) => Number((((day - from) / (to - from)) * 100).toFixed(2)) };
}
/** One of whole years, from the start of the first to the start of the last. */
export const yearTrack = (from: number, to: number) => dayTrack(dayOf(`${from}-01-01`), dayOf(`${to}-01-01`));

interface Shade {
  from: number;
  to: number;
  label: string;
}

/** The years, `every` so many, each with a line up through whatever stands on them, and
 *  a stretch worth pointing out, such as the last peak. */
export function Years({ track, every, shade }: { track: YearTrack; every: number; shade?: Shade }) {
  const year = (day: number) => 1970 + day / 365.25;
  const years: number[] = [];
  for (let y = Math.ceil(year(track.from) / every) * every; dayOf(`${y}-01-01`) < track.to; y += every) years.push(y);
  return (
    <span className="years" aria-hidden>
      {shade && (
        <i style={{ left: `${track.x(shade.from)}%`, right: `${100 - track.x(shade.to)}%` }}>
          <b>{shade.label}</b>
        </i>
      )}
      {years.map((y) => (
        <span key={y} style={{ left: `${track.x(dayOf(`${y}-01-01`))}%` }}>
          {y}
        </span>
      ))}
    </span>
  );
}

/** The four steps as a staircase: when each one came, and how long it went on. */
export function Staircase({
  steps,
  track,
  every,
  shade,
}: {
  steps: ReadonlyArray<{ step: Step; from: number; to: number }>;
  track: YearTrack;
  every: number;
  shade?: Shade;
}) {
  return (
    <span className="stairs" aria-hidden>
      <Years track={track} every={every} shade={shade} />
      {steps.map(({ step, from, to }) => (
        <span key={step.key} className="stair" style={vars({ from: `${track.x(from)}%`, to: `${track.x(to)}%` })}>
          <StepNumber n={step.n} />
        </span>
      ))}
    </span>
  );
}
