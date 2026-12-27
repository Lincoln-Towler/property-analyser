// The typical shape of an 18.6-year land cycle, with a marker for this year. An
// illustration, not data, and the page says so. Drawn on the server.

import { vars } from '@/lib/theme';
import type { AndersonState } from '@/lib/scoring/anderson';
import { currentPhase, phaseLabel, phaseYears } from '@/lib/cycle-view';
import { StepNumber } from './Lights';

/** How many years into the cycle its shape peaks. */
export const WAVE_TOP = 15.1;

/** The shape's turning points: [years into the cycle, height from 0 to 1]. */
const SHAPE: ReadonlyArray<readonly [number, number]> = [
  [0, 0.06],
  [6.9, 0.56],
  [8.5, 0.43],
  [WAVE_TOP, 1],
  [18.6, 0.07],
];

/** Height at a point in the cycle, eased between the turning points. */
function height(year: number): number {
  let i = 0;
  while (i < SHAPE.length - 2 && year > SHAPE[i + 1][0]) i++;
  const [x0, y0] = SHAPE[i];
  const [x1, y1] = SHAPE[i + 1];
  return y0 + ((y1 - y0) * (1 - Math.cos((Math.PI * (year - x0)) / (x1 - x0)))) / 2;
}

interface WaveProps {
  state: AndersonState;
  /** Name every phase under the curve, for the Cycle page and its panel. */
  full?: boolean;
  /** Numbers to stand on the curve: where the steps of a cycle's end usually come. */
  marks?: ReadonlyArray<{ n: number; year: number }>;
  h?: number;
  phoneH?: number;
  className?: string;
}

export function Wave({ state, full = false, marks = [], h = 118, phoneH, className = '' }: WaveProps) {
  const { phases, cyclePosition: position, cycleLength: length, cycleStart, cycleEndYear } = state;
  const x = (year: number) => Number(((year / length) * 100).toFixed(2));
  const y = (year: number) => Number(((1 - height(year)) * 100).toFixed(2));
  const now = currentPhase(state);
  const at = Math.min(position, length);

  const curve = (from: number, to: number) => {
    const years: number[] = [];
    for (let t = from; t < to; t += 0.12) years.push(t);
    years.push(to);
    return years.map((t, i) => `${i ? 'L' : 'M'}${x(t)} ${y(t)}`).join('');
  };
  const under = (from: number, to: number) => `${curve(from, to)}V104H${x(from)}Z`;
  const line = { fill: 'none', strokeLinecap: 'round', strokeLinejoin: 'round' } as const;
  const id = full ? 'wave-full' : 'wave';

  return (
    <div
      className={`wave ${className}`}
      style={vars({ h: `${h}px`, hp: phoneH ? `${phoneH}px` : null, mb: full ? '62px' : '34px' })}
      role="img"
      aria-label={`The typical shape of an 18.6-year land cycle, with a marker at year ${Math.floor(position)}, in the ${phaseLabel(now).toLowerCase()}. An illustration, not data.`}
    >
      <div className="wave-area" aria-hidden>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none">
          <defs>
            <linearGradient id={`${id}-now`} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" style={{ stopColor: 'var(--color-danger)' }} stopOpacity="0.42" />
              <stop offset="1" style={{ stopColor: 'var(--color-danger)' }} stopOpacity="0" />
            </linearGradient>
            <linearGradient id={`${id}-past`} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" style={{ stopColor: 'var(--color-steel)' }} stopOpacity="0.22" />
              <stop offset="1" style={{ stopColor: 'var(--color-steel)' }} stopOpacity="0" />
            </linearGradient>
          </defs>
          {now.start > 0 && <path d={under(0, now.start)} fill={`url(#${id}-past)`} />}
          {at > now.start && <path d={under(now.start, at)} fill={`url(#${id}-now)`} />}
          {now.start > 0 && <path d={curve(0, now.start)} {...line} style={{ stroke: 'var(--color-steel)' }} opacity="0.75" strokeWidth="3.5" />}
          {at < length && (
            <path d={curve(at, length)} {...line} style={{ stroke: 'var(--color-steel)' }} opacity="0.6" strokeWidth="3" strokeDasharray="1 7" />
          )}
          {at > now.start && <path d={curve(now.start, at)} {...line} style={{ stroke: 'var(--color-danger)' }} strokeWidth="4.5" />}
        </svg>
        {full &&
          phases
            .slice(1)
            .map((p) => <i key={p.start} className="phase-line" style={{ left: `${x(p.start)}%`, top: `calc(${y(p.start)}% + 7px)` }} />)}
        <span className="ground" />
        {marks.map(({ n, year }) => (
          <span key={n} className="wave-step" style={{ left: `${x(year)}%`, top: `${y(year)}%` }}>
            <StepNumber n={n} />
          </span>
        ))}
        <span className="now" style={{ left: `${x(at)}%`, top: `${y(at)}%` }} />
        {full ? (
          phases.map((p, i) => {
            const last = i === phases.length - 1;
            // Under a fifth of the width there's no room for the name on a phone.
            const slim = !last && p.end - p.start < length / 5;
            return (
              <span
                key={p.start}
                className={`wave-label ${last ? 'last' : ''} ${slim ? 'slim' : ''}`}
                data-now={p === now ? '' : undefined}
                style={last ? undefined : { left: `${x((p.start + p.end) / 2)}%` }}
              >
                <b>{phaseLabel(p)}</b>
                {phaseYears(p)}
              </span>
            );
          })
        ) : (
          <>
            <span className="wave-label first">{cycleStart}</span>
            <span className="wave-label last">
              <span className="approx">about </span>
              {cycleEndYear}
            </span>
          </>
        )}
      </div>
    </div>
  );
}
