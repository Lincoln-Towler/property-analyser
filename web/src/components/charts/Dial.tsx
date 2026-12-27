// The half dial: a fat needle, one segment per band, and the band it points at
// lit. Drawn on the server; the needle's sweep is CSS (.needle in charts.css) and
// stays still for reduced motion.
//
// The drawing is 448 by 268 with the hub at (224, 246). charts.css turns the
// needle about that same point.

import { useId } from 'react';
import { clamp } from '@/lib/chart';
import { SIGNAL_BANDS, paint, paintFill, signalBand, vars, type Tone } from '@/lib/theme';
import { sentenceCase } from '@/lib/format';

const W = 448;
const H = 268;
const CX = W / 2;
const CY = 246;
const OUTER = 214;
const INNER = 176;
/** Half the gap between two segments, in radians. */
const GAP = 0.014;

const at = (r: number, a: number) => `${(CX - r * Math.cos(a)).toFixed(2)} ${(CY - r * Math.sin(a)).toFixed(2)}`;

/** A ring segment with its four corners rounded by k. */
function segment(r0: number, r1: number, a0: number, a1: number, k: number): string {
  const d1 = k / r1;
  const d0 = k / r0;
  return [
    `M${at(r1, a0 + d1)}A${r1} ${r1} 0 0 1 ${at(r1, a1 - d1)}`,
    `Q${at(r1, a1)} ${at(r1 - k, a1)}L${at(r0 + k, a1)}`,
    `Q${at(r0, a1)} ${at(r0, a1 - d0)}A${r0} ${r0} 0 0 0 ${at(r0, a0 + d0)}`,
    `Q${at(r0, a0)} ${at(r0 + k, a0)}L${at(r1 - k, a0)}Q${at(r1, a0)} ${at(r1, a0 + d1)}Z`,
  ].join('');
}

interface HalfDialProps {
  value: number;
  /** The scale starts at 0 and ends here. A reading past it pins the needle. */
  max: number;
  bands: ReadonlyArray<{ from: number; to: number; tone: Tone }>;
  /** Small ticks, how far apart, and how many to each longer one. */
  tick: number;
  long: number;
  label: string;
}

function HalfDial({ value, max, bands, tick, long, label }: HalfDialProps) {
  const id = useId().replace(/[^\w-]/g, '');
  const angle = (v: number) => (v / max) * Math.PI;
  const shown = clamp(value, 0, max);
  const lit = bands.find((b) => shown >= b.from && shown < b.to) ?? bands[shown >= max ? bands.length - 1 : 0];
  const needle = INNER - 20;
  return (
    <div className="dial" role="img" aria-label={label}>
      <svg viewBox={`0 0 ${W} ${H}`} aria-hidden>
        <defs>
          <linearGradient id={id} x1="0" x2="1">
            <stop offset="0.52" stopColor="#fff" />
            <stop offset="0.53" stopColor="#c3c8d1" />
          </linearGradient>
        </defs>
        {Array.from({ length: Math.round(max / tick) + 1 }, (_, i) => {
          const major = i % long === 0;
          const a = angle(i * tick);
          const [x1, y1] = at(INNER - 9, a).split(' ');
          const [x2, y2] = at(INNER - (major ? 18 : 14), a).split(' ');
          return (
            <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--color-primary)" opacity={major ? 0.42 : 0.2} strokeWidth="1.5" strokeLinecap="round" />
          );
        })}
        {bands.map((b) => {
          const on = b === lit;
          const from = angle(b.from) + (b.from > 0 ? GAP : 0);
          const to = angle(b.to) - (b.to < max ? GAP : 0);
          return (
            <path
              key={b.from}
              d={on ? segment(INNER - 3, OUTER + 5, from, to, 9) : segment(INNER, OUTER, from, to, 7)}
              opacity={on ? 1 : 0.5}
              style={{
                fill: paintFill(b.tone),
                filter: on ? `drop-shadow(0 0 19px color-mix(in srgb, ${paint(b.tone)} 72%, transparent))` : undefined,
              }}
            />
          );
        })}
        <g className="needle" style={vars({ turn: `${((shown / max) * 180 - 90).toFixed(2)}deg` })}>
          <path
            d={`M${CX - 13} ${CY}L${CX - 3} ${CY - needle}a3 3 0 0 1 6 0L${CX + 13} ${CY}a13 13 0 0 1 -26 0Z`}
            fill={`url(#${id})`}
            style={{ filter: 'drop-shadow(0 3px 5px rgb(0 0 0 / 0.4))' }}
          />
        </g>
        <circle cx={CX} cy={CY} r="6.8" style={{ fill: paint(lit.tone) }} />
      </svg>
      {bands.slice(1).map((b) => {
        const [x, y] = at(OUTER + 21, angle(b.from)).split(' ').map(Number);
        return (
          <span key={b.from} className="at" style={{ left: `${(x / W) * 100}%`, top: `${(y / H) * 100}%` }} aria-hidden>
            {b.from}
          </span>
        );
      })}
    </div>
  );
}

/** The market meter, on Home. */
export function Dial({ score }: { score: number }) {
  const lit = signalBand(score);
  return (
    <HalfDial
      value={score}
      max={100}
      bands={SIGNAL_BANDS}
      tick={2.5}
      long={4}
      label={`Meter: ${score.toFixed(1)} out of 100, in the ${sentenceCase(lit.label)} band, ${lit.from} to ${lit.to}`}
    />
  );
}

/** The Sahm rule's gauge, on the Cycle page: up to its line, close to it, and past it. */
export function SahmDial({ value, partly, line }: { value: number; partly: number; line: number }) {
  return (
    <HalfDial
      value={value}
      max={line * 3}
      bands={[
        { from: 0, to: partly, tone: 'steel' },
        { from: partly, to: line, tone: 'caution' },
        { from: line, to: line * 3, tone: 'danger' },
      ]}
      tick={0.05}
      long={5}
      label={`Gauge: ${value.toFixed(2)} on a scale from 0 to ${line * 3}. The rule’s line is at ${line}.`}
    />
  );
}
