// The Sahm-rule gauge on /cycle: a half-circle from 0 to 1.5 points, with the
// rule's 0.5 line marked and a needle at the latest reading. Neutral on
// purpose (web/DESIGN.md): the arc is accent on the raised tone, with no
// traffic-light colours, so it can't read as a second verdict beside the
// dashboard's meter. A reading beyond the scale pins the needle to its end;
// the figure above the gauge gives the true value.

import { COLORS } from '@/lib/theme';

const MAX = 1.5;
const LINE = 0.5;
const [CX, CY, R] = [110, 106, 84];

/** The point at radius r for a reading: 0 at the left end, over the top, to 1.5 at the right. */
function at(v: number, r = R): [number, number] {
  const angle = Math.PI * (1 - Math.min(Math.max(v, 0), MAX) / MAX);
  return [CX + r * Math.cos(angle), CY - r * Math.sin(angle)];
}

/** The arc between two readings, clockwise over the top. */
function arc(from: number, to: number): string {
  const [x0, y0] = at(from);
  const [x1, y1] = at(to);
  return `M ${x0.toFixed(1)} ${y0.toFixed(1)} A ${R} ${R} 0 0 1 ${x1.toFixed(1)} ${y1.toFixed(1)}`;
}

export function SahmGauge({ value, when }: { value: number; when: string }) {
  const [nx, ny] = at(value, R - 20);
  const [ax, ay] = at(LINE, R - 12);
  const [bx, by] = at(LINE, R + 12);
  const [lx, ly] = at(LINE, R + 24);
  return (
    <svg
      viewBox="0 0 220 130"
      role="img"
      aria-label={`Sahm-rule reading ${value.toFixed(2)} in ${when}, on a scale from 0 to 1.5 points. The rule's line is at 0.5.`}
      className="block w-full max-w-[16rem]"
    >
      <path d={arc(0, MAX)} fill="none" stroke={COLORS.tile} strokeWidth={14} />
      {value > 0 && <path d={arc(0, value)} fill="none" stroke={COLORS.accent} strokeWidth={14} />}
      <line x1={ax.toFixed(1)} y1={ay.toFixed(1)} x2={bx.toFixed(1)} y2={by.toFixed(1)} stroke={COLORS.primary} strokeWidth={2} />
      <text x={lx.toFixed(1)} y={(ly + 4).toFixed(1)} textAnchor="middle" fill={COLORS.secondary} fontSize={11}>
        0.5
      </text>
      <text x={CX - R} y={CY + 20} textAnchor="middle" fill={COLORS.axis} fontSize={11}>
        0
      </text>
      <text x={CX + R} y={CY + 20} textAnchor="middle" fill={COLORS.axis} fontSize={11}>
        1.5
      </text>
      <line x1={CX} y1={CY} x2={nx.toFixed(1)} y2={ny.toFixed(1)} stroke={COLORS.primary} strokeWidth={2.5} strokeLinecap="round" />
      <circle cx={CX} cy={CY} r={5} fill={COLORS.primary} />
    </svg>
  );
}
