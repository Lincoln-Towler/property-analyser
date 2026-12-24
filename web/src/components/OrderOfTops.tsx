// The "order of tops" on /cycle: when each late-cycle sign topped last time
// (United States, 2005–08, fixed history) beside where each stands this cycle
// (its highest point since 2009, and the latest reading). Plain SVG and text
// rather than a chart library: dots on a time track, placed by percentage, so
// the text keeps its real size at any width. Server component.

import type { ReactNode } from 'react';
import type { DatedValue } from '@/lib/location-facts';
import type { TopRow } from '@/lib/cycle-signs';
import { COLORS } from '@/lib/theme';
import { fmtMonthYear, isoToTs } from '@/lib/format';

const ROW = 28;
const AXIS = 22;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const monthYear = (iso: string) => `${MONTHS[Number(iso.slice(5, 7)) - 1]} ${iso.slice(0, 4)}`;

/** Years to label along the track: every 1, 2, 4 or 5, at most five of them. */
function trackYears(from: number, to: number): number[] {
  for (const step of [1, 2, 4, 5, 10]) {
    const years: number[] = [];
    for (let y = Math.ceil(from / step) * step; y <= to; y += step) years.push(y);
    if (years.length <= 5) return years;
  }
  return [from, to];
}

function Track({
  count,
  from,
  to,
  children,
}: {
  count: number;
  from: number;
  to: number;
  children: (x: (iso: string) => string) => ReactNode;
}) {
  const t0 = Date.UTC(from, 0, 1);
  const t1 = Date.UTC(to, 0, 1);
  const x = (iso: string) => `${Math.min(100, Math.max(0, ((isoToTs(iso) - t0) / (t1 - t0)) * 100)).toFixed(2)}%`;
  const height = count * ROW;
  return (
    <svg
      width="100%"
      height={height + AXIS}
      aria-hidden
      className="overflow-visible"
      style={{ gridColumn: 2, gridRow: `1 / span ${count + 1}` }}
    >
      {trackYears(from, to).map((year, i) => {
        const at = x(`${year}-01-01`);
        // On a phone the track is narrow, so every other year is named
        return (
          <g key={year}>
            <line x1={at} x2={at} y1={0} y2={height} stroke={COLORS.grid} />
            <text x={at} y={height + 15} textAnchor="middle" fill={COLORS.axis} fontSize={11} className={i % 2 ? 'max-sm:hidden' : undefined}>
              {year}
            </text>
          </g>
        );
      })}
      {Array.from({ length: count }, (_, i) => (
        <line key={i} x1="0" x2="100%" y1={ROW * i + ROW / 2} y2={ROW * i + ROW / 2} stroke={COLORS.grid} />
      ))}
      {children(x)}
    </svg>
  );
}

function Rows({ count, children }: { count: number; children: ReactNode }) {
  return (
    <div
      className="grid grid-cols-[8rem_minmax(0,1fr)_3rem] gap-x-1.5 sm:grid-cols-[8.5rem_minmax(0,1fr)_4.75rem] sm:gap-x-3"
      style={{ gridTemplateRows: `repeat(${count}, ${ROW}px) ${AXIS}px` }}
    >
      {children}
    </div>
  );
}

function Label({ row, children }: { row: number; children: ReactNode }) {
  return (
    <span className="truncate text-xs leading-7 text-secondary" style={{ gridColumn: 1, gridRow: row + 1 }}>
      {children}
    </span>
  );
}

function Right({ row, children, className = '' }: { row: number; children: ReactNode; className?: string }) {
  return (
    <span className={`whitespace-nowrap text-right text-xs leading-7 tabular-nums ${className}`} style={{ gridColumn: 3, gridRow: row + 1 }}>
      {children}
    </span>
  );
}

const cy = (i: number) => ROW * i + ROW / 2;

export function LastCycleTops({ tops }: { tops: Array<{ sign: string; date: string }> }) {
  return (
    <Rows count={tops.length}>
      {tops.map((t, i) => (
        <Label key={t.sign} row={i}>
          {t.sign}
        </Label>
      ))}
      <Track count={tops.length} from={2005} to={2009}>
        {(x) => (
          <>
            {tops.slice(1).map((t, i) => (
              <line
                key={t.sign}
                x1={x(tops[i].date)}
                y1={cy(i)}
                x2={x(t.date)}
                y2={cy(i + 1)}
                stroke="rgba(255, 255, 255, 0.18)"
                strokeDasharray="3 4"
              />
            ))}
            {tops.map((t, i) => (
              <circle key={t.sign} cx={x(t.date)} cy={cy(i)} r={5} fill={COLORS.secondary} />
            ))}
          </>
        )}
      </Track>
      {tops.map((t, i) => (
        <Right key={t.sign} row={i} className="text-secondary">
          {/* "Jul '05" on a phone, where the column is narrow */}
          <span className="sm:hidden">{fmtMonthYear(t.date)}</span>
          <span className="max-sm:hidden">{monthYear(t.date)}</span>
        </Right>
      ))}
    </Rows>
  );
}

export function ThisCycleTops({ rows, to }: { rows: TopRow[]; to: number }) {
  const known = (r: TopRow): r is TopRow & { high: DatedValue; latest: DatedValue } => r.high !== null && r.latest !== null;
  return (
    <Rows count={rows.length}>
      {rows.map((r, i) => (
        <Label key={r.sign} row={i}>
          {r.sign}
        </Label>
      ))}
      <Track count={rows.length} from={2009} to={to}>
        {(x) =>
          rows.map((r, i) =>
            known(r) ? (
              <g key={r.sign}>
                <line x1={x(r.high.date)} x2={x(r.latest.date)} y1={cy(i)} y2={cy(i)} stroke={COLORS.accent} strokeOpacity={0.5} strokeWidth={2} />
                <circle cx={x(r.high.date)} cy={cy(i)} r={5} fill={COLORS.accent} />
                <circle cx={x(r.latest.date)} cy={cy(i)} r={4} fill={COLORS.surface} stroke={COLORS.primary} strokeWidth={1.5} />
              </g>
            ) : null,
          )
        }
      </Track>
      {rows.map((r, i) =>
        known(r) ? (
          <Right key={r.sign} row={i}>
            <span className="sr-only">
              Highest {monthYear(r.high.date)}, latest {monthYear(r.latest.date)}:{' '}
            </span>
            {r.gap ?? 'At its high'}
          </Right>
        ) : (
          <Right key={r.sign} row={i} className="text-tertiary">
            <span aria-hidden>—</span>
            <span className="sr-only">{r.publisher} unavailable</span>
          </Right>
        ),
      )}
    </Rows>
  );
}

/** The key for this cycle's marks. */
export function TopsKey() {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-tertiary">
      <li className="flex items-center gap-1.5">
        <svg width="10" height="10" aria-hidden>
          <circle cx="5" cy="5" r="5" fill={COLORS.accent} />
        </svg>
        Highest since 2009
      </li>
      <li className="flex items-center gap-1.5">
        <svg width="10" height="10" aria-hidden>
          <circle cx="5" cy="5" r="4" fill={COLORS.surface} stroke={COLORS.primary} strokeWidth={1.5} />
        </svg>
        Latest reading
      </li>
      <li>Right: how far below its high</li>
    </ul>
  );
}
