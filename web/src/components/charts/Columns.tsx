'use client';

// Columns, stacked when each one has parts. For amounts that belong to a period,
// such as homes for sale in a month or approvals in a year. One that fell hangs
// below the line. Drag across, or use the arrow keys, to read any of them.

import { useState, type KeyboardEvent, type PointerEvent } from 'react';
import { clamp, isoOfDay, niceTicks } from '@/lib/chart';
import { showDate, showValue, type DateFormat, type ValueFormat } from '@/lib/formats';
import { vars } from '@/lib/theme';

export interface ColumnsProps {
  /** What the graph shows, for a screen reader. */
  label: string;
  rows: ReadonlyArray<{
    day: number;
    /** One amount per key, in the same order. The first sits at the bottom. */
    values: readonly number[];
    /** Written on top of the column. */
    cap?: string;
    /** Written under it. Leave out to skip. */
    under?: string;
    /** Its own colour, such as red for a fall. */
    color?: string;
  }>;
  keys: ReadonlyArray<{ name: string; color: string }>;
  value?: ValueFormat;
  tick?: ValueFormat;
  date?: DateFormat;
  height?: number;
  phoneHeight?: number;
}

const sum = (values: readonly number[]) => values.reduce((a, b) => a + b, 0);

export function Columns({ label, rows, keys, value = 'count', tick = value, date = 'month', height = 240, phoneHeight = 210 }: ColumnsProps) {
  const [picked, setPicked] = useState<number | null>(null);
  if (!rows.length) return null;

  const totals = rows.map((r) => sum(r.values));
  const most = Math.max(...totals) || 1;
  // Room above for a number written on the tallest column.
  const high = most * (rows.some((r) => r.cap) ? 1.14 : 1.05);
  const low = Math.min(0, ...totals) * 1.2;
  const share = (v: number) => (v / (high - low)) * 100;
  const y = (v: number) => share(high - v);
  const n = rows.length;
  const last = n - 1;
  const at = picked === null ? null : Math.min(picked, last);
  const row = rows[at ?? last];
  const x = (((at ?? last) + 0.5) / n) * 100;
  const when = showDate(date, isoOfDay(row.day));
  const total = showValue(value, sum(row.values));

  // Labels under the columns. A phone gets every second or third, always with the newest.
  // A number on top goes with its label, so a wide one never runs into the next.
  const named = rows.map((r, i) => ({ i, text: r.under })).filter((r) => r.text);
  const every = (n: number) => new Set(named.filter((_, k) => (named.length - 1 - k) % n).map(({ i }) => i));
  const skip = Math.ceil((named.length * 46) / 242);
  const roomy = every(skip);
  // The narrowest phones have less room again, for the longer labels.
  const snug = every(skip * Math.ceil((named.length / skip) * (46 / 200)));

  const pick = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    setPicked(clamp(Math.floor(((e.clientX - box.left) / box.width) * n), 0, last));
  };
  const step = (e: KeyboardEvent<HTMLDivElement>) => {
    const from = at ?? last;
    const to = { ArrowLeft: from - 1, ArrowDown: from - 1, ArrowRight: from + 1, ArrowUp: from + 1, Home: 0, End: last }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    setPicked(clamp(to, 0, last));
  };

  return (
    <div className="plot" style={vars({ h: `${height}px`, hp: `${phoneHeight}px`, mt: '16px', mr: '54px', ml: '0px' })}>
      <div
        className="plot-area"
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-roledescription="graph"
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={at ?? last}
        aria-valuetext={`${total}, ${when}${keys.length > 1 ? `: ${keys.map((k, i) => `${showValue(value, row.values[i])} ${k.name}`).join(', ')}` : ''}`}
        onPointerDown={pick}
        onPointerMove={pick}
        onPointerLeave={() => setPicked(null)}
        onBlur={() => setPicked(null)}
        onKeyDown={step}
      >
        {niceTicks(low, high).map((v) => (
          <span key={v}>
            <span className={v === 0 ? 'base' : 'gridline'} style={{ top: `${y(v)}%` }} />
            <span className="y-label" style={{ top: `${y(v)}%` }}>
              {showValue(tick, v)}
            </span>
          </span>
        ))}
        <div className="columns" data-picking={at === null ? undefined : ''} style={vars({ gap: n > 24 ? '2px' : '6px' })}>
          {rows.map((r, i) => (
            <span
              key={r.day}
              className="column"
              data-on={i === at ? '' : undefined}
              data-down={totals[i] < 0 ? '' : undefined}
              style={{ height: `${share(Math.abs(totals[i]))}%`, bottom: `${share(Math.min(totals[i], 0) - low)}%` }}
            >
              {keys.map((k, j) => r.values[j] !== 0 && <i key={k.name} style={vars({ v: `${(r.values[j] / totals[i]) * 100}%`, c: r.color ?? k.color })} />)}
              {r.cap && <span className={roomy.has(i) ? 'cap roomy' : 'cap'}>{r.cap}</span>}
            </span>
          ))}
        </div>
        {named.map(({ i, text }) => (
          <span key={i} className="x-label" style={{ left: `${((i + 0.5) / n) * 100}%` }}>
            <span className={roomy.has(i) ? 'roomy' : snug.has(i) ? 'snug' : undefined}>{text}</span>
          </span>
        ))}
        {at !== null && (
          <div className="tip floating" style={{ left: `${x}%`, transform: `translateX(-${x}%)` }}>
            <b>{total}</b>
            {when}
            {keys.length > 1 &&
              keys.map((k, i) => (
                <span key={k.name}>
                  <i className="key-box" style={vars({ c: k.color })} />
                  {k.name}: {showValue(value, row.values[i])}
                </span>
              ))}
          </div>
        )}
      </div>
    </div>
  );
}
