'use client';

// The long-run charts on a location's page, from location_facts: asking price
// since SQM's records begin (with the worst fall marked), homes for sale by
// listing age, unemployment, and non-residential building approvals.
// Recharts, styled like every chart here: no axis lines, a faint grid, accent
// for the main series, zones filled at 8% (web/DESIGN.md).

import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AXIS_TICK, COLORS, TOOLTIP_STYLE } from '@/lib/theme';
import { fmtDate, fmtMoneyTick, fmtMonthYear, fmtPriceCompact, isoToTs, niceScale, tsToIso } from '@/lib/format';
import { LISTING_AGES, type DatedValue, type Fall, type ListingMonth } from '@/lib/location-facts';

/** Ticks on 1 January, every 1, 2, 4, 5 or 10 years: few enough to fit a phone. */
function yearTicks(minTs: number, maxTs: number, maxTicks = 5): number[] {
  const first = new Date(minTs).getUTCFullYear() + 1;
  const last = new Date(maxTs).getUTCFullYear();
  for (const step of [1, 2, 4, 5, 10]) {
    const ticks: number[] = [];
    for (let y = Math.ceil(first / step) * step; y <= last; y += step) ticks.push(Date.UTC(y, 0, 1));
    if (ticks.length <= maxTicks) return ticks;
  }
  return [minTs, maxTs];
}

const yearOf = (t: number) => String(new Date(t).getUTCFullYear());

/** A line over many years, with a dot and label where it ends. */
function LongLine({
  points,
  format,
  tickFormat,
  name,
  fall,
}: {
  points: DatedValue[];
  format: (v: number) => string;
  tickFormat: (v: number) => string;
  name: string;
  fall?: Fall | null;
}) {
  const data = points.map((p) => ({ t: isoToTs(p.date), v: p.value }));
  const minTs = data[0].t;
  const maxTs = data[data.length - 1].t;
  const last = data[data.length - 1];
  const y = niceScale(points.map((p) => p.value), 4);

  return (
    <ResponsiveContainer>
      <LineChart data={data} margin={{ top: 22, right: 52, bottom: 0, left: 4 }}>
        <CartesianGrid stroke={COLORS.grid} vertical={false} />
        {fall && (
          <ReferenceArea
            x1={isoToTs(fall.peak.date)}
            x2={isoToTs(fall.trough.date)}
            fill={COLORS.bad}
            fillOpacity={0.08}
            stroke="none"
            ifOverflow="visible"
            label={{
              value: `Worst fall, ${fall.trough.date.slice(0, 4)}: −${fall.pct.toFixed(1)}%`,
              position: 'insideTop',
              offset: -16,
              fill: COLORS.bad,
              fontSize: 11,
            }}
          />
        )}
        <XAxis
          dataKey="t"
          type="number"
          scale="time"
          domain={[minTs, maxTs]}
          ticks={yearTicks(minTs, maxTs)}
          tickFormatter={yearOf}
          tick={AXIS_TICK}
          tickMargin={6}
          axisLine={false}
          tickLine={false}
        />
        <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={48} domain={y.domain} ticks={y.ticks} tickFormatter={tickFormat} />
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(t: number) => fmtDate(tsToIso(t))}
          formatter={(v: number) => [format(v), name]}
        />
        <Line type="linear" dataKey="v" name={name} stroke={COLORS.accent} strokeWidth={2} dot={false} isAnimationActive={false} />
        <ReferenceDot
          x={last.t}
          y={last.v}
          r={4}
          fill={COLORS.accent}
          stroke="none"
          label={{ value: format(last.v), position: 'right', fill: COLORS.primary, fontSize: 12 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function PriceHistoryChart({ points, fall }: { points: DatedValue[]; fall: Fall | null }) {
  if (points.length < 2) return null;
  return (
    <div className="h-64 w-full sm:h-72">
      <LongLine points={points} fall={fall} name="Asking price" format={fmtPriceCompact} tickFormat={fmtMoneyTick} />
    </div>
  );
}

export function UnemploymentChart({ points }: { points: DatedValue[] }) {
  if (points.length < 2) return null;
  const pct = (v: number) => `${v.toFixed(1)}%`;
  return (
    <div className="h-44 w-full">
      <LongLine points={points} name="Unemployment" format={pct} tickFormat={(v) => `${v}%`} />
    </div>
  );
}

/** Listing ages, freshest first: the accent at three strengths for homes
 *  listed under 90 days, caution at two for those that have sat longer. */
export const LISTING_COLOURS = [
  { color: COLORS.accent, opacity: 1 },
  { color: COLORS.accent, opacity: 0.7 },
  { color: COLORS.accent, opacity: 0.45 },
  { color: COLORS.warn, opacity: 0.6 },
  { color: COLORS.warn, opacity: 1 },
] as const;

const LISTING_KEYS = ['a', 'b', 'c', 'd', 'e'] as const;

export function ListingsChart({ months }: { months: ListingMonth[] }) {
  const shown = months.slice(-36);
  if (shown.length < 2) return null;
  const data = shown.map((m) => ({ date: m.date, ...Object.fromEntries(LISTING_KEYS.map((k, i) => [k, m.counts[i]])) }));
  const y = niceScale([0, ...shown.map((m) => m.total)], 4);
  const latest = shown[shown.length - 1];

  return (
    <div>
      <ul className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-secondary">
        {LISTING_AGES.map((age, i) => (
          <li key={age} className="flex items-center gap-1.5">
            <span
              className="inline-block size-2.5 rounded-[3px]"
              style={{ background: LISTING_COLOURS[i].color, opacity: LISTING_COLOURS[i].opacity }}
              aria-hidden
            />
            {age[0].toUpperCase() + age.slice(1)} <span className="font-medium tabular-nums text-primary">{latest.counts[i]}</span>
          </li>
        ))}
      </ul>
      <div className="h-56 w-full">
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 4 }} barCategoryGap={1}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            <XAxis dataKey="date" tickFormatter={fmtMonthYear} interval={5} tick={AXIS_TICK} tickMargin={6} axisLine={false} tickLine={false} />
            <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={36} domain={y.domain} ticks={y.ticks} />
            <Tooltip {...TOOLTIP_STYLE} cursor={{ fill: 'rgba(255, 255, 255, 0.06)' }} labelFormatter={(d: string) => fmtMonthYear(d)} />
            {LISTING_KEYS.map((k, i) => (
              <Bar
                key={k}
                dataKey={k}
                name={LISTING_AGES[i]}
                stackId="age"
                fill={LISTING_COLOURS[i].color}
                fillOpacity={LISTING_COLOURS[i].opacity}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function ApprovalsChart({ rows }: { rows: Array<{ year: string; value: number }> }) {
  if (!rows.length) return null;
  const y = niceScale([0, ...rows.map((r) => r.value)], 4);
  return (
    <div className="h-44 w-full">
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 18, right: 8, bottom: 0, left: 4 }} barCategoryGap="24%">
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          <XAxis dataKey="year" tick={AXIS_TICK} tickMargin={6} axisLine={false} tickLine={false} />
          <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={44} domain={y.domain} ticks={y.ticks} tickFormatter={(v) => `$${v}m`} />
          <Tooltip {...TOOLTIP_STYLE} cursor={{ fill: 'rgba(255, 255, 255, 0.06)' }} formatter={(v: number) => [`$${v}m`, 'Non-residential']} />
          <Bar dataKey="value" fill={COLORS.accent} radius={[4, 4, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="value" position="top" formatter={(v: number) => `$${v}m`} style={{ fill: COLORS.primary, fontSize: 11 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
