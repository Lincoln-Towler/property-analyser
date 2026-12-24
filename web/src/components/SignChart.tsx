'use client';

// The long-run charts for the late-cycle signs on /cycle: a line (or two) over
// decades, with past land-cycle peaks shaded at 8% and named in the gutter
// above, turning points ringed, and a dot and label where each line ends.
// Styled like the location pages' long-run charts (web/DESIGN.md): no axis
// lines, a faint grid, accent for the main line.

import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AXIS_TICK, COLORS, TOOLTIP_STYLE } from '@/lib/theme';
import { isoToTs, niceScale, tsToIso } from '@/lib/format';
import type { DatedValue } from '@/lib/location-facts';

/** How values read. Functions can't cross from the server page, so it sends a name. */
export type SignFormat = 'count' | 'usd' | 'usd2' | 'pct' | 'pct2' | 'pts' | 'trillion' | 'plain';

const whole = (v: number) => Math.round(v).toLocaleString('en-AU');
const signed = (v: number, text: string) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${text}`;
const compact = (v: number) => (Math.abs(v) >= 1000 ? `${v / 1000}k` : String(v));

const FORMATS: Record<SignFormat, { value: (v: number) => string; tick: (v: number) => string }> = {
  count: { value: whole, tick: compact },
  usd: { value: (v) => `$${whole(v)}`, tick: compact },
  usd2: { value: (v) => `$${v.toFixed(2)}`, tick: compact },
  pct: { value: (v) => `${v.toFixed(1)}%`, tick: (v) => `${v}%` },
  pct2: { value: (v) => `${v.toFixed(2)}%`, tick: (v) => `${v}%` },
  pts: { value: (v) => signed(v, Math.abs(v).toFixed(2)), tick: (v) => signed(v, String(Math.abs(v))) },
  trillion: { value: (v) => `$${(v / 1000).toFixed(1)}t`, tick: (v) => (v ? `${v / 1000}t` : '0') },
  plain: { value: (v) => v.toFixed(2), tick: (v) => String(v) },
};

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** How dates read in the tooltip, by how often the series comes out. */
export type SignCadence = 'day' | 'month' | 'quarter' | 'year';

function fmtWhen(iso: string, cadence: SignCadence): string {
  const [y, m, d] = [iso.slice(0, 4), MONTHS[Number(iso.slice(5, 7)) - 1], Number(iso.slice(8, 10))];
  if (cadence === 'day') return `${d} ${m} ${y}`;
  if (cadence === 'quarter') return `${m} qtr ${y}`;
  if (cadence === 'year') return `30 Jun ${y}`;
  return `${m} ${y}`;
}

export interface ChartLine {
  name: string;
  points: DatedValue[];
  tone: 'accent' | 'avg';
}

export interface ChartMark {
  date: string;
  value: number;
  label: string;
  /** Where the label sits: above the ring, above and to one side, or level with it. */
  side: 'above' | 'above-left' | 'above-right' | 'left' | 'right';
}

export interface ChartZone {
  from: string;
  to: string;
  label: string;
}

/** Thin bars in a strip under the chart, in %, such as each year's change. */
export interface ChartBars {
  name: string;
  points: DatedValue[];
}

const signedPct = (v: number, digits: number) => signed(v, `${Math.abs(v).toFixed(digits)}%`);

/** Ticks on 1 January, every 1, 2, 4, 5 or 10 years: few enough to fit a phone. */
function yearTicks(minTs: number, maxTs: number, maxTicks = 6): number[] {
  const first = new Date(minTs).getUTCFullYear() + 1;
  const last = new Date(maxTs).getUTCFullYear();
  for (const step of [1, 2, 4, 5, 10, 20]) {
    const ticks: number[] = [];
    for (let y = Math.ceil(first / step) * step; y <= last; y += step) ticks.push(Date.UTC(y, 0, 1));
    if (ticks.length <= maxTicks) return ticks;
  }
  return [minTs, maxTs];
}

type LabelBox = { viewBox?: { x: number; y: number; width: number; height: number } };

/** A line's value where it ends, to the right of its dot. */
function EndLabel({ viewBox, text, color, dy }: LabelBox & { text: string; color: string; dy: number }) {
  if (!viewBox) return null;
  return (
    <text x={viewBox.x + viewBox.width + 6} y={viewBox.y + viewBox.height / 2 + 4 + dy} fill={color} fontSize={12} style={{ fontVariantNumeric: 'tabular-nums' }}>
      {text}
    </text>
  );
}

/** A turning point's label, beside or above its ring. */
function MarkLabel({ viewBox, text, side }: LabelBox & { text: string; side: ChartMark['side'] }) {
  if (!viewBox) return null;
  const cx = viewBox.x + viewBox.width / 2;
  const cy = viewBox.y + viewBox.height / 2;
  const place: Record<ChartMark['side'], [number, number, 'middle' | 'end' | 'start']> = {
    above: [cx, cy - 9, 'middle'],
    'above-left': [cx - 8, cy - 6, 'end'],
    'above-right': [cx + 8, cy - 6, 'start'],
    left: [cx - 9, cy + 4, 'end'],
    right: [cx + 9, cy + 4, 'start'],
  };
  const [x, y, anchor] = place[side];
  return (
    // A halo in the card's colour keeps the label readable where a line passes behind it
    <text
      x={x}
      y={y}
      textAnchor={anchor}
      fill={COLORS.secondary}
      stroke={COLORS.surface}
      strokeWidth={4}
      paintOrder="stroke"
      fontSize={11}
      style={{ fontVariantNumeric: 'tabular-nums' }}
    >
      {text}
    </text>
  );
}

/** The bar strip: the chart's time axis and peak shading, a zero line, and
 *  a range fitted to the nearest 5%, so small changes still show. */
function BarStrip({
  bars,
  minTs,
  maxTs,
  ticks,
  zones,
  cadence,
}: {
  bars: ChartBars;
  minTs: number;
  maxTs: number;
  ticks: number[];
  zones: readonly ChartZone[];
  cadence: SignCadence;
}) {
  const data = bars.points.map((p) => ({ t: isoToTs(p.date), v: p.value }));
  const values = bars.points.map((p) => p.value);
  const lo = Math.min(0, Math.floor(Math.min(...values) / 5) * 5);
  const hi = Math.max(0, Math.ceil(Math.max(...values) / 5) * 5);
  const yTicks = niceScale([...values, 0], 2).ticks.filter((t) => t >= lo && t <= hi);
  return (
    <div className="h-20 sm:h-24">
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 8, right: 58, bottom: 0, left: 0 }}>
          <CartesianGrid stroke={COLORS.grid} vertical={false} />
          {zones.map((z) => (
            <ReferenceArea
              key={z.label}
              x1={Math.max(isoToTs(z.from), minTs)}
              x2={Math.min(isoToTs(z.to), maxTs)}
              fill="#ffffff"
              fillOpacity={0.08}
              stroke="none"
              ifOverflow="visible"
            />
          ))}
          <XAxis
            dataKey="t"
            type="number"
            scale="time"
            domain={[minTs, maxTs]}
            ticks={ticks}
            tickFormatter={(t: number) => String(new Date(t).getUTCFullYear())}
            tick={AXIS_TICK}
            tickMargin={6}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            tick={AXIS_TICK}
            axisLine={false}
            tickLine={false}
            width={44}
            domain={[lo, hi]}
            ticks={yTicks}
            tickFormatter={(v: number) => signedPct(v, 0)}
          />
          <ReferenceLine y={0} stroke="rgba(255, 255, 255, 0.28)" />
          <Tooltip
            {...TOOLTIP_STYLE}
            cursor={{ fill: 'rgba(255, 255, 255, 0.06)' }}
            labelFormatter={(t: number) => fmtWhen(tsToIso(t), cadence)}
            formatter={(v: number) => [signedPct(v, 1), bars.name]}
          />
          <Bar dataKey="v" name={bars.name} fill={COLORS.accent} barSize={4} isAnimationActive={false} />
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export function SignChart({
  lines,
  format,
  tickFormat,
  cadence = 'month',
  scale,
  log = false,
  zones = [],
  marks = [],
  baseline,
  threshold,
  fillBelowZero = false,
  bars,
  size = 'md',
  label,
}: {
  /** The first line is the main one, in accent. */
  lines: ChartLine[];
  format: SignFormat;
  tickFormat?: SignFormat;
  cadence?: SignCadence;
  /** A fixed y range; otherwise one is fitted to the data. */
  scale?: { domain: [number, number]; ticks: number[] };
  log?: boolean;
  zones?: readonly ChartZone[];
  marks?: ChartMark[];
  /** A stronger line across the chart, such as zero. */
  baseline?: number;
  /** A dashed reference line, named in the axis column beside it like a tick,
   *  such as the Sahm rule's 0.5. Inside the chart, the line would run through it. */
  threshold?: { value: number; label: string };
  /** Fill the first line's spells below zero, as for an inverted yield curve. */
  fillBelowZero?: boolean;
  /** A strip of thin bars underneath, on the same time axis, which then carries the years. */
  bars?: ChartBars;
  size?: 'md' | 'sm';
  /** What the chart shows, for screen readers. */
  label: string;
}) {
  const shown = lines.filter((l) => l.points.length > 1);
  if (!shown.length) return null;
  const fmt = FORMATS[format];
  const tick = FORMATS[tickFormat ?? format].tick;
  const colour = (l: ChartLine) => (l.tone === 'accent' ? COLORS.accent : COLORS.avg);

  // One row per date, with a column per line, so lines on different dates share the axis
  const rows = new Map<number, Record<string, number>>();
  shown.forEach((l, i) => {
    for (const p of l.points) {
      const t = isoToTs(p.date);
      const row = rows.get(t) ?? { t };
      row[`v${i}`] = p.value;
      if (i === 0 && fillBelowZero) row.below = Math.min(p.value, 0);
      rows.set(t, row);
    }
  });
  const data = [...rows.values()].sort((a, b) => a.t - b.t);
  const minTs = data[0].t;
  const maxTs = data[data.length - 1].t;

  const values = shown.flatMap((l) => l.points.map((p) => p.value));
  const y = scale ?? niceScale(baseline === undefined ? values : [...values, baseline], 4);
  const span = y.domain[1] - y.domain[0];

  // Where two lines end close together, nudge their labels apart
  const ends = shown.map((l) => l.points[l.points.length - 1]);
  const nudges = ends.map(() => 0);
  if (ends.length === 2 && !log && Math.abs(ends[0].value - ends[1].value) < span * 0.07) {
    const upper = ends[0].value >= ends[1].value ? 0 : 1;
    nudges[upper] = -6;
    nudges[1 - upper] = 7;
  }

  // A peak is shaded when at least half of it is on the chart: a sliver at
  // the edge, as 1988–89 would be on a chart from mid-1989, says little
  const visibleZones = zones.filter((z) => {
    const [from, to] = [isoToTs(z.from), isoToTs(z.to)];
    return Math.min(to, maxTs) - Math.max(from, minTs) >= (to - from) / 2;
  });
  const xTicks = yearTicks(minTs, maxTs, size === 'md' ? 6 : 4);

  return (
    <div role="img" aria-label={label} className="w-full">
      <div className={size === 'md' ? 'h-52 sm:h-60' : 'h-40 sm:h-44'}>
        <ResponsiveContainer>
          <ComposedChart data={data} margin={{ top: 22, right: 58, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {visibleZones.map((z) => (
              <ReferenceArea
                key={z.label}
                x1={Math.max(isoToTs(z.from), minTs)}
                x2={Math.min(isoToTs(z.to), maxTs)}
                fill="#ffffff"
                fillOpacity={0.08}
                stroke="none"
                ifOverflow="visible"
                label={{ value: z.label, position: 'insideTop', offset: -16, fill: COLORS.secondary, fontSize: 11 }}
              />
            ))}
            <XAxis
              dataKey="t"
              type="number"
              scale="time"
              domain={[minTs, maxTs]}
              ticks={xTicks}
              tickFormatter={(t: number) => String(new Date(t).getUTCFullYear())}
              tick={AXIS_TICK}
              tickMargin={6}
              axisLine={false}
              tickLine={false}
              hide={Boolean(bars)}
            />
            <YAxis
              tick={AXIS_TICK}
              axisLine={false}
              tickLine={false}
              width={44}
              scale={log ? 'log' : 'auto'}
              domain={y.domain}
              ticks={y.ticks}
              allowDataOverflow={log}
              tickFormatter={tick}
            />
            {baseline !== undefined && <ReferenceLine y={baseline} stroke="rgba(255, 255, 255, 0.28)" />}
            {threshold && (
              <ReferenceLine
                y={threshold.value}
                stroke={COLORS.primary}
                strokeOpacity={0.7}
                strokeDasharray="4 4"
                label={{ value: threshold.label, position: 'left', offset: 8, fill: COLORS.secondary, fontSize: 11 }}
              />
            )}
            <Tooltip
              {...TOOLTIP_STYLE}
              labelFormatter={(t: number) => fmtWhen(tsToIso(t), cadence)}
              formatter={(v: number, name: string) => [fmt.value(v), name]}
            />
            {fillBelowZero && (
              <Area
                type="linear"
                dataKey="below"
                baseValue={0}
                fill={COLORS.accent}
                fillOpacity={0.35}
                stroke="none"
                tooltipType="none"
                connectNulls
                isAnimationActive={false}
              />
            )}
            {shown
              .map((l, i) => ({ l, i }))
              .reverse()
              .map(({ l, i }) => (
                <Line
                  key={l.name}
                  type="linear"
                  dataKey={`v${i}`}
                  name={l.name}
                  stroke={colour(l)}
                  strokeWidth={i === 0 ? 2 : 1.5}
                  dot={false}
                  connectNulls
                  isAnimationActive={false}
                />
              ))}
            {marks.map((m) => (
              <ReferenceDot
                key={`${m.date}-${m.label}`}
                x={isoToTs(m.date)}
                y={m.value}
                r={4}
                fill="none"
                stroke={COLORS.primary}
                strokeWidth={1.5}
                ifOverflow="visible"
                label={<MarkLabel text={m.label} side={m.side} />}
              />
            ))}
            {ends.map((p, i) => (
              <ReferenceDot
                key={`end-${shown[i].name}`}
                x={isoToTs(p.date)}
                y={p.value}
                r={4}
                fill={colour(shown[i])}
                stroke="none"
                ifOverflow="visible"
                label={<EndLabel text={fmt.value(p.value)} color={i === 0 ? COLORS.primary : colour(shown[i])} dy={nudges[i]} />}
              />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      {bars && bars.points.length > 1 && (
        <BarStrip bars={bars} minTs={minTs} maxTs={maxTs} ticks={xTicks} zones={visibleZones} cadence={cadence} />
      )}
    </div>
  );
}
