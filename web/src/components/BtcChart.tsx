'use client';

// Daily BTC price against the key-level ladder (client component — Recharts
// needs the DOM). Each band of the ladder is tinted with what it scores today, and
// the band that set the score more strongly, so the chart shows where the buy and
// sell zones are. Each level line takes its band's colour, and the labels are
// spread apart so close levels stay readable. The live 200-week average and
// realized price, when Coin Metrics answered, get their own colours, with today's
// values in the legend and a dot where each line ends.

import { LineChart, Line, XAxis, YAxis, Tooltip, ReferenceArea, ReferenceLine, ResponsiveContainer, Customized } from 'recharts';
import { COLORS, TOOLTIP_STYLE, AXIS_TICK } from '@/lib/theme';
import { fmtDate, fmtLevelUsd, fmtMoneyTick, fmtUsd, isoToTs, niceScale, timeAxis, tsToIso } from '@/lib/format';
import { signalName, spreadLabels, type LevelZone } from '@/lib/btc-view';
import { AVG_200W_DASH, LineSwatch, REALIZED_DASH } from './LineSwatch';

export interface BtcChartPoint {
  date: string;
  price: number;
  avg200w?: number | null;
  realized?: number | null;
}

const SERIES_ORDER: Record<string, number> = { price: 0, avg200w: 1, realized: 2 };
const ZONE_OPACITY = 0.08; // DESIGN.md: signal zones are filled at 8%
const BAND_OPACITY = 0.18; // the band that set the score
const LABEL_GAP = 12.5; // px between level labels: 11px text and a little air
const WIDE_PLOT = 420; // px of plot width from which the end label names its line

type SeriesKey = 'price' | 'avg200w' | 'realized';

/** The last reading of a series that has one, as a point on the chart. */
function lastValue(points: BtcChartPoint[], key: SeriesKey): { t: number; v: number } | null {
  for (let i = points.length - 1; i >= 0; i--) {
    const v = points[i][key];
    if (v != null) return { t: isoToTs(points[i].date), v };
  }
  return null;
}

interface LineEnd {
  key: string;
  t: number;
  v: number;
  color: string;
  r: number;
  /** A label above the dot: the long form where the plot is wide enough. */
  tag?: { long: string; short: string };
}

type Scale = (value: number) => number;

interface OverlayProps {
  levels: Array<{ level: number; color: string }>;
  ends: LineEnd[];
  // Passed in by Recharts' <Customized>, along with the rest of the chart's state
  xAxisMap?: Record<string, { scale: Scale }>;
  yAxisMap?: Record<string, { scale: Scale }>;
  offset?: { left: number; top: number; width: number; height: number };
}

/** Drawn over the lines, where the axis scales are known in pixels: the level
 *  labels in the right-hand gutter, spread apart, and a dot where each line ends. */
function ChartOverlay({ levels, ends, xAxisMap, yAxisMap, offset }: OverlayProps) {
  const x = xAxisMap ? Object.values(xAxisMap)[0]?.scale : undefined;
  const y = yAxisMap ? Object.values(yAxisMap)[0]?.scale : undefined;
  if (!x || !y || !offset) return null;
  const right = offset.left + offset.width;
  const want = levels.map((l) => y(l.level));
  const at = spreadLabels(want, LABEL_GAP, offset.top, offset.top + offset.height + 4);
  const wide = offset.width >= WIDE_PLOT;
  return (
    <g>
      {levels.map((l, i) => (
        <g key={l.level}>
          {/* A short leader when a label had to move off its line */}
          {Math.abs(at[i] - want[i]) > 1 && (
            <path d={`M${right + 1} ${want[i]} L${right + 5} ${at[i]}`} stroke={l.color} strokeOpacity={0.7} fill="none" />
          )}
          <text x={right + 7} y={at[i]} dy="0.32em" fontSize={11} fill={l.color}>
            {fmtLevelUsd(l.level)}
          </text>
        </g>
      ))}
      {ends.map((e) => {
        const cx = x(e.t);
        const cy = y(e.v);
        // Above the dot, or below it when that would leave the chart
        const tagY = cy - 9 - 11 < offset.top ? cy + 18 : cy - 9;
        return (
          <g key={e.key}>
            {e.tag && (
              // The card's own colour as a halo, so the label reads where a line passes behind it
              <text
                x={cx - 8}
                y={tagY}
                textAnchor="end"
                fontSize={11}
                fontWeight={600}
                fill={e.color}
                stroke={COLORS.surface}
                strokeWidth={5}
                strokeLinejoin="round"
                paintOrder="stroke"
              >
                {wide ? e.tag.long : e.tag.short}
              </text>
            )}
            <circle cx={cx} cy={cy} r={e.r} fill={e.color} stroke={COLORS.surface} strokeWidth={2} />
          </g>
        );
      })}
    </g>
  );
}

export function BtcHistoryChart({
  points,
  zones,
  band,
  current,
}: {
  points: BtcChartPoint[];
  /** Every band of the ladder with its colour at today's flags (levelZones). */
  zones: LevelZone[];
  /** The band that set the score: its level (null = below every level) and the
   *  next level up. Null when there's no reading. */
  band: { floor: number | null; ceiling: number | null } | null;
  /** Today's 200-week average and realized price. Coin Metrics can be a day ahead
   *  of the last price reading, so these, not the lines' last points, are the
   *  values to print, the same as the key levels show. */
  current?: { avg200w: number | null; realized: number | null };
}) {
  const data = points.map((p) => ({ t: isoToTs(p.date), price: p.price, avg200w: p.avg200w ?? null, realized: p.realized ?? null }));
  const axis = timeAxis(points.map((p) => p.date), 6);
  const hasAvg = data.some((d) => d.avg200w !== null);
  const hasRealized = data.some((d) => d.realized !== null);
  const values = data.flatMap((d) => [d.price, d.avg200w, d.realized]).filter((v): v is number => v !== null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const colorAt = new Map(zones.flatMap((z) => (z.from === null ? [] : [[z.from, z.color] as const])));
  // Levels within ~8% of the plotted range; anything further would only
  // squash the lines.
  const visible = [...colorAt.keys()].filter((l) => l >= lo * 0.92 && l <= hi * 1.08).sort((a, b) => b - a);
  const y = niceScale([lo, hi, ...visible], 6);
  const [d0, d1] = y.domain;
  const shown = zones.filter((z) => (z.from ?? -Infinity) < d1 && (z.to ?? Infinity) > d0);
  // Each signal once for the key under the chart, top of the chart first
  const zoneKey = [...new Map([...shown].reverse().map((z) => [signalName(z.signal), z.color])).entries()];

  const last = { price: lastValue(points, 'price'), avg: lastValue(points, 'avg200w'), realized: lastValue(points, 'realized') };
  const now = {
    avg: current?.avg200w ?? last.avg?.v ?? null,
    realized: current?.realized ?? last.realized?.v ?? null,
  };
  const ends: LineEnd[] = [];
  if (hasRealized && last.realized) ends.push({ key: 'realized', ...last.realized, color: COLORS.realized, r: 4 });
  if (hasAvg && last.avg && now.avg !== null) {
    const value = fmtUsd(now.avg);
    ends.push({ key: 'avg', ...last.avg, color: COLORS.avg, r: 4, tag: { long: `200W avg ${value}`, short: value } });
  }
  if (last.price) ends.push({ key: 'price', ...last.price, color: COLORS.accent, r: 5 });
  // The band that set the score is tinted more strongly. Below every level, that's the bottom stretch.
  const isScoreBand = (z: LevelZone) => band !== null && z.from === band.floor;

  return (
    <div>
      <p className="mb-2.5 flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-secondary">
        <span className="flex items-center gap-1.5">
          <LineSwatch color={COLORS.accent} />
          Price
          {last.price && <span className="font-semibold text-primary">{fmtUsd(last.price.v)}</span>}
        </span>
        {hasAvg && (
          <span className="flex items-center gap-1.5">
            <LineSwatch color={COLORS.avg} dash={AVG_200W_DASH} />
            200-week average
            {now.avg !== null && <span className="font-semibold text-avg">{fmtUsd(now.avg)}</span>}
          </span>
        )}
        {hasRealized && (
          <span className="flex items-center gap-1.5">
            <LineSwatch color={COLORS.realized} dash={REALIZED_DASH} />
            Realized price
            {now.realized !== null && <span className="font-semibold text-realized">{fmtUsd(now.realized)}</span>}
          </span>
        )}
      </p>
      <div className="h-[19rem] w-full md:h-[25rem]">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 56, bottom: 0, left: 0 }}>
            {shown.map((z) => (
              <ReferenceArea
                key={`zone-${z.from ?? 'below'}`}
                y1={Math.max(z.from ?? d0, d0)}
                y2={Math.min(z.to ?? d1, d1)}
                fill={z.color}
                fillOpacity={isScoreBand(z) ? BAND_OPACITY : ZONE_OPACITY}
                stroke="none"
              />
            ))}
            {visible.map((level) => {
              const isBand = band !== null && (level === band.floor || level === band.ceiling);
              return (
                <ReferenceLine
                  key={level}
                  y={level}
                  stroke={colorAt.get(level)}
                  strokeOpacity={isBand ? 0.9 : 0.5}
                  strokeDasharray={isBand ? '6 3' : '2 4'}
                />
              );
            })}
            <XAxis
              dataKey="t"
              type="number"
              scale="time"
              domain={axis.domain}
              ticks={axis.ticks}
              tickFormatter={axis.format}
              tick={AXIS_TICK}
              tickMargin={6}
              axisLine={false}
              tickLine={false}
            />
            <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} width={52} domain={y.domain} ticks={y.ticks} tickFormatter={fmtMoneyTick} />
            <Tooltip
              {...TOOLTIP_STYLE}
              labelFormatter={(t: number) => fmtDate(tsToIso(t))}
              formatter={(value: number, name: string) => [fmtUsd(value), name]}
              itemSorter={(item) => SERIES_ORDER[String(item.dataKey)] ?? 9}
            />
            {hasRealized && (
              <Line
                type="linear"
                dataKey="realized"
                name="Realized price"
                stroke={COLORS.realized}
                strokeWidth={2}
                strokeDasharray={REALIZED_DASH}
                strokeLinecap="round"
                dot={false}
                activeDot={false}
                connectNulls
                isAnimationActive={false}
              />
            )}
            {hasAvg && (
              <Line
                type="linear"
                dataKey="avg200w"
                name="200-week average"
                stroke={COLORS.avg}
                strokeWidth={2}
                strokeDasharray={AVG_200W_DASH}
                dot={false}
                activeDot={false}
                connectNulls
                isAnimationActive={false}
              />
            )}
            <Line
              type="linear"
              dataKey="price"
              name="Price"
              stroke={COLORS.accent}
              strokeWidth={2}
              strokeLinejoin="round"
              dot={false}
              activeDot={{ r: 4, stroke: 'none' }}
              isAnimationActive={false}
            />
            <Customized component={<ChartOverlay levels={visible.map((level) => ({ level, color: colorAt.get(level) ?? COLORS.secondary }))} ends={ends} />} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      {zoneKey.length > 0 && (
        <p className="mt-2 flex flex-wrap gap-x-3.5 gap-y-1 text-xs text-tertiary">
          {zoneKey.map(([name, color]) => (
            <span key={name} className="flex items-center gap-1.5">
              <span className="inline-block size-2.5 rounded-[3px]" style={{ background: color }} aria-hidden />
              {name}
            </span>
          ))}
        </p>
      )}
    </div>
  );
}
