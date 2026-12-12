'use client';

// Daily BTC price against the key-level ladder (client component — Recharts
// needs the DOM). The current band is shaded and every key level near the
// price range is drawn as a reference line, so the chart shows where price
// sits in the framework rather than a score that has not moved. The live
// 200-week average and realized price, when Coin Metrics answered, are drawn
// as dashed and dotted lines.

import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  CartesianGrid,
} from 'recharts';
import { COLORS, TOOLTIP_STYLE, AXIS_TICK } from '@/lib/theme';
import { fmtDate, fmtLevelUsd, fmtMoneyTick, fmtUsd, isoToTs, niceScale, timeAxis, tsToIso } from '@/lib/format';
import { AVG_200W_DASH, LineSwatch, REALIZED_DASH } from './LineSwatch';

export interface BtcChartPoint {
  date: string;
  price: number;
  avg200w?: number | null;
  realized?: number | null;
}

const SERIES_ORDER: Record<string, number> = { price: 0, avg200w: 1, realized: 2 };

export function BtcHistoryChart({
  points,
  levels,
  support,
  resistance,
}: {
  points: BtcChartPoint[];
  levels: number[];
  /** The band that set the score: its level and the next level up. */
  support: number | null;
  resistance: number | null;
}) {
  const data = points.map((p) => ({ t: isoToTs(p.date), price: p.price, avg200w: p.avg200w ?? null, realized: p.realized ?? null }));
  const axis = timeAxis(points.map((p) => p.date), 6);
  const hasAvg = data.some((d) => d.avg200w !== null);
  const hasRealized = data.some((d) => d.realized !== null);
  const values = data.flatMap((d) => [d.price, d.avg200w, d.realized]).filter((v): v is number => v !== null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  // Levels within ~8% of the plotted range; anything further would only
  // squash the lines.
  const visible = [...new Set(levels)].filter((l) => l >= lo * 0.92 && l <= hi * 1.08);
  const y = niceScale([lo, hi, ...visible], 6);

  return (
    <div>
      <div className="h-72 w-full">
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 56, bottom: 0, left: 0 }}>
            <CartesianGrid stroke={COLORS.grid} vertical={false} />
            {support !== null && resistance !== null && (
              <ReferenceArea y1={support} y2={resistance} fill={COLORS.primary} fillOpacity={0.05} stroke="none" />
            )}
            {visible.map((level) => {
              const isBand = level === support || level === resistance;
              return (
                <ReferenceLine
                  key={level}
                  y={level}
                  stroke={COLORS.primary}
                  strokeOpacity={isBand ? 0.4 : 0.14}
                  strokeDasharray={isBand ? '6 3' : '2 4'}
                  label={{
                    value: fmtLevelUsd(level),
                    position: 'right',
                    fill: isBand ? COLORS.secondary : COLORS.axis,
                    fontSize: 11,
                  }}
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
            {hasAvg && (
              <Line
                type="linear"
                dataKey="avg200w"
                name="200-week average"
                stroke={COLORS.secondary}
                strokeWidth={1.5}
                strokeDasharray={AVG_200W_DASH}
                dot={false}
                activeDot={false}
                connectNulls
                isAnimationActive={false}
              />
            )}
            {hasRealized && (
              <Line
                type="linear"
                dataKey="realized"
                name="Realized price"
                stroke={COLORS.secondary}
                strokeWidth={2}
                strokeDasharray={REALIZED_DASH}
                strokeLinecap="round"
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
              dot={false}
              activeDot={{ r: 4, stroke: 'none' }}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      {(hasAvg || hasRealized) && (
        <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-tertiary">
          <span className="flex items-center gap-1.5">
            <LineSwatch color={COLORS.accent} />
            Price
          </span>
          {hasAvg && (
            <span className="flex items-center gap-1.5">
              <LineSwatch color={COLORS.secondary} dash={AVG_200W_DASH} />
              200-week average
            </span>
          )}
          {hasRealized && (
            <span className="flex items-center gap-1.5">
              <LineSwatch color={COLORS.secondary} dash={REALIZED_DASH} />
              Realized price
            </span>
          )}
        </p>
      )}
    </div>
  );
}
