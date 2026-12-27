// A small line graph for a tile or a row: no axes, a dot where it ends, and the
// target behind it when there is one. Drawn on the server, with no script.
//
// The shading shows the gap between the line and its target, or between the line
// and the value it shouldn't cross, which is what the status is about. Without
// either it fades out below the line.

import { useId } from 'react';
import { areaPath, frame, gapEdge, linePath, type Point, type Range } from '@/lib/chart';
import { crossingBands, paint, vars, type Crossing, type Tone, type ToneBand } from '@/lib/theme';
import { BandedLine } from './BandedLine';

interface SparkProps {
  points: readonly Point[];
  tone?: Tone;
  height?: number;
  width?: number;
  /** Holds each value until the next one, like the cash rate. */
  step?: boolean;
  log?: boolean;
  /** Values the scale must reach, such as the edge of a target. */
  include?: readonly number[];
  /** The line takes the colour of the band it's in, like the market score. */
  bands?: readonly ToneBand[];
  /** Past this the line turns red, with the gap shaded. */
  crossed?: Crossing;
  zone?: Range | null;
  zoneLabel?: string;
  warn?: number | null;
  warnLabel?: string;
  /** A plain line across, such as where the next band starts. */
  rule?: number;
  ruleLabel?: string;
  /** The reading from which the line takes its colour, marked with a dot. Grey before it. */
  split?: number | null;
  /** The ends of the timeline, when it's shared with other lines. */
  days?: readonly [from: number, to: number];
  end?: boolean;
  fill?: boolean;
  className?: string;
}

export function Spark({
  points,
  tone = 'steel',
  height = 64,
  width = 2.25,
  step = false,
  log = false,
  include = [],
  bands: givenBands,
  crossed,
  zone,
  zoneLabel,
  warn,
  warnLabel,
  rule,
  ruleLabel,
  split = null,
  days,
  end = true,
  fill = true,
  className = '',
}: SparkProps) {
  const id = useId().replace(/[^\w-]/g, '');
  if (points.length < 2) return null;

  const bands = givenBands ?? (crossed && crossingBands(crossed));
  const f = frame([points], { include: crossed ? [...include, crossed.at] : include, pad: 0.09, log, days });
  const latest = points[points.length - 1];
  const colour = bands?.find((b) => latest[1] >= (b.from ?? -Infinity) && latest[1] < (b.to ?? Infinity))?.tone ?? tone;
  const line = { fill: 'none', strokeWidth: width, strokeLinejoin: 'round', strokeLinecap: 'round' } as const;
  const inScale = (v: number | null | undefined): v is number => v != null && v > f.low && v < f.high;

  const edge = crossed ?? (zone ? gapEdge(zone, latest[1]) : null);
  const gapColour = paint(crossed ? 'danger' : colour);
  const edgeY = edge ? f.y(edge.at) : 0;
  const zoneTop = zone && zone[1] !== null ? f.y(zone[1]) : 0;
  const zoneBottom = zone && zone[0] !== null ? f.y(zone[0]) : 100;
  const coloured = split === null ? points : points.slice(split);

  return (
    <span className={`spark ${className}`} style={vars({ h: `${height}px`, c: paint(colour) })} aria-hidden>
      {zone && <span className="zone" style={{ top: `${zoneTop}%`, bottom: `${100 - zoneBottom}%` }} />}
      {zone && zoneLabel && (
        <span className="tag" style={{ top: zone[0] !== null && zone[1] === null ? `calc(${zoneTop}% + 13px)` : `calc(${zoneBottom}% - 13px)` }}>
          {zoneLabel}
        </span>
      )}
      {inScale(warn) && <span className="warn" style={{ top: `${f.y(warn)}%` }} />}
      {inScale(warn) && warnLabel && (
        <span className="tag" style={{ top: `calc(${f.y(warn)}% + 12px)` }}>
          {warnLabel}
        </span>
      )}
      {crossed && <span className="rule" style={{ top: `${f.y(crossed.at)}%` }} />}
      {inScale(rule) && <span className="rule" style={{ top: `${f.y(rule)}%` }} />}
      {inScale(rule) && ruleLabel && (
        <span className="tag rule-tag" style={{ top: `calc(${f.y(rule)}% - 10px)` }}>
          {ruleLabel}
        </span>
      )}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <defs>
          {edge ? (
            <>
              <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={edge.side === 'above' ? 0 : 100} y2={edgeY}>
                <stop offset="0" style={{ stopColor: gapColour }} stopOpacity="0.46" />
                <stop offset="1" style={{ stopColor: gapColour }} stopOpacity="0.1" />
              </linearGradient>
              <clipPath id={`${id}c`}>
                <rect x="0" width="100" y={edge.side === 'above' ? 0 : edgeY} height={edge.side === 'above' ? edgeY : 100 - edgeY} />
              </clipPath>
            </>
          ) : (
            fill && (
              <linearGradient id={`${id}f`} x1="0" x2="0" y1="0" y2="1">
                <stop offset="0" style={{ stopColor: paint(colour) }} stopOpacity="0.34" />
                <stop offset="1" style={{ stopColor: paint(colour) }} stopOpacity="0" />
              </linearGradient>
            )
          )}
        </defs>
        {edge ? (
          <path clipPath={`url(#${id}c)`} d={areaPath(points, f, edgeY, step)} fill={`url(#${id}f)`} />
        ) : (
          fill && coloured.length > 1 && <path d={areaPath(coloured, f, 100, step)} fill={`url(#${id}f)`} />
        )}
        {split !== null && split > 0 && (
          <path {...line} d={linePath(points.slice(0, split + 1), f, step)} style={{ stroke: paint('steel') }} opacity="0.55" />
        )}
        {coloured.length > 1 &&
          (bands ? (
            <BandedLine {...line} id={`${id}b`} bands={bands} y={f.y} d={linePath(coloured, f, step)} />
          ) : (
            <path {...line} d={linePath(coloured, f, step)} style={{ stroke: paint(tone) }} />
          ))}
      </svg>
      {split !== null && split > 0 && split < points.length - 1 && (
        <span className="turn" style={{ left: `${f.x(points[split][0])}%`, top: `${f.y(points[split][1])}%` }} />
      )}
      {end && <span className="end" style={{ left: `${f.x(latest[0])}%`, top: `${f.y(latest[1])}%` }} />}
    </span>
  );
}
