// A small line graph for a tile or a row: no axes, a dot where it ends, and the
// target behind it when there is one. Drawn on the server, with no script.
//
// The shading shows the gap between the line and its target, which is what the
// status is about. Without a target it fades out below the line.

import { useId } from 'react';
import { areaPath, clamp, frame, gapEdge, linePath, type Point, type Range } from '@/lib/chart';
import { SIGNAL_BANDS, paint, signalBand, vars, type Tone } from '@/lib/theme';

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
  /** The market score: the line takes the colour of the band it's in. */
  bands?: boolean;
  zone?: Range | null;
  zoneLabel?: string;
  warn?: number | null;
  warnLabel?: string;
  /** A plain line across, such as where the next band starts. */
  rule?: number;
  ruleLabel?: string;
  /** The reading from which the line takes its colour. Grey before it. */
  split?: number | null;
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
  bands = false,
  zone,
  zoneLabel,
  warn,
  warnLabel,
  rule,
  ruleLabel,
  split = null,
  end = true,
  fill = true,
  className = '',
}: SparkProps) {
  const id = useId().replace(/[^\w-]/g, '');
  if (points.length < 2) return null;

  const f = frame([points], { include, pad: 0.09, log });
  const latest = points[points.length - 1];
  const colour = bands ? signalBand(latest[1]).tone : tone;
  const stroke = bands ? `url(#${id}b)` : paint(tone);
  const inScale = (v: number | null | undefined): v is number => v != null && v > f.low && v < f.high;

  const edge = zone ? gapEdge(zone, latest[1]) : null;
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
      {inScale(rule) && <span className="rule" style={{ top: `${f.y(rule)}%` }} />}
      {inScale(rule) && ruleLabel && (
        <span className="tag rule-tag" style={{ top: `calc(${f.y(rule)}% - 10px)` }}>
          {ruleLabel}
        </span>
      )}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <defs>
          {bands && (
            <linearGradient id={`${id}b`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="100" y2="0">
              {SIGNAL_BANDS.flatMap((b) =>
                [b.from, b.to].map((v) => (
                  <stop key={`${b.label}${v}`} offset={clamp((v - f.low) / (f.high - f.low), 0, 1)} style={{ stopColor: paint(b.tone) }} />
                )),
              )}
            </linearGradient>
          )}
          {edge ? (
            <>
              <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={edge.side === 'above' ? 0 : 100} y2={edgeY}>
                <stop offset="0" style={{ stopColor: paint(colour) }} stopOpacity="0.46" />
                <stop offset="1" style={{ stopColor: paint(colour) }} stopOpacity="0.1" />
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
          <path
            d={linePath(points.slice(0, split + 1), f, step)}
            fill="none"
            style={{ stroke: paint('steel') }}
            opacity="0.55"
            strokeWidth={width}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}
        {coloured.length > 1 && (
          <path
            d={linePath(coloured, f, step)}
            fill="none"
            style={{ stroke }}
            strokeWidth={width}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        )}
      </svg>
      {end && <span className="end" style={{ left: `${f.x(latest[0])}%`, top: `${f.y(latest[1])}%` }} />}
    </span>
  );
}
