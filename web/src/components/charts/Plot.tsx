'use client';

// The full graph: axes, a target zone, a crosshair to drag, and arrow keys to
// step through the readings. Drawn on the server too, so it's on the page before
// the script is. Every position is a percentage (lib/chart.ts), so nothing has to
// be measured and nothing moves.

import { useId, useMemo, useState, type KeyboardEvent, type PointerEvent } from 'react';
import {
  areaPath,
  clamp,
  dateTicks,
  frame,
  gapEdge,
  isoOfDay,
  lineBeside,
  linePath,
  logTicks,
  nearest,
  nearestLine,
  niceTicks,
  placeLabel,
  type Point,
  type Range,
  type Spot,
} from '@/lib/chart';
import { showDate, showValue, type DateFormat, type ValueFormat } from '@/lib/formats';
import { paint, vars, type Crossing, type Tone, type ToneBand } from '@/lib/theme';
import { BandedLine } from './BandedLine';

export interface PlotLine {
  points: readonly Point[];
  tone: Tone;
  /** Named in the tooltip when there's more than one line. */
  name?: string;
  /** Holds each value until the next one, like the cash rate. */
  step?: boolean;
  width?: number;
  /** A faint line for company: no dot, and the crosshair skips it. */
  quiet?: boolean;
  /** Colours the line by its value, such as the market score's bands. */
  bands?: readonly ToneBand[];
  /** Grey until this day, then its own colour: a sign that has come off its high. */
  since?: number;
}

export interface PlotProps {
  /** What the graph shows, for a screen reader. */
  label: string;
  lines: readonly PlotLine[];
  value?: ValueFormat;
  tick?: ValueFormat;
  date?: DateFormat;
  height?: number;
  phoneHeight?: number;
  /** Values the scale must reach. */
  include?: readonly number[];
  log?: boolean;
  /** 'gap' shades from the line to its target. */
  fill?: 'fade' | 'gap' | 'none';
  /** Past this the main line turns red, with the gap shaded. */
  crossed?: Crossing;
  zone?: { range: Range; label: string } | null;
  /** Dashed lines across. A bare number for a label can go on the axis instead. */
  rules?: ReadonlyArray<{ at: number; label: string; tone?: Tone; onAxis?: boolean }>;
  base?: number;
  /** Stretches of time worth pointing out, such as past peaks. */
  shade?: ReadonlyArray<{ from: number; to: number; label: string; short?: string }>;
  marks?: ReadonlyArray<{ at: number; label: string }>;
  /** The only days the crosshair stops at, each with a dot, and what a screen reader
   *  says there. The page around the graph shows the reading, so there's no tooltip
   *  and the crosshair stays where it was left. */
  stops?: ReadonlyArray<{ at: number; says: string }>;
  /** The stop it's on. */
  stop?: number;
  /** Told when it moves. A pointer only looks, until it clicks or lifts, so a thumb
   *  that lands here to scroll the page changes nothing. */
  onStop?: (index: number | null, how: 'look' | 'pick') => void;
  /** Lets any line be the lit one, quiet ones too. Told which is nearest the pointer,
   *  with the same difference between looking and picking. Up and Down change line. */
  onLine?: (index: number | null, how: 'look' | 'pick') => void;
  /** Coloured bands down the right-hand side. The values move to the left. */
  ladder?: readonly ToneBand[];
}

/** A line's colour at one of its readings. */
function toneAt(line: PlotLine, [day, value]: Point): Tone {
  if (line.since !== undefined && day < line.since) return 'steel';
  return line.bands?.find((b) => (b.from === null || value >= b.from) && (b.to === null || value < b.to))?.tone ?? line.tone;
}

/** A line's readings from where it takes its colour, and those before. */
function parts(line: PlotLine): { before: readonly Point[]; points: readonly Point[] } {
  const cut = line.since === undefined ? 0 : line.points.findIndex(([day]) => day >= line.since!);
  return cut < 1 ? { before: [], points: line.points } : { before: line.points.slice(0, cut + 1), points: line.points.slice(cut) };
}

/** The route a line takes on screen, for keeping labels clear of it. */
function trace(line: PlotLine, x: (d: number) => number, y: (v: number) => number) {
  return line.points.flatMap(([day, value], i) => {
    const here = [x(day), y(value)] as const;
    return line.step && i ? [[x(day), y(line.points[i - 1][1])] as const, here] : [here];
  });
}

function draw(p: PlotProps, id: string) {
  const { include = [], log = false, zone, rules = [], base, shade = [], marks = [], ladder, crossed, value = 'plain' } = p;
  const lines = p.lines.filter((l) => l.points.length > 1);
  const shown = lines.filter((l) => !l.quiet);
  const main = shown[0] ?? lines[0];
  if (!main) return null;

  const f = frame(lines.map((l) => l.points), { include, log });
  const fill = p.fill ?? (crossed ? 'none' : zone ? 'gap' : shown.length === 1 ? 'fade' : 'none');
  const latest = main.points[main.points.length - 1];
  const fillTone = toneAt(main, latest);
  const top = shade.length ? 30 : 16;
  const phone = { width: ladder ? 180 : 250, height: (p.phoneHeight ?? 230) - top - 28 };

  // Labels go where there's room, each one clear of the line and of the last.
  const taken = [trace(main, f.x, f.y)];
  const place = (text: string, spots: Spot[]) => {
    const spot = placeLabel(text, spots, taken, phone);
    taken.push([...spot.box]);
    return { side: spot.side, top: `calc(${spot.at}% + ${spot.nudge}px)` };
  };
  const inside = (s: Spot) => {
    const y = (s.at / 100) * phone.height + s.nudge;
    return y > 6 && y < phone.height - 6;
  };
  const either = (at: number): Spot[] => {
    const both = [{ at, nudge: -11 }, { at, nudge: 13 }];
    const fit = both.filter(inside);
    return fit.length ? fit : [both[0]];
  };

  const edge = zone ? gapEdge(zone.range, latest[1]) : null;
  const edgeY = edge ? f.y(edge.at) : 0;
  const zoneTop = zone && zone.range[1] !== null ? f.y(zone.range[1]) : 0;
  const zoneBottom = zone && zone.range[0] !== null ? f.y(zone.range[0]) : 100;
  const zoneRoom = ((zoneBottom - zoneTop) / 100) * phone.height;
  const zoneLabel =
    zone &&
    place(zone.label, zoneRoom > 44 ? [{ at: zoneTop, nudge: 15 }, { at: zoneBottom, nudge: -14 }] : [{ at: (zoneTop + zoneBottom) / 2, nudge: 0 }]);

  const spans = shade
    .filter((s) => s.to > f.from && s.from < f.to)
    .map((s) => ({ ...s, x0: f.x(Math.max(s.from, f.from)), x1: f.x(Math.min(s.to, f.to)) }));

  const still = (
    <>
      {spans.map((s) => (
        <span key={s.label} className="span" style={{ left: `${s.x0}%`, width: `${s.x1 - s.x0}%`, ...vars({ c: paint('primary') }) }} />
      ))}
      {zone && <span className="zone" style={{ top: `${zoneTop}%`, height: `${Math.max(0, zoneBottom - zoneTop)}%` }} />}
      {(log ? logTicks(f.low, f.high) : niceTicks(f.low, f.high)).map((v) => (
        <span key={v}>
          <span className="gridline" style={{ top: `${f.y(v)}%` }} />
          <span className="y-label" style={{ top: `${f.y(v)}%` }}>
            {showValue(p.tick ?? value, v)}
          </span>
        </span>
      ))}
      {base !== undefined && <span className="base" style={{ top: `${f.y(base)}%` }} />}

      <svg viewBox="0 0 100 100" preserveAspectRatio="none">
        <defs>
          {fill === 'fade' && (
            <linearGradient id={`${id}f`} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0" style={{ stopColor: paint(fillTone) }} stopOpacity="0.3" />
              <stop offset="1" style={{ stopColor: paint(fillTone) }} stopOpacity="0" />
            </linearGradient>
          )}
          {fill === 'gap' && edge && (
            <>
              <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1={edge.side === 'above' ? 0 : 100} y2={edgeY}>
                <stop offset="0" style={{ stopColor: paint(fillTone) }} stopOpacity="0.42" />
                <stop offset="1" style={{ stopColor: paint(fillTone) }} stopOpacity="0.09" />
              </linearGradient>
              <clipPath id={`${id}c`}>
                <rect x="0" width="100" y={edge.side === 'above' ? 0 : edgeY} height={edge.side === 'above' ? edgeY : 100 - edgeY} />
              </clipPath>
            </>
          )}
          {crossed && (
            <clipPath id={`${id}c`}>
              <rect x="0" width="100" y={crossed.side === 'above' ? 0 : f.y(crossed.at)} height={crossed.side === 'above' ? f.y(crossed.at) : 100 - f.y(crossed.at)} />
            </clipPath>
          )}
        </defs>
        {fill === 'fade' && <path d={areaPath(parts(main).points, f, 100, main.step)} fill={`url(#${id}f)`} />}
        {fill === 'gap' && edge && <path clipPath={`url(#${id}c)`} d={areaPath(main.points, f, edgeY, main.step)} fill={`url(#${id}f)`} />}
        {crossed && <path clipPath={`url(#${id}c)`} d={areaPath(main.points, f, f.y(crossed.at), main.step)} style={{ fill: paint('danger') }} opacity="0.5" />}
        {/* Quiet lines first, so the ones that matter sit on top. */}
        {lines
          .map((l, i) => ({ l, i }))
          .sort((a, b) => Number(!!b.l.quiet) - Number(!!a.l.quiet) || b.i - a.i)
          .map(({ l, i }) => {
            const { before, points } = parts(l);
            const line = { fill: 'none', strokeWidth: l.width ?? (l.quiet ? 1.5 : 2.5), strokeLinejoin: 'round', strokeLinecap: 'round' } as const;
            return (
              <g key={i} opacity={l.quiet ? 0.34 : undefined}>
                {before.length > 1 && <path {...line} d={linePath(before, f, l.step)} style={{ stroke: paint('steel') }} opacity="0.6" />}
                {l.bands ? (
                  <BandedLine {...line} id={`${id}l${i}b`} bands={l.bands} y={f.y} d={linePath(points, f, l.step)} />
                ) : (
                  <path {...line} d={linePath(points, f, l.step)} style={{ stroke: paint(l.tone) }} />
                )}
              </g>
            );
          })}
      </svg>

      {rules.map((r) => (
        <span key={r.label} className="rule" style={{ top: `${f.y(r.at)}%`, ...vars({ c: paint(r.tone ?? 'danger') }) }} />
      ))}
      {zoneLabel && (
        <span className="tag" data-side={zoneLabel.side} style={{ top: zoneLabel.top }}>
          {zone.label}
        </span>
      )}
      {rules.map((r) => {
        if (r.onAxis) {
          return (
            <span key={r.label} className="y-label strong" style={{ top: `${f.y(r.at)}%` }}>
              {r.label}
            </span>
          );
        }
        const spot = place(r.label, either(f.y(r.at)));
        return (
          <span key={r.label} className="tag" data-side={spot.side} style={{ top: spot.top }}>
            {r.label}
          </span>
        );
      })}
      {spans.map((s) => (
        <span key={s.label} className="span-label" style={{ left: `clamp(28px, ${(s.x0 + s.x1) / 2}%, 100% - 28px)` }}>
          <span className="roomy">{s.label}</span>
          <span className="tight">{s.short ?? s.label}</span>
        </span>
      ))}
      {(['tight', 'roomy'] as const).map((set) =>
        dateTicks(f.from, f.to, set === 'roomy' ? 760 : ladder ? 185 : 270)
          .map((t) => ({ ...t, x: f.x(t.day) }))
          .filter((t) => t.x > (set === 'roomy' ? 1.5 : 4) && t.x < 98.5)
          .map((t) => (
            <span key={`${set}${t.day}`} className={`x-label ${set}`} style={{ left: `${t.x}%` }}>
              {t.label}
            </span>
          )),
      )}
      {ladder
        ?.map((b) => ({ ...b, y0: b.to === null ? 0 : f.y(b.to), y1: b.from === null ? 100 : f.y(b.from) }))
        .filter((b) => b.y1 - b.y0 > 0.5)
        .map((b) => (
          <span key={b.label}>
            <span className="rung" style={{ top: `calc(${b.y0}% + 1px)`, height: `calc(${b.y1 - b.y0}% - 2px)`, ...vars({ c: paint(b.tone) }) }} />
            {b.y1 - b.y0 > 4 && (
              <span className="rung-label" style={{ top: `${(b.y0 + b.y1) / 2}%` }}>
                {b.label}
              </span>
            )}
          </span>
        ))}
      {p.stops?.map(({ at }, i) => {
        const here = main.points[nearest(main.points, at)];
        return <span key={i} className="stop" style={{ left: `${f.x(here[0])}%`, top: `${f.y(here[1])}%`, ...vars({ c: paint(toneAt(main, here)) }) }} />;
      })}
      {/* The main line's dot goes last, so another can't cover it. */}
      {[...shown].reverse().map((l, i) => {
        const last = l.points[l.points.length - 1];
        return <span key={i} className="end" style={{ left: `${f.x(last[0])}%`, top: `${f.y(last[1])}%`, ...vars({ c: paint(toneAt(l, last)) }) }} />;
      })}
      {marks
        .filter((m) => m.at >= f.from && m.at <= f.to)
        .map((m) => {
          const i = nearest(main.points, m.at);
          const [day, v] = main.points[i];
          const at = { left: `${f.x(day)}%`, top: `${f.y(v)}%` };
          // Where the line climbs away, there's room under it.
          const under = (main.points[i + 1]?.[1] ?? v) > v;
          return (
            <span key={m.label}>
              <span className="mark" style={at} />
              <span className="mark-label" data-flip={f.x(day) > 55 ? '' : undefined} data-under={under ? '' : undefined} style={at}>
                {m.label}
              </span>
            </span>
          );
        })}
    </>
  );
  return { f, main, shown, still, top };
}

/** The furthest a line's nearest reading can be from the crosshair and still count. */
const NEAR = 122;

export function Plot(props: PlotProps) {
  const id = useId().replace(/[^\w-]/g, '');
  const drawing = useMemo(() => draw(props, id), [props, id]);
  /** The day under the crosshair, when the page around it doesn't hold that. */
  const [seen, setSeen] = useState<number | null>(null);
  if (!drawing) return null;

  const { f, main, shown, still, top } = drawing;
  const { value = 'plain', date = 'day', height = 280, phoneHeight = 230, ladder, stops, stop = 0, onStop, onLine } = props;
  // The days the crosshair can be on: every reading, or only the stops.
  const days: readonly Point[] = stops ? stops.map((s) => [s.at, 0]) : main.points;
  const last = days.length - 1;
  const at = stops ? clamp(stop, 0, last) : seen === null ? null : nearest(days, seen);
  const day = days[at ?? last][0];
  const x = f.x(day);
  const when = showDate(date, isoOfDay(day));
  const readings = shown
    .map((line) => ({ line, point: line.points[nearest(line.points, day)] }))
    .filter(({ point }) => Math.abs(point[0] - day) < NEAR);
  const move = (i: number, how: 'look' | 'pick' = 'pick') => (stops ? onStop?.(i, how) : setSeen(days[i][0]));
  const paths = props.lines.map((l) => l.points);
  const lit = props.lines.indexOf(main);

  const aim = (e: PointerEvent<HTMLDivElement>) => {
    const how = e.type === 'pointerup' ? 'pick' : 'look';
    const box = e.currentTarget.getBoundingClientRect();
    const spot = { x: ((e.clientX - box.left) / box.width) * 100, y: ((e.clientY - box.top) / box.height) * 100 };
    const under = f.from + (spot.x / 100) * (f.to - f.from);
    if (onLine) {
      const line = nearestLine(paths, f, spot, box, lit);
      onLine(line, how);
      setSeen(paths[line][nearest(paths[line], under)][0]);
      return;
    }
    let to = nearest(days, under);
    // Two stops can share a day. The one that's showing stays, and a tap swaps them.
    if (at !== null && days[to][0] === day) {
      const other = [at - 1, at + 1].find((i) => days[i]?.[0] === day);
      to = e.type === 'pointerdown' ? (other ?? at) : at;
    }
    move(to, how);
  };
  // Also what follows a lifted finger, and one the page has started to scroll with.
  const leave = () => {
    onStop?.(null, 'look');
    onLine?.(null, 'look');
    setSeen(null);
  };
  const step = (e: KeyboardEvent<HTMLDivElement>) => {
    if (onLine && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
      e.preventDefault();
      setSeen(day);
      onLine(lineBeside(paths, lit, day, e.key === 'ArrowUp'), 'pick');
      return;
    }
    const from = at ?? last;
    const leap = Math.max(1, Math.round(last / 10));
    const to = {
      ArrowLeft: from - 1,
      ArrowDown: from - 1,
      ArrowRight: from + 1,
      ArrowUp: from + 1,
      PageDown: from - leap,
      PageUp: from + leap,
      Home: 0,
      End: last,
    }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    move(clamp(to, 0, last));
  };

  return (
    <div
      className="plot"
      data-axis={ladder ? 'left' : undefined}
      data-lines={onLine && ''}
      style={vars({ h: `${height}px`, hp: `${phoneHeight}px`, mt: `${top}px`, mr: ladder ? '94px' : '54px', ml: ladder ? '48px' : '0px' })}
    >
      <div
        className="plot-area"
        role="slider"
        tabIndex={0}
        aria-label={props.label}
        aria-roledescription="graph"
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={at ?? last}
        aria-valuetext={
          stops?.[at ?? last].says ??
          `${onLine ? `${main.name}, ` : ''}${readings.map(({ line, point }) => `${showValue(value, point[1])}${shown.length > 1 && line.name ? ` ${line.name}` : ''}`).join(', ')}, ${when}`
        }
        onPointerDown={aim}
        onPointerMove={aim}
        onPointerUp={aim}
        onPointerLeave={leave}
        onBlur={leave}
        onKeyDown={step}
      >
        {still}
        {at !== null && (
          <>
            <span className="cursor" style={{ left: `${x}%` }} />
            {readings.map(({ line, point }, i) => (
              <span key={i} className="spot" style={{ left: `${f.x(point[0])}%`, top: `${f.y(point[1])}%`, ...vars({ c: paint(toneAt(line, point)) }) }} />
            ))}
            {!stops && (
              <div className="tip floating" style={{ left: `${x}%`, transform: `translateX(-${x}%)` }}>
                {onLine ? (
                  <>
                    <b>{main.name}</b>
                    {showValue(value, main.points[at][1])},{' '}
                  </>
                ) : shown.length < 2 ? (
                  <b>{readings.map(({ point }) => showValue(value, point[1]))}</b>
                ) : (
                  readings.map(({ line, point }, i) => (
                    <span key={i}>
                      <i className="key-line" style={vars({ c: paint(toneAt(line, point)) })} />
                      <b>{showValue(value, point[1])}</b>
                      {line.name}
                    </span>
                  ))
                )}
                {when}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

export interface PlotView extends Partial<Omit<PlotProps, 'lines' | 'label'>> {
  name: string;
  /** Show readings from this day on. Leave out for all of them. */
  from?: number;
  /** Said under the graph, in this view only. */
  note?: string;
}

/** A graph with a choice of how far back to look. */
export function RangedPlot({ views, start = 0, ...plot }: PlotProps & { views: readonly PlotView[]; start?: number }) {
  const [on, setOn] = useState(start);
  const { name: _name, from, note, ...own } = views[on];
  const lines = from === undefined ? plot.lines : plot.lines.map((l) => ({ ...l, points: l.points.filter(([day]) => day >= from) }));
  return (
    <>
      <div className="segments" role="group" aria-label="How far back">
        {views.map((v, i) => (
          <button key={v.name} type="button" aria-pressed={i === on} onClick={() => setOn(i)}>
            {v.name}
          </button>
        ))}
      </div>
      <Plot {...plot} {...own} lines={lines} />
      {note && <p className="note">{note}</p>}
    </>
  );
}
