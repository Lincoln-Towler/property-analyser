// What colours mean, in one place. A tone is a colour token's name, and the
// values live only in app/globals.css, so a chart line, a dot and a bar can never
// drift apart. See web/DESIGN.md for the rules.

import type { CSSProperties } from 'react';

export const TONES = [
  'danger',
  'reduce',
  'caution',
  'light-buy',
  'buy',
  'go',
  'max-buy',
  'steel',
  'avg',
  'realized',
  'primary',
  'tertiary',
] as const;

export type Tone = (typeof TONES)[number];

/** A tone as a CSS colour: paint('buy') → 'var(--color-buy)'. */
export const paint = (tone: Tone): string => `var(--color-${tone})`;

/** The same for a large solid shape. Red goes a shade deeper there: thin lines
 *  and small dots need the lighter red to stay clear on the glass. The neutral
 *  goes see-through, so a plain bar never outshines one that means something. */
export function paintFill(tone: Tone): string {
  if (tone === 'danger') return 'var(--color-danger-fill)';
  if (tone === 'steel') return 'color-mix(in srgb, var(--color-steel) 58%, transparent)';
  return paint(tone);
}

/** Custom properties for a style: vars({ c: 'red', p: 0.4 }) → --c and --p. */
export function vars(values: Record<string, string | number | null | undefined>): CSSProperties {
  return Object.fromEntries(
    Object.entries(values)
      .filter(([, v]) => v !== null && v !== undefined)
      .map(([k, v]) => [`--${k}`, v]),
  ) as CSSProperties;
}

/** A colour for a range of values. Leave an end open with null. */
export interface ToneBand {
  from: number | null;
  to: number | null;
  tone: Tone;
  label?: string;
}

/** A value that matters, such as zero for a yield curve: past it, on that side,
 *  the line turns red and the gap is shaded. */
export interface Crossing {
  at: number;
  side: 'above' | 'below';
}
export const crossingBands = ({ at, side }: Crossing): ToneBand[] => [
  { from: null, to: at, tone: side === 'below' ? 'danger' : 'steel' },
  { from: at, to: null, tone: side === 'above' ? 'danger' : 'steel' },
];

/** Market-score zones. Thresholds mirror signalForScore in the engine
 *  (pinned by tests/ui.test.ts) — keep the two in step. */
export const SIGNAL_BANDS: Array<{ from: number; to: number; label: string; tone: Tone }> = [
  { from: 0, to: 30, label: 'Wait', tone: 'danger' },
  { from: 30, to: 40, label: 'Caution', tone: 'reduce' },
  { from: 40, to: 50, label: 'Hold', tone: 'caution' },
  { from: 50, to: 60, label: 'Moderate Buy', tone: 'light-buy' },
  { from: 60, to: 75, label: 'Buy', tone: 'buy' },
  { from: 75, to: 100, label: 'Strong Buy', tone: 'go' },
];

export function signalBand(score: number) {
  return SIGNAL_BANDS.find((b) => score < b.to) ?? SIGNAL_BANDS[SIGNAL_BANDS.length - 1];
}

type Neighbour = { label: string; distance: number; at: number } | null;

/** How far the score sits above the band below it and below the band above it.
 *  Null at either end of the scale. */
export function bandDistances(score: number): { below: Neighbour; above: Neighbour } {
  const i = SIGNAL_BANDS.indexOf(signalBand(score));
  const band = SIGNAL_BANDS[i];
  return {
    below: i > 0 ? { label: SIGNAL_BANDS[i - 1].label, distance: score - band.from, at: band.from } : null,
    above: i < SIGNAL_BANDS.length - 1 ? { label: SIGNAL_BANDS[i + 1].label, distance: band.to - score, at: band.to } : null,
  };
}

/** A location's score starts at a neutral 50 and isn't a buying signal, so it has its
 *  own colours: green from 70, amber from 40, red below. The market score and its
 *  gauges all use signalBand, so 37 is the same orange on the dial and on a gauge. */
export function locationTone(score: number): Tone {
  if (score >= 70) return 'go';
  return score >= 40 ? 'caution' : 'danger';
}

export type StatusKind = 'success' | 'warning' | 'danger';

export const STATUS_META: Record<StatusKind, { label: string; tone: Tone }> = {
  success: { label: 'On target', tone: 'go' },
  warning: { label: 'Watch', tone: 'caution' },
  danger: { label: 'Past warning', tone: 'danger' },
};

/** The engine's own verdict on a reading (classifyIndicator) as a status. Every
 *  page uses this one rule, so no two pages can disagree about an indicator. */
export const SIDE_STATUS: Record<'bullish' | 'neutral' | 'bearish', StatusKind> = {
  bullish: 'success',
  neutral: 'warning',
  bearish: 'danger',
};
