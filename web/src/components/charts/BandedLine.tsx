// A line coloured by its value: the same line once per band, each cut to its own
// stripe. Used by both graphs, on the server and in the browser.
//
// One line with a striped gradient would be simpler, but Safari puts a gradient in
// the wrong place on a line whose width doesn't scale, as soon as the page scrolls.

import type { SVGProps } from 'react';
import { clamp } from '@/lib/chart';
import { paint, type ToneBand } from '@/lib/theme';

interface BandedLineProps extends Omit<SVGProps<SVGPathElement>, 'y' | 'style'> {
  /** Unique on the page. Each stripe's clip is named after it. */
  id: string;
  bands: readonly ToneBand[];
  /** A value's height in the drawing, 0 at the top to 100. */
  y: (value: number) => number;
}

/** The stripes in view, top to bottom, as heights in the drawing. The outer two run
 *  past its edges, so a line along the very top or foot keeps its full width. */
export function bandStripes(bands: readonly ToneBand[], y: (value: number) => number) {
  const at = (value: number | null, open: number) => (value === null ? open : clamp(y(value), 0, 100));
  return bands
    .map((b) => ({ tone: b.tone, top: at(b.to, 0), foot: at(b.from, 100) }))
    .filter((s) => s.foot > s.top)
    .sort((a, b) => a.top - b.top)
    .map((s) => ({ ...s, top: s.top === 0 ? -20 : s.top, foot: s.foot === 100 ? 120 : s.foot }));
}

export function BandedLine({ id, bands, y, ...line }: BandedLineProps) {
  return bandStripes(bands, y).map((s, i) => (
    <g key={i} clipPath={`url(#${id}${i})`}>
      <clipPath id={`${id}${i}`}>
        <rect x="-10" width="120" y={s.top} height={s.foot - s.top} />
      </clipPath>
      <path {...line} style={{ stroke: paint(s.tone) }} />
    </g>
  ));
}
