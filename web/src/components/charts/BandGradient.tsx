// A line coloured by its value: one hard-edged stripe per band. Used by both
// graphs, on the server and in the browser.

import { clamp } from '@/lib/chart';
import { paint, type ToneBand } from '@/lib/theme';

export function BandGradient({ id, bands, y }: { id: string; bands: readonly ToneBand[]; y: (value: number) => number }) {
  const at = (value: number | null, open: number) => (value === null ? open : clamp(y(value) / 100, 0, 1));
  return (
    <linearGradient id={id} gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="0" y2="100">
      {[...bands]
        .sort((a, b) => (b.from ?? -Infinity) - (a.from ?? -Infinity))
        .flatMap((b) => [
          <stop key={`${b.from}t`} offset={at(b.to, 0)} style={{ stopColor: paint(b.tone) }} />,
          <stop key={`${b.from}b`} offset={at(b.from, 1)} style={{ stopColor: paint(b.tone) }} />,
        ])}
    </linearGradient>
  );
}
