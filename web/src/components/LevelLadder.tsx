// The Bitcoin price levels, highest first, each with what the signal would say
// there at today's flags. The price sits among them where it belongs.

import type { BtcKeyLevel } from '@/lib/btc';
import { btcSignalForScore, buildLadder, effectiveScore, signalTone, type LadderMarker } from '@/lib/btc-view';
import { fmtSigned, fmtUsd } from '@/lib/format';
import { paint, vars } from '@/lib/theme';

interface LevelLadderProps {
  levels: BtcKeyLevel[];
  price: number;
  /** The signal's own score today, for the price's row. */
  score: number;
  band: string | null;
  /** The active flags' sum, before the cap. */
  modifier: number;
  markers?: LadderMarker[];
  /** Add how far each level is from the price, and what's known about it. */
  detailed?: boolean;
}

export function LevelLadder({ levels, price, score, band, modifier, markers = [], detailed = false }: LevelLadderProps) {
  const far = (pct: number | null) => (pct === null ? '' : `${fmtSigned(pct, Math.abs(pct) < 10 ? 1 : 0)}%`);
  return (
    <ol className="ladder">
      {buildLadder(levels, price, band, markers).map((row) => {
        if (row.kind === 'price') {
          return (
            <li key="price" className="now">
              <i aria-hidden />
              <b>{fmtUsd(row.price)}</b>
              <span>Price at the last reading</span>
              <span className="far">{score.toFixed(1)}</span>
            </li>
          );
        }
        if (row.kind === 'marker') {
          return (
            <li key={row.marker.key} style={vars({ c: paint(row.marker.key === 'realized_price' ? 'realized' : 'avg') })}>
              <i className="marker" aria-hidden />
              <b>{fmtUsd(row.marker.value)}</b>
              <span>{row.marker.label}</span>
              <span className="far">{far(row.distancePct)}</span>
            </li>
          );
        }
        const { level } = row;
        const at = effectiveScore(level.base_score, modifier);
        return (
          <li key={`${level.level_usd}-${level.label}`} style={vars({ c: paint(signalTone(btcSignalForScore(at))) })}>
            <i aria-hidden />
            <b>{fmtUsd(level.level_usd)}</b>
            <span>{level.label}</span>
            <span className="far">{detailed ? `${at.toFixed(1)}, ${far(row.distancePct)}` : at.toFixed(1)}</span>
            {detailed && level.notes && <small>{level.notes}</small>}
          </li>
        );
      })}
    </ol>
  );
}
