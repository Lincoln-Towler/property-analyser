// The Bitcoin price levels, highest first, each with what the signal would say
// there at today's flags. The price sits among them where it belongs.

import type { ReactNode } from 'react';
import type { BtcKeyLevel } from '@/lib/btc';
import { BTC_INDICATOR_LABEL, type BtcIndicatorKey } from '@/lib/btc-indicators';
import {
  BTC_DRIFT_WARN_PCT,
  btcSignalForScore,
  buildLadder,
  effectiveScore,
  levelDrift,
  signalName,
  signalTone,
  tidyLabel,
  type LadderMarker,
} from '@/lib/btc-view';
import { fmtSigned, fmtUsd } from '@/lib/format';
import { paint, vars } from '@/lib/theme';
import { Dot } from './ui';

interface LevelLadderProps {
  levels: BtcKeyLevel[];
  price: number;
  /** The signal's own score today, for the price's row. */
  score: number;
  band: string | null;
  /** The active flags' sum, before the cap. */
  modifier: number;
  /** The live averages. Given, each one takes its place among the levels, and a
   *  level named after one says when the two have drifted apart. */
  live?: Record<BtcIndicatorKey, number | null> | null;
  /** Add how far each level is from the price, and let its notes open. */
  detailed?: boolean;
}

export function LevelLadder({ levels, price, score, band, modifier, live = null, detailed = false }: LevelLadderProps) {
  const far = (pct: number | null) => (pct === null ? '' : `${fmtSigned(pct, Math.abs(pct) < 10 ? 1 : 0)}%`);
  const markers = (Object.keys(BTC_INDICATOR_LABEL) as BtcIndicatorKey[]).flatMap((key): LadderMarker[] => {
    const value = live?.[key];
    return value == null ? [] : [{ key, label: BTC_INDICATOR_LABEL[key], value }];
  });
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
              <span>{row.marker.label} today</span>
              <span className="far">
                <small>{far(row.distancePct)}</small>
              </span>
            </li>
          );
        }
        const { level } = row;
        const at = effectiveScore(level.base_score, modifier);
        const signal = btcSignalForScore(at);
        const drift = levelDrift(level, live);
        const line: ReactNode = (
          <>
            <i aria-hidden />
            <b>{fmtUsd(level.level_usd)}</b>
            <span>{tidyLabel(level.label)}</span>
            <span className="far">
              {at.toFixed(1)}
              {detailed && <small>{far(row.distancePct)}</small>}
            </span>
          </>
        );
        const key = `${level.level_usd}-${level.label}`;
        const colour = vars({ c: paint(signalTone(signal)) });
        if (!detailed) {
          return (
            <li key={key} style={colour}>
              {line}
            </li>
          );
        }
        return (
          <li key={key} className="opens" style={colour}>
            <details>
              <summary>{line}</summary>
              <p>
                {signalName(signal)}: the band scores {level.base_score.toFixed(1)} and today’s flags make it {at.toFixed(1)}. {level.notes}
              </p>
            </details>
            {drift && Math.abs(drift.pct) > BTC_DRIFT_WARN_PCT && (
              <p>
                <Dot tone="caution" /> The {BTC_INDICATOR_LABEL[drift.key].toLowerCase()} is now {fmtUsd(drift.live)}, {Math.abs(drift.pct)}%{' '}
                {drift.pct > 0 ? 'above' : 'below'} this level.
              </p>
            )}
          </li>
        );
      })}
    </ol>
  );
}
