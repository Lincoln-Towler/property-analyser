// Formats by name. A graph is set up on the server and read out in the browser,
// and a function can't be passed between the two, so a graph names the format it
// wants instead: value="percent1" date="month".

import { fmtDate, fmtMonth, fmtPriceCompact, fmtSigned, fmtUsd, sentenceCase } from './format';
import { signalBand } from './theme';

const count = (v: number, digits = 0) =>
  v.toLocaleString('en-AU', { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const VALUE_FORMATS = {
  count: (v: number) => count(v), // 206,821
  // 240K, and 2.4M once it's millions
  thousands: (v: number) => (Math.abs(v) >= 1_000_000 ? `${Number((v / 1_000_000).toFixed(2))}M` : v === 0 ? '0' : `${Number((v / 1000).toFixed(1))}K`),
  percent0: (v: number) => `${v.toFixed(0)}%`,
  percent1: (v: number) => `${v.toFixed(1)}%`,
  percent2: (v: number) => `${v.toFixed(2)}%`,
  percent: (v: number) => `${Number(v.toFixed(2))}%`, // axis steps: 2.5%, 3%
  gap2: (v: number) => `${fmtSigned(v, 2)} pts`, // percentage points between two rates
  gap: (v: number) => (v === 0 ? '0' : fmtSigned(v, Number.isInteger(v) ? 0 : 1)),
  plain: (v: number) => String(Number(v.toFixed(2))),
  decimal2: (v: number) => v.toFixed(2),
  usd: (v: number) => fmtUsd(v), // $48,348
  usd1: (v: number) => `$${count(v, 1)}`,
  usd2: (v: number) => `$${count(v, 2)}`,
  usdK: (v: number) => `$${Number((v / 1000).toFixed(1))}K`,
  price: (v: number) => fmtPriceCompact(v), // $1.15M
  // From $ millions: $537M, and $6.3B once it's billions
  millions: (v: number) => (v === 0 ? '$0' : v >= 1000 ? `$${Number((v / 1000).toFixed(1))}B` : `$${v < 10 ? Number(v.toFixed(1)) : Math.round(v)}M`),
  trillions: (v: number) => `$${(v / 1000).toFixed(1)}T`, // from $ billions
  score: (v: number) => `${v.toFixed(1)}, ${sentenceCase(signalBand(v).label)}`,
} as const;

export type ValueFormat = keyof typeof VALUE_FORMATS;

export const DATE_FORMATS = {
  day: (iso: string) => fmtDate(iso),
  week: (iso: string) => `week to ${fmtDate(iso)}`,
  month: (iso: string) => fmtMonth(iso),
  quarter: (iso: string) => {
    const [month, year] = fmtMonth(iso).split(' ');
    return `${month} quarter ${year}`;
  },
  june: (iso: string) => `June ${iso.slice(0, 4)}`,
} as const;

export type DateFormat = keyof typeof DATE_FORMATS;

export const showValue = (format: ValueFormat, v: number): string => VALUE_FORMATS[format](v);
export const showDate = (format: DateFormat, iso: string): string => DATE_FORMATS[format](iso);
