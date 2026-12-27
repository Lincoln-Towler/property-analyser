import { describe, expect, it } from 'vitest';
import { computeIndicators, indicatorsOnDates, parseCoinMetrics, type BtcIndicatorDay } from '../src/lib/btc-indicators';

// Consecutive days from a start date, with a price for each.
function days(start: string, count: number, price: (i: number, date: string) => number, mvrv: number | null = 2): BtcIndicatorDay[] {
  const t0 = Date.parse(`${start}T00:00:00Z`);
  return Array.from({ length: count }, (_, i) => {
    const date = new Date(t0 + i * 86_400_000).toISOString().slice(0, 10);
    return { date, price: price(i, date), mvrv };
  });
}
const isSunday = (date: string) => new Date(`${date}T00:00:00Z`).getUTCDay() === 0;

describe('btc indicators', () => {
  it('reads Coin Metrics rows, which arrive as strings, oldest first', () => {
    const rows = [
      { asset: 'btc', time: '2026-12-10T00:00:00.000000000Z', PriceUSD: '47010.35', CapMVRVCur: '0.9162' },
      { asset: 'btc', time: '2026-12-09T00:00:00.000000000Z', PriceUSD: '49518.17' }, // no MVRV that day
      { asset: 'btc', time: 'bad', PriceUSD: '1' },
      { asset: 'btc', time: '2026-12-08T00:00:00.000000000Z' }, // no price
      null,
    ];
    expect(parseCoinMetrics(rows)).toEqual([
      { date: '2026-12-09', price: 49518.17, mvrv: null },
      { date: '2026-12-10', price: 47010.35, mvrv: 0.9162 },
    ]);
  });

  it('averages the last 200 Sunday closes, and has no average before 200 weeks', () => {
    // 2022-05-08 is a Sunday. Each Sunday closes at its week number (1, 2, 3, …); other days at 0.
    let week = 0;
    const series = days('2022-05-08', 1500, (_, date) => (isSunday(date) ? ++week : 0));
    const out = computeIndicators(series, '2022-05-08')!;
    // 1,500 days hold 215 Sundays: the last 200 are weeks 16…215, averaging 115.5
    expect(week).toBe(215);
    expect(out.avg200w).toBeCloseTo(115.5, 9);
    // It runs to the last Sunday, here the day before the data ends
    expect([out.week, out.asOf]).toEqual(['2026-06-14', '2026-06-15']);
    // Day 1,393 (index 1,393) is the 200th Sunday: the first average, of weeks 1…200
    expect(out.series[1392].avg200w).toBeNull();
    expect(out.series[1393].avg200w).toBeCloseTo(100.5, 9);
    // The average holds between Sundays
    expect(out.series[1394].avg200w).toBeCloseTo(100.5, 9);
  });

  it('works out the realized price as price over MVRV, carried over a missing day', () => {
    const series = days('2026-12-01', 3, () => 50000);
    series[2].mvrv = null;
    const out = computeIndicators(series, '2026-12-02')!;
    expect(out.realized).toBe(25000);
    expect(out.asOf).toBe('2026-12-03');
    expect([out.avg200w, out.week]).toEqual([null, null]); // three days isn't 200 weeks
    expect(out.series.map((p) => p.date)).toEqual(['2026-12-02', '2026-12-03']);
    expect(out.series[1].realized).toBe(25000);
    expect(computeIndicators([], '2026-12-01')).toBeNull();
  });

  it('lines the series up with the chart days, carrying the latest value forward', () => {
    const series = [
      { date: '2026-12-01', avg200w: 1, realized: 10 },
      { date: '2026-12-03', avg200w: 3, realized: 30 },
    ];
    expect(indicatorsOnDates(series, ['2026-11-30', '2026-12-01', '2026-12-02', '2026-12-05'])).toEqual([
      { avg200w: null, realized: null },
      { avg200w: 1, realized: 10 },
      { avg200w: 1, realized: 10 },
      { avg200w: 3, realized: 30 },
    ]);
  });
});
