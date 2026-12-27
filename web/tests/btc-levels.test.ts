// The daily job's update of Bitcoin's price levels (lib/btc-levels.ts), on a fake
// network: what it works out from Coin Metrics, and what it sends the database.

import { afterEach, describe, expect, it, vi } from 'vitest';
import { updateBtcLevels } from '../src/lib/btc-levels';
import { supabaseClient } from '../src/lib/supabase';

const MONDAY = new Date('2026-12-28T21:00:05Z');
const LAST_SUNDAY = '2026-12-27';

/** Every close is $1,000 but the last Sunday's $201,000, so 200 weeks average $2,000. */
function closes(from: string) {
  const data: Array<Record<string, string>> = [];
  for (let t = Date.parse(from); t <= Date.parse(LAST_SUNDAY); t += 86_400_000) {
    const time = new Date(t).toISOString();
    data.push({ asset: 'btc', time, PriceUSD: time.startsWith(LAST_SUNDAY) ? '201000' : '1000' });
  }
  return data;
}

/** Answers for both, and returns what the database is sent. */
function network(coinMetrics: (url: URL) => Response, database = () => new Response('13', { status: 200 })) {
  const sent: unknown[] = [];
  vi.stubGlobal('fetch', async (address: string, init?: RequestInit) => {
    const url = new URL(address);
    if (url.hostname === 'community-api.coinmetrics.io') return coinMetrics(url);
    sent.push([url.pathname, JSON.parse(String(init?.body))]);
    return database();
  });
  return sent;
}
const answers = (url: URL) => Response.json({ data: closes(url.searchParams.get('start_time')!) });
const update = () => updateBtcLevels(supabaseClient('https://example.supabase.co', 'key'), MONDAY);
afterEach(() => vi.unstubAllGlobals());

describe('updating the Bitcoin price levels', () => {
  it('sends the database the average and the Sunday it runs to', async () => {
    const sent = network(answers);
    expect(await update()).toEqual({ week_ending: LAST_SUNDAY, average: 2000, levels_moved: 13 });
    expect(sent).toEqual([['/rest/v1/rpc/set_btc_200w_average', { new_week: LAST_SUNDAY, new_average: 2000 }]]);
  });

  it('leaves the levels alone when Coin Metrics has no answer, or not enough history', async () => {
    const down = network(() => new Response('', { status: 503 }));
    await expect(update()).rejects.toThrow('Coin Metrics gave no 200-week average');
    expect(down).toEqual([]);
    const short = network(() => Response.json({ data: closes('2026-01-01') }));
    await expect(update()).rejects.toThrow('Coin Metrics gave no 200-week average');
    expect(short).toEqual([]);
  });

  it('gives the database’s own reason when it refuses the average', async () => {
    const message = 'The 200-week average can’t have gone from 68694.64 to 2000 in 1 week(s)';
    network(answers, () => Response.json({ code: 'P0001', message }, { status: 400 }));
    await expect(update()).rejects.toThrow(message);
  });
});
