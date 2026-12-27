// Keeps Bitcoin's price levels on its 200-week average. Each level is a percentage
// of the average (btc_key_levels.pct_of_200w_avg), so they all move when a new week
// changes it. The daily job runs this, and set_btc_200w_average() in Supabase saves
// the average and moves the levels (migration 0029).

import { fetchBtcIndicators } from './btc-indicators';
import type { supabaseClient } from './supabase';

/** What was saved, for the job's own report. Throws when it couldn't be. */
export async function updateBtcLevels(supabase: ReturnType<typeof supabaseClient>, now: Date) {
  // Asking from a new day each time keeps yesterday's cached answer out of it
  const live = await fetchBtcIndicators(now.toISOString().slice(0, 10));
  if (live?.avg200w == null || live.week === null) throw new Error('Coin Metrics gave no 200-week average');
  const { data, error } = await supabase.rpc('set_btc_200w_average', { new_week: live.week, new_average: live.avg200w });
  if (error) throw new Error(error.message);
  return { week_ending: live.week, average: Math.round(live.avg200w), levels_moved: data as number };
}
