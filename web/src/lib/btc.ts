// Data layer for the BTC signal page. The btc_* tables are RLS-locked
// (deny-all for anon), so reads happen server-side with the service-role
// key — the same one the snapshot cron uses. Rendered output is cached by
// ISR like every other page; the key never reaches the browser.

import 'server-only';
import { cache } from 'react';
import { adelaideDay } from './format';
import { supabaseClient } from './supabase';

export interface BtcKeyLevel {
  id: number;
  /** Today's figure. It moves with the 200-week average (btc-levels.ts), so a band is known by its level's id. */
  level_usd: number;
  label: string;
  signal: string;
  base_score: number;
  emoji: string | null;
  source: string | null;
  notes: string | null;
}

/** The 200-week average the levels are set from. */
export interface BtcAverage {
  /** The Sunday it runs to. */
  week_ending: string;
  average_usd: number;
  /** When the daily job last worked it out. */
  checked_at: string;
}

export interface BtcContextFlag {
  flag_key: string;
  flag_label: string;
  category: string | null;
  score_modifier: number;
  current_value: string | null;
  is_active: boolean;
  updated_at: string | null;
}

export interface BtcLogEntry {
  logged_at: string;
  price_usd: number;
  signal: string;
  intensity: string | null;
  score: number;
  base_score: number | null;
  modifier_total: number | null;
  current_band: string | null;
  /** The level of the band that set the score (null = below every level): its id, and what it was that day.
   *  Readings from before 12 Dec 2026 have no id. */
  band_id: number | null;
  band_level: number | null;
}

export interface BtcDailyPoint {
  date: string;
  price: number;
  score: number;
}

/** One Cowen video the workflow has processed. `summary` and `key_levels` are
 *  paraphrased on purpose; transcripts are never stored or shown. */
export interface BtcVideo {
  video_id: string;
  title: string;
  published_at: string | null;
  url: string | null;
  summary: string | null;
  stance: string | null;
  key_levels: string | null;
  status: string;
  attempts: number;
}

/** One row of the log in btc_flag_suggestions: a change that was applied, or couldn't be. */
export interface BtcFlagChange {
  action: string;
  flag_key: string;
  flag_label: string | null;
  score_modifier: number | null;
  reason: string | null;
  status: string;
  apply_note: string | null;
  created_at: string;
}

export interface BtcData {
  /** Highest first. */
  levels: BtcKeyLevel[];
  average: BtcAverage | null;
  flags: BtcContextFlag[];
  latest: BtcLogEntry | null;
  daily: BtcDailyPoint[];
  videos: BtcVideo[];
  changes: BtcFlagChange[];
  fetchedAt: string;
}

const num = (v: unknown): number => Number(v);
const numOrNull = (v: unknown): number | null => (v == null ? null : Number(v));

/** Returns null when Supabase env vars are absent (e.g. CI builds). */
export const getBtcData = cache(async (): Promise<BtcData | null> => {
  const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
  const serviceKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url || !serviceKey) return null;

  const supabase = supabaseClient(url, serviceKey);

  const [levels, average, flags, log, videos, changes] = await Promise.all([
    supabase
      .from('btc_key_levels')
      .select('id, level_usd, label, signal, base_score, emoji, source, notes')
      .order('level_usd', { ascending: false }),
    supabase
      .from('btc_200w_average')
      .select('week_ending, average_usd, checked_at')
      .order('week_ending', { ascending: false })
      .limit(1),
    supabase
      .from('btc_context_flags')
      .select('flag_key, flag_label, category, score_modifier, current_value, is_active, updated_at')
      .order('score_modifier', { ascending: true }),
    supabase
      .from('btc_signal_log')
      .select(
        'logged_at, price_usd, signal, intensity, score, base_score, modifier_total, current_band, band_id, band_level',
      )
      // Trial calls with made-up prices (migration 0019) aren't readings
      .eq('is_test', false)
      .order('logged_at', { ascending: true }),
    supabase
      .from('btc_video_analysis')
      .select('video_id, title, published_at, url, summary, stance, key_levels, status, attempts')
      .order('published_at', { ascending: false })
      .limit(10),
    supabase
      .from('btc_flag_suggestions')
      .select('action, flag_key, flag_label, score_modifier, reason, status, apply_note, created_at')
      .in('status', ['applied', 'failed'])
      .order('created_at', { ascending: false })
      .order('id', { ascending: false })
      .limit(12),
  ]);

  if (levels.error) throw new Error(`btc_key_levels query failed: ${levels.error.message}`);
  if (average.error) throw new Error(`btc_200w_average query failed: ${average.error.message}`);
  if (flags.error) throw new Error(`btc_context_flags query failed: ${flags.error.message}`);
  if (log.error) throw new Error(`btc_signal_log query failed: ${log.error.message}`);
  if (videos.error) throw new Error(`btc_video_analysis query failed: ${videos.error.message}`);
  if (changes.error) throw new Error(`btc_flag_suggestions query failed: ${changes.error.message}`);

  const entries: BtcLogEntry[] = (log.data ?? []).map((r) => ({
    logged_at: r.logged_at,
    price_usd: num(r.price_usd),
    signal: r.signal,
    intensity: r.intensity,
    score: num(r.score),
    base_score: numOrNull(r.base_score),
    modifier_total: numOrNull(r.modifier_total),
    current_band: r.current_band,
    band_id: r.band_id,
    band_level: numOrNull(r.band_level),
  }));

  // One point per day in Adelaide (the last reading that day): a re-run of the
  // workflow can log a second reading on the same day.
  const byDay = new Map<string, BtcDailyPoint>();
  for (const e of entries) {
    const date = adelaideDay(e.logged_at);
    byDay.set(date, { date, price: e.price_usd, score: e.score });
  }

  const [newest] = average.data ?? [];
  return {
    levels: (levels.data ?? []).map((r) => ({
      id: r.id,
      level_usd: num(r.level_usd),
      label: r.label,
      signal: r.signal,
      base_score: num(r.base_score),
      emoji: r.emoji,
      source: r.source,
      notes: r.notes,
    })),
    average: newest ? { ...newest, average_usd: num(newest.average_usd) } : null,
    flags: (flags.data ?? []).map((r) => ({
      flag_key: r.flag_key,
      flag_label: r.flag_label,
      category: r.category,
      score_modifier: num(r.score_modifier),
      current_value: r.current_value,
      is_active: r.is_active,
      updated_at: r.updated_at,
    })),
    latest: entries.length ? entries[entries.length - 1] : null,
    daily: [...byDay.values()],
    videos: (videos.data ?? []).map((r) => ({ ...r, attempts: num(r.attempts) })),
    changes: (changes.data ?? []).map((r) => ({ ...r, score_modifier: numOrNull(r.score_modifier) })),
    fetchedAt: new Date().toISOString(),
  };
});
