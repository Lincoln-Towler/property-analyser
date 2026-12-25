// Display formatting shared by every page, so dates, money and indicator
// values read the same everywhere. Pure functions — safe in server and
// client components. Dates are parsed from their ISO parts rather than via
// Date objects so a 'YYYY-MM-DD' never shifts a day across time zones. A full
// timestamp is shown as the day it was in Adelaide.

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const ADELAIDE = new Intl.DateTimeFormat('en-AU', { timeZone: 'Australia/Adelaide', year: 'numeric', month: '2-digit', day: '2-digit' });

/** The day it was in Adelaide, as 'YYYY-MM-DD'. The morning's Bitcoin reading is
 *  stored as '2026-12-24T19:31:08+00:00', which is 25 Dec there. A plain date is
 *  already a day, so it's left alone. */
export function adelaideDay(iso: string): string {
  if (!/^\d{4}-\d{2}-\d{2}[T ]\d/.test(iso)) return iso;
  const at = new Date(iso);
  if (Number.isNaN(at.getTime())) return iso;
  const parts = Object.fromEntries(ADELAIDE.formatToParts(at).map((p) => [p.type, p.value]));
  return `${parts.year}-${parts.month}-${parts.day}`;
}

function isoParts(iso: string): [number, number, number] | null {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(adelaideDay(iso));
  return m ? [Number(m[1]), Number(m[2]), Number(m[3])] : null;
}

/** '2026-11-01' → '1 Nov 2026' */
export function fmtDate(iso: string | null | undefined): string {
  if (!iso) return '—';
  const p = isoParts(iso);
  if (!p) return iso;
  return `${p[2]} ${MONTHS[p[1] - 1]} ${p[0]}`;
}

/** '2026-11-01' → '1 Nov' */
export function fmtDayMonth(iso: string | null | undefined): string {
  if (!iso) return '—';
  const p = isoParts(iso);
  if (!p) return iso;
  return `${p[2]} ${MONTHS[p[1] - 1]}`;
}

/** '2026-11-01' → "Nov '26" */
export function fmtMonthYear(iso: string | null | undefined): string {
  if (!iso) return '—';
  const p = isoParts(iso);
  if (!p) return iso;
  return `${MONTHS[p[1] - 1]} '${String(p[0]).slice(2)}`;
}

/** '2026-11-01' → 'Nov 2026' */
export function fmtMonth(iso: string | null | undefined): string {
  if (!iso) return '—';
  const p = isoParts(iso);
  if (!p) return iso;
  return `${MONTHS[p[1] - 1]} ${p[0]}`;
}

/** ['A'] → 'A', ['A', 'B'] → 'A and B', ['A', 'B', 'C'] → 'A, B and C'. */
export function joinNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? '';
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** 1.3 → '+1.3', -4.41 → '−4.4', and 0 → '0.0' with no sign. A real minus, so
 *  columns of figures line up. */
export function fmtSigned(value: number, digits = 1): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value > 0 ? '+' : '−'}${text}`;
}

/** ISO timestamp → "6:01 am ACDT, 3 Nov": Adelaide time, with its zone. */
export function fmtAdelaideTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const parts = new Intl.DateTimeFormat('en-AU', {
    timeZone: 'Australia/Adelaide',
    hour: 'numeric',
    minute: '2-digit',
    hour12: true,
    timeZoneName: 'short',
    day: 'numeric',
    month: 'numeric',
  }).formatToParts(date);
  const get = (type: Intl.DateTimeFormatPartTypes) => parts.find((p) => p.type === type)?.value ?? '';
  return `${get('hour')}:${get('minute')} ${get('dayPeriod').toLowerCase()} ${get('timeZoneName')}, ${get('day')} ${MONTHS[Number(get('month')) - 1]}`;
}

const LONG_MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];

/** '2026-07-14' → 'July' */
export function monthName(iso: string): string {
  return LONG_MONTHS[Number(iso.slice(5, 7)) - 1] ?? '';
}

const COUNT_WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];

/** 11 → 'eleven', and 13 → '13'. For counts inside a sentence. */
export function countWord(n: number): string {
  return COUNT_WORDS[n] ?? String(n);
}

/** 'SELL / TAKE PROFIT' → 'Sell / take profit'; 'Moderate Buy' → 'Moderate buy'. */
export function sentenceCase(text: string): string {
  const lower = text.toLowerCase();
  return lower.charAt(0).toUpperCase() + lower.slice(1);
}

/** Epoch ms → ISO date, for chart axes that work in timestamps. */
export function tsToIso(ts: number): string {
  return new Date(ts).toISOString().slice(0, 10);
}

/** 'YYYY-MM-DD' → epoch ms at UTC midnight. */
export function isoToTs(iso: string): number {
  const p = isoParts(iso);
  return p ? Date.UTC(p[0], p[1] - 1, p[2]) : Date.parse(iso);
}

/** Australian property prices: 1150000 → '$1.15M', 955000 → '$955K'. */
export function fmtPriceCompact(value: number): string {
  if (Math.abs(value) >= 1_000_000) {
    return `$${(value / 1_000_000).toFixed(2).replace(/\.?0+$/, '')}M`;
  }
  if (Math.abs(value) >= 1000) return `$${Math.round(value / 1000)}K`;
  return `$${Math.round(value)}`;
}

/** Whole dollars with separators: 77704.64 → '$77,705'. */
export function fmtUsd(value: number): string {
  return `$${Math.round(value).toLocaleString('en-US')}`;
}

/** Signal strings from the engine lead with an emoji ('🟡 Hold'); the UI
 *  renders its own coloured badge, so drop the glyph for display. */
export function stripLeadingEmoji(text: string): string {
  return text.replace(/^[^\p{L}\p{N}]+/u, '').trim();
}
