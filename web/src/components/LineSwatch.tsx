// A short sample of a chart line for legends and labels: solid, dashed or
// dotted. No hooks, so server pages and client charts can both use it.

export function LineSwatch({ color, dash }: { color: string; dash?: string }) {
  return (
    <svg width="18" height="6" viewBox="0 0 18 6" aria-hidden className="shrink-0">
      <line x1="1.5" y1="3" x2="16.5" y2="3" stroke={color} strokeWidth={2} strokeDasharray={dash} strokeLinecap="round" />
    </svg>
  );
}

/** Dash patterns shared by the BTC chart and the key-level markers. */
export const AVG_200W_DASH = '5 4';
export const REALIZED_DASH = '0.5 3.5';
