// Turns Claude's answers into rows for btc_video_analysis and btc_flag_suggestions.
// Suggestions are checked before saving: only Cowen's own views count, unknown flags are
// dropped, duplicates of existing flags become updates, and modifiers are kept between
// -0.5 and +0.5.
const built = $('Build Claude request').all();
const CATEGORIES = new Set(['CYCLE', 'MACRO', 'ON_CHAIN']);
const clamp = n => Math.max(-0.5, Math.min(0.5, Math.round(Number(n) * 10) / 10));
const slug = s => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 80);
const text = (s, max) => (s && String(s).trim()) ? String(s).trim().slice(0, max) : null;

const videos = [];
const suggestions = [];

$input.all().forEach((item, i) => {
  const b = built[i].json;
  const row = {
    video_id: b.video_id, title: b.title, published_at: b.published_at, url: b.url,
    transcript_chars: b.transcript_chars || null, attempts: b.attempts || 1,
    summary: null, stance: null, key_levels: null, model: null, status: 'failed', error: null,
  };

  try {
    if (b.error) throw new Error(b.error);
    const r = item.json;
    if (r.error || !Array.isArray(r.content)) throw new Error('Claude request failed: ' + JSON.stringify(r.error || r).slice(0, 300));
    if (r.stop_reason !== 'end_turn') throw new Error('Claude stopped early: ' + r.stop_reason);
    const answer = JSON.parse(r.content.find(c => c.type === 'text').text);

    row.summary = text(answer.summary, 1200);
    row.stance = ['bullish', 'bearish', 'neutral', 'mixed'].includes(answer.stance) ? answer.stance : null;
    row.key_levels = text(answer.key_levels, 500);
    row.model = r.model || null;
    row.status = 'analysed';

    // A video of other people changes nothing, and nor does a guest's view in one of his own
    const cowenSpeaks = ['cowen', 'cowen_and_guests'].includes(answer.who_speaks);
    const his = cowenSpeaks ? (answer.suggestions || []).filter(s => s.from_guest === false) : [];

    const known = new Map(b.flags.map(f => [f.flag_key, f]));
    for (const s of his.slice(0, 8)) {
      const flag_key = slug(s.flag_key);
      const size = Number.isFinite(s.score_modifier) ? clamp(s.score_modifier) : null;
      let action = s.action;
      if (!flag_key || !['add', 'update', 'retire'].includes(action)) continue;
      if (action === 'add' && known.has(flag_key)) action = 'update';
      // A flag that's switched off or has no size does nothing, so it never takes one of the 20 places
      if (action === 'add' && (!size || s.is_active === false)) continue;
      if (action === 'update' && size === 0) action = 'retire';
      if (action !== 'add' && !known.has(flag_key)) continue;             // can't change a flag that doesn't exist
      if (action === 'retire' && known.get(flag_key).is_active === false) continue; // already retired
      if (suggestions.some(x => x.video_id === b.video_id && x.flag_key === flag_key)) continue; // one change per flag per video

      suggestions.push({
        video_id: b.video_id,
        action,
        flag_key,
        flag_label: text(s.flag_label, 200),
        category: CATEGORIES.has(s.category) ? s.category : null,
        current_value: text(s.current_value, 500),
        score_modifier: action === 'retire' ? null : size,
        is_active: action === 'retire' ? false : action === 'add' ? true : (typeof s.is_active === 'boolean' ? s.is_active : null),
        reason: text(s.reason, 500),
      });
    }
  } catch (e) {
    row.error = String(e.message || e).slice(0, 500);
  }
  videos.push(row);
});

// If several videos in this run suggest a change to the same flag, keep only the newest video's
// (videos are processed oldest first, so later entries win).
const newest = new Map();
for (const s of suggestions) newest.set(s.flag_key, s);

// Rows apply in the order they're saved, so retire first: that frees room before anything is added.
const order = { retire: 0, update: 1, add: 2 };
const ordered = [...newest.values()].sort((a, b) => order[a.action] - order[b.action]);

return [{ json: { videos, suggestions: ordered } }];
