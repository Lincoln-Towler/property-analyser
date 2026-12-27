// What opens from the Bitcoin page: the price levels, how the score is made, each
// group of flags, the flags' recent changes and each video.

import type { ReactNode } from 'react';
import type { BtcContextFlag, BtcData, BtcFlagChange, BtcLogEntry, BtcVideo } from '@/lib/btc';
import type { BtcIndicators } from '@/lib/btc-indicators';
import {
  BTC_BAND_BUFFER,
  BTC_MAX_ACTIVE_FLAGS,
  BTC_MODIFIER_CAP,
  BTC_SIGNALS,
  CATEGORY_LABEL,
  CHANGE_LABEL,
  bandHoldText,
  btcSignalForScore,
  changeName,
  flagsSentence,
  nearestLevels,
  signalBuild,
  signalName,
  signalTone,
  stanceTone,
  tidyLabel,
  type BandMoves,
  type FlagGroup,
} from '@/lib/btc-view';
import { fmtDate, fmtDayMonth, fmtSigned, fmtUsd, sentenceCase } from '@/lib/format';
import { paintFill, vars } from '@/lib/theme';
import { LevelLadder } from './LevelLadder';
import { Panel } from './Panels';
import { Dot, Facts, Figures, Fold, ScoreSteps, Source, Status } from './ui';

export const videoPanel = (v: BtcVideo) => `video-${v.video_id}`;

/** How far a level is from the price: '$45,000' and '−6.9%'. */
function Level({ at, price }: { at: number; price: number }) {
  return (
    <>
      {fmtUsd(at)}
      <small>{fmtSigned(((at - price) / price) * 100)}% from here</small>
    </>
  );
}

export function LevelsPanel({
  data,
  latest,
  moves,
  flagTotal,
  indicators,
}: {
  data: BtcData;
  latest: BtcLogEntry;
  moves: BandMoves;
  flagTotal: number;
  indicators: BtcIndicators | null;
}) {
  const holds = bandHoldText(moves);
  const { support, resistance } = nearestLevels(data.levels, latest.price_usd);
  return (
    <Panel id="levels" title="Price levels">
      <p>
        The band the price is in sets the score. It changes only once the price is {BTC_BAND_BUFFER * 100}% past a level, so a small move across one can’t
        flip the signal back and forth.
      </p>
      {data.average && (
        <p>
          Each level is a set percentage of Bitcoin’s 200-week average, which was {fmtUsd(data.average.average_usd)} on {fmtDayMonth(data.average.week_ending)}.
          They all move with it once a week.
        </p>
      )}
      <Facts
        items={[
          ...(support === null ? [] : [['Support', <Level key="s" at={support} price={latest.price_usd} />] as [string, ReactNode]]),
          ...(resistance === null ? [] : [['Resistance', <Level key="r" at={resistance} price={latest.price_usd} />] as [string, ReactNode]]),
          ...(holds ? [['This band holds', holds] as [string, ReactNode]] : []),
        ]}
      />
      <h3>Every level, at today’s flags</h3>
      <p>The number is the score out of 10 there. Tap a level for what’s behind it.</p>
      <div className="mt-4">
        <LevelLadder
          detailed
          levels={data.levels}
          price={latest.price_usd}
          score={latest.score}
          modifier={flagTotal}
          realized={indicators?.realized}
        />
      </div>
      <Figures
        title="Recent readings"
        head={['Day', 'Price and score']}
        rows={data.daily
          .slice(-10)
          .reverse()
          .map((d) => [fmtDate(d.date), `${fmtUsd(d.price)}, ${d.score.toFixed(1)}`])}
      />
      {indicators && (
        <p className="note">
          The 200-week average and realized price are Coin Metrics community data, to {fmtDayMonth(indicators.asOf)}. Its realized price can differ from the
          figure Cowen quotes.
        </p>
      )}
    </Panel>
  );
}

export function BuildPanel({ latest, groups }: { latest: BtcLogEntry; groups: FlagGroup[] }) {
  const { base_score: base, modifier_total: modifier, score } = latest;
  if (base === null || modifier === null) return null;
  const now = btcSignalForScore(score);
  return (
    <Panel id="build" title={`How ${score.toFixed(1)} is made`}>
      <p>
        The band the price is in scores {base.toFixed(1)}. {flagsSentence(modifier)}
      </p>
      <ScoreSteps start={base} startLabel="Price band" steps={signalBuild(base, modifier, score, groups)} total={score} totalLabel="Score" tone={signalTone(now)} />
      <p>
        Each flag can count for 0.5 at most, and all of them together for {BTC_MODIFIER_CAP}.
      </p>
      <h3>What each score means</h3>
      <ul className="bands mt-3" style={vars({ n: BTC_SIGNALS.length })}>
        {[...BTC_SIGNALS].reverse().map((s, i, all) => (
          <li key={s.signal} aria-current={s.signal === now ? 'true' : undefined} style={vars({ c: paintFill(signalTone(s.signal)) })}>
            <i />
            <b>{signalName(s.signal)}</b>
            <span>{all[i + 1] ? `${s.from} to ${all[i + 1].from}` : `${s.from} or more`}</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

function FlagRow({ flag: f }: { flag: BtcContextFlag }) {
  const size = Math.min(1, Math.abs(f.score_modifier) / 0.5) * 50;
  return (
    <div>
      <dt>
        {tidyLabel(f.flag_label)}
        {f.current_value && <small>{f.current_value}</small>}
        <small>Updated {fmtDate(f.updated_at)}</small>
      </dt>
      <span className="lane centred" aria-hidden>
        <i style={vars({ from: `${f.score_modifier < 0 ? 50 - size : 50}%`, size: `${size}%`, c: paintFill(f.score_modifier < 0 ? 'danger' : 'go') })} />
      </span>
      <dd>{fmtSigned(f.score_modifier)}</dd>
    </div>
  );
}

export function FlagsPanel({ group: g, retired }: { group: FlagGroup; retired: BtcContextFlag[] }) {
  const name = CATEGORY_LABEL[g.category] ?? g.category;
  return (
    <Panel id={`flags-${g.category}`} title={`${name} flags`}>
      <div className="big">{fmtSigned(g.net)}</div>
      <p className="unit mt-1">
        {g.bearishCount} bearish and {g.bullishCount} bullish
      </p>
      <dl className="steps flags">
        {g.flags.map((f) => (
          <FlagRow key={f.flag_key} flag={f} />
        ))}
      </dl>
      {retired.length > 0 && (
        <Fold title={`${retired.length} retired`}>
          <dl className="pairs">
            {retired.map((f) => (
              <div key={f.flag_key}>
                <dt>
                  {tidyLabel(f.flag_label)}
                  <small>Off since {fmtDate(f.updated_at)}</small>
                </dt>
                <dd>{fmtSigned(f.score_modifier)}</dd>
              </div>
            ))}
          </dl>
        </Fold>
      )}
      <p className="note">
        Our own summaries of what Benjamin Cowen covers in his videos. Each flag counts for 0.5 at most, and at most {BTC_MAX_ACTIVE_FLAGS} are on at once.
      </p>
    </Panel>
  );
}

export function ChangesPanel({ changes, flags }: { changes: BtcFlagChange[]; flags: BtcContextFlag[] }) {
  if (!changes.length) return null;
  return (
    <Panel id="changes" title="Recent flag changes">
      <p>Made automatically each morning from new videos, newest first.</p>
      <ul className="log">
        {changes.map((c, i) => {
          const retired = c.action === 'retire' || c.score_modifier === null;
          return (
            <li key={`${c.created_at}-${c.flag_key}-${i}`}>
              <Dot tone={retired ? 'steel' : c.score_modifier! < 0 ? 'danger' : 'go'} />
              <div>
                <b>{tidyLabel(changeName(c, flags))}</b>
                <small>
                  {CHANGE_LABEL[c.action] ?? sentenceCase(c.action)} {fmtDate(c.created_at)}. {c.reason}
                </small>
                {c.status === 'failed' && (
                  <small>
                    <Status tone="danger">Not applied: {c.apply_note}</Status>
                  </small>
                )}
                {c.status === 'applied' && c.apply_note && <small>{c.apply_note}</small>}
              </div>
              <span className="figure">{retired ? 'Off' : fmtSigned(c.score_modifier!)}</span>
            </li>
          );
        })}
      </ul>
    </Panel>
  );
}

export function VideoPanel({ video: v }: { video: BtcVideo }) {
  return (
    <Panel id={videoPanel(v)} title={v.title}>
      <p className="mt-0!">
        {v.stance && <Status tone={stanceTone(v.stance)}>{sentenceCase(v.stance)}</Status>} {fmtDate(v.published_at)}
      </p>
      {v.summary && <p>{v.summary}</p>}
      {v.key_levels && (
        <>
          <h3>Levels he mentions</h3>
          <p>{v.key_levels}</p>
        </>
      )}
      <p className="note">
        An AI-written summary, not his words. {v.url && <Source href={v.url}>Watch the video</Source>}
      </p>
    </Panel>
  );
}
