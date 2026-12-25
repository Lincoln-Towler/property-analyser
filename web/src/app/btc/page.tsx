import type { Metadata } from 'next';
import { getBtcData, type BtcLogEntry } from '@/lib/btc';
import { fetchBtcIndicators, indicatorsOnDates } from '@/lib/btc-indicators';
import {
  BTC_BAND_BUFFER,
  BTC_MODIFIER_CAP,
  CATEGORY_LABEL,
  bandMoves,
  flagsSentence,
  groupFlags,
  holdPosition,
  levelZones,
  scorePosition,
  shortLabel,
  signalName,
  signalNotes,
  signalSteps,
  signalTone,
  stanceTone,
  type BandMoves,
  type FlagGroup,
  type LevelZone,
} from '@/lib/btc-view';
import { toPoints } from '@/lib/chart';
import { countWord, fmtAdelaideTime, fmtDate, fmtDayMonth, fmtSigned, fmtUsd, monthName, sentenceCase } from '@/lib/format';
import { paint, paintFill, vars } from '@/lib/theme';
import { BTC_USEFUL_LINKS, linkHost } from '@/lib/useful-links';
import { BuildPanel, ChangesPanel, FlagsPanel, LevelsPanel, VideoPanel, videoPanel } from '@/components/BtcPanels';
import { Plot } from '@/components/charts/Plot';
import { Chevron, OutIcon } from '@/components/icons';
import { SetupNotice } from '@/components/SetupNotice';
import { Big, CardHead, Colophon, Dot, Notice, PageTitle, PanelLink, SectionHead, Status } from '@/components/ui';

export const revalidate = 3600;
export const metadata: Metadata = { title: 'Bitcoin' };

/* ---------- where the price sits in its band ---------- */

function BandCard({ latest, moves, zones }: { latest: BtcLogEntry; moves: BandMoves; zones: LevelZone[] }) {
  const at = holdPosition(moves, latest.price_usd);
  const own = zones.findIndex((z) => z.from === moves.floor);
  // Each end takes the colour of the signal the price would move into there.
  const [under, here, over] = [zones[own - 1], zones[own], zones[own + 1]].map((z) => paint((z ?? zones[own]).tone));
  return (
    <PanelLink to="levels" className="card span6">
      <CardHead opens>{latest.current_band ? shortLabel(latest.current_band) : 'Below every level'}</CardHead>
      {at === null ? (
        <span className="note">
          {moves.floor === null
            ? `The price is under every level, so the lowest band’s score applies until it reaches ${fmtUsd(moves.upAt ?? 0)}.`
            : `The top band. It holds while the price stays above ${fmtUsd(moves.downBelow ?? 0)}.`}
        </span>
      ) : (
        <>
          <span className="note">The band holds while the price stays in this range.</span>
          <span className="channel" aria-hidden>
            <i style={vars({ size: '100%', c: `linear-gradient(90deg, ${under}, ${here} 22%, ${here} 78%, ${over})` })} />
            <b className="knob" style={vars({ at: `${at * 100}%` })} />
          </span>
          <span className="ends">
            <span>{fmtUsd(moves.downBelow!)}</span>
            <span>{fmtUsd(moves.upAt!)}</span>
          </span>
        </>
      )}
    </PanelLink>
  );
}

/* ---------- how the score is made ---------- */

function BuildCard({ latest }: { latest: BtcLogEntry }) {
  const { base_score: base, modifier_total: modifier, score } = latest;
  if (base === null || modifier === null) return null;
  const [low, high] = [scorePosition(Math.min(base, score)), scorePosition(Math.max(base, score))];
  return (
    <PanelLink to="build" className="card span6">
      <CardHead opens>How {score.toFixed(1)} is made</CardHead>
      <span className="note">
        The price band scores {base.toFixed(1)}. {flagsSentence(modifier)}
      </span>
      <span className="channel" aria-hidden>
        <i className={high > low ? 'before' : undefined} style={vars({ size: `${low}%`, c: paintFill(signalTone(latest.signal)) })} />
        {high > low && <i className="after" style={{ ...vars({ from: `${low}%`, size: `${high - low}%`, c: paintFill(score < base ? 'danger' : 'go') }), opacity: 0.6 }} />}
      </span>
      <span className="ends">
        <span>1</span>
        <span>10</span>
      </span>
    </PanelLink>
  );
}

/* ---------- the flags ---------- */

function FlagCard({ group: g, most, n }: { group: FlagGroup; most: number; n: number }) {
  return (
    <PanelLink to={`flags-${g.category}`} className="card span4 wide" style={vars({ n })}>
      <CardHead opens>{CATEGORY_LABEL[g.category] ?? g.category}</CardHead>
      <Big>{fmtSigned(g.net)}</Big>
      <span className="lean" aria-hidden>
        <span>
          <i style={vars({ c: paintFill('danger'), p: Math.abs(g.bearishSum) / most })} />
        </span>
        <span>
          <i style={vars({ c: paintFill('go'), p: g.bullishSum / most })} />
        </span>
      </span>
      <span className="ends mt-2.5!">
        <span>{g.bearishCount} bearish</span>
        <span>{g.bullishCount} bullish</span>
      </span>
    </PanelLink>
  );
}

/* ---------- the page ---------- */

export default async function BtcPage() {
  const data = await getBtcData();
  // Bitcoin's tables are closed to the public key
  if (!data) return <SetupNotice second="SUPABASE_SERVICE_ROLE_KEY" />;
  const { levels, flags, latest, daily, videos, changes } = data;
  if (!latest) {
    return (
      <>
        <PageTitle title="Bitcoin" />
        <Notice status="warning">The signal hasn’t had a reading yet, so there’s nothing to show.</Notice>
      </>
    );
  }

  const groups = groupFlags(flags);
  const flagTotal = Math.round(groups.reduce((sum, g) => sum + g.net, 0) * 10) / 10;
  const active = groups.reduce((sum, g) => sum + g.flags.length, 0);
  const most = Math.max(0.1, ...groups.flatMap((g) => [Math.abs(g.bearishSum), g.bullishSum]));
  const moves = bandMoves(levels, latest.band_level);
  const zones = levelZones(levels, flagTotal);
  const steps = signalSteps(zones);

  // The live 200-week average and realized price. Shown, never scored.
  const indicators = await fetchBtcIndicators(daily[0].date);
  const averages = indicators ? indicatorsOnDates(indicators.series, daily.map((d) => d.date)) : [];
  const line = (key: 'avg200w' | 'realized') => toPoints(daily.flatMap((d, i) => (averages[i]?.[key] == null ? [] : [{ date: d.date, value: averages[i][key]! }])));
  const [average, realized] = [line('avg200w'), line('realized')];
  const live = indicators && { '200w_avg': indicators.avg200w, realized_price: indicators.realized };
  const notes = signalNotes({ latest, levels, flagTotal, live, now: new Date() });

  const watched = videos.filter((v) => v.status === 'analysed').slice(0, 3);
  const [firstDay, lastDay] = [daily[0].date, daily[daily.length - 1].date];
  const since = `Since ${monthName(firstDay)}${firstDay.slice(0, 4) === lastDay.slice(0, 4) ? '' : ` ${firstDay.slice(0, 4)}`}`;
  // The colours on the price line, lowest first, for its key.
  const colours = steps.map((s) => paint(s.tone));

  return (
    <>
      <PageTitle
        title={
          <>
            <span className="sr-only">Bitcoin at </span>
            {fmtUsd(latest.price_usd)}
          </>
        }
      >
        <strong>
          <Status tone={signalTone(latest.signal)}>
            {signalName(latest.signal)}, {latest.score.toFixed(1)} out of 10.
          </Status>
        </strong>{' '}
        {latest.intensity && `${latest.intensity.replace(' — ', ': ')}.`}
      </PageTitle>

      {notes.length > 0 && (
        <section className="card mb-3.5">
          <ul className="advice mt-0!">
            {notes.map((note) => (
              <li key={note}>
                <Dot tone="caution" />
                {note}
              </li>
            ))}
          </ul>
        </section>
      )}

      <div className="deck">
        <section className="card span12">
          <div className="hd">
            <h2>{since}</h2>
            <PanelLink to="levels" className="push side">
              All levels <Chevron />
            </PanelLink>
          </div>
          <p className="note mt-3! sm:mt-1!">The price takes the colour of today’s signal at that level.</p>
          <ul className="legend mt-2">
            <li>
              <i className="key-line" style={vars({ c: `linear-gradient(90deg, ${colours.join(', ')})` })} aria-hidden /> Price
            </li>
            {average.length > 1 && (
              <li>
                <i className="key-line" style={vars({ c: paint('avg') })} aria-hidden /> 200-week average
              </li>
            )}
            {realized.length > 1 && (
              <li>
                <i className="key-line" style={vars({ c: paint('realized') })} aria-hidden /> Realized price
              </li>
            )}
          </ul>
          <Plot
            label={`Bitcoin’s price ${since.toLowerCase()}, latest ${fmtUsd(latest.price_usd)}. The bands show the signal at each price.`}
            lines={[
              { points: toPoints(daily.map((d) => ({ date: d.date, value: d.price }))), tone: signalTone(latest.signal), bands: steps, name: 'Price', width: 3 },
              ...(average.length > 1 ? [{ points: average, tone: 'avg' as const, name: '200-week average', width: 2 }] : []),
              ...(realized.length > 1 ? [{ points: realized, tone: 'realized' as const, name: 'Realized price', width: 2 }] : []),
            ]}
            value="usd"
            tick="usdK"
            date="day"
            fill="none"
            ladder={steps}
            include={steps.flatMap((s) => [s.from, s.to].flatMap((v) => (v === null ? [] : [v * 0.95, v * 1.08])))}
            height={380}
            phoneHeight={300}
          />
        </section>
        <BandCard latest={latest} moves={moves} zones={zones} />
        <BuildCard latest={latest} />
      </div>

      <SectionHead
        title="What’s pulling on it"
        side={
          changes.length > 0 && (
            <PanelLink to="changes" className="push">
              Recent changes <Chevron />
            </PanelLink>
          )
        }
      >
        {active === 0
          ? 'No flags right now. They come from Benjamin Cowen’s new videos, checked each morning.'
          : `${sentenceCase(countWord(active))} ${active === 1 ? 'flag' : 'flags'}, updated each morning from Benjamin Cowen’s new videos. Together they can move the score by ${BTC_MODIFIER_CAP} at most.`}
      </SectionHead>
      <div className="deck tiles">
        {groups.map((g, n) => (
          <FlagCard key={g.category} group={g} most={most} n={n} />
        ))}
      </div>

      {watched.length > 0 && (
        <>
          <SectionHead title="Latest from Benjamin Cowen">AI-written summaries, not his words.</SectionHead>
          <div className="deck">
            {watched.map((v, n) => (
              <PanelLink key={v.video_id} to={videoPanel(v)} className="card span4 brief" style={vars({ n })}>
                <CardHead opens>{v.title}</CardHead>
                <span className="meta">
                  {v.stance && <Status tone={stanceTone(v.stance)}>{sentenceCase(v.stance)}</Status>}
                  <span>{fmtDate(v.published_at)}</span>
                </span>
                {v.summary && <span className="gist">{v.summary}</span>}
              </PanelLink>
            ))}
          </div>
        </>
      )}

      {BTC_USEFUL_LINKS.length > 0 && (
        <>
          <SectionHead title="Useful links">Other people’s sites. They open in a new tab.</SectionHead>
          <div className="deck">
            {BTC_USEFUL_LINKS.map((link, n) => (
              <a key={link.href} href={link.href} target="_blank" rel="noopener noreferrer" className="card span4" style={vars({ n })}>
                <span className="hd">
                  <span>{link.name}</span>
                  <OutIcon />
                </span>
                <span className="note">{linkHost(link.href)}</span>
              </a>
            ))}
          </div>
        </>
      )}

      <Colophon fetchedAt={data.fetchedAt}>
        Not financial advice. The price is one reading a day, last taken at {fmtAdelaideTime(latest.logged_at)}. A band changes only once the price is{' '}
        {BTC_BAND_BUFFER * 100}% past a level.{' '}
        {indicators
          ? `The averages are Coin Metrics community data, to ${fmtDayMonth(indicators.asOf)}.`
          : 'Coin Metrics didn’t answer, so the 200-week average and realized price are missing until the next refresh.'}{' '}
        When the price climbs back above the 200-week average, this page will say it’s time to plan the selling side.
      </Colophon>

      <LevelsPanel data={data} latest={latest} moves={moves} flagTotal={flagTotal} indicators={indicators} />
      <BuildPanel latest={latest} groups={groups} />
      {groups.map((g) => (
        <FlagsPanel key={g.category} group={g} retired={flags.filter((f) => !f.is_active && (f.category ?? 'OTHER') === g.category)} />
      ))}
      <ChangesPanel changes={changes} flags={flags} />
      {watched.map((v) => (
        <VideoPanel key={v.video_id} video={v} />
      ))}
    </>
  );
}
