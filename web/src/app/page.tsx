import Link from 'next/link';
import { getSiteData, getLocationsOverview } from '@/lib/data';
import { getBtcData } from '@/lib/btc';
import { signalName, signalTone } from '@/lib/btc-view';
import { calculateMarketScoreV3, type IndicatorScore } from '@/lib/scoring/engine';
import { buildCommentaryParts } from '@/lib/scoring/commentary';
import { riskNotice, scoreDaysAgo } from '@/lib/scoring/ui-helpers';
import { scoreAllLocations, type ScoredLocation } from '@/lib/scoring/location';
import { makeUpOf } from '@/lib/score-build';
import { causesOf, mainCause } from '@/lib/score-moves';
import { indicatorViews, tileReach, type IndicatorView } from '@/lib/indicator-view';
import { askingPriceHistory, type LocationFact } from '@/lib/location-facts';
import { locationSlug, placeOf, shortName, stateOf } from '@/lib/location-page';
import { cycleSentence, cycleTitle, cycleYear, currentCycle, whatComesNext } from '@/lib/cycle-view';
import { toPoints } from '@/lib/chart';
import { countWord, fmtDate, fmtDayMonth, fmtPriceCompact, fmtSigned, fmtUsd, monthName, sentenceCase } from '@/lib/format';
import { LOCATION_GOOD, SIGNAL_BANDS, paint, paintFill, scoreTone, signalBand, vars, type StatusKind } from '@/lib/theme';
import { Dial } from '@/components/charts/Dial';
import { Spark } from '@/components/charts/Spark';
import { Wave } from '@/components/charts/Wave';
import { Chevron } from '@/components/icons';
import { IndicatorPanel } from '@/components/IndicatorPanel';
import { LevelLadder } from '@/components/LevelLadder';
import { LocationPanel } from '@/components/LocationPanel';
import { Panel } from '@/components/Panels';
import { HistoryPanel, PILLARS, PillarPanel, PillarTube, ScorePanel, bandReach, nextBandRule, scorePoints } from '@/components/ScorePanels';
import { SetupNotice } from '@/components/SetupNotice';
import { Big, CardHead, Colophon, Dot, Meter, Notice, PanelLink, SectionHead, Status } from '@/components/ui';

export const revalidate = 3600;

/** The commentary's advice as two short sentences instead of one with a dash. */
function twoSentences(text: string): string {
  return text
    .split(' — ')
    .map((part) => sentenceCase(part))
    .join('. ');
}

/** A tile's size follows its weight, so the biggest tiles count for the most. */
function tileSize(v: IndicatorView, all: IndicatorView[]): string {
  if (v.weight >= 25) return 'span6 lead';
  if (v.weight < 15) return 'span3';
  // An odd number of small tiles leaves a gap on a phone, so the first goes full width.
  const small = all.filter((x) => x.weight < 25);
  return small.length % 2 && small[0] === v ? 'span4 wide' : 'span4';
}

function IndicatorTile({ view: v, all, n }: { view: IndicatorView; all: IndicatorView[]; n: number }) {
  const lead = v.weight >= 25;
  const none = Math.abs(v.effect) < 0.05;
  const says = [
    `${v.name} ${v.reading}`,
    v.status?.label.toLowerCase(),
    v.target && `target ${v.target}`,
    none ? 'no effect on the score' : `${fmtSigned(v.effect)} points`,
  ];
  return (
    <PanelLink to={v.key} className={`card tile ${tileSize(v, all)}`} style={vars({ n })} label={says.filter(Boolean).join(', ')}>
      <span className="hd">
        {v.look.short ? (
          <span>
            <span className="short">{v.look.short}</span>
            <span className="full">{v.name}</span>
          </span>
        ) : (
          <span>{v.name}</span>
        )}
        <span className="effect">{none ? '0' : fmtSigned(v.effect)}</span>
        <Chevron />
      </span>
      <span className="big">{v.reading}</span>
      <span className="meta">
        {v.status && <Status tone={v.status.tone}>{v.status.label}</Status>}
        {v.shortTarget && <span>target {v.shortTarget}</span>}
      </span>
      <Spark
        points={v.points}
        tone={v.status?.tone}
        step={v.look.step}
        height={lead ? 104 : 66}
        include={tileReach(v)}
        zone={v.zone}
        zoneLabel={lead ? (v.target ?? undefined) : undefined}
        warn={v.warning?.value}
        warnLabel={lead ? v.warning?.name : undefined}
      />
    </PanelLink>
  );
}

function LocationRow({ me, all, facts }: { me: ScoredLocation; all: ScoredLocation[]; facts: LocationFact[] }) {
  const price = me.metrics.median_price?.value;
  const growth = me.metrics.annual_growth?.value;
  const tone = scoreTone(me.score, LOCATION_GOOD);
  return (
    <PanelLink to={locationSlug(me.location)} className="row home-row">
      <span className="rank">{placeOf(all, me)}</span>
      <span className="name">
        {shortName(me.location)}
        <small>{stateOf(me.location)}</small>
      </span>
      <span>
        <Spark points={toPoints(askingPriceHistory(facts).slice(-61))} tone={tone} height={34} width={2} end={false} />
      </span>
      <span className="figure">
        {price !== undefined && fmtPriceCompact(price)}
        {growth !== undefined && <small>{fmtSigned(growth)}%</small>}
      </span>
      <Meter score={me.score} good={LOCATION_GOOD} />
    </PanelLink>
  );
}

const LEGEND: Array<[kind: StatusKind, words: string]> = [
  ['danger', 'past warning'],
  ['warning', 'to watch'],
  ['success', 'on target'],
];

export default async function Home() {
  const [data, btc, places] = await Promise.all([
    getSiteData(),
    // Home is still worth showing when Bitcoin's tables can't be read.
    getBtcData().catch(() => null),
    getLocationsOverview(),
  ]);
  if (!data) return <SetupNotice />;

  const now = new Date();
  const result = calculateMarketScoreV3(data.scoring, data.propertyData, now);
  if (result.breakdown.error) return <Notice status="danger">No indicator has a reading, so there’s no score today.</Notice>;

  const { score } = result;
  const band = signalBand(score);
  const { scored, tracked } = indicatorViews(data, result, now);
  const scores = (result.breakdown.indicator_scores ?? {}) as Record<string, IndicatorScore>;
  const pillars = result.breakdown.sub_scores;
  const risks = ((result.breakdown.risk_warnings as string[] | undefined) ?? []).map(riskNotice);
  const advice = twoSentences(buildCommentaryParts(data.scoring, score, now).recommendation);

  // How far the score has moved in a month (or since it began), and why.
  const history = data.scoreHistory;
  const then = history.find((r) => r.score_date === scoreDaysAgo(history)?.date) ?? history[0];
  const made = makeUpOf(result);
  const recent = then && {
    when: `since ${fmtDate(then.score_date)}`,
    from: then.final_score,
    to: score,
    causes: then.made && made ? causesOf({ score: then.final_score, made: then.made }, { score, made }) : [],
  };
  const why = recent && mainCause(recent.causes, score - recent.from);
  const rule = nextBandRule(score);

  const cycle = currentCycle(now);
  const { year, rest } = cycleYear(cycle);
  const next = whatComesNext(cycle);

  const flagTotal = btc?.flags.filter((f) => f.is_active).reduce((sum, f) => sum + f.score_modifier, 0) ?? 0;
  const signal = btc?.latest?.signal;

  const locations = scoreAllLocations(data.propertyData);
  const factsOf = (location: string) => places?.byLocation[location]?.facts ?? [];
  const half = Math.ceil(locations.length / 2);

  // The strip and the tiles agree: worst first, each as wide as its weight.
  const byStatus = LEGEND.map(([kind, words]) => ({ words, views: scored.filter((v) => v.status?.kind === kind) }));
  const share = (views: IndicatorView[]) => Math.round(views.reduce((sum, v) => sum + v.share, 0));

  return (
    <>
      <div className="deck">
        <section className="card hero span12" style={vars({ c: paint(band.tone) })}>
          <div className="halo" aria-hidden />
          <div className="words">
            <h1 className="hd">Market score</h1>
            <p className="score">{score.toFixed(1)}</p>
            <p className="verdict">
              <Dot tone={band.tone} />
              {sentenceCase(band.label)}
            </p>
            <p className="say">{advice}</p>
            {risks.map((r) => (
              <p key={r.text} className="mt-3 text-[15px] font-semibold">
                {r.text}
              </p>
            ))}
            <PanelLink to="score" className="push" label="How it’s made: the market score">
              <span className="wide-only">How it’s made</span> <Chevron />
            </PanelLink>
          </div>
          <Dial score={score} />
          {pillars && (
            <div className="tubes">
              {PILLARS.map((p) => (
                <PillarTube key={p.key} pillar={p} value={pillars[p.key]} />
              ))}
            </div>
          )}
        </section>

        {history.length > 1 ? (
          <PanelLink to="history" className="card glance span5" style={vars({ n: 1 })}>
            <CardHead opens>Since {monthName(history[0].score_date)}</CardHead>
            <Big unit={`since ${fmtDayMonth(then.score_date)}`}>{fmtSigned(score - recent.from)}</Big>
            <p className="unit mt-1">
              {why && `${why}. `}
              {rule && `${rule.label}.`}
            </p>
            <Spark points={scorePoints(history)} bands={SIGNAL_BANDS} step height={96} include={bandReach(score)} rule={rule?.at} className="mr-1.5 mt-4" />
          </PanelLink>
        ) : (
          <section className="card glance span5">
            <CardHead>Score history</CardHead>
            <p className="note mt-2">{data.errors.scoreHistory ? 'Couldn’t be read just now.' : 'One reading is saved each day, so the line starts tomorrow.'}</p>
          </section>
        )}

        <PanelLink to="cycle" className="card glance span4" style={vars({ n: 2 })}>
          <CardHead opens>Land cycle</CardHead>
          <Big unit={rest}>{year}</Big>
          <Wave state={cycle} className="to-floor" />
        </PanelLink>

        {btc?.latest && signal ? (
          <PanelLink to="btc" className="card glance span3" style={vars({ n: 3 })}>
            <CardHead opens>Bitcoin</CardHead>
            <Big>{fmtUsd(btc.latest.price_usd)}</Big>
            <p className="mt-1.5 text-sm">
              <Status tone={signalTone(signal)}>
                {signalName(signal)}, {btc.latest.score.toFixed(1)}
                <span className="wide-only"> out of 10</span>
              </Status>
            </p>
            <Spark
              points={toPoints(btc.daily.map((d) => ({ date: d.date, value: d.price })))}
              tone={signalTone(signal)}
              height={72}
              className="to-floor mr-1.5 md:mt-3.5"
            />
          </PanelLink>
        ) : (
          <section className="card glance span3">
            <CardHead>Bitcoin</CardHead>
            <p className="note mt-2">No reading just now.</p>
          </section>
        )}
      </div>

      <SectionHead
        title="What’s moving the score"
        side={
          <div className="legend">
            {byStatus.map(({ words, views }, i) => (
              <Status key={words} tone={(['danger', 'caution', 'go'] as const)[i]}>
                {views.length} {words}
              </Status>
            ))}
          </div>
        }
      >
        Bigger tiles count for more. The number in the corner is what each one adds to, or takes from, a neutral 50.
      </SectionHead>
      <div className="mix" role="img" aria-label={`Share of the score: ${byStatus.map(({ words, views }) => `${share(views)}% ${words}`).join(', ')}`}>
        {byStatus.flatMap(({ views }) => views).map((v) => (
          <i key={v.key} style={vars({ w: v.weight, c: paintFill(v.status!.tone) })} />
        ))}
      </div>
      <div className="deck tiles">
        {scored.map((v, n) => (
          <IndicatorTile key={v.key} view={v} all={scored} n={n} />
        ))}
      </div>

      <SectionHead
        title="Where it looks strongest"
        side={
          <Link href="/locations" className="push">
            Compare them <Chevron />
          </Link>
        }
      >
        {sentenceCase(countWord(locations.length))} locations, scored on growth, yield, vacancy and days on market. The line is five years of asking prices.
      </SectionHead>
      {locations.length ? (
        <div className="card p-4">
          <div className="pair">
            <div className="rows">
              {locations.slice(0, half).map((l) => (
                <LocationRow key={l.location} me={l} all={locations} facts={factsOf(l.location)} />
              ))}
            </div>
            <div className="rows more">
              {locations.slice(half).map((l) => (
                <LocationRow key={l.location} me={l} all={locations} facts={factsOf(l.location)} />
              ))}
            </div>
          </div>
        </div>
      ) : (
        <Notice status="warning">
          {data.errors.propertyData ? 'The locations couldn’t be read just now. The figures are still saved.' : 'No location has any figures yet.'}
        </Notice>
      )}

      <Colophon fetchedAt={data.fetchedAt}>
        One input among many, not financial advice. Figures from the Reserve Bank, the ABS, the BIS, SQM Research, Roy Morgan, Cotality and PropertyUpdate.
      </Colophon>

      <ScorePanel result={result} tracked={tracked} />
      {recent && <HistoryPanel history={history} score={score} recent={recent} />}
      {pillars && PILLARS.map((p) => <PillarPanel key={p.key} pillar={p} value={pillars[p.key]} scores={scores} views={scored} />)}
      {[...scored, ...tracked].map((v) => (
        <IndicatorPanel key={v.key} view={v} />
      ))}
      <Panel id="cycle" title={cycleTitle(cycle)}>
        <p>{cycleSentence(cycle)}</p>
        <div className="mt-6">
          <Wave state={cycle} full h={250} phoneH={200} />
        </div>
        <p className="note">An illustration of the typical shape, not data.</p>
        <h3>{next.title}</h3>
        <p>{next.text}</p>
        <Link href="/cycle" className="push">
          See the late-cycle signs <Chevron />
        </Link>
      </Panel>
      {btc?.latest && (
        <Panel id="btc" title="Bitcoin levels">
          <p>
            What the signal would say at each price, with today’s flags. The number on the right is the score out of 10.
          </p>
          <div className="mt-5">
            <LevelLadder
              levels={btc.levels}
              price={btc.latest.price_usd}
              score={btc.latest.score}
              band={btc.latest.current_band}
              modifier={flagTotal}
            />
          </div>
          <Link href="/btc" className="push">
            Open Bitcoin <Chevron />
          </Link>
          <p className="note">One reading a day, at about 6 am in Adelaide. Not financial advice.</p>
        </Panel>
      )}
      {locations.map((l) => (
        <LocationPanel
          key={l.location}
          me={l}
          all={locations}
          rows={data.propertyData.filter((r) => r.location === l.location)}
          facts={factsOf(l.location)}
          projects={places?.byLocation[l.location]?.projects ?? []}
        />
      ))}
    </>
  );
}
