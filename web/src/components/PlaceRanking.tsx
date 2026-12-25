'use client';

// The Locations page: every asking price on one graph with one place picked out,
// a chip for each measure, and the list ranked by it. Picking a chip slides the
// rows into their new order. Pointing at a row picks out its line.

import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { MEASURES, rankPlaces, rankingSentence, valueOf, type Measure, type Place } from '@/lib/location-rank';
import { countWord } from '@/lib/format';
import { LOCATION_GOOD, scoreTone } from '@/lib/theme';
import { Plot, type PlotLine } from './charts/Plot';
import { Spark } from './charts/Spark';
import { HeadToHead } from './HeadToHead';
import { Chevron } from './icons';
import { isCalm } from './panel-drag';
import { Panel } from './Panels';
import { Meter, PageTitle, PanelLink, StaleDate } from './ui';

const CHIPS: Measure[] = ['score', 'growth', 'yield', 'vacancy', 'days', 'price'];
const COLUMNS: Array<Exclude<Measure, 'score'>> = ['price', 'growth', 'yield', 'vacancy', 'days'];

/** Five years of monthly prices. */
const RECENT = 61;

export function PlaceRanking({ places }: { places: Place[] }) {
  const [by, setBy] = useState<Measure>('score');
  const [picked, setPicked] = useState<string | null>(null);
  const ranked = useMemo(() => rankPlaces(places, by), [places, by]);
  const lead = places.find((p) => p.slug === picked) ?? ranked[0].place;

  // Rows slide from where they were to where they are.
  const list = useRef<HTMLDivElement>(null);
  const tops = useRef(new Map<Element, number>());
  const rank = (measure: Measure) => {
    if (measure === by) return;
    tops.current = new Map([...(list.current?.children ?? [])].map((row) => [row, row.getBoundingClientRect().top]));
    setBy(measure);
    setPicked(null);
  };
  useLayoutEffect(() => {
    if (!isCalm()) {
      for (const [row, top] of tops.current) {
        const moved = top - row.getBoundingClientRect().top;
        if (moved) row.animate([{ transform: `translateY(${moved}px)` }, { transform: 'none' }], { duration: 480, easing: 'cubic-bezier(0.22, 0.9, 0.26, 1)' });
      }
    }
    tops.current = new Map();
  }, [by]);

  const lines = useMemo<PlotLine[]>(
    () => [
      { points: lead.points, tone: scoreTone(lead.score, LOCATION_GOOD), name: lead.name, width: 3 },
      ...places.filter((p) => p !== lead).map((p): PlotLine => ({ points: p.points, tone: 'steel', quiet: true })),
    ],
    [places, lead],
  );
  const drawn = places.filter((p) => p.points.length > 1);
  const price = valueOf(lead, 'price');
  const growth = valueOf(lead, 'growth');

  return (
    <>
      <PageTitle title="Locations">
        <span aria-live="polite">{rankingSentence(places, by)}</span>
      </PageTitle>

      <div className="stack">
        <section className="card">
          <div className="hd">
            <h2>
              {lead.name}, {lead.state}
            </h2>
            <PanelLink to="compare" className="push side">
              Compare two <Chevron />
            </PanelLink>
          </div>
          {price !== undefined && (
            <div className="big">
              {MEASURES.price.show(price)}{' '}
              <span className="unit max-md:mt-1 max-md:block">
                {growth !== undefined && `${MEASURES.growth.show(growth)} in a year. `}Asking price, 3‑bed houses.
              </span>
            </div>
          )}
          {lead.points.length > 1 && (
            <div className="mt-3">
              <Plot
                label={`Asking prices for 3-bed houses since ${new Date(lead.points[0][0] * 86_400_000).getUTCFullYear()} in ${countWord(drawn.length)} locations, with ${lead.name} picked out`}
                lines={lines}
                value="price"
                date="month"
                fill="none"
                height={280}
                phoneHeight={220}
              />
            </div>
          )}
        </section>

        <div className="chips" role="group" aria-label="Rank by">
          {CHIPS.map((m) => (
            <button key={m} type="button" aria-pressed={m === by} onClick={() => rank(m)}>
              {MEASURES[m].name}
            </button>
          ))}
        </div>

        <section className="card list" aria-label={`Locations ranked by ${MEASURES[by].name.toLowerCase()}`}>
          <div className="place-row columns-hd" aria-hidden>
            <span />
            <span className="start">Location</span>
            <span className="start">Five years</span>
            {COLUMNS.map((m) => (
              <span key={m}>{MEASURES[m].name}</span>
            ))}
            <span className="start for-meter">Score</span>
          </div>
          <div className="rows" ref={list}>
            {ranked.map(({ place, rank: n }) => (
              <div
                key={place.slug}
                onPointerEnter={(e) => e.pointerType === 'mouse' && setPicked(place.slug)}
                onFocus={(e) => e.target.matches(':focus-visible') && setPicked(place.slug)}
              >
                {/* On a phone there's room for one reading: the one it's ranked by. */}
                <PanelLink to={place.slug} className="row place-row">
                  <span className="rank">{n ?? '–'}</span>
                  <span className="name">
                    {place.name}
                    <small>{place.state}</small>
                  </span>
                  <span>
                    <Spark points={place.points.slice(-RECENT)} tone={scoreTone(place.score, LOCATION_GOOD)} height={36} width={2} end={false} />
                  </span>
                  {COLUMNS.map((m) => {
                    const reading = place.readings[m];
                    return (
                      <span key={m} className={`figure ${m === by ? 'on' : ''}`}>
                        <span className="sr-only">{MEASURES[m].name} </span>
                        {reading ? MEASURES[m].show(reading.value) : 'No data'}
                        <small>
                          <StaleDate date={reading?.date} latest={place.latest} />
                        </small>
                      </span>
                    );
                  })}
                  <Meter score={place.score} good={LOCATION_GOOD} className={by === 'score' ? 'on' : ''} />
                  <Chevron />
                </PanelLink>
              </div>
            ))}
          </div>
        </section>
      </div>

      <Panel id="compare" title="Side by side">
        <HeadToHead places={places} first={lead.slug} />
      </Panel>
    </>
  );
}
