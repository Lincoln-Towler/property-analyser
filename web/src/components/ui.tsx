// The pieces every page is built from, so the same thing looks and reads the same
// everywhere. Server-safe: no hooks and no script. The rules are in web/DESIGN.md
// and the styles in app/glass.css.

import type { CSSProperties, ReactNode } from 'react';
import Link from 'next/link';
import { STATUS_META, paint, paintFill, scoreTone, vars, type StatusKind, type Tone } from '@/lib/theme';
import { fmtAdelaideTime, fmtMonth, fmtSigned } from '@/lib/format';
import { BackIcon, Chevron } from './icons';

/** A link that opens a panel (see Panels.tsx). With no script it does nothing worse
 *  than put the panel's name in the address. */
export function PanelLink({
  to,
  className,
  style,
  label,
  children,
}: {
  to: string;
  className?: string;
  style?: CSSProperties;
  /** A spoken name, for a link whose content doesn't read well on its own. */
  label?: string;
  children: ReactNode;
}) {
  return (
    <a href={`#${encodeURIComponent(to)}`} data-panel="" aria-haspopup="dialog" aria-label={label} className={className} style={style}>
      {children}
    </a>
  );
}

export const Dot = ({ tone }: { tone: Tone }) => <i className="dot" style={vars({ c: paint(tone) })} aria-hidden />;

/** A status: its colour and its word, always together. */
export function Status({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <span className="status">
      <Dot tone={tone} />
      {children}
    </span>
  );
}

/** A page's heading. On a phone it moves up beside the health light. `back` adds
 *  the way out of a page that sits under another, and `state` is where a place is:
 *  after its name, or under it on a phone. */
export function PageTitle({ title, state, back, children }: { title: ReactNode; state?: string; back?: { href: string; label: string }; children?: ReactNode }) {
  return (
    <header className="title">
      {back ? (
        <div className="under">
          <Link href={back.href} aria-label={back.label} className="round">
            <BackIcon />
          </Link>
          <h1>
            {title}
            {state && (
              <span className="state">
                <span>, </span>
                {state}
              </span>
            )}
          </h1>
        </div>
      ) : (
        <h1>{title}</h1>
      )}
      {children && <p>{children}</p>}
    </header>
  );
}

/** A heading between groups of cards, with a line of explanation and room for a
 *  legend or a button. */
export function SectionHead({ title, side, children }: { title: string; side?: ReactNode; children?: ReactNode }) {
  return (
    <div className="sec">
      <div>
        <h2>{title}</h2>
        {children && <p>{children}</p>}
      </div>
      {side}
    </div>
  );
}

/** A card's own heading. `opens` adds the chevron that says it can be tapped. */
export function CardHead({ children, side, opens = false }: { children: ReactNode; side?: ReactNode; opens?: boolean }) {
  return (
    <div className="hd">
      {opens ? <span>{children}</span> : <h2>{children}</h2>}
      {side}
      {opens && <Chevron />}
    </div>
  );
}

/** The one big figure, with the quiet words that go with it. */
export function Big({ children, unit }: { children: ReactNode; unit?: ReactNode }) {
  return (
    <div className="big">
      {children}
      {unit && (
        <>
          {' '}
          <span className="unit">{unit}</span>
        </>
      )}
    </div>
  );
}

/** A 0 to 100 score as a bar and its number. */
export function Meter({ score, good, className = '', children }: { score: number; good?: number; className?: string; children?: ReactNode }) {
  return (
    <span className={`meter ${className}`} style={vars({ c: paintFill(scoreTone(score, good)), p: score / 100 })}>
      <i />
      {children ?? score}
    </span>
  );
}

/** How a score is made: up or down from where it starts, one step at a time, to
 *  the total. The scale is trimmed so the steps are easy to see, and says so. */
export function ScoreSteps({
  start,
  startLabel = 'Start',
  steps,
  total,
  totalLabel,
  tone,
  digits = 1,
}: {
  start: number;
  startLabel?: string;
  steps: Array<{ key: string; label: ReactNode; from: number; to: number }>;
  total: number;
  totalLabel: string;
  tone: Tone;
  digits?: number;
}) {
  const all = [start, total, ...steps.flatMap((s) => [s.from, s.to])];
  const low = Math.max(0, Math.floor(Math.min(...all) - 3));
  const high = Math.ceil(Math.max(...all) + 1);
  const at = (v: number) => ((v - low) / (high - low)) * 100;
  const bar = (a: number, b: number, colour: string, faint = false) => (
    <span className="lane" aria-hidden>
      <i style={{ ...vars({ from: `${at(Math.min(a, b))}%`, size: `${Math.abs(at(a) - at(b))}%`, c: colour }), opacity: faint ? 0.5 : undefined }} />
    </span>
  );
  return (
    <>
      <dl className="steps">
        <div>
          <dt>{startLabel}</dt>
          {bar(low, start, paint('steel'), true)}
          <dd>{start}</dd>
        </div>
        {steps.map((s) => (
          <div key={s.key}>
            <dt>{s.label}</dt>
            {bar(s.from, s.to, paintFill(s.to < s.from ? 'danger' : 'go'))}
            <dd>{fmtSigned(s.to - s.from, digits)}</dd>
          </div>
        ))}
        <div className="total">
          <dt>{totalLabel}</dt>
          {bar(low, total, paintFill(tone))}
          <dd>{total.toFixed(digits)}</dd>
        </div>
      </dl>
      {low > 0 && <p className="note">The bars start at {low}, so the steps are easy to see.</p>}
    </>
  );
}

/** Small boxes of label and value: a reading's target, its warning, its weight. */
export function Facts({ items }: { items: Array<[label: ReactNode, value: ReactNode]> }) {
  return (
    <dl className="facts">
      {items.map(([label, value], i) => (
        <div key={i} className="fact">
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Label on the left, value on the right. */
export function Pairs({ items }: { items: Array<[label: ReactNode, value: ReactNode]> }) {
  return (
    <dl className="pairs">
      {items.map(([label, value], i) => (
        <div key={i}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Something longer, folded away until it's asked for. */
export function Fold({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <details className="fold">
      <summary>{title}</summary>
      {children}
    </details>
  );
}

/** The figures behind a graph, newest first, for reading instead of looking. */
export function Figures({ title = 'Recent figures', head, rows }: { title?: string; head: [string, string]; rows: Array<[ReactNode, ReactNode]> }) {
  return (
    <Fold title={title}>
      <table className="figures">
        <thead>
          <tr>
            {head.map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([a, b], i) => (
            <tr key={i}>
              <td>{a}</td>
              <td>{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Fold>
  );
}

/** A status message across the page, for when something is broken. */
export function Notice({ status, children }: { status: StatusKind; children: ReactNode }) {
  return (
    <p className="notice" role="status" style={vars({ c: paint(STATUS_META[status].tone) })}>
      {children}
    </p>
  );
}

/** A link to another site. It opens in a new tab and says where it goes. */
export function Source({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer" className="inline-link">
      {children}
    </a>
  );
}

/** The days between two readings before the older one needs its date beside it. */
const OLD_DAYS = 60;

/** A reading's month, shown only when it's two months older than the newest one
 *  beside it. Otherwise every figure would repeat much the same date. */
export function StaleDate({ date, latest, before }: { date: string | undefined; latest: string | null; before?: string }) {
  if (!date || !latest || Date.parse(latest) - Date.parse(date) < OLD_DAYS * 86_400_000) return null;
  return (
    <>
      {before}
      <time dateTime={date}>{fmtMonth(date)}</time>
    </>
  );
}

/** The small print at the foot of a page: sources, then when it was read. */
export function Colophon({ children, fetchedAt }: { children?: ReactNode; fetchedAt?: string }) {
  return (
    <p className="colophon">
      {children} {fetchedAt && <>Read at {fmtAdelaideTime(fetchedAt)}.</>}
    </p>
  );
}
