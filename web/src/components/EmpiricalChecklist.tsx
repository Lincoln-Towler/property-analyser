// The long-term checklist on a location's page: Hotspotting's nine EMPIRICAL
// tests, run on our own data (lib/location-checklist.ts). Server component.
//
// The nine letters sit on tiles, each letter in its result's colour with a short
// bar of that colour under it. A status colour may fill a mark like the bar,
// but the page's one solid fill is its score (web/DESIGN.md).

import { checklistSummary, type Check, type CheckStatus } from '@/lib/location-checklist';

const TEXT: Record<CheckStatus, string> = { pass: 'text-go', fail: 'text-danger', waiting: 'text-tertiary' };
const MARK: Record<CheckStatus, string> = { pass: 'bg-go', fail: 'bg-danger', waiting: 'bg-raised' };
const LABEL: Record<CheckStatus, string> = { pass: 'Pass', fail: 'Fail', waiting: 'Waiting' };

export function EmpiricalChecklist({ checks }: { checks: Check[] }) {
  return (
    <div>
      <ol className="grid max-w-xl grid-cols-9 gap-1 sm:gap-1.5">
        {checks.map((c, i) => (
          <li key={i} className="flex flex-col items-center rounded-lg bg-tile pb-2 pt-1.5">
            <span className={`text-lg font-semibold leading-tight ${TEXT[c.status]}`} aria-hidden>
              {c.letter}
            </span>
            <span className={`mt-1 h-1 w-4 rounded-full ${MARK[c.status]}`} aria-hidden />
            <span className="sr-only">
              {c.name}: {LABEL[c.status]}
            </span>
          </li>
        ))}
      </ol>
      <p className="mt-2 text-[13px] text-secondary">
        Hotspotting&apos;s nine EMPIRICAL tests, run on our own data. {checklistSummary(checks)}
      </p>

      {/* Two columns on wider screens, read down each one, so the letters still spell it out in order. */}
      <ol className="mt-4 md:columns-2 md:gap-x-10">
        {checks.map((c, i) => (
          <li key={i} className="mb-3 grid break-inside-avoid grid-cols-[1.25rem_1fr] gap-x-2">
            <span className={`text-[15px] font-semibold leading-5 ${TEXT[c.status]}`} aria-hidden>
              {c.letter}
            </span>
            <div className="min-w-0">
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="text-sm font-medium">{c.name}</h3>
                <span className={`shrink-0 text-[13px] font-medium ${TEXT[c.status]}`}>{LABEL[c.status]}</span>
              </div>
              <p className="text-[13px] text-secondary">{c.finding}</p>
              <p className="text-xs text-tertiary">
                {c.rule}. {c.source}
              </p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
