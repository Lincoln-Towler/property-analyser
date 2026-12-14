# Handoff 2026-12-14 (Location deep-dive)

On 14 Dec, after sending screenshots of Hotspotting's Wodonga pages, Lincoln asked to:
- find infrastructure data to feed into the locations (the old site had an infrastructure page)
- analyse Hotspotting's EMPIRICAL checklist, and look harder at how we score locations
- maybe build a page per location with all the extra data
- start small with Wodonga, then automate with n8n

**Status:**
- Phase 1 is merged (PR #37). The tables and Wodonga's data are in the database.
- Phase 3 (n8n) is merged (PR #38). Lincoln imported both workflows on 14 Dec and ran them: all 11 locations loaded, 15,796 rows, the same as the dry run.
- Phase 2 is done: the other ten's projects were checked and loaded on 14 Dec (`0026`, 42 projects). All 11 pages now pass Infrastructure. Phase 4 hasn't started.

## Phase 2, as built (14 Dec)

- **42 projects for the other ten** (`0026`, applied 14 Dec), on top of Wodonga's eight: 50 in all.
- **Each was checked on its owner's page or a government page**, and links there. Leads came from searches and state budget papers. Hotspotting was never a source.
- **Capitals list only their largest projects** within 35 km: Sydney 5, Brisbane 4, Perth 3, Adelaide 4.
- **Port Adelaide and Adelaide overlap.** Port Adelaide's list holds the projects around the Port. The city-wide ones are on Adelaide's list, and the Osborne submarine yard is on both.
- **Values only where the owner publishes one figure for the whole project.** Sydney Metro West is published as a range ($27–29b), so it has none. The page's total says "where a value is published".
- **Distances** are straight lines from the centre OpenStreetMap gives for the place: to the site where it's mapped, otherwise the suburb's centre. Roads use their nearest point, railways the nearest new or rebuilt station.
- **Left out:** projects whose site or status couldn't be confirmed, and two more than 35 km away (Western Sydney Airport, the Hills of Gold wind farm). The list is in `0026`'s header.
- **Nothing re-checks them.** Each project shows the date it was checked, which turns amber after six months, in mid-June 2027.

## Phase 3, as built (14 Dec)

- **Two workflows fill `location_facts` for all 11:**
  - *Location Data (SQM)* (Mondays) now also saves SQM's history: monthly asking prices since 2009, and listings by age.
  - *Location Facts (ABS, DEWR)* (new, 1st of each month) saves the ABS and DEWR figures.
- **Monthly, not quarterly**, as first planned: DEWR and the ABS publish on dates that move, so a monthly look catches each release within a month.
- **DEWR's file** is found on its page each run, never pinned. DEWR's site blocks the user agent "axios", which n8n uses, so the fetches send their own.
- **Checked:** a dry run of the workflows' code against the live sources matched Wodonga's 1,504 rows in the database exactly. All 11 load: 15,796 rows.
- **`/audit`** watches both: the SQM history is late after 21 days, the ABS and DEWR line after 250 days without a new DEWR quarter.

**What each location can have**

| | Towns (7) | Capital cities (4) |
|---|---|---|
| SQM asking prices, listings by age | yes | yes, whole city |
| ABS population, migration, approvals, industries | council area | Greater Capital City area: the whole city, the same area as SQM's |
| DEWR unemployment (Small Area Labour Markets) | council area | none |
| Sales records (three tests) | VIC, SA, NSW only | Sydney, Adelaide only |

- DEWR publishes council areas and smaller areas only. Its "Sydney", "Brisbane", "Perth" and "Adelaide" are the city councils, not the cities SQM covers, and adding councils up would be our own estimate. So the capitals' Increasing employment test waits, and says why.
- The ABS's Labour Force survey does publish jobs for each whole city. It's a different source, so it isn't used here; it could be a later addition.
- Council areas used: Tamworth Regional (17310), Newcastle (15900), Albany (50080), Greater Geelong (22750), Wellington for Sale (26810), Port Adelaide Enfield (45890), Wodonga (27170). DEWR calls Tamworth "Tamworth"; the codes match.

**Found on DEWR's methodology page:** "Employment should not be derived from SALM". The Increasing employment test did exactly that: people in work = labour force less the unemployed. So Lincoln switched it on 14 Dec to the draft test, "unemployment lower than a year ago", which uses only what DEWR publishes. The page's "People in work" row became the unemployment rate for the same reason.

## Phase 1, as built (14 Dec)

Lincoln saw the mockup and asked for EMPIRICAL's names word for word. He then said "Yes, build it".

- **Pages:** `/locations/[slug]` for all 11, linked from `/locations`. Only Wodonga has the full detail. The others show the score breakdown, the checklist (mostly waiting) and their sources.
- **Tables:** `location_facts` and `location_projects` (`0023`, applied 14 Dec).
- **Wodonga's data:**
  - 1,504 facts from SQM, the ABS and DEWR (`0024`), built by `supabase/loaders/location_facts.mjs`.
  - Eight projects (`0025`), each checked on its owner's page. Distances are straight lines from the town centre, via OpenStreetMap.
- **The checklist as built.** The bars follow Hotspotting's where their page states one.

| Test | Passes when | Source |
|---|---|---|
| Economy | the biggest industry employs 20% of working residents or less | ABS Census |
| Market size | 40 or more sales a year | state sales records (not loaded) |
| Population | a council area of 20,000 people or more | ABS |
| Infrastructure | a project committed or being built within 35 km | `location_projects` |
| Rental market | vacancy under 3% and yield over 3.5% | SQM |
| Increasing employment | the unemployment rate lower than in the same quarter a year earlier (switched 14 Dec; the same rate fails) | DEWR |
| Capital growth | sales over the last 12 months up on the 12 months before | state sales records (not loaded) |
| Acceleration | the latest quarter's sales up on the same quarter a year earlier | state sales records (not loaded) |
| Low risk | the worst fall in asking prices since 2009 under 20% | SQM |

- **How it differs from the draft tests below:**
  - Rental market uses Hotspotting's bar, not the score's cut-offs.
- **Wodonga's result:** 6 pass, 3 waiting.
- **Worst fall:** the page reads one price a month (the month's last weekly reading). So it shows 11.7%, February to October 2019, where the weekly survey below has 11.8%, February to November 2019.

## What existed before Phase 1

- **Location score** (`web/src/lib/scoring/location.ts`): starts at 50, then adds or takes off points for four readings: 12-month growth, rental yield, vacancy and days on market.
  - It measures the market today only. Nothing covers the long-term drivers (people, jobs, investment).
  - It has cliff edges. Adelaide lost 10 points on 14 Dec when days on market went from 24 to 37.
  - Days on market is its only manual input.
- **The old infrastructure page** was the Streamlit "Infrastructure Tracker", one of five "leading indicator" modules ([[Leading Indicators Modules]]).
  - Its table `infrastructure_projects` never held a row.
  - The empty tables are still in the database: `0016`, which drops them, was never applied.
  - Its scoring counted projects within 5 km, weighted by budget tier ($1bn / $500m / $100m) and status.

## Hotspotting's EMPIRICAL checklist

It's nine pass/fail tests, Hotspotting's own model.
- On 14 Dec Lincoln asked for its nine test names word for word on our page ("Market size", not "Market depth"), credited to Hotspotting.
- Still don't copy its text, results or project database onto the public site.

| Test | Their bar (from the Wodonga page) | Wodonga |
|---|---|---|
| Economy | biggest industry a small share of jobs | pass (17%) |
| Market size | 40+ sales a year | pass (353) |
| Population | council area of 20,000+ | pass (43,253, the 2021 Census) |
| Infrastructure | committed projects within 35 km | pass ("$15.2bn, 56 projects") |
| Rental market | vacancy under 3%, yield over 3.5% | pass (1.3%, 4.5%) |
| Increasing employment | jobs from the project pipeline | pass |
| Capital growth | 12-month sales count rising | fail (451 → 353) |
| Acceleration | latest quarter's sales up on a year ago | fail (−8%) |
| Low risk | small worst fall in prices | pass (21% over 17 years) |

### Spot check of the Wodonga page (14 Dec)

- **HyP Murray Valley** is listed at $10.0 billion.
  - It's really a 10 MW hydrogen plant costing about $65m, per AGIG and ARENA.
  - Construction started in late 2024 and gas was due to flow in 2025.
  - That one entry is two-thirds of the "$15.2bn".
  - Found later on 14 Dec: AGIG decided in June 2026 not to go ahead, so Hotspotting still lists a cancelled project.
- **Stale or wrong statuses:**
  - Several projects marked "construction commenced" were due to finish in 2025: the Wodonga TAFE youth foyer, Mars Petcare and the West Wodonga wastewater plant.
  - The mental health hospital is abandoned.
  - The Baranduda battery is still at the planning stage.
- **Copied details:** Junction Place shows Station Square's details (160 hotel rooms).
- **The page disagrees with itself:**
  - 353 or 381 sales
  - +7% or +9% growth
  - 32 or 33 days on market
  - a "total family income of 11,406", which is really a count of families

So use Hotspotting as a lead list and a cross-check, not as the source.

## Free data checked on 14 Dec

| Test | Source | Covers | How often |
|---|---|---|---|
| Rental | SQM vacancy and rents, already in the Monday feed | all 11 | weekly / monthly |
| Low risk | SQM asking prices. The page the feed already downloads holds weekly history back to 2009 | all 11 | weekly |
| Stock, and how long listings sit | SQM `property/total-property-listings?...&t=1`. Its `var data` holds monthly stock by listing age since Jan 2010: `r30` under 30 days, `r60`, `r90`, `r180` 90–180 days, `r180p` over 180 | all 11 | monthly |
| Population, migration | ABS `ABS_REGIONAL_LGA2021` v1.7.0: `ERP_P_20` (yearly to 2025), `MIGRATION_4` (internal), `MIGRATION_7` (overseas) | council areas; capitals need the GCCSA version, `ABS_REGIONAL_ASGS2021` | yearly |
| Economy | the same dataset, `EMP_IND_2`…`EMP_IND_22`: industry shares from the 2011, 2016 and 2021 Censuses | council areas | each Census |
| Investment | the same dataset, `BUILDING_9`: value of non-residential building approved, year to June. Monthly in `BA_LGA2026` | council areas | yearly / monthly |
| Jobs | DEWR, Small Area Labour Markets, "smoothed LGA datafiles (ASGS 2025)", to the June quarter 2026. The old jobsandskills.gov.au address returns 404 | council areas | quarterly |
| Market size, sales momentum | Valuer-General Victoria, quarterly sales and medians by suburb (data.vic, CC BY 3.0 AU), about 6 months behind. SA and NSW publish similar data | VIC, SA, NSW (8 of 11) | quarterly |
| Projects | no free national list; Hotspotting's comes from Hubexo, which is paid | by hand | — |

- ABS query shape: `https://data.api.abs.gov.au/rest/data/ABS,ABS_REGIONAL_LGA2021,1.7.0/{MEASURE}.LGA2021.{code}.A?format=jsondata&dimensionAtObservation=AllDimensions`. `readAbs()` in `n8n/src/code/abs_helpers.js` already reads this format.
- Council codes (LGA 2021): Wodonga 27170, Greater Geelong 22750, Wellington (Sale) 26810, Albany 50080, Tamworth Regional 17310, Newcastle 15900. Port Adelaide is in Port Adelaide Enfield.
- WA and QLD have no free sales data, so Perth, Albany and Brisbane can't have the sales tests.

### SQM survey of all 11 (14 Dec)

- Stock and listing age are for November 2026.
- "Worst fall" uses the 13-week average asking price for 3-bed houses, since 2009.

| Location | Stock | vs a year ago | Listed under 30 days | Listed over 90 days | Worst fall | When |
|---|---|---|---|---|---|---|
| Sydney | 40,579 | +20% | 32% | 37% | 8.8% | Oct 2017 – Jan 2019 |
| Brisbane | 23,061 | +56% | 31% | 32% | 10.6% | since Apr 2026, still falling |
| Perth | 18,299 | +38% | 38% | 27% | 15.6% | Sep 2014 – Jun 2020 |
| Adelaide | 13,491 | +55% | 41% | 26% | 6.3% | Apr 2011 – Nov 2012 |
| Tamworth | 507 | +37% | 32% | 35% | 11.7% | Jan 2015 – Nov 2016 |
| Newcastle | 141 | +11% | 30% | 40% | 24.0% | Sep 2024 – Sep 2025 |
| Albany | 408 | +28% | 29% | 35% | 21.7% | Jun 2011 – Jul 2019 |
| Geelong | 232 | +4% | 22% | 58% | 22.7% | Oct 2018 – Oct 2019 |
| Sale | 194 | −28% | 25% | 51% | 15.7% | Aug 2010 – Dec 2012 |
| Port Adelaide | 82 | +37% | 35% | 32% | 34.5% | Dec 2009 – Nov 2012 |
| Wodonga | 285 | +32% | 31% | 34% | 11.8% | Feb 2019 – Nov 2019 |

Small postcodes are noisy (Port Adelaide has 82 listings, Newcastle 141), so their worst falls may be partly noise.

### Wodonga from the ABS

- **People:** 44,717 in 2025, up from 42,666 in 2020.
  - Growth comes mostly from overseas arrivals (+176 in 2025).
  - More people left for the rest of Australia than arrived in 2022–24.
- **Industry (2021 Census):** health care 16.9%, public administration 11.6%, retail 10.8%, construction 9.9%, manufacturing 9.8%.
- **Non-residential building approved:** $37m, $99m, $44m, $130m, then $537m in 2024–25.

## Proposal

**Two views per location:**
1. **Market now:** today's score.
   - Later, swap the manual days on market for SQM's listing age, and add stock vs a year ago. That makes it fully automatic.
   - That's a scoring change, so it gets its own PR with the before and after.
2. **Long-term checklist:** pass/fail tests with our own thresholds. Each shows its number, source and date.
   - It's display only at first: it doesn't change the score.

**Draft tests** (thresholds to agree):
- People: council area of 20,000+, growing over 5 years
- Economy: biggest industry 20% or less of jobs
- Jobs: unemployment lower than a year ago
- Investment: non-residential approvals above their 5-year average, and at least one checked project under construction
- Rental: vacancy under 2% and yield over 4% (the score's own cut-offs)
- Market depth: 40+ house sales a year
- Sales momentum: house sales up on a year ago
- Downside: worst fall since 2009 under 20%

**A page per location** (`/locations/[slug]`): today's readings with their history, the checklist, the project list, people and industry facts, and every source with its date.

**Projects table** (new, rather than the old one):
- Columns: name, category, value, status, start and finish, distance, source link, and the date it was last checked.
- Only projects with a primary source go in: the council, the state government, or the company behind it.
- `/audit` flags any project not checked for 6 months.
- Score projects by count and status, not summed dollars: one bad entry (the $10bn) swamps a sum.

## Phases

1. **Wodonga pilot** (built 14 Dec, see above):
   - A mockup for Lincoln to choose from.
   - Then the page: it works for all 11 with what we have, with full detail for Wodonga.
   - The projects table with Wodonga's checked list, and Wodonga's ABS facts loaded once.
2. **The other 10 locations:** projects by hand, plus the ABS and SQM figures. Done 14 Dec: the figures by n8n (Phase 3), the projects by hand (`0026`).
3. **n8n:**
   - Add the listings page to the Monday workflow.
   - Build a new quarterly workflow for the ABS, Small Area Labour Markets and Valuer-General data, with `/audit` watching it.
   - The loader's logic (`supabase/loaders/location_facts.mjs`) is the starting point. Its DEWR address is pinned to one quarter's file, so the workflow has to find each new one.
4. **Decide** whether the checklist feeds the score.

## Open decisions for Lincoln

- ~~OK to start Phase 1?~~ Yes (14 Dec), and it's built.
- Should the checklist sit beside the score or become part of it? It's built beside the score, display only. That's Phase 4.
- Are the thresholds right? The table above shows what's built.
- ~~Which next: Phase 3 (n8n) or Phase 2 (the other ten by hand)?~~ Phase 3 first, as Lincoln ordered (built 14 Dec). Phase 2, the other ten's projects, followed the same day (`0026`).
- ~~**Increasing employment:** DEWR says not to derive employment from its figures, which the test did.~~ Lincoln chose the draft test, "unemployment lower than a year ago" (14 Dec). The other options were to keep the test and call it our estimate, or to use the ABS's jobs figures (whole cities only).
