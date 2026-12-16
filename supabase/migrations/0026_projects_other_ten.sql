-- 0026: projects for the other ten locations, checked against their owners'
-- own pages (Phase 2 of the location pages; Wodonga's are in 0025).
--
-- ALREADY APPLIED to production on 2026-12-14, through the Supabase MCP's
-- execute_sql (so it has no entry in list_migrations). Rerunning it is safe:
-- each row updates on (location, name). Pure inserts into location_projects,
-- which held only Wodonga's rows, so nothing existing was changed.
--
-- Lincoln asked for this on 14 Dec 2026 ("start phase 2 projects for the
-- other ten").
--
-- How the list was made:
-- - Leads came from web searches, state budget papers and government project
--   lists. Each project here was then checked on its owner's page or a
--   government page, which is what source_url points to.
-- - The capital cities' lists hold only their largest projects within 35 km of
--   the city centre, not every project. Port Adelaide's list holds the
--   projects in and around the Port itself; the city-wide ones are on
--   Adelaide's list, and the Osborne submarine yard is on both.
-- - distance_km is the straight line from the centre OpenStreetMap gives for
--   the place (e.g. "Tamworth, New South Wales"):
--   - to the site itself where it's mapped;
--   - otherwise to the suburb's centre: Calala 5.1 km, Tomago 13.7 km,
--     Mayfield North 4.7 km, Charlemont 6.8 km, Wurruk 3.1 km, Wentworth
--     Point 13.0 km, and Osborne, 5.4 km from Port Adelaide and 17.9 km from
--     Adelaide;
--   - for roads, to the nearest point of the road (Albany Ring Road 2.1 km;
--     T2D's stretch of South Road 2.7 km, at Mile End), to the junction being
--     rebuilt (Menang Drive and Chester Pass Road 7.2 km; Victoria Road and
--     Pelican Point Road 5.9 km), or to the suburb where it passes nearest
--     (the M1 extension at Tomago; the Western Harbour Tunnel at Birchgrove
--     and Rozelle, 3.2 km);
--   - for railways, to the nearest new or rebuilt station (Hunter Street
--     0.4 km, Sydenham 6.3 km, Albert Street 0.2 km, King George Square
--     0.1 km, Kuraby 16.5 km, Thornlie 13.4 km).
-- - value_m is left empty unless the owner publishes one figure for the whole
--   project:
--   - Newcastle Airport's $55m is a federal grant, not the cost, and Kurri
--     Kurri's last cost estimate (about $1.3b, December 2024) was conditional
--     and is out of date.
--   - Sydney Metro West's cost is published as a range ($27b to $29b,
--     December 2025), so it stays empty.
--   - Cross River Rail's $19.041b is the Queensland Government's final cost
--     after settling with the contractors (statement of 16 October 2025).
--   - T2D's $15.4b is from the federal infrastructure minister's release of
--     18 May 2026; each government put in $7.7b.
--   - The Women and Babies Hospital's $1.89b covers the whole project,
--     including the expansions at Osborne Park and Perth Children's.
--   - Logan and Gold Coast Faster Rail's $5.75b is the two governments'
--     joint funding.
-- - status 'committed' means funded and approved but not started (see 0023).
--   A project that is funded but not yet approved, or approved but with no
--   financing announced, stays 'proposed' (Newcastle Logistics Precinct,
--   Kingswood Battery). Kurri Kurri is still being commissioned, so it stays
--   'under_construction'. Brisbane Stadium counts as under way from its early
--   works, as the John Hunter precinct does. Walyalup Bridge is open to
--   traffic, so it's 'complete', although finishing works continue.
-- - Left out:
--   - the North Bellarine Aquatic Centre (Geelong): its site couldn't be
--     confirmed;
--   - RAAF Base East Sale's $124.5m facilities: their status couldn't be
--     confirmed on a Defence page;
--   - the Sale Hospital Community Services Building upgrade: its government
--     page now returns "not found";
--   - The Wedge in Sale: $3.4m, too small to list;
--   - the Semaphore foreshore works ($25m): the council's page couldn't be
--     read;
--   - the Hills of Gold wind farm: more than 35 km from Tamworth;
--   - Western Sydney Airport: about 44 km from Sydney's centre.

INSERT INTO public.location_projects
  (location, name, category, status, value_m, start_year, finish_year, distance_km, summary, source_name, source_url, checked_on)
VALUES
  -- Tamworth NSW
  ('Tamworth NSW', 'Tamworth Mental Health Unit', 'health', 'complete', NULL, 2024, 2026, 1.8,
   'A new 37-bed mental health unit joined to Tamworth Hospital by a bridge, replacing the Banksia unit, with adolescent, adult and older persons'' beds. On 30 June 2026 the NSW Government said patients would move in within weeks.',
   'NSW Government (Minister for Mental Health)', 'https://www.nsw.gov.au/ministerial-releases/new-mental-health-unit-tamworth', '2026-12-14'),
  ('Tamworth NSW', 'Nioka Palliative Care Unit expansion', 'health', 'under_construction', NULL, 2025, 2027, 1.8,
   'Doubles the palliative care unit at Tamworth Hospital from 6 to 12 beds and refurbishes the existing unit. Building began in October 2025; in September 2026 NSW Health said it would finish in 2027.',
   'NSW Health', 'https://www.health.nsw.gov.au/news/Pages/20260904_00.aspx', '2026-12-14'),
  ('Tamworth NSW', 'UNE Tamworth Central campus', 'education', 'under_construction', 36.6, 2026, 2028, 1.0,
   'A University of New England campus on the old velodrome site in the city centre. Building began in April 2026, and UNE expects to open it for teaching at the start of 2028.',
   'University of New England', 'https://www.une.edu.au/study/study-centres/une-tamworth/une-tamworth-central', '2026-12-14'),
  ('Tamworth NSW', 'Calala Battery Energy Storage System', 'energy', 'under_construction', NULL, 2025, 2027, 5.1,
   'A 250 MW, 500 MWh battery at Calala, connected to the Tamworth substation. Equis reached financial close and began building in March 2025, and expects it to be fully running in 2027.',
   'Equis', 'https://www.equis.com/wp-content/uploads/2025/03/EDPL-Press-Release-Equis-Reaches-Financial-Close-of-Calala-BESS-24-03-2025.pdf', '2026-12-14'),
  ('Tamworth NSW', 'Kingswood Battery', 'energy', 'proposed', NULL, NULL, NULL, 6.3,
   'A battery of up to 270 MW and 1,080 MWh at Kingswood, south of Tamworth, proposed by Iberdrola. The Independent Planning Commission approved it in March 2026. Iberdrola expected building to start in late 2026 or early 2027; we found no notice that it has.',
   'NSW Planning Portal', 'https://www.planningportal.nsw.gov.au/major-projects/projects/kingswood-battery-energy-storage-system', '2026-12-14'),
  ('Tamworth NSW', 'Aquatic, Education and Health Centre of Excellence', 'community', 'proposed', 68.3, NULL, NULL, 4.9,
   'A new indoor aquatic centre at Hillvue. After design work with the builder its cost rose to $68.3 million, and in July 2026 the council asked the state and federal governments to cover the shortfall. We found no notice that building has started.',
   'Tamworth Regional Council', 'https://www.tamworth.nsw.gov.au/about/news/latest-news/2026/july/aquatic-centre-funding-update-july-2026', '2026-12-14'),

  -- Newcastle NSW
  ('Newcastle NSW', 'John Hunter Health and Innovation Precinct', 'health', 'under_construction', 890, 2022, NULL, 7.6,
   'Redevelopment of the John Hunter and John Hunter Children''s hospitals at New Lambton Heights, with a new acute services building. That building was finished in mid-2026 and was due to take patients later in the year; refurbishing the existing hospital follows in 2027.',
   'NSW Health Infrastructure', 'https://www.nsw.gov.au/health-and-wellbeing/health-infrastructure-projects/john-hunter-health-and-innovation-precinct', '2026-12-14'),
  ('Newcastle NSW', 'M1 Pacific Motorway extension to Raymond Terrace', 'transport', 'complete', 2240, 2024, 2026, 13.7,
   'A 15 km motorway from Black Hill to Raymond Terrace, bypassing the Hexham and Heatherbrae bottlenecks. It opened in September 2026, about 18 months earlier than first planned. The $2.24 billion also covers the Hexham Straight widening.',
   'NSW Government (Premier and Minister for Roads)', 'https://www.nsw.gov.au/ministerial-releases/m1-extension-opens-hunter', '2026-12-14'),
  ('Newcastle NSW', 'Tomago Battery', 'energy', 'under_construction', 800, 2025, 2027, 13.7,
   'A 500 MW, 2,000 MWh grid battery being built by AGL at Tomago. Building began in December 2025, and AGL aims to start running it in the second half of 2027.',
   'AGL', 'https://www.agl.com.au/about-agl/operations/tomago-battery', '2026-12-14'),
  ('Newcastle NSW', 'Kurri Kurri Power Station (Hunter Power Project)', 'energy', 'under_construction', NULL, NULL, NULL, 31.7,
   'A 660 MW gas power station at Loxford, near Kurri Kurri, built by Snowy Hydro to run when demand is high. It has sent power to the grid during testing; in December 2026 Snowy Hydro said testing on its backup diesel fuel would restart in early 2027.',
   'Snowy Hydro', 'https://www.snowyhydro.com.au/kurrikurri/communityupdates', '2026-12-14'),
  ('Newcastle NSW', 'Newcastle Airport terminal expansion', 'transport', 'complete', NULL, 2023, 2025, 15.0,
   'A larger passenger terminal at Williamtown, including an upgraded international terminal. Work began in July 2023 and it opened in September 2025.',
   'Newcastle Airport', 'https://newcastleairport.com.au/our-future/planning-infrastructure/terminal-upgrade-project/', '2026-12-14'),
  ('Newcastle NSW', 'Newcastle Logistics Precinct', 'industry', 'proposed', 115.5, 2027, NULL, 4.7,
   'Storage at the Port of Newcastle for wind turbines and other parts on their way to renewable energy zones, on the government-owned Intertrade site. The NSW Government is putting in $115.5 million; three builders were shortlisted, and EnergyCo expects building to start in 2027.',
   'EnergyCo (NSW Government)', 'https://www.energyco.nsw.gov.au/our-projects/enabling-projects/newcastle-logistics-precinct', '2026-12-14'),
  ('Newcastle NSW', 'Honeysuckle HQ', 'housing', 'proposed', NULL, NULL, NULL, 1.6,
   'The last stage of the Honeysuckle waterfront renewal: about 1,000 homes, space for about 4,000 workers and a 180-room hotel. In May 2026 the NSW Government chose DOMA Group to deliver it.',
   'Hunter and Central Coast Development Corporation', 'https://www.hccdc.nsw.gov.au/news/honeysuckle-hq-deliver-homes-jobs-and-vibrant-waterfront', '2026-12-14'),

  -- Albany WA
  ('Albany WA', 'Albany Ring Road', 'transport', 'complete', 225, 2020, 2024, 2.1,
   'A heavy-vehicle route around Albany from Albany Highway to Princess Royal Drive, taking port-bound trucks out of the town centre. It opened in May 2024.',
   'WA Government (joint media statement)', 'https://www.wa.gov.au/government/media-statements/Cook-Labor-Government/Joint-media-statement---Albany-puts-a-ring-on-it-as-major-project-officially-opens-20240518', '2026-12-14'),
  ('Albany WA', 'Menang Drive and Chester Pass Road flyover', 'transport', 'under_construction', 60, 2026, 2027, 7.2,
   'The last link of the Albany Ring Road: a flyover so port-bound trucks on Chester Pass Road can join Menang Drive without stopping. Building began in February 2026, and Main Roads expects to finish in mid-2027.',
   'WA Government (media statement)', 'https://www.wa.gov.au/government/media-statements/Cook%20Labor%20Government/Construction-of-new-Albany-flyover-to-begin-this-month-20260202', '2026-12-14'),
  ('Albany WA', 'Albany Health Campus expansion', 'health', 'committed', 60, NULL, NULL, 3.0,
   'A new 32-bed modular ward beside Albany''s hospital, linked to the existing buildings. The 2026-27 State Budget fully funded its design and construction.',
   'WA Government (media statement)', 'https://www.wa.gov.au/government/media-statements/Cook%20Labor%20Government/Budget-fully-funds-Albany-Health-Campus-expansion-20260422', '2026-12-14'),
  ('Albany WA', 'Albany Airport upgrade', 'transport', 'committed', 41.6, NULL, NULL, 11.2,
   'A stronger runway, taxiways and aprons so heavier, more modern aircraft can use the airport. It has a budget of $41.6 million and was still being planned when we checked.',
   'WA Government (Building for Tomorrow)', 'https://www.buildingfortomorrow.wa.gov.au/projects/albany-airport/', '2026-12-14'),
  ('Albany WA', 'Port of Albany Berths 1 and 2 upgrade', 'transport', 'proposed', NULL, NULL, NULL, 1.3,
   'The 2026-27 State Budget pays for a business case to upgrade the port''s Berths 1 and 2, for grain exports and more cruise ships. Only the business case is funded so far.',
   'WA State Budget 2026-27 (Great Southern)', 'https://www.ourstatebudget.wa.gov.au/2026-27/regions/great-southern.pdf', '2026-12-14'),

  -- Geelong VIC
  ('Geelong VIC', 'Barwon Women''s and Children''s', 'health', 'under_construction', NULL, NULL, 2028, 0.6,
   'A new women''s and children''s hospital at University Hospital Geelong, with a specialist clinic building and a multi-storey tower. The Victorian Health Building Authority calls it a more than $500 million project and expects it to be finished in 2028.',
   'Victorian Health Building Authority', 'https://www.vhba.vic.gov.au/newsletter/barwon-womens-and-childrens-newsletter-sept-26', '2026-12-14'),
  ('Geelong VIC', 'Nyaal Banyul Geelong Convention and Event Centre', 'tourism', 'complete', 449.1, NULL, 2026, 0.8,
   'A convention and event centre on the Western Beach waterfront, with a 1,000-seat theatre, exhibition and meeting space and a public plaza. Building finished in 2026, and Development Victoria lists it as complete and open.',
   'Development Victoria', 'https://www.development.vic.gov.au/projects/nyaal-banyul', '2026-12-14'),
  ('Geelong VIC', 'Barwon Heads Road Upgrade Stage 2', 'transport', 'under_construction', 318.18, NULL, 2028, 6.8,
   'Upgrading Barwon Heads Road from Reserve Road, Charlemont, to Lower Duneed Road, Connewarre, a road about 35,000 drivers use each day. The section to Lake Road is due by mid-2027 and the rest by late 2028.',
   'Victoria''s Big Build', 'https://bigbuild.vic.gov.au/projects/roads/barwon-heads-road-upgrade/stage-2', '2026-12-14'),

  -- Sale VIC
  ('Sale VIC', 'Maffra aged care facility', 'health', 'under_construction', 69.7, 2025, 2028, 18.0,
   'A new 30-bed aged care home at Maffra District Hospital, with single rooms and shared living spaces. Building began in October 2025 and is due to finish in 2028.',
   'Victorian Health Building Authority', 'https://www.vhba.vic.gov.au/aged-care/public-sector-residential-aged-care/maffra-aged-care-facility', '2026-12-14'),
  ('Sale VIC', 'Sale Alternative Truck Route', 'transport', 'proposed', NULL, NULL, NULL, 3.1,
   'A route to take trucks around Sale instead of through the town centre, on upgraded roads and bridges, planned with Wellington Shire. Two bridges and a roundabout on the Princes Highway are done; Transport Victoria lists the rest as planned.',
   'Transport Victoria', 'https://transport.vic.gov.au/news-and-resources/projects-hub/gippsland/alternative-truck-route-sale', '2026-12-14'),

  -- Port-Adelaide SA
  ('Port-Adelaide SA', 'Osborne Submarine Construction Yard', 'defence', 'under_construction', 8500, NULL, NULL, 5.4,
   'The yard at Osborne where Australia''s nuclear-powered submarines will be built, about ten times the size of the existing Osborne South shipyard. Construction is under way, and the Australian Government''s investment in it reached $8.5 billion in 2026.',
   'Australian Submarine Agency', 'https://www.asa.gov.au/news/australias-future-submarine-construction-yard-takes-shape', '2026-12-14'),
  ('Port-Adelaide SA', 'Lefevre Peninsula road upgrades', 'transport', 'under_construction', 100, 2026, NULL, 5.9,
   'Upgrades to Victoria Road''s junctions with Pelican Point Road and Veitch Road, for growing freight, passenger and defence industry traffic as the submarine yard grows. Early works were under way in August 2026, and major construction is expected to start in early 2027.',
   'Australian Government (Minister for Infrastructure)', 'https://minister.infrastructure.gov.au/c-king/media-release/works-underway-vital-defence-precinct-upgrades', '2026-12-14'),
  ('Port-Adelaide SA', 'Our Port (Port Adelaide renewal)', 'housing', 'under_construction', NULL, 2012, 2027, 0.4,
   'Renewal SA''s renewal of 40 hectares of the Port Adelaide waterfront with the council, including Dock One, Fletcher''s Slip and Newport Quays, with room for up to 1,000 new homes. Townhouses and apartments are being built, and Renewal SA expects to finish in 2027.',
   'Renewal SA', 'https://renewalsa.sa.gov.au/projects/port-adelaide/', '2026-12-14'),

  -- Sydney NSW
  ('Sydney NSW', 'Sydney Metro West', 'transport', 'under_construction', NULL, NULL, 2032, 0.4,
   'A new metro line from Westmead to Hunter Street in the Sydney CBD, with stations including Parramatta, Sydney Olympic Park, The Bays and Pyrmont. It targets a 2032 opening; in December 2025 the NSW Government estimated its cost at $27 to $29 billion.',
   'Sydney Metro', 'https://www.sydneymetro.info/west/project-overview', '2026-12-14'),
  ('Sydney NSW', 'Western Harbour Tunnel', 'transport', 'under_construction', NULL, NULL, 2028, 3.2,
   'A 6.5-kilometre road tunnel under Sydney Harbour, linking Rozelle with the Warringah Freeway at North Sydney. Its second tunnel boring machine started digging in August 2026, and the NSW Government says it is on track to open in 2028.',
   'NSW Government (Minister for Roads)', 'https://www.nsw.gov.au/ministerial-releases/second-giant-tunnel-boring-machine-begins-excavating-for-western-harbour-tunnel', '2026-12-14'),
  ('Sydney NSW', 'Royal Prince Alfred Hospital redevelopment', 'health', 'under_construction', 940, NULL, 2029, 3.3,
   'A new hospital building and refurbished spaces at Royal Prince Alfred Hospital in Camperdown, the largest investment in its 140-year history. Construction is expected to finish in 2028/29.',
   'NSW Health Infrastructure', 'https://www.nsw.gov.au/health-and-wellbeing/health-infrastructure-projects/royal-prince-alfred-hospital-redevelopment', '2026-12-14'),
  ('Sydney NSW', 'Southwest Metro (Sydenham to Bankstown)', 'transport', 'complete', NULL, NULL, 2026, 6.3,
   'The 130-year-old Bankstown line, converted for driverless metro trains, making one 66-kilometre metro line from Bankstown through the CBD to Tallawong. Passenger services began on 30 October 2026.',
   'NSW Government (Premier and Minister for Transport)', 'https://www.nsw.gov.au/ministerial-releases/southwest-metro-train-has-left-station', '2026-12-14'),
  ('Sydney NSW', 'Parramatta Light Rail Stage 2', 'transport', 'under_construction', NULL, 2025, NULL, 13.0,
   'Light rail from Stage 1 at Camellia to Sydney Olympic Park, via Rydalmere, Ermington, Melrose Park and Wentworth Point, built in phases. Work began in 2025 on its first section, including a bridge over the Parramatta River between Melrose Park and Wentworth Point.',
   'Transport for NSW', 'https://www.nsw.gov.au/driving-boating-and-transport/projects/stage-2', '2026-12-14'),

  -- Brisbane QLD
  ('Brisbane QLD', 'Cross River Rail', 'transport', 'under_construction', 19041, NULL, 2029, 0.2,
   'A new rail line through the Brisbane CBD with new underground stations, including Albert Street. In October 2025 the Queensland Government put its final cost at $19.041 billion, after settling cost overruns with the contractors, and expected the first passenger services in 2029.',
   'Queensland Government (Minister for Transport and Main Roads)', 'https://statements.qld.gov.au/statements/103713', '2026-12-14'),
  ('Brisbane QLD', 'Brisbane Stadium at Victoria Park', 'sport', 'under_construction', NULL, 2026, NULL, 1.8,
   'A new 63,000-seat stadium in Victoria Park for the opening and closing ceremonies and athletics of the 2032 Olympic and Paralympic Games, and afterwards the home ground of the Brisbane Lions and Brisbane Heat. Early works began in mid-2026 and are due to finish by mid-2027.',
   'Games Independent Infrastructure and Coordination Authority', 'https://giica.au/news/next-stage-of-early-works-on-new-brisbane-stadium-led-by-queensland-family-owned-construction-giant', '2026-12-14'),
  ('Brisbane QLD', 'Logan and Gold Coast Faster Rail', 'transport', 'under_construction', 5750, NULL, NULL, 16.5,
   'Doubling the rail line to four tracks along the 20 km between Kuraby and Beenleigh, with station upgrades and level crossing removals, funded equally by the Australian and Queensland governments. The Kuraby and Loganlea works were under construction when checked; the other stations were still being planned.',
   'Queensland Department of Transport and Main Roads', 'https://www.tmr.qld.gov.au/projects/programs/logan-and-gold-coast-faster-rail', '2026-12-14'),
  ('Brisbane QLD', 'Brisbane Metro', 'transport', 'complete', NULL, NULL, 2025, 0.1,
   'Brisbane City Council''s high-frequency metro buses: M1 from Eight Mile Plains to Roma Street, stopping at City Hall / King George Square, and M2 from UQ Lakes to the Royal Brisbane and Women''s Hospital. Running since 2025.',
   'Brisbane City Council', 'https://www.brisbane.qld.gov.au/traffic-and-transport/public-transport/brisbane-metro', '2026-12-14'),

  -- Perth WA
  ('Perth WA', 'New Women and Babies Hospital', 'health', 'under_construction', 1890, 2025, 2029, 12.7,
   'A new 274-bed hospital for women and babies in the Fiona Stanley Hospital precinct at Murdoch, with expanded services at Osborne Park Hospital and Perth Children''s Hospital. Above-ground works began in September 2026, and it is expected to open in 2029.',
   'WA Government (Building for Tomorrow)', 'https://www.buildingfortomorrow.wa.gov.au/projects/new-women-and-babies-hospital', '2026-12-14'),
  ('Perth WA', 'Walyalup Bridge (new Fremantle Traffic Bridge)', 'transport', 'complete', 596.5, 2024, 2026, 13.8,
   'A new bridge over the Swan River at Fremantle for road, shared path and river users, replacing the old timber traffic bridge. It opened on 1 November 2026; finishing works and the feature lighting continue after the opening.',
   'WA Government (Building for Tomorrow)', 'https://www.buildingfortomorrow.wa.gov.au/projects/swan-river-crossings', '2026-12-14'),
  ('Perth WA', 'Thornlie-Cockburn Line', 'transport', 'complete', NULL, NULL, 2025, 13.4,
   'A 17-kilometre rail line from Thornlie to Cockburn Central, Perth''s first east-west cross line, with new stations at Nicholson Road and Ranford Road. It opened in June 2025, with the new elevated inner section of the Armadale Line.',
   'WA Government (joint media statement)', 'https://www.wa.gov.au/government/media-statements/Cook%20Labor%20Government/Joint-media-statement---METRONET-network-elevated-with-major-new-rail-lines-officially-open-20250608', '2026-12-14'),

  -- Adelaide SA
  ('Adelaide SA', 'River Torrens to Darlington (T2D) Project', 'transport', 'under_construction', 15400, 2025, 2031, 2.7,
   'The last 10.5 km of non-stop South Road, between the River Torrens and Darlington, mostly in two sets of tunnels, completing 78 km of motorway without traffic lights from Gawler to Old Noarlunga. Main works began in 2025 and tunnelling in the second half of 2026; it is due to open to traffic in 2031.',
   'SA Department for Infrastructure and Transport', 'https://dit.sa.gov.au/infrastructure/projects/river-torrens-to-darlington', '2026-12-14'),
  ('Adelaide SA', 'New Women''s and Children''s Hospital', 'health', 'under_construction', NULL, NULL, NULL, 1.9,
   'SA Health''s new Women''s and Children''s Hospital in the Adelaide BioMed City precinct near the Royal Adelaide Hospital, with more beds, theatres and emergency capacity than the current hospital, and room to grow. Works are under way.',
   'SA Department for Infrastructure and Transport', 'https://dit.sa.gov.au/infrastructure/projects/new-womens-and-childrens-hospital', '2026-12-14'),
  ('Adelaide SA', 'Adelaide Aquatic Centre', 'sport', 'complete', 135, NULL, 2026, 3.0,
   'The State Government''s new aquatic centre in North Adelaide, which opened on 26 January 2026.',
   'SA Department for Infrastructure and Transport', 'https://dit.sa.gov.au/news/articles/2026/january/adelaide-aquatic-centre-opens-with-a-splash', '2026-12-14'),
  ('Adelaide SA', 'Osborne Submarine Construction Yard', 'defence', 'under_construction', 8500, NULL, NULL, 17.9,
   'The yard at Osborne where Australia''s nuclear-powered submarines will be built, about ten times the size of the existing Osborne South shipyard. Construction is under way, and the Australian Government''s investment in it reached $8.5 billion in 2026.',
   'Australian Submarine Agency', 'https://www.asa.gov.au/news/australias-future-submarine-construction-yard-takes-shape', '2026-12-14')
ON CONFLICT (location, name) DO UPDATE SET
  category = EXCLUDED.category, status = EXCLUDED.status, value_m = EXCLUDED.value_m,
  start_year = EXCLUDED.start_year, finish_year = EXCLUDED.finish_year, distance_km = EXCLUDED.distance_km,
  summary = EXCLUDED.summary, source_name = EXCLUDED.source_name, source_url = EXCLUDED.source_url,
  checked_on = EXCLUDED.checked_on;
