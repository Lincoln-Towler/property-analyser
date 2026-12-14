-- 0025: Wodonga's projects, checked against their owners' own pages.
--
-- ALREADY APPLIED to production on 2026-12-14, through the Supabase MCP's
-- execute_sql (so it has no entry in list_migrations). Rerunning it is safe:
-- each row updates on (location, name).
--
-- Lincoln agreed to the Wodonga pilot on 14 Dec 2026 ("Yes, build it").
--
-- How the list was made:
-- - Hotspotting's project list was the starting point, used as leads only. Each
--   project here was checked on its owner's page or a government page, which is
--   what source_url points to. Nothing is copied from Hotspotting.
-- - Leads that couldn't be confirmed were left out: "The Quarter" mental
--   health hospital (no trace of it anywhere), and a Junction Place hotel
--   (reported in the trade press only).
-- - The Wodonga TAFE "McKoy St" lead turned out to be two things: a refit of its
--   Building A (finished April 2026, cost not published, left out as minor) and
--   the Youth Foyer below.
-- - distance_km is the straight line from Wodonga's centre, using OpenStreetMap:
--   to the site itself where it's mapped, otherwise to the suburb's centre
--   (Baranduda 9 km, West Wodonga 6 km).
-- - value_m is left empty when the owner doesn't publish one figure: Mars says
--   "multi-million-dollar", and the battery's filing gives a range ($500m–$1b).
-- - status 'committed' means funded and approved but not started (see 0023).
--   The battery has a planning permit and financing, but we found no notice
--   that building has started, so it stays 'committed'.

INSERT INTO public.location_projects
  (location, name, category, status, value_m, start_year, finish_year, distance_km, summary, source_name, source_url, checked_on)
VALUES
  ('Wodonga VIC', 'Albury Wodonga Regional Hospital', 'health', 'under_construction', 558, 2025, 2028, 6.5,
   'A seven-storey Clinical Services Building and a two-storey Northeast Building at the Albury campus. The Northeast Building is due in December 2026; work on the main building is due to start in February 2027 and finish in 2028.',
   'NSW Health Infrastructure', 'https://www.nsw.gov.au/health-and-wellbeing/health-infrastructure-projects/albury-wodonga-regional-hospital-project', '2026-12-14'),
  ('Wodonga VIC', 'Wodonga Wastewater Treatment Plant upgrade', 'water', 'under_construction', 73, 2024, 2026, 6,
   'Upgrade of the West Wodonga plant to serve the city''s growth beyond 2045, and to make biogas. North East Water planned to finish by the end of 2025, later early 2026. We found no notice that it has finished.',
   'North East Water', 'https://nerwa.vic.gov.au/about-us/news-updates/news-media-archive/wodongas-wastewater-treatment-plant-upgraded-to-support-a-growing-population', '2026-12-14'),
  ('Wodonga VIC', 'Logic Innovation Precinct (Wodonga TAFE)', 'education', 'under_construction', 24, 2025, 2026, 15.6,
   'Heavy-vehicle and advanced-manufacturing training centre at the LOGIC estate, Barnawartha North. Building began in September 2025 and it was due to open in mid-2026. We found no notice that it has opened.',
   'Australian Government (Minister for Regional Development)', 'https://minister.infrastructure.gov.au/mcbain/media-release/rubber-hits-road-wodonga-heavy-vehicle-training-facility', '2026-12-14'),
  ('Wodonga VIC', 'Baranduda Electrical Energy Reserve', 'energy', 'committed', NULL, 2026, 2028, 9,
   'A 400 MW, 1.8 GWh battery beside the Wodonga Terminal Station, with a state planning permit. The developer''s filing puts its cost at $500m to $1b and completion in 2028. We found no notice that building has started.',
   'Australian Industry Participation plan (Birdwood Energy)', 'https://www.industry.gov.au/sites/default/files/aip/2025-12/baranduda_electrical_energy_reserve_aipp_summary.pdf', '2026-12-14'),
  ('Wodonga VIC', 'Junction Place, next stage', 'urban renewal', 'proposed', NULL, NULL, NULL, 0.1,
   'The former railyards beside the CBD. Development Victoria has picked Birchmore Group for sites 1, 3, 4 and 5 and TVN On-Country for site 2; Birchmore is still in detailed design.',
   'Development Victoria', 'https://www.development.vic.gov.au/projects/junction-place-wodonga', '2026-12-14'),
  ('Wodonga VIC', 'Mars Petcare factory expansion', 'industry', 'complete', NULL, NULL, 2026, 1.7,
   'A new 7,800 m² line making cat-food pouches, finished in June 2026. It added more than 65 full-time jobs, taking the site to nearly 500 staff.',
   'Regional Development Victoria', 'https://www.rdv.vic.gov.au/news/paw-fection-wodonga-pet-food-factory-expanded', '2026-12-14'),
  ('Wodonga VIC', 'Education First Youth Foyer', 'housing', 'complete', 15.75, 2023, 2025, 3.2,
   'Homes for up to 40 young people aged 16 to 24 at Wodonga TAFE''s McKoy Street campus. The first residents moved in in May 2025.',
   'Wodonga TAFE', 'https://www.wodongatafe.edu.au/about-us/major-projects/youth-foyer', '2026-12-14'),
  ('Wodonga VIC', 'Hydrogen Park Murray Valley', 'energy', 'cancelled', NULL, 2024, NULL, 6,
   'A 10 MW electrolyser that would have blended up to 10% hydrogen into the Albury-Wodonga gas network. Building began in October 2024; the owner, AGIG, decided not to go ahead in June 2026.',
   'Australian Gas Networks', 'https://www.australiangasnetworks.com.au/hydrogen-park-murray-valley', '2026-12-14')
ON CONFLICT (location, name) DO UPDATE SET
  category = EXCLUDED.category, status = EXCLUDED.status, value_m = EXCLUDED.value_m,
  start_year = EXCLUDED.start_year, finish_year = EXCLUDED.finish_year, distance_km = EXCLUDED.distance_km,
  summary = EXCLUDED.summary, source_name = EXCLUDED.source_name, source_url = EXCLUDED.source_url,
  checked_on = EXCLUDED.checked_on;
