"""Builds the 'Location Facts (ABS, DEWR)' n8n workflow from the tested Code-node scripts.

The slower figures behind each location's page: the ABS's population, migration,
building approvals and Census industry mix, and DEWR's Small Area Labour Markets.
The SQM history for the same pages is saved by 'Location Data (SQM)' every Monday.
"""
import json
import pathlib
import uuid

HERE = pathlib.Path(__file__).parent
code = lambda *files: "\n\n".join((HERE / "code" / f).read_text().strip() for f in files)
SUPABASE_CRED = {"supabaseApi": {"id": "0NLZ4l4z7Vzt7w2t", "name": "Supabase account"}}
SUPABASE = "https://uorrpukzqwyvzbewgudk.supabase.co/rest/v1"
# DEWR's page for the council-area files. The file's own address changes each quarter,
# so "Find newest DEWR file" reads it from this page.
DEWR_PAGE = "https://www.dewr.gov.au/employment-research/resources/salm-smoothed-lga-datafiles-asgs-2025"
nid = lambda: str(uuid.uuid4())
FETCH_SETTINGS = {"onError": "continueRegularOutput", "retryOnFail": True, "maxTries": 2, "waitBetweenTries": 5000}
# DEWR's site drops requests whose user agent says "axios" (the library behind n8n's
# HTTP step), and the ABS refuses requests with none, so every fetch names itself.
USER_AGENT = "Mozilla/5.0 (property-analyser feed)"


def code_node(name, js, pos):
    return {"parameters": {"jsCode": js}, "type": "n8n-nodes-base.code", "typeVersion": 2,
            "position": pos, "id": nid(), "name": name}


def fetch(name, url, pos, batch_ms=None, once=False):
    options = {"response": {"response": {"responseFormat": "text"}}}
    if batch_ms:
        options["batching"] = {"batch": {"batchSize": 1, "batchInterval": batch_ms}}
    node = {
        "parameters": {
            "url": url,
            "sendHeaders": True,
            "headerParameters": {"parameters": [{"name": "User-Agent", "value": USER_AGENT}]},
            "options": options,
        },
        "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.4, "position": pos,
        "id": nid(), "name": name, **FETCH_SETTINGS,
    }
    if once:
        node["executeOnce"] = True  # the step before hands over one item per location; this needs one request
    return node


nodes = [
    {
        # Monthly, although DEWR publishes quarterly and the ABS yearly: their release dates
        # move (DEWR's next is "December 2026 or January 2027"), so a monthly look picks each
        # one up within a month. A run that finds nothing new changes nothing.
        "parameters": {"rule": {"interval": [{"field": "months", "triggerAtDayOfMonth": 1, "triggerAtHour": 7, "triggerAtMinute": 30}]}},
        "type": "n8n-nodes-base.scheduleTrigger", "typeVersion": 1.3, "position": [-820, 300],
        "id": nid(), "name": "1st of each month 7:30am",
    },
    code_node("Areas", code("locations.js", "location_facts_areas.js"), [-600, 300]),
    # one request a second, to be gentle on the ABS's API
    fetch("Fetch ABS figures", "={{ $json.url }}", [-380, 300], batch_ms=1000),
    fetch("Fetch DEWR page", DEWR_PAGE, [-160, 300], once=True),
    code_node("Find newest DEWR file", code("location_facts_helpers.js", "salm_find_file.js"), [60, 300]),
    fetch("Fetch DEWR file", "={{ $json.url }}", [280, 300]),
    code_node("Build location facts", code("location_facts_helpers.js", "location_facts_abs_dewr.js"), [500, 300]),
    {
        # One request per location. Response Format stays on Autodetect: forcing JSON
        # crashes on Supabase's empty 201 reply.
        "parameters": {
            "method": "POST",
            "url": f"{SUPABASE}/location_facts?on_conflict=location,metric_name,detail,as_of",
            "authentication": "predefinedCredentialType", "nodeCredentialType": "supabaseApi",
            "sendHeaders": True,
            "headerParameters": {"parameters": [{"name": "Prefer", "value": "resolution=merge-duplicates,return=minimal"}]},
            "sendBody": True, "specifyBody": "json",
            "jsonBody": "={{ JSON.stringify($json.rows) }}",
            "options": {},
        },
        "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.4, "position": [720, 300],
        "id": nid(), "name": "Save to location_facts", "credentials": SUPABASE_CRED, **FETCH_SETTINGS,
    },
    {
        "parameters": {
            "content": "## Location facts from the ABS and DEWR\n"
                       "On the 1st of each month: the slower figures behind each location's page, saved to "
                       "`location_facts` (one request per location).\n\n"
                       "- **ABS:** population, net migration, building approvals and the Census industry mix. "
                       "Towns use their council area; capital cities use the whole city (Greater Capital City area).\n"
                       "- **DEWR:** unemployment, each quarter, for council areas only. Its file moves every quarter, "
                       "so *Find newest DEWR file* reads the address from DEWR's page.\n"
                       "- The whole history goes each time: both publishers revise earlier figures.\n"
                       "- If one source fails, the rest still save; see `missing` in *Build location facts*.\n"
                       "- The locations are listed in the **Areas** step (the same list as *Location Data (SQM)*).",
            "height": 400, "width": 560, "color": 4,
        },
        "type": "n8n-nodes-base.stickyNote", "typeVersion": 1, "position": [-860, -150],
        "id": nid(), "name": "About this workflow",
    },
]

chain = ["1st of each month 7:30am", "Areas", "Fetch ABS figures", "Fetch DEWR page", "Find newest DEWR file",
         "Fetch DEWR file", "Build location facts", "Save to location_facts"]
connections = {a: {"main": [[{"node": b, "type": "main", "index": 0}]]} for a, b in zip(chain, chain[1:])}

workflow = {
    "name": "Location Facts (ABS, DEWR)",
    "nodes": nodes,
    "connections": connections,
    "pinData": {},
    "settings": {"executionOrder": "v1"},
}
out = HERE.parent / "workflows" / "Location Facts (ABS, DEWR).json"
out.write_text(json.dumps(workflow, indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out.name}: {len(nodes)} nodes")
