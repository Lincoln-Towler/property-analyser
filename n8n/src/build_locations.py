"""Builds the 'Location Data (SQM)' n8n workflow from the tested Code-node scripts."""
import json
import pathlib
import uuid

HERE = pathlib.Path(__file__).parent
code = lambda *files: "\n\n".join((HERE / "code" / f).read_text().strip() for f in files)
SUPABASE_CRED = {"supabaseApi": {"id": "0NLZ4l4z7Vzt7w2t", "name": "Supabase account"}}
SUPABASE = "https://uorrpukzqwyvzbewgudk.supabase.co/rest/v1"
nid = lambda: str(uuid.uuid4())


def save(name, table, on_conflict, pos, **settings):
    """An upsert into a Supabase table. Response Format stays on Autodetect: forcing
    JSON crashes on Supabase's empty 201 reply."""
    return {
        "parameters": {
            "method": "POST",
            "url": f"{SUPABASE}/{table}?on_conflict={on_conflict}",
            "authentication": "predefinedCredentialType", "nodeCredentialType": "supabaseApi",
            "sendHeaders": True,
            "headerParameters": {"parameters": [{"name": "Prefer", "value": "resolution=merge-duplicates,return=minimal"}]},
            "sendBody": True, "specifyBody": "json",
            "jsonBody": "={{ JSON.stringify($json.rows) }}",
            "options": {},
        },
        "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.4, "position": pos,
        "id": nid(), "name": name, "credentials": SUPABASE_CRED, **settings,
    }


nodes = [
    {
        "parameters": {"rule": {"interval": [{"field": "weeks", "triggerAtDay": [1], "triggerAtHour": 7, "triggerAtMinute": 15}]}},
        "type": "n8n-nodes-base.scheduleTrigger", "typeVersion": 1.3, "position": [-600, 300],
        "id": nid(), "name": "Every Monday 7:15am",
    },
    {
        "parameters": {"jsCode": code("locations.js", "locations_list.js")},
        "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [-380, 300],
        "id": nid(), "name": "Locations",
    },
    {
        "parameters": {
            "url": "={{ $json.url }}",
            "options": {
                "response": {"response": {"responseFormat": "text"}},
                # one page every 1.5 seconds, to be gentle on SQM's site
                "batching": {"batch": {"batchSize": 1, "batchInterval": 1500}},
            },
        },
        "type": "n8n-nodes-base.httpRequest", "typeVersion": 4.4, "position": [-160, 300],
        "id": nid(), "name": "Fetch SQM pages",
        "onError": "continueRegularOutput", "retryOnFail": True, "maxTries": 2, "waitBetweenTries": 5000,
    },
    {
        "parameters": {"jsCode": code("location_metrics.js")},
        "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [60, 300],
        "id": nid(), "name": "Calculate location metrics",
    },
    save("Save to property_data", "property_data", "date,location,metric_name", [280, 300]),
    {
        "parameters": {"jsCode": code("location_facts_helpers.js", "location_facts_sqm.js")},
        "type": "n8n-nodes-base.code", "typeVersion": 2, "position": [60, 520],
        "id": nid(), "name": "Build location facts (SQM)",
    },
    # One request per location. On Error: Continue, so one failed save doesn't stop the rest.
    save("Save to location_facts", "location_facts", "location,metric_name,detail,as_of", [280, 520],
         onError="continueRegularOutput", retryOnFail=True, maxTries=2, waitBetweenTries=5000),
    {
        "parameters": {
            "content": "## Location data from SQM Research\n"
                       "Every Monday: fetches four SQM pages for each location.\n\n"
                       "**Top row:** works out **vacancy, rental yield, 12-month growth and asking price** "
                       "and saves them to `property_data` (the location scores).\n\n"
                       "**Bottom row:** builds the long-run history for each location's page "
                       "(monthly asking prices since 2009, and homes for sale by how long they've been listed) "
                       "and saves it to `location_facts`, one request per location.\n\n"
                       "- Days on market and sales volume are left alone (manual entries).\n"
                       "- To add a location, edit the list in the **Locations** step "
                       "(and in *Location Facts (ABS, DEWR)*, which shares it).\n"
                       "- A page that fails just skips that location's figure; see `skipped` and `missing`.",
            "height": 380, "width": 520, "color": 4,
        },
        "type": "n8n-nodes-base.stickyNote", "typeVersion": 1, "position": [-700, -130],
        "id": nid(), "name": "About this workflow",
    },
]

connections = {}


def link(a, b):
    connections.setdefault(a, {"main": [[]]})["main"][0].append({"node": b, "type": "main", "index": 0})


for a, b in [
    ("Every Monday 7:15am", "Locations"),
    ("Locations", "Fetch SQM pages"),
    ("Fetch SQM pages", "Calculate location metrics"),
    ("Calculate location metrics", "Save to property_data"),
    ("Fetch SQM pages", "Build location facts (SQM)"),
    ("Build location facts (SQM)", "Save to location_facts"),
]:
    link(a, b)

workflow = {
    "name": "Location Data (SQM)",
    "nodes": nodes,
    "connections": connections,
    "pinData": {},
    "settings": {"executionOrder": "v1"},
}
out = HERE.parent / "workflows" / "Location Data (SQM).json"
out.write_text(json.dumps(workflow, indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out.name}: {len(nodes)} nodes")
