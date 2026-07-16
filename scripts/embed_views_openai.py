#!/usr/bin/env python3
"""
Embed Cube *view* (domain_view) metadata into Qdrant.

Unlike embed_cubes_openai.py (which embeds raw cubes), this script is
VIEW-centric: it reads each Cube view from the /meta API and embeds every
measure / dimension / segment that the view exposes.

Because the same underlying field can be included by several views, it is
embedded once PER view -- e.g. `total_claim_approved` in both
`revenue_lifecycle` and `claims_operations` produces two separate records
with two different ids.

Record shape (Qdrant payload):
    id           "measure.revenue_lifecycle.total_claim_approved"  ({type}.{domain_view}.{field})
    domain_view  "revenue_lifecycle"
    type         "measure" | "dimension" | "segment"
    name         "total_claim_approved"          (field name as exposed in the view)
    title        "Total Claim Approved"
    description   "..."
    text          the blob that actually gets embedded

The Qdrant point id itself must be a UUID/int, so it is uuid5(id) -- deterministic,
so re-running upserts in place instead of duplicating.
"""
import os
import sys
import uuid
import requests

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
CUBE_META_URL = os.environ.get("CUBE_META_URL", "http://localhost:4000/cubejs-api/v1/meta")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "cube_metadata_openai")
EMBED_MODEL = "text-embedding-3-small"
VECTOR_SIZE = 1536


def load_api_key():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and os.path.exists(".env"):
        with open(".env", "r") as env_f:
            for line in env_f:
                if line.strip().startswith("OPENAI_API_KEY="):
                    api_key = line.strip().split("=", 1)[1].strip().strip('"').strip("'")
    return api_key


def field_name(member_name, view):
    """`revenue_lifecycle.pre_auth_total_approved_amount` -> `pre_auth_total_approved_amount`."""
    prefix = view + "."
    return member_name[len(prefix):] if member_name.startswith(prefix) else member_name


def collect_elements(meta, only_view=None):
    """Walk every view's members into flat records.

    If only_view is given, embed just that one view.
    """
    elements = []
    views = [c for c in meta.get("cubes", []) if c.get("type") == "view"]
    if only_view:
        views = [v for v in views if v["name"] == only_view]
    for v in views:
        dv = v["name"]
        for etype, key in (("measure", "measures"),
                           ("dimension", "dimensions"),
                           ("segment", "segments")):
            for m in v.get(key, []):
                # aliasMember is "<source_cube>.<field>" -> the TRUE cube + field name,
                # without the view's prefix (so "claims_status" -> cube "claims", name "status").
                alias = m.get("aliasMember") or m["name"]
                parts = alias.split(".", 1)
                cube = parts[0]
                fname = parts[1] if len(parts) > 1 else field_name(m["name"], dv)
                elements.append({
                    "id": f"{etype}.{dv}.{cube}.{fname}",
                    "domain_view": dv,
                    "cube": cube,
                    "type": etype,
                    "name": fname,
                    "title": (m.get("shortTitle") or m.get("title") or "").strip(),
                    "description": (m.get("description") or "").strip(),
                })
    return elements, [v["name"] for v in views]


def main():
    api_key = load_api_key()
    if not api_key:
        print("Error: OPENAI_API_KEY is not set (checked env var and .env).")
        sys.exit(1)

    # 1. Fetch resolved view metadata from Cube
    print(f"Fetching Cube metadata from {CUBE_META_URL} ...")
    meta = requests.get(CUBE_META_URL).json()
    if "error" in meta:
        print("Cube schema has compile errors, cannot embed:\n", meta["error"])
        sys.exit(1)

    only_view = sys.argv[1] if len(sys.argv) > 1 else None
    all_view_names = [c["name"] for c in meta.get("cubes", []) if c.get("type") == "view"]
    if only_view and only_view not in all_view_names:
        print(f"Error: view '{only_view}' not found. Available views: {all_view_names}")
        sys.exit(1)

    elements, view_names = collect_elements(meta, only_view=only_view)
    if only_view:
        print(f"Embedding a SINGLE view: {only_view}")
    print(f"Found {len(view_names)} view(s): {view_names}")
    print(f"Collected {len(elements)} view-field records to embed.")
    if not elements:
        print("Nothing to embed. Aborting.")
        sys.exit(1)

    # 2. Wipe & recreate the collection (fresh slate)
    print(f"Recreating collection '{COLLECTION}' ...")
    requests.delete(f"{QDRANT_URL}/collections/{COLLECTION}")
    create = requests.put(
        f"{QDRANT_URL}/collections/{COLLECTION}",
        json={"vectors": {"size": VECTOR_SIZE, "distance": "Cosine"}},
    )
    if create.status_code != 200:
        print("Failed to create collection:", create.text)
        sys.exit(1)

    # 3. Embed in batches and build points
    points = []
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    batch_size = 50
    for idx in range(0, len(elements), batch_size):
        batch = elements[idx:idx + batch_size]
        texts = [
            f"Domain View: {e['domain_view']}\n"
            f"Cube: {e['cube']}\n"
            f"Type: {e['type']}\n"
            f"Name: {e['name']}\n"
            f"Title: {e['title']}\n"
            f"Description: {e['description']}"
            for e in batch
        ]
        print(f"Requesting embeddings for records {idx} to {idx + len(batch)} ...")
        resp = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers=headers,
            json={"input": texts, "model": EMBED_MODEL},
        )
        if resp.status_code != 200:
            print("Failed to get embeddings from OpenAI:", resp.text)
            sys.exit(1)
        embeddings = [x["embedding"] for x in resp.json()["data"]]
        for e, text, vector in zip(batch, texts, embeddings):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, e["id"]))
            points.append({
                "id": point_id,
                "vector": vector,
                "payload": {**e, "text": text},
            })

    # 4. Upsert to Qdrant
    print(f"Upserting {len(points)} points to Qdrant ...")
    upsert_url = f"{QDRANT_URL}/collections/{COLLECTION}/points?wait=true"
    for i in range(0, len(points), 100):
        chunk = points[i:i + 100]
        r = requests.put(upsert_url, json={"points": chunk})
        if r.status_code != 200:
            print("Error upserting chunk:", r.text)
            sys.exit(1)

    print(f"Done. Embedded {len(points)} view-field records across {len(view_names)} domain views.")


if __name__ == "__main__":
    main()
