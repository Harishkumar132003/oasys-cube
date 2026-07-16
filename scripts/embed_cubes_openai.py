import os
import sys
import uuid
import yaml
import requests

def parse_args():
    if len(sys.argv) > 1:
        return sys.argv[1]
    # Default to pre_auth.yml
    return "pre_auth.yml"

def format_title(name):
    acronyms = {
        'id': 'ID',
        'uhid': 'UHID',
        'ai': 'AI',
        'adr': 'ADR',
        'nmi': 'NMI',
        'inr': 'INR',
        'fk': 'FK',
        'tpa': 'TPA',
        'tpas': 'TPAs',
        'dob': 'DOB',
        'llm': 'LLM',
        'llms': 'LLMs'
    }
    words = name.split('_')
    formatted_words = []
    for w in words:
        wl = w.lower()
        if wl in acronyms:
            formatted_words.append(acronyms[wl])
        else:
            formatted_words.append(w.capitalize())
    return " ".join(formatted_words)

def main():
    # 1. Retrieve OPENAI_API_KEY
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and os.path.exists(".env"):
        with open(".env", "r") as env_f:
            for line in env_f:
                if line.strip().startswith("OPENAI_API_KEY="):
                    api_key = line.strip().split("=", 1)[1].strip().strip('"').strip("'")

    if not api_key:
        print("Error: OPENAI_API_KEY is not set. Please set it as an environment variable or add it to .env.")
        sys.exit(1)

    # 2. Check Qdrant connection
    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    try:
        qdrant_status = requests.get(f"{qdrant_url}/").json()
        print("Connected to Qdrant version:", qdrant_status.get("version"))
    except Exception as e:
        print(f"Error connecting to Qdrant at {qdrant_url}: {e}")
        sys.exit(1)

    # 3. Setup Qdrant collection
    collection_name = "cube_metadata_openai"
    exists_resp = requests.get(f"{qdrant_url}/collections/{collection_name}")
    if exists_resp.status_code == 404 or "not found" in exists_resp.text.lower():
        print(f"Collection '{collection_name}' not found. Creating collection...")
        create_resp = requests.put(
            f"{qdrant_url}/collections/{collection_name}",
            json={
                "vectors": {
                    "size": 1536,
                    "distance": "Cosine"
                }
            }
        )
        if create_resp.status_code != 200:
            print("Failed to create collection:", create_resp.text)
            sys.exit(1)
        print("Collection created successfully.")
    else:
        print(f"Collection '{collection_name}' already exists.")

    # 4. Parse YAML schema file
    schema_filename = parse_args()
    cubes_dir = "/home/wizzgeeks/workspace/oasys-cube/model/cubes"
    
    filepath = os.path.join(cubes_dir, schema_filename) if not os.path.isabs(schema_filename) else schema_filename
    if not os.path.exists(filepath):
        print(f"Error: Schema file '{filepath}' does not exist.")
        sys.exit(1)

    print(f"Parsing schema from: {filepath}...")
    with open(filepath, 'r') as f:
        schema = yaml.safe_load(f)

    # Collect elements to embed
    elements = []

    for cube in schema.get('cubes', []):
        cube_name = cube.get('name', '')
        cube_title = cube.get('title', '')
        cube_desc = cube.get('description', '') or ''
        cube_desc = cube_desc.strip()
        
        # Add Cube definition itself
        elements.append({
            'cube': cube_name,
            'type': 'Cube',
            'name': cube_name,
            'title': cube_title,
            'description': cube_desc
        })

        # Add Joins
        for jn in cube.get('joins', []):
            name = jn.get('name', '')
            title = format_title(name)
            
            # Read relation/expression for description
            rel = jn.get('relationship', '')
            sql = jn.get('sql', '').strip()
            desc = f"Join to {name}. Relationship: {rel}. SQL: {sql}."
            
            elements.append({
                'cube': cube_name,
                'type': 'Join',
                'name': name,
                'title': title,
                'description': desc
            })

        # Add Dimensions
        for dim in cube.get('dimensions', []):
            name = dim.get('name', '')
            title = dim.get('title', '')
            desc = dim.get('description', '') or ''
            elements.append({
                'cube': cube_name,
                'type': 'Dimension',
                'name': name,
                'title': title,
                'description': desc.strip()
            })

        # Add Measures
        for msr in cube.get('measures', []):
            name = msr.get('name', '')
            title = msr.get('title', '')
            desc = msr.get('description', '') or ''
            elements.append({
                'cube': cube_name,
                'type': 'Measure',
                'name': name,
                'title': title,
                'description': desc.strip()
            })

        # Add Segments
        for seg in cube.get('segments', []):
            name = seg.get('name', '')
            title = seg.get('title', '')
            desc = seg.get('description', '') or ''
            elements.append({
                'cube': cube_name,
                'type': 'Segment',
                'name': name,
                'title': title,
                'description': desc.strip()
            })

    print(f"Found {len(elements)} elements to embed (including Joins).")

    # 5. Format text blobs and get embeddings from OpenAI
    points = []
    batch_size = 50

    for idx in range(0, len(elements), batch_size):
        batch = elements[idx:idx+batch_size]
        
        # Construct document blobs
        texts = []
        for item in batch:
            blob = f"Cube: {item['cube']}\nType: {item['type']}\nName: {item['name']}\nTitle: {item['title']}\nDescription: {item['description']}"
            texts.append(blob)
            
        print(f"Requesting embeddings for batch {idx} to {idx+len(batch)}...")
        openai_url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        req_body = {
            "input": texts,
            "model": "text-embedding-3-small"
        }
        
        try:
            resp = requests.post(openai_url, headers=headers, json=req_body)
            if resp.status_code != 200:
                print("Failed to get embeddings from OpenAI:", resp.text)
                sys.exit(1)
            
            resp_data = resp.json()
            embeddings = [x['embedding'] for x in resp_data['data']]
            
            # Build Qdrant points
            for item, text, vector in zip(batch, texts, embeddings):
                # Deterministic UUID based on cube, type, and name to prevent duplicates
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{item['cube']}_{item['type']}_{item['name']}"))
                points.append({
                    "id": point_id,
                    "vector": vector,
                    "payload": {
                        "cube": item['cube'],
                        "type": item['type'],
                        "name": item['name'],
                        "title": item['title'],
                        "description": item['description'],
                        "text": text
                    }
                })
                
        except Exception as e:
            print(f"Error during OpenAI API call: {e}")
            sys.exit(1)

    # 6. Upsert points to Qdrant
    print(f"Upserting {len(points)} points to Qdrant...")
    upsert_url = f"{qdrant_url}/collections/{collection_name}/points?wait=true"

    chunk_size = 100
    for i in range(0, len(points), chunk_size):
        chunk = points[i:i+chunk_size]
        upsert_resp = requests.put(upsert_url, json={"points": chunk})
        if upsert_resp.status_code != 200:
            print(f"Error upserting chunk: {upsert_resp.text}")
            sys.exit(1)

    print("Cube metadata successfully embedded and stored in Qdrant!")

if __name__ == "__main__":
    main()
