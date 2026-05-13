from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import asyncio, csv, time
from io import StringIO
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.http import models
import uuid

app = FastAPI()

_model = None
_qdrant = None
_COLLECTION = "item_references"
_INQUIRY_COLLECTION = "inquiry_history"
_ready_event = asyncio.Event()

def _load_model_blocking():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return m

def _ensure_collection(client: QdrantClient, name: str):
    collections = client.get_collections().collections
    if not any(c.name == name for c in collections):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )

    # ✅ Tambahkan ini — build HNSW index
    client.update_collection(
        collection_name=name,
        optimizer_config=models.OptimizersConfigDiff(
            indexing_threshold=2000
        ),
    )

@app.on_event("startup")
async def on_startup():
    global _model, _qdrant
    loop = asyncio.get_running_loop()

    _model = await loop.run_in_executor(None, _load_model_blocking)

    _qdrant = QdrantClient(host="localhost", port=6333)
    await loop.run_in_executor(None, _ensure_collection, _qdrant, _COLLECTION)

    await loop.run_in_executor(None, _ensure_collection, _qdrant, _INQUIRY_COLLECTION)

    _ready_event.set()

@app.get("/healthz")
async def healthz():
    return {"ready": _ready_event.is_set()}

class EmbedRequest(BaseModel):
    text: str

@app.post("/embed")
async def embed(req: EmbedRequest):
    embedding = _model.encode([req.text], normalize_embeddings=True)[0].tolist()
    return {"embedding": embedding}

@app.post("/import-csv")
async def import_csv(file: UploadFile = File(...)):
    if not _ready_event.is_set():
        raise HTTPException(status_code=503, detail="Service not ready")

    content = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(StringIO(content), delimiter=';', quotechar='"')

    items = []
    for row in reader:
        item_id = (row.get("item_id") or "").strip()
        item_description = (row.get("item_description") or "").strip()
        if not item_id or not item_description:
            continue
        if len(item_description.encode('utf-8')) == 0:
            print("Empty desc:", item_id)
        items.append({
            "item_id": item_id,
            "item_description": item_description
        })

    if not items:
        return {"status": "success", "inserted": 0}

    BATCH = 1000
    total = 0
    t0 = time.time()

    for i in range(0, len(items), BATCH):
        chunk = items[i:i + BATCH]
        texts = [x["item_description"] for x in chunk]
        try:
            ids = [int(x["item_id"]) for x in chunk]
        except ValueError as e:
            print("Invalid ID found:", e)

        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(
            None, lambda: _model.encode(texts, normalize_embeddings=True)
        )

        embeddings = embeddings.tolist()

        if any(len(vec) != 384 for vec in embeddings):
            print("⚠️ Invalid embedding size detected, skipping batch")
            continue

        _qdrant.upsert(
            collection_name=_COLLECTION,
            points=models.Batch(
                ids=ids,
                vectors=embeddings,
                payloads=chunk
            )
        )
        total += len(chunk)

        print(f"Inserted {total}/{len(items)} items...")

    return {
        "status": "success",
        "inserted": total,
        "seconds": round(time.time() - t0, 2)
    }

class SuggestRequest(BaseModel):
    text: str
    limit: int = 5

@app.post("/suggest")
def suggest(req: SuggestRequest):

    vector = _model.encode(
        [req.text],
        normalize_embeddings=True
    )[0].tolist()

    history = _qdrant.query_points(
        collection_name=_INQUIRY_COLLECTION,
        query=vector,
        limit=1,
        with_payload=True,
    )

    if history.points and history.points[0].score > 0.7:
        p = history.points[0]

        return {
            "results": [{
                "item_id": p.payload["item_id"],
                "item_description": p.payload["item_description"],
                "score": p.score,
                "source": "historical"
            }]
        }

    results = _qdrant.query_points(
        collection_name=_COLLECTION,
        query=vector,
        limit=req.limit,
        with_payload=True,
    )

    return {
        "results": [
            {
                "item_id": r.payload["item_id"],
                "item_description": r.payload["item_description"],
                "score": r.score,
                "source": "vector"
            }
            for r in results.points
        ]
    }
    
@app.get("/")
def root():
    return {"message": "FastAPI is running and connected to Qdrant!"}

class BulkSuggestRequest(BaseModel):
    texts: List[str]
    limit: int = 3
    
def normalize_item_id(item_id):
    if item_id is None:
        return None
    return str(item_id).strip().lower()   # 🔥 kunci utama deduplicate

@app.post("/bulk-suggest")
def bulk_suggest(req: BulkSuggestRequest):

    results_all = []

    embeddings = _model.encode(
        req.texts,
        normalize_embeddings=True,
        batch_size=256
    )

    for emb in embeddings:

        results_map = {}

        # =========================
        # 1️⃣ HISTORY
        # =========================
        history = _qdrant.query_points(
            collection_name=_INQUIRY_COLLECTION,
            query=emb.tolist(),
            limit=3,
            with_payload=True,
        )

        if history.points:
            for p in history.points:

                if p.score <= 0.9:
                    continue

                raw_id = p.payload.get("item_id")
                item_id = normalize_item_id(raw_id)

                if not item_id:
                    continue

                if item_id not in results_map:
                    results_map[item_id] = {
                        "item_id": raw_id,  # keep original
                        "item_description": p.payload.get("item_description"),
                        "score": round(p.score, 4),
                        "source": "historical"
                    }
                else:
                    # merge → pilih score tertinggi
                    if p.score > results_map[item_id]["score"]:
                        results_map[item_id].update({
                            "score": round(p.score, 4),
                            "source": "historical"
                        })

        # =========================
        # 2️⃣ VECTOR
        # =========================
        res = _qdrant.query_points(
            collection_name=_COLLECTION,
            query=emb.tolist(),
            limit=req.limit,
            with_payload=True,
            search_params=models.SearchParams(
                hnsw_ef=64,
                exact=False,
            ),
        )

        for p in res.points:

            raw_id = p.payload.get("item_id")
            item_id = normalize_item_id(raw_id)

            if not item_id:
                continue

            if item_id not in results_map:
                results_map[item_id] = {
                    "item_id": raw_id,
                    "item_description": p.payload.get("item_description"),
                    "score": round(p.score, 4),
                    "source": "vector"
                }
            else:
                # kalau sudah ada
                existing = results_map[item_id]

                # 🔥 RULE:
                # - historical selalu menang
                # - tapi score tetap bisa di-update kalau vector lebih tinggi

                if existing["source"] == "historical":
                    if p.score > existing["score"]:
                        existing["score"] = round(p.score, 4)
                else:
                    if p.score > existing["score"]:
                        existing.update({
                            "score": round(p.score, 4),
                            "source": "vector"
                        })

        # =========================
        # 3️⃣ FINAL CLEAN + SORT
        # =========================
        final_results = sorted(
            results_map.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        results_all.append(final_results)

    return {"results": results_all}

@app.post("/test")
def bulk_suggest():
    search_result = _qdrant.query_points(
        collection_name="test_collection",
        query=[0.2, 0.1, 0.9, 0.7],
        with_payload=False,
        limit=3
    ).points

    print(search_result)
    
class LearnItem(BaseModel):
    inquiry_text: str
    item_id: int

class BulkLearnRequest(BaseModel):
    items: List[LearnItem]
    
@app.post("/learn-csv")
async def learn_csv(file: UploadFile = File(...)):

    if not _ready_event.is_set():
        raise HTTPException(status_code=503, detail="Service not ready")

    content = (await file.read()).decode("utf-8-sig", errors="replace")

    reader = csv.DictReader(StringIO(content), delimiter=';', quotechar='"')

    rows = []

    for row in reader:

        inquiry = (row.get("inquiry_description") or "").strip()
        item = (row.get("item_description") or "").strip()
        item_id = (row.get("item_id") or "").strip()

        if not inquiry or not item_id:
            continue

        rows.append({
            "inquiry_text": inquiry,
            "item_description": item,
            "item_id": int(item_id)
        })

    if not rows:
        return {"status": "empty", "inserted": 0}

    BATCH = 500
    total = 0

    for i in range(0, len(rows), BATCH):

        chunk = rows[i:i+BATCH]

        texts = [x["inquiry_text"] for x in chunk]

        embeddings = _model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=256
        )

        points = []

        for j, emb in enumerate(embeddings):

            item = chunk[j]

            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=emb.tolist(),
                    payload={
                        "inquiry_text": item["inquiry_text"],
                        "item_description": item["item_description"],
                        "item_id": item["item_id"]
                    }
                )
            )

        _qdrant.upsert(
            collection_name=_INQUIRY_COLLECTION,
            points=points
        )

        total += len(points)

        print(f"learned {total}/{len(rows)}")

    return {
        "status": "success",
        "inserted": total
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8002,
        reload=False,
        lifespan="auto", 
        log_level="info",
    )
