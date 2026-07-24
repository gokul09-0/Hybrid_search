import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

from hybrid_engine import HybridSearchEngine

app = FastAPI(title="Lab 3: Hybrid Search with Metadata Filtering", version="1.0.0")

# Initialize Hybrid Search Engine
engine = HybridSearchEngine()

class SearchRequest(BaseModel):
    query: str
    category: Optional[str] = None
    brand: Optional[str] = None
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    in_stock_only: Optional[bool] = False
    alpha: Optional[float] = 0.5
    top_k: Optional[int] = 10

@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "total_products": len(engine.products),
        "categories": engine.get_categories(),
        "brands": engine.get_brands()
    }

@app.post("/api/search")
def search_products(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty.")
    
    results = engine.search(
        query=req.query.strip(),
        category=req.category,
        brand=req.brand,
        min_price=req.min_price,
        max_price=req.max_price,
        in_stock_only=req.in_stock_only or False,
        alpha=req.alpha if req.alpha is not None else 0.5,
        top_k=req.top_k or 10
    )
    return results

@app.get("/api/products")
def get_all_products():
    return {
        "total": len(engine.products),
        "products": engine.products
    }

# Serve Static Web UI
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def read_root():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Hybrid Search API running. Static UI located in static/."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
