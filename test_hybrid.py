import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from hybrid_engine import HybridSearchEngine

def run_tests():
    print("==================================================")
    print("   RUNNING LAB 3 HYBRID SEARCH & METADATA TESTS   ")
    print("==================================================")

    # 1. Test Engine Initialization
    engine = HybridSearchEngine()
    assert len(engine.products) >= 15, "Error: Product catalog incomplete!"
    print(f"[OK] Product catalog loaded: {len(engine.products)} items.")

    # 2. Test Category Metadata Filtering
    res_audio = engine.search("noise canceling", category="Audio & Headphones")
    assert res_audio["total_eligible"] > 0
    for item in res_audio["results"]:
        assert item["product"]["category"] == "Audio & Headphones"
    print(f"[OK] Category metadata filter passed ({res_audio['total_eligible']} items).")

    # 3. Test Numeric Price Metadata Filtering
    res_price = engine.search("laptop", max_price=2000.0)
    assert res_price["total_eligible"] > 0
    for item in res_price["results"]:
        assert item["product"]["price"] <= 2000.0
    print(f"[OK] Max price metadata filter passed ({res_price['total_eligible']} items).")

    # 4. Test In-Stock Filter
    res_stock = engine.search("phone", in_stock_only=True)
    for item in res_stock["results"]:
        assert item["product"]["in_stock"] is True
    print(f"[OK] In-stock metadata filter passed.")

    # 5. Test Keyword Exact Match vs Vector Semantic Match
    # Exact model code "WH-1000XM5"
    res_exact = engine.search("WH-1000XM5", alpha=0.0) # Keyword only
    assert len(res_exact["results"]) > 0
    assert "WH-1000XM5" in res_exact["results"][0]["product"]["name"]
    print(f"[OK] BM25 exact keyword match test passed ({res_exact['results'][0]['product']['name']}).")

    # Semantic Query "device to clean floors automatically"
    res_semantic = engine.search("device to clean floors automatically", alpha=1.0) # Vector only
    assert len(res_semantic["results"]) > 0
    assert "Roomba" in res_semantic["results"][0]["product"]["name"] or "Vacuum" in res_semantic["results"][0]["product"]["name"]
    print(f"[OK] Vector semantic match test passed ({res_semantic['results'][0]['product']['name']}).")

    print("==================================================")
    print("   ALL LAB 3 HYBRID SEARCH TESTS PASSED SUCCESSFULLY! ")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
