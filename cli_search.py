import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from hybrid_engine import HybridSearchEngine

def print_separator(char="=", length=75):
    print(char * length)

def run_cli():
    print_separator()
    print("   LAB 3: HYBRID SEARCH WITH METADATA FILTERING (CLI)")
    print_separator()
    
    engine = HybridSearchEngine()
    print(f"Loaded Catalog: {len(engine.products)} items")
    print(f"Categories: {', '.join(engine.get_categories())}")
    print_separator()

    while True:
        try:
            print("\nOptions:")
            print("  [1] Search with Metadata Filters")
            print("  [2] Quick Test: Search 'headphones' under $400 in Audio")
            print("  [3] Quick Test: Search 'laptop' under $2000")
            print("  [q] Quit")

            choice = input("\nSelect Option [1, 2, 3, q]: ").strip()
            if choice.lower() == 'q':
                print("Exiting Hybrid Search CLI. Goodbye!")
                break

            category = None
            max_price = None
            in_stock_only = False
            alpha = 0.5
            query = ""

            if choice == "2":
                query = "headphones"
                category = "Audio & Headphones"
                max_price = 400.0
            elif choice == "3":
                query = "laptop"
                max_price = 2000.0
            elif choice == "1":
                query = input("Enter search query (e.g. noise canceling headphones, M3 MacBook): ").strip()
                if not query:
                    continue
                
                cat_input = input(f"Filter by Category [Leave blank for all, or choose from {engine.get_categories()}]: ").strip()
                if cat_input:
                    category = cat_input

                price_input = input("Filter by Max Price (e.g. 500, leave blank for any): ").strip()
                if price_input:
                    try:
                        max_price = float(price_input)
                    except ValueError:
                        pass

                stock_input = input("In-stock items only? [y/N]: ").strip().lower()
                if stock_input == 'y':
                    in_stock_only = True

                alpha_input = input("Hybrid Alpha Weight [0.0 Keyword Only <---> 1.0 Vector Only, default 0.5]: ").strip()
                if alpha_input:
                    try:
                        alpha = float(alpha_input)
                    except ValueError:
                        pass
            else:
                continue

            print(f"\nExecuting Hybrid Search for '{query}'...")
            res = engine.search(
                query=query,
                category=category,
                max_price=max_price,
                in_stock_only=in_stock_only,
                alpha=alpha,
                top_k=5
            )

            print_separator("-")
            print(f"SEARCH RESULTS ({res['total_eligible']} total matching metadata filters)")
            print(f"Filters Applied: {res['metadata_filters_applied']}")
            print(f"Alpha Weight: {res['alpha']} (0.0=Keyword, 1.0=Vector)")
            print_separator("-")

            for rank, item in enumerate(res["results"], 1):
                p = item["product"]
                print(f" #{rank} | {p['name']} (${p['price']}) - Brand: {p['brand']}")
                print(f"     Category: {p['category']} | Stock: {'In Stock' if p['in_stock'] else 'Out of Stock'}")
                print(f"     Description: {p['description'][:90]}...")
                print(f"     RRF Score: {item['hybrid_score']} | Vector Rank: #{item['vector_rank']} | BM25 Score: {item['keyword_bm25_score']}")
                print_separator(".")

        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    run_cli()
