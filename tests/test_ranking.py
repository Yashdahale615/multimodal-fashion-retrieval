"""
test_ranking.py
Quick test script to verify ranking improvements
"""

from retriever.retrieve import get_pipeline
from utils import get_logger, load_config

logger = get_logger("test_ranking")


def test_queries():
    """Test problematic queries mentioned by user."""
    
    # Test queries that previously failed
    test_cases = [
        {
            "query": "Floral summer dress",
            "expected": "Should rank floral dresses at top",
        },
        {
            "query": "A red tie and a white shirt in a formal setting",
            "expected": "Should return empty if no ties exist, or only images with ties",
        },
        {
            "query": "striped shirt",
            "expected": "Should only return striped patterns",
        },
        {
            "query": "white blouse black pants office",
            "expected": "Should match both colors and office setting",
        },
    ]
    
    print("\n" + "="*80)
    print("RANKING IMPROVEMENT TEST")
    print("="*80 + "\n")
    
    pipeline = get_pipeline()
    
    for i, test in enumerate(test_cases, 1):
        query = test["query"]
        expected = test["expected"]
        
        print(f"\n{'─'*80}")
        print(f"Test {i}: {query}")
        print(f"Expected: {expected}")
        print(f"{'─'*80}")
        
        try:
            results = pipeline.search(query)
            
            if not results:
                print("❌ No results returned")
                print("   → This is OK if no matching images exist")
            else:
                print(f"✅ Found {len(results)} results\n")
                
                for rank, r in enumerate(results, 1):
                    image_id = r["image_id"]
                    score = r["final_score"]
                    vlm_score = r.get("vlm_score", 0)
                    semantic_score = r.get("semantic_score", 0)
                    
                    meta = r.get("metadata", {})
                    upper_g = meta.get("upper_garment", "?")
                    upper_c = meta.get("upper_color", "?")
                    upper_p = meta.get("upper_pattern", "?")
                    lower_g = meta.get("lower_garment", "?")
                    lower_c = meta.get("lower_color", "?")
                    accessories = meta.get("accessories", [])
                    scene = meta.get("scene", "?")
                    
                    print(f"  Rank {rank}: {image_id} (score: {score:.3f})")
                    print(f"    ├─ Upper: {upper_c} {upper_g} ({upper_p})")
                    print(f"    ├─ Lower: {lower_c} {lower_g}")
                    print(f"    ├─ Accessories: {', '.join(accessories) if accessories else 'none'}")
                    print(f"    ├─ Scene: {scene}")
                    print(f"    └─ Scores: VLM={vlm_score:.3f}, Semantic={semantic_score:.3f}")
                    print()
            
        except Exception as exc:
            print(f"❌ Error: {exc}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    test_queries()
