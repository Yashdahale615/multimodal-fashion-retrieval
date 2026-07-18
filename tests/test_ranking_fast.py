"""
test_ranking_fast.py
Quick test WITHOUT VLM (metadata + embeddings only) for speed
"""

from utils import get_logger, load_config
from indexer.embedder import TextEmbedder
from indexer.faiss_builder import FAISSBuilder
from retriever.query_parser import QueryParser
from retriever.text_encoder import QueryEncoder
from retriever.search import SemanticSearch
from retriever.metadata_filter import MetadataFilter
import json

logger = get_logger("test_ranking_fast")


def fast_test():
    """Test without VLM - just FAISS + metadata filtering."""
    
    print("\n" + "="*80)
    print("FAST RANKING TEST (No VLM)")
    print("="*80 + "\n")
    
    # Load config
    cfg = load_config("configs/config.yaml")
    
    # Load metadata
    with open(cfg["database"]["metadata_json_path"], "r", encoding="utf-8") as f:
        metadata_store = json.load(f)
    print(f"✅ Loaded {len(metadata_store)} metadata records\n")
    
    # Setup embedder
    ecfg = cfg["models"]["embedder"]
    embedder = TextEmbedder(
        model_name=ecfg["name"],
        device=ecfg["device"],
        batch_size=ecfg["batch_size"],
        normalize=ecfg["normalize"],
        max_length=ecfg["max_length"],
    )
    
    # Setup FAISS
    faiss_builder = FAISSBuilder(
        index_type=cfg["database"]["faiss_index_type"],
        nprobe=cfg["database"]["faiss_nprobe"],
    )
    faiss_builder.load(cfg["database"]["faiss_index_path"])
    print(f"✅ Loaded FAISS index\n")
    
    # Setup components
    query_parser = QueryParser(vlm_parser=None, use_vlm=False)
    query_encoder = QueryEncoder(embedder)
    semantic_search = SemanticSearch(faiss_builder, top_k=50)
    
    # Adjusted weights for testing
    metadata_filter = MetadataFilter(
        metadata_store=metadata_store,
        top_k=20,
        weights=cfg["retriever"]["score_weights"],
    )
    
    # Test queries
    test_cases = [
        "Floral summer dress",
        "striped shirt",
        "white blouse black pants office",
        "red dress",
    ]
    
    for query in test_cases:
        print(f"\n{'─'*80}")
        print(f"Query: {query}")
        print(f"{'─'*80}")
        
        # Parse query
        query_meta = query_parser.parse(query)
        print(f"Parsed: {query_meta.get('upper_garment')}, {query_meta.get('upper_color')}, "
              f"{query_meta.get('upper_pattern')}")
        
        # Encode query
        query_vec = query_encoder.encode_query(query_meta)
        
        # FAISS search
        candidates = semantic_search.search(query_vec)
        print(f"FAISS found: {len(candidates)} candidates")
        
        # Metadata filter
        filtered = metadata_filter.filter_and_score(query_meta, candidates)
        print(f"After filter: {len(filtered)} results\n")
        
        # Show top 5
        for i, r in enumerate(filtered[:5], 1):
            image_id = r["image_id"]
            score = r.get("combined_score", 0)
            meta = r.get("metadata", {})
            
            upper_g = meta.get("upper_garment", "?")
            upper_c = meta.get("upper_color", "?")
            upper_p = meta.get("upper_pattern", "?")
            lower_g = meta.get("lower_garment", "?")
            lower_c = meta.get("lower_color", "?")
            lower_p = meta.get("lower_pattern", "?")
            
            print(f"  {i}. {image_id} (score: {score:.3f})")
            print(f"     Upper: {upper_c} {upper_g} ({upper_p})")
            print(f"     Lower: {lower_c} {lower_g} ({lower_p})")
    
    print("\n" + "="*80)
    print("FAST TEST COMPLETE")
    print("="*80 + "\n")
    
    # Check if we have floral patterns
    print("\nChecking dataset for patterns...")
    pattern_counts = {}
    for img_id, meta in metadata_store.items():
        up = meta.get("upper_pattern")
        lp = meta.get("lower_pattern")
        if up:
            pattern_counts[up] = pattern_counts.get(up, 0) + 1
        if lp:
            pattern_counts[lp] = pattern_counts.get(lp, 0) + 1
    
    print("Pattern distribution:")
    for pattern, count in sorted(pattern_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {pattern}: {count}")


if __name__ == "__main__":
    fast_test()
