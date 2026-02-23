"""
Cosmos Embedder - Generate semantic embeddings for the knowledge universe
Optimized for 10k-50k articles with batching and progress tracking
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
import os
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION  
# ═══════════════════════════════════════════════════════════════════════════════

# Model options (trade-off between quality and speed):
# - 'all-MiniLM-L6-v2': Fast, good quality, 384 dims (recommended for 50k+)
# - 'all-mpnet-base-v2': Best quality, slower, 768 dims (recommended for <20k)
# - 'paraphrase-MiniLM-L3-v2': Fastest, decent quality, 384 dims

MODEL_NAME = 'all-MiniLM-L6-v2'
BATCH_SIZE = 128  # Adjust based on your GPU/RAM


def embed_articles(model_name=MODEL_NAME, batch_size=BATCH_SIZE):
    """
    Generate embeddings for all articles with batching and progress tracking.
    """
    
    input_path = os.path.join("data", "articles.json")
    if not os.path.exists(input_path):
        print(f"❌ Error: {input_path} not found. Run scraper.py first.")
        return None
    
    print("=" * 70)
    print("🧠 COSMOS EMBEDDER - Mapping Semantic Space")
    print("=" * 70)
    
    # Load articles
    with open(input_path, "r", encoding="utf-8") as f:
        articles = json.load(f)
    
    print(f"Loaded: {len(articles):,} articles")
    print(f"Model: {model_name}")
    print(f"Batch size: {batch_size}")
    print("=" * 70)
    
    # Initialize model
    print("\n📦 Loading model...")
    model = SentenceTransformer(model_name)
    
    # Prepare texts - combine title and summary for richer embeddings
    texts = [f"{a['title']}. {a['summary']}" for a in articles]
    
    # Generate embeddings with batching
    print(f"\n🔄 Generating embeddings...")
    start_time = datetime.now()
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # L2 normalize for cosine similarity
    )
    
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\n✅ Embeddings generated in {elapsed:.1f}s")
    print(f"   Shape: {embeddings.shape}")
    print(f"   Rate: {len(articles) / elapsed:.1f} articles/second")
    
    # Save embeddings
    output_path = os.path.join("data", "embeddings.npy")
    np.save(output_path, embeddings)
    print(f"\n💾 Saved embeddings to {output_path}")
    
    # Save metadata
    metadata = {
        "model": model_name,
        "dimensions": embeddings.shape[1],
        "num_articles": len(articles),
        "generated": datetime.now().isoformat(),
    }
    with open(os.path.join("data", "embeddings_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    
    return embeddings


def embed_single_text(text, model=None, model_name=MODEL_NAME):
    """
    Embed a single text for real-time Context Engine queries.
    Returns normalized embedding vector.
    """
    if model is None:
        model = SentenceTransformer(model_name)
    
    embedding = model.encode([text], normalize_embeddings=True)
    return embedding[0]


def compute_similarity_matrix(embeddings, save=True):
    """
    Compute pairwise cosine similarity matrix.
    Warning: Memory intensive for large datasets!
    For 50k articles, this would be 50k x 50k = 2.5 billion floats = 10GB
    
    For large datasets, use approximate nearest neighbors instead.
    """
    print("\n📊 Computing similarity matrix...")
    
    # For normalized vectors, cosine similarity = dot product
    similarity = np.dot(embeddings, embeddings.T)
    
    if save:
        output_path = os.path.join("data", "similarity_matrix.npy")
        np.save(output_path, similarity)
        print(f"Saved similarity matrix to {output_path}")
    
    return similarity


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Cosmos Embedder")
    parser.add_argument("--model", "-m", type=str, default=MODEL_NAME,
                        help=f"Model name (default: {MODEL_NAME})")
    parser.add_argument("--batch", "-b", type=int, default=BATCH_SIZE,
                        help=f"Batch size (default: {BATCH_SIZE})")
    
    args = parser.parse_args()
    
    embed_articles(model_name=args.model, batch_size=args.batch)