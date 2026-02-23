"""
Context Engine API Server
Real-time semantic embedding and knowledge graph path-finding

This server provides:
1. Real-time embedding of new words/concepts
2. Similarity search against the knowledge cosmos
3. Semantic path-finding between concepts (Batman → AI)
4. WebSocket support for live updates
"""


import os  # Add this missing import
import json  # Add this missing import
import numpy as np  # Add this missing import
import heapq  # Add this missing import
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from collections import deque

# Optional: Flask-SocketIO for real-time updates
try:
    from flask_socketio import SocketIO, emit
    HAS_SOCKETIO = True
except ImportError:
    HAS_SOCKETIO = False
    print("Note: Install flask-socketio for real-time updates: pip install flask-socketio")

app = Flask(__name__, static_folder='public')
CORS(app)

if HAS_SOCKETIO:
    socketio = SocketIO(app, cors_allowed_origins="*")

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

model = None
embeddings = None
galaxy_data = None
titles = None
title_to_idx = {}

# Dynamic nodes added by users
dynamic_nodes = []
dynamic_embeddings = []



def load_data():
    """Load the knowledge cosmos data."""
    global model, embeddings, galaxy_data, titles, title_to_idx
    
    print("🔄 Loading Context Engine data...")
    
    # Load the embedding model
    print("   Loading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Load embeddings
    embeddings_path = os.path.join("data", "embeddings.npy")
    if os.path.exists(embeddings_path):
        embeddings = np.load(embeddings_path)
        print(f"   Loaded embeddings: {embeddings.shape}")
    else:
        print("   ⚠️  No embeddings found - run the pipeline first")
        embeddings = np.array([])
    
    # Load galaxy data
    galaxy_path = os.path.join("public", "galaxy.json")
    if os.path.exists(galaxy_path):
        with open(galaxy_path, "r", encoding="utf-8") as f:
            galaxy_data = json.load(f)
        print(f"   Loaded galaxy: {len(galaxy_data)} nodes")
    else:
        galaxy_data = []
    
    # Build title index
    titles = [node["title"] for node in galaxy_data]
    title_to_idx = {t.lower(): i for i, t in enumerate(titles)}
    
    print("✅ Context Engine ready!")


# ═══════════════════════════════════════════════════════════════════════════════
# API ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Serve the main visualization."""
    return send_from_directory('public', 'index.html')


@app.route('/galaxy.json')
def serve_galaxy_json():
    """Serve the galaxy.json file."""
    return send_from_directory('public', 'galaxy.json')


@app.route('/api/status')
def status():
    """Check if the engine is ready."""
    return jsonify({
        "status": "ready" if embeddings is not None and len(embeddings) > 0 else "no_data",
        "nodes": len(galaxy_data) if galaxy_data else 0,
        "dynamic_nodes": len(dynamic_nodes),
        "embedding_dims": embeddings.shape[1] if embeddings is not None and len(embeddings) > 0 else 0
    })


@app.route('/api/galaxy')
def get_galaxy():
    """Return the full galaxy data."""
    return jsonify(galaxy_data + dynamic_nodes)


@app.route('/api/embed', methods=['POST'])
def embed_concept():
    """
    Embed a new concept and find its position in the cosmos.
    
    Request body:
    {
        "text": "Batman",
        "add_to_galaxy": true  // Optional: permanently add to visualization
    }
    
    Returns:
    {
        "text": "Batman",
        "embedding": [...],  // Optional, if requested
        "position": {"x": ..., "y": ..., "z": ...},
        "nearest": [
            {"title": "...", "similarity": 0.8, "id": 123},
            ...
        ]
    }
    """
    data = request.json
    text = data.get("text", "").strip()
    
    if not text:
        return jsonify({"error": "No text provided"}), 400
    
    if embeddings is None or len(embeddings) == 0:
        return jsonify({"error": "No embeddings loaded"}), 500
    
    # Generate embedding for the new concept
    new_embedding = model.encode([text], normalize_embeddings=True)[0]
    
    # Find nearest neighbors
    similarities = np.dot(embeddings, new_embedding)
    top_k = 10
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    
    nearest = []
    for idx in top_indices:
        nearest.append({
            "id": int(idx),
            "title": galaxy_data[idx]["title"],
            "similarity": float(similarities[idx]),
            "x": galaxy_data[idx]["x"],
            "y": galaxy_data[idx]["y"],
            "z": galaxy_data[idx]["z"],
            "cluster": galaxy_data[idx]["cluster"]
        })
    
    # Estimate position for the new node
    # Use weighted average of nearest neighbors
    weights = np.array([n["similarity"] for n in nearest[:5]])
    weights = weights / weights.sum()
    
    position = {
        "x": sum(nearest[i]["x"] * weights[i] for i in range(5)),
        "y": sum(nearest[i]["y"] * weights[i] for i in range(5)),
        "z": sum(nearest[i]["z"] * weights[i] for i in range(5))
    }
    
    # Add some jitter to avoid exact overlap
    position["x"] += np.random.normal(0, 5)
    position["y"] += np.random.normal(0, 5)
    position["z"] += np.random.normal(0, 5)
    
    result = {
        "text": text,
        "position": position,
        "nearest": nearest,
        "strongest_link": nearest[0] if nearest else None
    }
    
    # Optionally add to the galaxy
    if data.get("add_to_galaxy", False):
        new_node = {
            "id": len(galaxy_data) + len(dynamic_nodes),
            "title": text,
            "summary": f"User-added concept: {text}",
            "x": position["x"],
            "y": position["y"],
            "z": position["z"],
            "cluster": -2,  # Special cluster for user nodes
            "is_dynamic": True
        }
        dynamic_nodes.append(new_node)
        dynamic_embeddings.append(new_embedding)
        result["node"] = new_node
        
        # Broadcast to connected clients
        if HAS_SOCKETIO:
            socketio.emit('new_node', new_node)
    
    return jsonify(result)


@app.route('/api/path', methods=['POST'])
def find_path():
    """
    Find the semantic path between two concepts through the knowledge graph.
    
    Request body:
    {
        "from": "Batman",
        "to": "Artificial Intelligence",
        "max_hops": 5
    }
    
    Returns the chain of concepts connecting them, with similarity scores.
    """
    data = request.json
    from_text = data.get("from", "").strip()
    to_text = data.get("to", "").strip()
    max_hops = data.get("max_hops", 5)
    
    if not from_text or not to_text:
        return jsonify({"error": "Both 'from' and 'to' are required"}), 400
    
    if embeddings is None or len(embeddings) == 0:
        return jsonify({"error": "No embeddings loaded"}), 500
    
    # Check if concepts exist in galaxy, otherwise embed them
    from_idx = title_to_idx.get(from_text.lower())
    to_idx = title_to_idx.get(to_text.lower())
    
    # Embed source if not in galaxy
    if from_idx is None:
        from_embedding = model.encode([from_text], normalize_embeddings=True)[0]
        # Find nearest existing node
        similarities = np.dot(embeddings, from_embedding)
        from_idx = int(np.argmax(similarities))
        from_direct_sim = float(similarities[from_idx])
    else:
        from_embedding = embeddings[from_idx]
        from_direct_sim = 1.0
    
    # Embed target if not in galaxy
    if to_idx is None:
        to_embedding = model.encode([to_text], normalize_embeddings=True)[0]
        similarities = np.dot(embeddings, to_embedding)
        to_idx = int(np.argmax(similarities))
        to_direct_sim = float(similarities[to_idx])
    else:
        to_embedding = embeddings[to_idx]
        to_direct_sim = 1.0
    
    # Direct similarity between source and target
    direct_similarity = float(np.dot(from_embedding, to_embedding))
    
    # Find path using A* search through the similarity graph
    path = find_semantic_path(from_idx, to_idx, embeddings, max_hops)
    
    # Build result
    path_nodes = []
    for i, node_idx in enumerate(path):
        node = galaxy_data[node_idx]
        similarity_to_next = None
        if i < len(path) - 1:
            similarity_to_next = float(np.dot(embeddings[node_idx], embeddings[path[i+1]]))
        
        path_nodes.append({
            "id": node_idx,
            "title": node["title"],
            "x": node["x"],
            "y": node["y"],
            "z": node["z"],
            "cluster": node["cluster"],
            "similarity_to_next": similarity_to_next
        })
    
    return jsonify({
        "from": from_text,
        "to": to_text,
        "direct_similarity": direct_similarity,
        "path": path_nodes,
        "hops": len(path) - 1,
        "path_found": len(path) > 0
    })


def find_semantic_path(start_idx, end_idx, embeddings, max_hops=5):
    """
    Find a path through the semantic space using A* search.
    The heuristic is the cosine similarity to the target.
    """
    if start_idx == end_idx:
        return [start_idx]
    
    # Priority queue: (negative_similarity, hops, path)
    # We negate similarity because heapq is a min-heap
    start_sim = float(np.dot(embeddings[start_idx], embeddings[end_idx]))
    heap = [(-start_sim, 0, [start_idx])]
    visited = set()
    
    # Precompute similarities to target for heuristic
    target_sims = np.dot(embeddings, embeddings[end_idx])
    
    while heap:
        neg_sim, hops, path = heapq.heappop(heap)
        current = path[-1]
        
        if current == end_idx:
            return path
        
        if current in visited or hops >= max_hops:
            continue
        
        visited.add(current)
        
        # Find neighbors (top similar nodes)
        current_sims = np.dot(embeddings, embeddings[current])
        
        # Get top-k neighbors (excluding visited)
        top_k = 20
        neighbor_indices = np.argsort(current_sims)[-top_k-len(visited):][::-1]
        
        for neighbor in neighbor_indices:
            if neighbor in visited:
                continue
            
            new_path = path + [int(neighbor)]
            # Priority: combination of path quality and heuristic to goal
            priority = -target_sims[neighbor]  # How close to target
            heapq.heappush(heap, (priority, hops + 1, new_path))
    
    # No path found, return best effort (closest we got)
    return [start_idx]


@app.route('/api/search')
def search():
    """
    Search for nodes by title.
    
    Query params:
    - q: search query
    - limit: max results (default 20)
    """
    query = request.args.get('q', '').lower().strip()
    limit = int(request.args.get('limit', 20))
    
    if not query:
        return jsonify([])
    
    results = []
    for i, node in enumerate(galaxy_data):
        if query in node["title"].lower():
            results.append({
                "id": i,
                "title": node["title"],
                "x": node["x"],
                "y": node["y"],
                "z": node["z"],
                "cluster": node["cluster"]
            })
            if len(results) >= limit:
                break
    
    return jsonify(results)


@app.route('/api/neighbors/<int:node_id>')
def get_neighbors(node_id):
    """Get nearest neighbors for a specific node."""
    if node_id < 0 or node_id >= len(galaxy_data):
        return jsonify({"error": "Invalid node ID"}), 404 # Check if node_id is within valid range
    
    if embeddings is None or len(embeddings) == 0:
        return jsonify({"error": "No embeddings loaded"}), 500
    
    similarities = np.dot(embeddings, embeddings[node_id])
    top_k = 20
    top_indices = np.argsort(similarities)[-top_k-1:-1][::-1]  # Exclude self and get top neighbors
    
    neighbors = []
    for idx in top_indices:
        neighbors.append({
            "id": int(idx),
            "title": galaxy_data[idx]["title"],
            "similarity": float(similarities[idx]),
            "x": galaxy_data[idx]["x"],
            "y": galaxy_data[idx]["y"],
            "z": galaxy_data[idx]["z"]
        })
    
    return jsonify({
        "node": galaxy_data[node_id],
        "neighbors": neighbors
    })


# ═══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET EVENTS (if flask-socketio is installed)
# ═══════════════════════════════════════════════════════════════════════════════

if HAS_SOCKETIO:
    @socketio.on('connect')
    def handle_connect():
        print("Client connected")
        emit('status', {'nodes': len(galaxy_data), 'dynamic': len(dynamic_nodes)})
    
    @socketio.on('embed_live')
    def handle_embed_live(data):
        """Real-time embedding as user types."""
        text = data.get('text', '').strip()
        if not text or len(text) < 2:
            return
        
        if embeddings is None or len(embeddings) == 0:
            return
        
        new_embedding = model.encode([text], normalize_embeddings=True)[0]
        similarities = np.dot(embeddings, new_embedding)
        top_idx = int(np.argmax(similarities))
        
        emit('embed_result', {
            'text': text,
            'nearest': {
                'title': galaxy_data[top_idx]['title'],
                'similarity': float(similarities[top_idx]),
                'x': galaxy_data[top_idx]['x'],
                'y': galaxy_data[top_idx]['y'],
                'z': galaxy_data[top_idx]['z']
            }
        })


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    load_data()
    
    print("\n" + "=" * 70)
    print("🚀 CONTEXT ENGINE SERVER")
    print("=" * 70)
    print("API Endpoints:")
    print("  GET  /api/status          - Check engine status")
    print("  GET  /api/galaxy          - Get all nodes")
    print("  POST /api/embed           - Embed new concept")
    print("  POST /api/path            - Find semantic path")
    print("  GET  /api/search?q=...    - Search nodes")
    print("  GET  /api/neighbors/<id>  - Get node neighbors")
    print("=" * 70)
    
    if HAS_SOCKETIO:
        print("WebSocket enabled for real-time updates")
        socketio.run(app, host='0.0.0.0', port=5000, debug=True)
    else:
        app.run(host='0.0.0.0', port=5000, debug=True)
