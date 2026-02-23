
# Knowledge Cosmos — The Context Engine

> A local, offline, 3D visualization of human knowledge. Scrapes Wikipedia, converts articles into semantic vectors using deep learning, reduces them to 3D coordinates via manifold learning, and renders an interactive universe where **distance equals meaning**.

**38,000+ nodes** · **11 knowledge categories** · **Semantic search & A\* pathfinding** · **Runs entirely offline after initial scrape**

### Key Technologies
- **Deep Learning / NLP** — Transformer embeddings (`all-MiniLM-L6-v2`) via `sentence-transformers`
- **Manifold Learning** — UMAP dimensionality reduction (384-D → 3-D)
- **Computational Math** — Cosine similarity for nearest-neighbor search, A\* for semantic pathfinding
- **3D Rendering** — Three.js + WebGL with GPU-accelerated `BufferGeometry` for 100k+ points
- **Heuristic Validation** — Keyword-based category scoring to color-code knowledge clusters

---

## Table of Contents

1. [What Is This Project?](#what-is-this-project)
2. [How It Works — The Full Picture](#how-it-works--the-full-picture)
3. [The Tech Stack (Detailed Breakdown)](#the-tech-stack-detailed-breakdown)
    - [Artificial Intelligence & NLP](#1-artificial-intelligence--nlp)
    - [Computational Mathematics](#2-computational-mathematics)
    - [Visualization & Rendering](#3-visualization--rendering)
4. [Project Structure](#project-structure)
5. [Installation & Setup](#installation--setup)
6. [The Pipeline — Step by Step](#the-pipeline--step-by-step)
    - [Step 1: Scraping (`scraper.py`)](#step-1-scraping-scraperpy)
    - [Step 2: Embedding (`embedder.py`)](#step-2-embedding-embedderpy)
    - [Step 3: Dimensionality Reduction (`reduce.py`)](#step-3-dimensionality-reduction-reducepy)
    - [Step 4: Serving & Querying (`context_engine.py`)](#step-4-serving--querying-context_enginepy)
    - [Step 5: Viewing (`index.html`)](#step-5-viewing-indexhtml)
7. [API Reference](#api-reference)
8. [The Category System](#the-category-system)
9. [Cluster Manager (`cluster_manager.py`)](#cluster-manager-cluster_managerpy)
10. [Data Files & Artifacts](#data-files--artifacts)
11. [Capabilities & Use Cases](#capabilities--use-cases)
12. [Performance Notes & Known Limits](#performance-notes--known-limits)
13. [Quick-Start Cheat Sheet](#quick-start-cheat-sheet)
14. [Current Status & Roadmap](#current-status--roadmap)

---

## What Is This Project?

Knowledge Cosmos is a **self-contained, offline encyclopedia** rendered as a navigable 3D point cloud. Every dot is a Wikipedia article. The spatial position of each dot is determined not by hand but by **machine learning** — articles about similar topics cluster together naturally, and unrelated topics drift apart. The result is a galaxy-scale map of human knowledge you can fly through, search, and query on your own machine with no internet connection required after the initial data scrape.

At its core, the project answers one question: **"What does human knowledge look like when you map meaning into physical space?"**

You can:

- Rotate, zoom, and fly through tens of thousands of knowledge nodes in real time.
- Search for any concept and watch the camera snap to it.
- Type in a brand-new concept that doesn't exist in the dataset and see exactly where the AI places it relative to established knowledge.
- Ask the engine to find the **semantic shortest path** between two unrelated topics (e.g., "Pizza" → "Nuclear Physics") and watch it draw the conceptual stepping stones.
- See color-coded clusters (Science, Technology, History, Arts, Entertainment, Sports, Society, People, Lifestyle, Health) emerge organically from the data.

---

## How It Works — The Full Picture

The project is a five-stage pipeline. Each stage transforms the data into a progressively more useful form, the end result being a color-coded and multi-cluster data visualization. 

```
Wikipedia  ──►  Raw Articles  ──►  384-D Vectors  ──►  3D Coordinates + Colors  ──►  Interactive 3D Scene
 (internet)     (articles.json)    (embeddings.npy)     (galaxy.json)                (browser @ localhost:5000)
                     scraper.py         embedder.py           reduce.py                   context_engine.py + index.html
```

1. **Scrape**: A breadth-first crawler starting from ~170+ seed topics pulls article titles, summaries, URLs, and outbound links from Wikipedia.
2. **Embed**: A pre-trained Transformer neural network (sentence transformers) reads each article's title and summary and outputs a 384-dimensional numerical vector that encodes the article's semantic meaning.
3. **Reduce**: UMAP (a manifold learning algorithm) takes those 384-dimensional vectors and projects them down to 3 dimensions (X, Y, Z) while preserving the local neighborhood structure. A category system assigns each node a color based on keyword scoring and heuristic validation.
4. **Serve**: A Flask API loads the embeddings and galaxy data into memory, exposes endpoints for search, real-time embedding of new concepts, nearest-neighbor lookup, and A\* semantic pathfinding.
5. **View**: A Three.js application in the browser fetches the galaxy data, renders every node as a GPU-accelerated point using `BufferGeometry`, and provides a full UI with search, pathfinding, tooltips, legend, and smooth camera animations.

---

## The Tech Stack (Detailed Breakdown)

### 1. Artificial Intelligence & NLP

#### Deep Learning — The "Brain" (`embedder.py`)

- **Technology**: Uses the `all-MiniLM-L6-v2` model from the [`sentence-transformers`](https://www.sbert.net/) library. This is a pre-trained **Transformer neural network** (based on Microsoft's MiniLM architecture, distilled from a larger model) that has been fine-tuned on over 1 billion sentence pairs for semantic similarity tasks.
- **How it works**: The model tokenizes input text, passes it through 6 layers of multi-head self-attention and feed-forward networks, and produces a single 384-dimensional vector (called an **embedding**) that represents the meaning of the entire input. These vectors live in a high-dimensional space where semantically similar texts are geometrically close.
  - Example: The embeddings for "King" and "Queen" will be near each other. The embeddings for "King" and "Refrigerator" will be far apart.
  - Crucially, this is not keyword matching — the model understands paraphrases, synonyms, and conceptual relationships it learned during training on massive internet corpora.
- **Input**: `"{title}. {summary}"` — combining the title with the summary gives the model richer context.
- **Output**: A NumPy array of shape `(N, 384)` where N is the number of articles, saved to `data/embeddings.npy`.
- **Normalization**: All embeddings are L2-normalized at generation time, which means cosine similarity between any two embeddings can be computed as a simple dot product (avoiding expensive norm calculations at query time).
- **Alternative models available**:
  - `all-mpnet-base-v2`: Higher quality, 768 dimensions, slower — better for smaller datasets (<20k).
  - `paraphrase-MiniLM-L3-v2`: Fastest, decent quality, 384 dimensions — good if speed is critical.

#### Manifold Learning — The "Cartographer" (`reduce.py`)

- **Technology**: **UMAP** (Uniform Manifold Approximation and Projection), from the `umap-learn` library.
- **How it works**: UMAP is a nonlinear dimensionality reduction algorithm. It works in two phases:
  1. **Graph construction**: It builds a weighted k-nearest-neighbor graph in the high-dimensional space (384-D), modeling the data as a topological manifold (a "shape" in high-dimensional space).
  2. **Layout optimization**: It optimizes a low-dimensional layout (3-D in our case) that preserves the topological structure — nearby points in 384-D stay nearby in 3-D, and distant points stay distant.
- **Why not PCA or t-SNE?**
  - PCA is linear and cannot capture the curved, nonlinear relationships in semantic space.
  - t-SNE is good at preserving local structure but notoriously bad at preserving global structure (clusters look right but their relative positions are meaningless). t-SNE is also very slow on large datasets.
  - UMAP preserves **both** local and global structure, runs significantly faster than t-SNE, and scales well to tens of thousands of points.
- **Output**: Three floating-point coordinates (X, Y, Z) per article, which become the spatial position of each node in the 3D scene.

#### Heuristic Validation — The "Editor" (`reduce.py`)

- **Technology**: Keyword Parsing & Scoring.
- **How it works**: After UMAP places the points, the reducer assigns a **category** (and therefore a color) to each node. It does this using a dictionary of known keywords mapped to categories:
  - Category keywords like `"quantum"`, `"molecule"`, `"genome"` → SCIENCES
  - Keywords like `"recipe"`, `"fashion"`, `"yoga"` → LIFESTYLE
  - Keywords like `"batman"`, `"movie"`, `"netflix"` → ENTERTAINMENT
- The system scans each article's title and summary text, tallies keyword hits for each category, and assigns the category with the highest score.
- **Why this exists**: Pure clustering algorithms (like HDBSCAN or K-Means on the embeddings) produce mathematically optimal clusters but with no human-readable labels. The heuristic keyword system provides **interpretable, stable** category assignments that make sense to a human looking at the visualization.
- **Smart Unknown Handling**: If no keywords match (score is zero), the node is labeled "UNKNOWN" (category 99). The `cluster_manager.py` tool can later audit and reassign these.

### 2. Computational Mathematics

#### Vector Algebra — The "Compass" (`context_engine.py`)

- **Technology**: **Cosine Similarity** computed via dot product.
- **How it works**: Because all embeddings are L2-normalized, the cosine similarity between two vectors equals their dot product:
  ```
  similarity(A, B) = A · B = Σ(Aᵢ × Bᵢ)
  ```
  This produces a value between -1 (opposite meaning) and +1 (identical meaning), with 0 meaning unrelated.
- **Application**: When you type a word into the search bar, the engine:
  1. Embeds your query into a 384-D vector using the same Transformer model.
  2. Computes the dot product of your query vector against **every** embedding in the dataset (a single matrix-vector multiplication).
  3. Sorts by descending similarity and returns the top-K nearest neighbors.
- **Performance**: A dot product of a (1, 384) vector against a (10000, 384) matrix takes ~1ms on a modern CPU using NumPy's BLAS-optimized routines. This is why search feels instant.

#### Graph Theory — The "Navigator" (`context_engine.py`)

- **Technology**: **A\* Search Algorithm** adapted for semantic space.
- **How it works**: The pathfinding system treats the knowledge cosmos as an implicit graph where every node is connected to every other node (with edge weights being cosine similarity). To find the path from concept A to concept B:
  1. Start at node A.
  2. Compute the K nearest neighbors of the current node.
  3. For each neighbor, compute a heuristic score: `h(n) = cosine_similarity(n, target)`.
  4. Use a priority queue (min-heap) to always expand the most promising node (the one most similar to the target).
  5. Continue until the target is reached or `max_hops` is exceeded.
- **Result**: A chain of articles that form a semantically coherent path. For example:
  ```
  Pizza → Italian cuisine → Mediterranean → Greece → Philosophy → Logic → Mathematics → Physics → Nuclear Physics
  ```
- **Why A\*?**: A naive BFS would explore nodes in all directions equally. A\* uses the similarity-to-target as a heuristic to prioritize nodes that are "heading toward" the destination, making it dramatically faster.

### 3. Visualization & Rendering

#### 3D Graphics Engine (`index.html`)

- **Technology**: [**Three.js**](https://threejs.org/) (a JavaScript 3D library built on **WebGL**).
- **Core rendering approach**: The entire point cloud is rendered as a single `THREE.Points` object with a `THREE.BufferGeometry`. This means:
  - All 10,000+ node positions are stored in a single `Float32Array` and uploaded to the GPU once.
  - All colors are stored in another `Float32Array`.
  - The GPU renders all points in a single draw call, which is orders of magnitude faster than creating individual `THREE.Mesh` objects for each node.
- **Key visual features**:
  - **OrbitControls**: Left-drag to rotate, scroll to zoom, right-drag to pan.
  - **Raycasting**: On mouse move, a `THREE.Raycaster` checks which point (if any) is under the cursor. This powers the hover tooltip with title, summary, and category tag.
  - **Highlight sprite**: When you click a node or search for one, a glowing ring sprite is placed at that node's position for clear visual feedback.
  - **Smooth camera animation**: When focusing on a node, the camera interpolates from its current position to the target using spherical linear interpolation (Slerp), providing a cinematic "fly to" effect.
  - **Dust particles**: Ambient background particles are generated around the centroid of the data to give the scene a nebula-like atmosphere.
  - **Legend**: An auto-generated color legend in the bottom-left maps category colors to names.
  - **Dynamic nodes**: Newly embedded concepts appear in a distinct green color (`#00ff88`) so they stand out from the pre-computed dataset.
  - **Path visualization**: When a semantic path is found, colored lines and node highlights are drawn to visualize the conceptual chain.
- **UI features**:
  - **Live preview**: As you type in the search bar, the engine shows real-time similarity results before you press Enter.
  - **Smart search/add toggle**: The search button icon swaps between a magnifying glass (if the typed text matches an existing node) and a plus icon (if it's a new concept that would need to be embedded).
  - **Tooltip positioning**: Tooltips auto-flip to stay within the viewport bounds.
  - **Collapsible sidebar**: The context engine panel can be minimized to maximize the 3D viewport, with a floating "Open Engine" button to restore it.
  - **Path Finder panel**: A dedicated sub-panel with two input fields ("From" and "To") and a "Find Path" button for the A\* semantic pathfinding feature.

---

## Project Structure

```
Manifold/
├── public/
│   ├── index.html              # The full 3D visualization application (Three.js + UI)
│   └── galaxy.json             # The final output: node positions, colors, categories, metadata
├── data/
│   ├── articles.json           # Raw scraped articles (title, summary, url, links)
│   ├── embeddings.npy          # 384-D embedding vectors (NumPy binary)
│   ├── embeddings_metadata.json# Metadata about the embedding run (model, dims, count, timestamp)
│   └── similarity_matrix.npy   # (Optional) Full pairwise similarity matrix
├── scraper.py                  # Wikipedia BFS crawler
├── embedder.py                 # Transformer-based semantic embedding generator
├── reduce.py                   # UMAP dimensionality reduction + category assignment
├── context_engine.py           # Flask API server (search, embed, pathfind, serve UI)
├── cluster_manager.py          # Manual category audit and reassignment tool
├── startup.txt                 # Quick-start notes
├── summary.md                  # Concise project summary
└── READ-ME.md                  # This file
```

---

## Installation & Setup

### Prerequisites

- **Python 3.9+** (3.10 or 3.11 recommended)
- **pip** (comes with Python)
- A machine with at least **8 GB RAM** (16 GB recommended for 50k+ nodes)
- A **GPU is optional** but speeds up embedding generation significantly (CUDA-compatible NVIDIA GPU)
- **Internet connection** required only during the scraping phase

### Step-by-step installation

```bash
# 1. Clone and navigate to the project directory
git clone https://github.com/YOUR_USERNAME/Manifold-Knowledge-Cosmos.git
cd Manifold-Knowledge-Cosmos

# 2. Create a virtual environment (recommended)
python -m venv .venv

# 3. Activate it
#    Windows PowerShell:
.\.venv\Scripts\activate
#    Windows CMD:
.venv\Scripts\activate.bat
#    Linux/macOS:
source .venv/bin/activate

# 4. Install all dependencies
pip install wikipedia sentence-transformers umap-learn scikit-learn flask flask-cors hdbscan

# Optional: for real-time WebSocket support
pip install flask-socketio
```

### Dependency breakdown

| Package                | Purpose                                              |
| ---------------------- | ---------------------------------------------------- |
| `wikipedia`            | Python wrapper for the Wikipedia API (used by scraper)|
| `sentence-transformers`| Hugging Face library for pre-trained embedding models |
| `umap-learn`           | UMAP dimensionality reduction algorithm               |
| `scikit-learn`         | StandardScaler, general ML utilities                  |
| `flask`                | Lightweight web server for the API                    |
| `flask-cors`           | Cross-origin resource sharing for the API             |
| `hdbscan`              | Density-based clustering (used in reduce.py)          |
| `flask-socketio`       | (Optional) WebSocket support for live updates         |

---

## The Pipeline — Step by Step

### Step 1: Scraping (`scraper.py`)

**What it does**: Crawls Wikipedia starting from a broad set of 170+ seed topics, performing a breadth-first traversal to discover and download articles.

**Seed topics** span 15+ domains intentionally:
- **Sciences**: Physics, Chemistry, Biology, Mathematics, Astronomy, Quantum mechanics, Genetics, Neuroscience, Geology, Ecology, Paleontology, Biochemistry, Astrophysics, Particle physics, Thermodynamics, Organic chemistry, Microbiology, Botany, Zoology, Oceanography, Meteorology, Cosmology
- **Technology**: Computer science, AI, Internet, Robotics, Cryptocurrency, Space exploration, Machine learning, Cybersecurity, Cloud computing, Blockchain, VR, Nanotech, Software engineering, Data science, Neural networks, Programming languages, Operating systems, Smartphones
- **History**: WWII, Ancient Rome, Renaissance, Industrial Revolution, Ancient Egypt, Ancient Greece, Roman Empire, Middle Ages, WWI, Cold War, French Revolution, American Revolution, Byzantine Empire, Mongol Empire, Ottoman Empire, British Empire, Civil Rights Movement, Holocaust, Crusades, Viking Age
- **Geography**: Climate change, Ecology, Ocean, Mountain, continents, Pacific Ocean, Amazon rainforest, Sahara, Antarctica, Himalayas, Mediterranean Sea, Great Barrier Reef, natural disasters, major cities
- **Arts**: Painting, Sculpture, Architecture, Classical music, Rock, Hip hop, Jazz, Literature, Poetry, Novel, Theatre, Cinema, Photography, Dance, Opera, art movements
- **Entertainment**: Cinema, TV, Video games, Marvel, DC, Animation, Batman, Star Wars, Harry Potter, Lord of the Rings, Pokemon, Disney, Nintendo, PlayStation, Netflix, Anime, Manga, specific game titles
- **Sports**: Olympics, Football, Basketball, FIFA World Cup, Super Bowl, Tennis, Golf, Cricket, Rugby, Boxing, MMA, F1, Swimming, Athletics, Cycling, leagues, Esports
- **Society**: Philosophy, Psychology, Sociology, Human rights, Economics, Politics, Religion, governance systems, major religions, Ethics, Law, Education, Journalism
- **People**: Einstein, Da Vinci, Shakespeare, Napoleon, Lincoln, Gandhi, Steve Jobs, Elon Musk, Taylor Swift, Beyoncé, Ronaldo, Messi, Michael Jackson, Beatles, Picasso, MLK
- **Lifestyle**: Cuisine, Coffee, Wine, Beer, Chocolate, Fashion, Cooking, Travel, Tourism, Vegetarianism, Fast food, Yoga, Meditation, Camping, Hiking, Sneakers, Tattoo, Perfume, Internet Culture
- **Health**: Medicine, Surgery, Vaccine, Antibiotic, Disease, Cancer, Diabetes, Mental health, Human body, Heart, Brain, DNA, Public health, Pandemic, Nutrition, Fitness, Pharmacy, Virus, Bacteria, Immune system

**Configuration constants**:
- `TARGET_ARTICLES = 15000` — The crawler stops after reaching this count
- `MAX_LINKS_PER_PAGE = 50` — How many outbound links to follow from each article's link list
- `SUMMARY_LENGTH = 800` — Characters of summary text to store per article (longer summaries give richer embeddings)
- `RATE_LIMIT_DELAY = 0.3` — Seconds between Wikipedia API requests (to avoid rate limiting)
- `CHECKPOINT_INTERVAL = 100` — Saves progress to disk every 100 articles (crash recovery)
- `MAX_RETRIES = 3` — Retries for failed HTTP requests

**Modes of operation**:
```bash
python scraper.py                    # Default: BFS from all seeds until TARGET reached
python scraper.py --quick            # 500 articles from a single seed (for testing)
python scraper.py --seed "Batman"    # Deep dive into one topic
python scraper.py --cosmos           # Round-robin ALL seeds for maximum diversity
```

**Output**: `data/articles.json` — A JSON array where each article is:
```json
{
  "title": "Quantum mechanics",
  "summary": "Quantum mechanics is a fundamental theory in physics...",
  "url": "https://en.wikipedia.org/wiki/Quantum_mechanics",
  "links": ["Wave function", "Schrödinger equation", "Heisenberg", ...]
}
```

**Important notes**:
- This is the **only step that requires internet**.
- Scraping 10,000+ articles can take 1–3 hours depending on network speed and rate limiting.
- The checkpoint system means you can interrupt and resume without losing progress.
- Duplicate articles are tracked by URL and skipped automatically.

---

### Step 2: Embedding (`embedder.py`)

**What it does**: Loads every article from `data/articles.json`, passes each one through a Transformer neural network, and outputs a 384-dimensional vector per article.

**How to run**:
```bash
python embedder.py                           # Default settings
python embedder.py --model all-mpnet-base-v2 # Use higher-quality model
python embedder.py --batch 256               # Larger batch size (if you have GPU RAM)
```

**Processing details**:
1. Loads the `all-MiniLM-L6-v2` model (~80 MB download on first run, cached thereafter).
2. For each article, constructs the input string: `"{title}. {summary}"`.
3. Encodes all texts in batches of 128 (configurable via `--batch`), with a progress bar via `tqdm`.
4. L2-normalizes all output vectors (so cosine similarity = dot product).
5. Saves the resulting matrix to `data/embeddings.npy`.
6. Saves metadata (model name, dimensions, article count, timestamp) to `data/embeddings_metadata.json`.

**Output**:
- `data/embeddings.npy` — NumPy binary file, shape `(N, 384)`, dtype `float32`
- `data/embeddings_metadata.json` — JSON with generation metadata

**Performance**:
- On CPU: ~50–100 articles/second
- On GPU (CUDA): ~500–1000 articles/second
- 10,000 articles ≈ 1–3 minutes on CPU, ~15 seconds on GPU

**Optional function**: `compute_similarity_matrix()` — Computes the full `N × N` pairwise cosine similarity matrix. **Warning**: This is `O(N²)` in memory. For 50,000 articles, this would be 50,000 × 50,000 × 4 bytes = **10 GB**. Only use for small datasets. For large datasets, the context engine uses on-the-fly dot products instead.

**Utility function**: `embed_single_text(text)` — Embeds a single text string on demand. Used by the context engine for real-time queries.

---

### Step 3: Dimensionality Reduction (`reduce.py`)

**What it does**: Takes the 384-dimensional embeddings and produces a 3D point cloud with category labels and colors.

**How to run**:
```bash
python reduce.py
```

**Processing pipeline** (inside `reduce.py`):

1. **Load** `data/embeddings.npy` and `data/articles.json`.
2. **Standardize** embeddings using `sklearn.preprocessing.StandardScaler` (zero mean, unit variance per dimension).
3. **Run UMAP** with parameters tuned for 3D visualization:
    - `n_components=3` (output dimensions)
    - `n_neighbors` — Controls how much UMAP focuses on local vs. global structure (higher = more global)
    - `min_dist` — Controls how tightly points cluster (lower = denser clusters)
    - `metric='cosine'` — Use cosine distance, matching how the embeddings were designed
4. **Assign categories** using the keyword scoring system (see [The Category System](#the-category-system)).
5. **Build galaxy.json** — Each node gets:
    ```json
    {
      "id": 0,
      "title": "Quantum mechanics",
      "summary": "Quantum mechanics is a fundamental theory...",
      "url": "https://en.wikipedia.org/wiki/Quantum_mechanics",
      "x": 42.3,
      "y": -15.7,
      "z": 88.1,
      "category": 0,
      "category_name": "SCIENCES",
      "color": "#5DADE2",
      "is_dynamic": false
    }
    ```
6. **Save** to `public/galaxy.json`.

**Output**: `public/galaxy.json` — The final dataset consumed by the 3D viewer.

---

### Step 4: Serving & Querying (`context_engine.py`)

**What it does**: A Flask web server that:
1. Serves the `index.html` visualization at `http://localhost:5000`.
2. Serves `galaxy.json` to the frontend.
3. Exposes a REST API for real-time embedding, similarity search, neighbor lookup, and semantic pathfinding.

**How to run**:
```bash
python context_engine.py
```

**On startup**, it:
1. Loads the `all-MiniLM-L6-v2` model into memory (takes ~2–5 seconds).
2. Loads `data/embeddings.npy` into a NumPy array.
3. Loads `public/galaxy.json` and builds a title-to-index lookup table.
4. Prints the available API endpoints to the console.
5. Starts the Flask server on port 5000.

**Real-time embedding** (the `/api/embed` endpoint):
When a user types a new concept that doesn't exist in the dataset:
1. The Transformer model embeds the text into a 384-D vector.
2. The engine computes dot products against all stored embeddings.
3. Returns the top-K nearest neighbors with similarity scores.
4. Estimates a 3D position using a **weighted average** of the 5 nearest neighbors' positions (weighted by similarity), plus small Gaussian jitter to prevent exact overlap.
5. Optionally adds the new node to the galaxy as a "dynamic node" (shown in green).

**Semantic pathfinding** (the `/api/path` endpoint):
Uses the A\* algorithm described in [Graph Theory](#graph-theory--the-navigator-context_enginepy) above. The implementation:
1. Accepts "from" and "to" text strings.
2. Looks up or embeds both concepts.
3. Uses a min-heap priority queue where priority = `-(cosine_similarity_to_target)`.
4. At each step, expands the current node's nearest neighbors.
5. Tracks visited nodes to avoid cycles.
6. Returns the path as an ordered list of node titles with pairwise similarity scores.

**WebSocket support** (optional):
If `flask-socketio` is installed, the server also accepts WebSocket connections for live embedding events (e.g., streaming similarity results as the user types).

---

### Step 5: Viewing (`index.html`)

**What it does**: A single-file web application (HTML + CSS + JavaScript) that renders the entire 3D visualization in the browser.

**How to access**: Navigate to `http://localhost:5000` after starting `context_engine.py`.

**Architecture**:
- Uses ES modules with an import map to load Three.js and OrbitControls from a CDN (no build step required).
- All state is managed in module-scope variables (`galaxyData`, `points`, `controls`, etc.).
- The `init()` function orchestrates startup: load data → init scene → create points → create legend → set up event listeners → start animation loop.

**Rendering pipeline** (`createPoints()`):
1. Creates a `Float32Array` of length `N × 3` for positions.
2. Creates a `Float32Array` of length `N × 3` for colors (R, G, B per vertex).
3. Populates both arrays from `galaxy.json` data.
4. Constructs a `THREE.BufferGeometry` with `position` and `color` attributes.
5. Creates a `THREE.Points` object with a `THREE.PointsMaterial` configured for:
    - Vertex coloring (`vertexColors: true`)
    - Additive blending for a glow effect
    - Appropriate point size
6. Adds the points object to the scene.

**Interaction system**:
- **Hover**: `onMouseMove` fires a raycast against the point cloud. If a point is hit (within `threshold = 3` units), the tooltip is shown with the node's title, summary excerpt, and category tag. The tooltip position is clamped to stay on-screen.
- **Click**: `onClick` calls `focusOn(node)`, which:
  1. Moves the highlight sprite to the node's position.
  2. Computes a target camera position offset from the node.
  3. Animates the camera using smooth interpolation (Slerp/Lerp) over multiple frames.
  4. Sets the OrbitControls target to the node position.
- **Search**: The input field in the context engine panel triggers `livePreview()` on each keystroke (debounced). If the typed text matches an existing node title, the search icon is shown; otherwise, a "+" (add) icon is shown.
- **Embed**: Pressing Enter or clicking the button calls `embedConcept()`, which POSTs to `/api/embed` and either focuses on an existing node or creates a new dynamic node.
- **Pathfinding**: The "Find Path" button POSTs to `/api/path` and calls `displayPath()` to draw the result as connected highlighted nodes with line segments.

**Dynamic node addition** (`addNode()`):
When the API returns a new embedded concept:
1. A new entry is pushed to `galaxyData`.
2. The `BufferGeometry` is recreated with the additional point (position and color).
3. The new point gets the `DYNAMIC_COLOR` (bright green `#00ff88`) to distinguish it visually.
4. Lines are drawn from the new node to its nearest neighbors using `drawConnections()`.

**Visual effects**:
- **Dust particles**: `createDust(cx, cy, cz)` generates a secondary particle system of small, dim, randomly positioned dots around the dataset centroid, creating a nebula/cosmic dust ambiance.
- **Highlight sprite**: `createHighlightSprite()` creates a glowing ring texture on a canvas, applies it to a `THREE.Sprite`, and positions it at the focused node. This provides clear visual feedback for the selected node.
- **Animation loop**: `animate()` calls `requestAnimationFrame` recursively, updating `controls` and rendering the scene at the display's refresh rate.

**UI components**:
| Component | Location | Function |
|-----------|----------|----------|
| Logo + subtitle | Top-left | Branding |
| Stats display | Top-right | Shows node count, dynamic node count, embedding dimensions |
| Context Engine panel | Right sidebar | Search, embed, live preview, pathfinder |
| Minimize/Restore button | Panel header / floating | Toggle sidebar visibility |
| Tooltip | Follows cursor | Shows hovered node info |
| Legend | Bottom-left | Color-coded category key |
| Controls bar | Bottom-center | Reset View button + interaction instructions |

**Styling**:
- **Fonts**: JetBrains Mono (monospaced, for data/UI) and Syne (display, for headings).
- **Color scheme**: Deep dark background (`#030306`), frosted glass panels with backdrop blur, indigo accent (`#6366f1`), green for success/dynamic nodes (`#10b981`), amber for warnings.
- **Responsive considerations**: The UI uses fixed positioning and viewport units, designed for desktop/laptop screens. The crosshair cursor reinforces the "exploration" metaphor.

---

## API Reference

All API endpoints are served from `http://localhost:5000`.

### `GET /`
Serves the main `index.html` visualization page.

### `GET /galaxy.json`
Serves the raw `galaxy.json` data file.

### `GET /api/status`
Returns engine health and statistics.
```json
{
  "status": "ready",
  "nodes": 10134,
  "dynamic_nodes": 3,
  "embedding_dims": 384
}
```

### `GET /api/galaxy`
Returns the full galaxy data array (including any dynamic nodes added this session).

### `POST /api/embed`
Embed a new concept, find its nearest neighbors, and optionally add it to the galaxy.

**Request body**:
```json
{
  "text": "Batman",
  "add_to_galaxy": true
}
```

**Response**:
```json
{
  "text": "Batman",
  "position": { "x": 42.1, "y": -15.3, "z": 88.7 },
  "nearest": [
     { "title": "The Dark Knight", "similarity": 0.87, "id": 5234, "x": 43.0, "y": -14.9, "z": 89.1 },
     { "title": "DC Comics", "similarity": 0.82, "id": 5201, "x": 41.5, "y": -16.1, "z": 87.3 }
  ],
  "strongest_link": { "title": "The Dark Knight", "similarity": 0.87, "id": 5234 }
}
```

### `POST /api/path`
Find a semantic path between two concepts.

**Request body**:
```json
{
  "from": "Pizza",
  "to": "Nuclear Physics",
  "max_hops": 5
}
```

**Response**:
```json
{
  "from": "Pizza",
  "to": "Nuclear Physics",
  "direct_similarity": 0.12,
  "path": [
     { "title": "Pizza", "similarity_to_next": 0.75 },
     { "title": "Italian cuisine", "similarity_to_next": 0.68 },
     { "title": "Chemistry", "similarity_to_next": 0.55 },
     { "title": "Physics", "similarity_to_next": 0.82 },
     { "title": "Nuclear Physics", "similarity_to_next": null }
  ],
  "hops": 4
}
```

### `GET /api/search?q=<query>`
Search for nodes matching a query string (by title).

### `GET /api/neighbors/<node_id>`
Get the nearest semantic neighbors of a specific node by ID.

---

## The Category System

Categories are assigned by keyword scoring in `reduce.py`. Each article's title and summary are scanned for keywords from each category. The category with the highest score wins.

| ID | Name           | Color   | Example Keywords                                     |
|----|----------------|---------|------------------------------------------------------|
| 0  | SCIENCES       | `#5DADE2` (Blue) | quantum, molecule, genome, physics, biology, chemistry |
| 1  | TECHNOLOGY     | `#AF7AC5` (Purple) | algorithm, software, AI, computer, code, digital      |
| 2  | HISTORY        | `#48C9B0` (Teal) | war, empire, dynasty, revolution, ancient, medieval   |
| 3  | GEOGRAPHY      | `#F5B041` (Amber) | continent, ocean, mountain, river, climate, island    |
| 4  | ARTS           | `#EC7063` | painting, sculpture, symphony, poetry, opera, gallery |
| 5  | ENTERTAINMENT  | `#FF69B4` | movie, game, anime, comic, netflix, disney, batman   |
| 6  | SPORTS         | `#FF9F43` | football, basketball, olympic, tournament, athlete   |
| 7  | SOCIETY        | `#FF69B4` | politics, religion, law, economics, democracy, rights |
| 8  | PEOPLE         | `#F0B27A` | (assigned by matching known person names/patterns)    |
| 9  | LIFESTYLE      | `#58D68D` | recipe, fashion, yoga, coffee, travel, cooking       |
| 10 | HEALTH         | `#E74C3C` | disease, medicine, surgery, vaccine, mental, therapy |
| 99 | UNKNOWN        | `#808080` | No keywords matched; needs manual review             |

---

## Cluster Manager (`cluster_manager.py`)

A command-line utility for auditing and correcting category assignments after the pipeline has run.

**Usage**:
```bash
# Audit: Show all nodes in a specific category
python cluster_manager.py --audit ENTERTAINMENT

# Find: Search for nodes by keyword in title/summary
python cluster_manager.py --find "cheese"

# Auto-fix: Run heuristic re-evaluation on all nodes (dry run)
python cluster_manager.py --fix

# Auto-fix: Apply changes to galaxy.json
python cluster_manager.py --fix --apply

# Reassign: Move a specific node to a different category
python cluster_manager.py --reassign "Apple Cheese" LIFESTYLE

# List unknowns: Show all nodes with category 99 (UNKNOWN)
python cluster_manager.py --bulk-unknown
```

**Why this exists**: Automated category assignment is good but not perfect. Some articles are genuinely ambiguous (e.g., "Joker" could be Entertainment or a card game). This tool lets you inspect and correct mistakes without re-running the entire pipeline.

---

## Data Files & Artifacts

| File                        | Location           | Format          | Size (approx.)    | Description                                      |
|-----------------------------|--------------------|-----------------|--------------------|-------------------------------------------------|
| `articles.json`             | `data/`            | JSON array      | 20–80 MB           | Raw scraped Wikipedia articles                   |
| `embeddings.npy`            | `data/`            | NumPy binary    | ~15 MB per 10k     | 384-D embedding vectors (`float32`)              |
| `embeddings_metadata.json`  | `data/`            | JSON            | <1 KB               | Model name, dims, count, timestamp               |
| `similarity_matrix.npy`     | `data/`            | NumPy binary    | N² × 4 bytes       | (Optional) Full pairwise cosine similarity       |
| `galaxy.json`               | `public/`          | JSON array      | 5–30 MB             | Final 3D positions, colors, categories, metadata |
| `index.html`                | `public/`          | HTML            | ~30 KB              | Complete visualization application               |

---

## Capabilities & Use Cases

### Offline Knowledge Base
Once scraped, the entire system runs with **zero internet connectivity**. Launch the context engine and browse all of human knowledge from a single laptop.

### Semantic Discovery
See hidden connections between topics that a traditional search engine or encyclopedia would never surface. Because spatial proximity equals semantic similarity, you can visually discover that:
- "GPU" sits on the border between "Technology" and "Gaming"
- "Nutrition" bridges "Health" and "Lifestyle"
- "Renaissance" connects "History" and "Arts"

### Concept Pathfinding
Ask the system: *"How do I get from 'Pizza' to 'Nuclear Physics'?"* — The A\* algorithm will compute the most semantically coherent chain of concepts connecting them, revealing surprising intellectual bridges.

### Personalized Knowledge Injection
Type any concept — even one that doesn't exist in Wikipedia — into the search bar and the AI will:
1. Understand what it means (via the Transformer model).
2. Place it in exact relation to all other known concepts.
3. Tell you what it's most similar to.

This is powerful for things like: *"Where does my startup idea fit in the landscape of human knowledge?"*

### Research & Exploration
For students, researchers, or the intellectually curious: browse the cosmos to find unexpected connections, discover topics you didn't know existed, or understand how different domains of knowledge relate to each other at a structural level.

---

## Performance Notes & Known Limits

### Rendering Performance
- **10,000 nodes**: Silky smooth on any modern machine. No optimizations needed.
- **50,000 nodes**: Still performant thanks to `BufferGeometry` and single-draw-call rendering.
- **100,000+ nodes**: GPU rendering remains fast, but **raycasting** (hover detection) may introduce mouse lag because it checks every point on every frame.
  - **Fix**: If this happens, integrate [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) to organize points into a bounding volume hierarchy for O(log N) raycasting instead of O(N).

### Memory
- Embeddings: `N × 384 × 4 bytes`. For 50,000 articles: ~75 MB.
- Galaxy JSON: Roughly 3 KB per node. For 50,000 articles: ~150 MB.
- Similarity matrix: `N² × 4 bytes`. For 50,000 articles: **10 GB**. Do not compute unless you have the RAM.

### API Latency
- Embedding a new concept: ~50–200ms (model inference + dot product against all embeddings).
- Search by dot product: ~1–5ms for 10k nodes.
- A\* pathfinding: Variable, typically <500ms for paths of 5 hops or fewer.

### Scraper
- Rate limited to ~3 requests/second by default to respect Wikipedia's API guidelines.
- Some articles may fail to scrape (disambiguation pages, protected articles, etc.) — these are skipped with retry logic.

---

## Quick-Start Cheat Sheet

```bash
# === FIRST TIME SETUP (requires internet) ===
pip install -r requirements.txt

# Scrape Wikipedia (takes 1-3 hours)
python scraper.py

# Generate embeddings (takes 1-5 minutes)
python embedder.py

# Reduce to 3D + assign categories (takes 1-3 minutes)
python reduce.py

# === LAUNCH (works offline forever after) ===
# Activate your virtual environment, then:
python context_engine.py

# Open browser to http://localhost:5000
```

---

## Current Status & Roadmap

### Current State
- **Dataset size**: Grown from 20 → 500 → ~10,100+ nodes, with infrastructure supporting 50k+.
- **Pipeline**: Fully functional end-to-end (scrape → embed → reduce → serve → view).
- **Rendering**: High-performance GPU-accelerated point cloud with smooth interactions.
- **Category system**: 11 categories with keyword-based validation and manual audit tools.
- **API**: Full REST API with real-time embedding, search, neighbor lookup, and A\* pathfinding.
- **UI**: Polished interface with live search preview, path finder, tooltips, legend, collapsible sidebar, highlight sprites, and smooth camera animations.

### Future Possibilities
- **Scale to 50k–100k+ nodes** for the full "Hubble Deep Field" effect.
- **BVH-accelerated raycasting** for smooth hover at very high node counts.
- **Persistent dynamic nodes** — save user-added concepts between sessions.
- **Cluster boundaries** — render translucent convex hulls around category clusters.
- **Time dimension** — animate the growth of knowledge over time (using article creation dates).
- **Multi-user** — WebSocket-based shared exploration sessions.
- **Mobile** — Touch-friendly controls and responsive UI.
- **Export** — Export paths, neighborhoods, or the full graph as CSV/JSON for external analysis.
