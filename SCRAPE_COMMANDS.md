# ═══════════════════════════════════════════════════════════════════════════════
# SEMANTIC COSMOS - SCRAPER COMMANDS REFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════
# BASIC MODES
# ═══════════════════════════════════════════

# Quick test (500 articles from AI)
python scraper.py --quick

# Single seed deep dive
python scraper.py --seed Batman -t 1000

# Default BFS (15k articles from default seeds)
python scraper.py


# ═══════════════════════════════════════════
# COSMOS MODE - Full Universe Coverage
# ═══════════════════════════════════════════

# Full cosmos: all seeds × 200 articles each
python scraper.py --cosmos

# Lighter cosmos: all seeds × 100 articles each
python scraper.py --cosmos --per-seed 100 

# Partial cosmos: first 50 seeds × 200 articles
python scraper.py --cosmos --seeds 50

# Custom combo
python scraper.py --cosmos --seeds 75 --per-seed 150


# ═══════════════════════════════════════════
# UTILITIES - Finding Seeds
# ═══════════════════════════════════════════

# List all seeds with their current indices
python scraper.py --list-seeds

# Find a seed by name (shows index + suggested commands)
python scraper.py --find-seed "quantum"
python scraper.py --find-seed "computer"
python scraper.py --find-seed "batman"


# ═══════════════════════════════════════════
# INCREMENTAL SCRAPING - NAME-BASED (RECOMMENDED)
# ═══════════════════════════════════════════
# These commands are SAFE even after adding/removing seeds from the list.
# The scraper finds the seed by name, not by position.

# Start from a specific seed (by name)
python scraper.py --cosmos --start-from "Computer science" --append

# Scrape a range of seeds (by name)
python scraper.py --cosmos --start-from "Ancient Egypt" --end-at "Ottoman Empire" --append

# Scrape from a category's first topic to its last
python scraper.py --cosmos --start-from "Physics" --end-at "Mathematical analysis" --append
python scraper.py --cosmos --start-from "Computer science" --end-at "Password manager" --append

# Add a single new topic to existing galaxy
python scraper.py --seed "Cooking" -t 500 --append
python scraper.py --seed "Minecraft" -t 500 --append
python scraper.py --seed "Taylor Swift" -t 300 --append
python scraper.py --seed "Youtube" -t 500 --append
-----------to run next
python scraper.py --seed "Semantics" -t 10 --append
python scraper.py --seed "Breadth First Search" -t 10 --append


; # ═══════════════════════════════════════════
; # INCREMENTAL SCRAPING - INDEX-BASED (LEGACY)
; # ═══════════════════════════════════════════
; # ⚠️  WARNING: These commands may break after modifying the seed list!
; # ⚠️  If you add/remove seeds, the indices shift and --skip N points to wrong place.
; # ⚠️  Use --start-from "Name" instead for safety.

; # Skip first 50 seeds, scrape the rest, APPEND to existing data
; python scraper.py --cosmos --skip 50 --append

; # Skip first 100 seeds, scrape the rest, APPEND to existing data
; python scraper.py --cosmos --skip 100 --append

; # Scrape seeds 51-100 only (skip 50, limit to next 50), APPEND
; python scraper.py --cosmos --skip 50 --seeds 50 --append


# ═══════════════════════════════════════════
# FULL PIPELINE (after scraping)
# ═══════════════════════════════════════════

# 1. Embed articles (generate vector representations)
python embedder.py

# 2. Reduce to 3D + cluster
python reduce.py

# 3. Run the visualization server
python server.py              # Simple viewer (lightweight)
python context_engine.py      # Full Context Engine (real-time embedding + dynamic context menu)

# 4. Open browser
# http://localhost:5000


# ═══════════════════════════════════════════
# FLAGS REFERENCE
# ═══════════════════════════════════════════
#
# BASIC:
#   --quick, -q        Quick test mode (500 articles from AI)
#   --seed, -s         Single seed topic for deep dive
#   --target, -t       Target number of articles (default: 15000)
#
# COSMOS MODE:
#   --cosmos, -c       Cosmos mode: round-robin all seeds
#   --per-seed, -n     Articles per seed in cosmos mode (default: 200)
#   --seeds            Limit number of seeds to process
#   --fast, -f         Faster rate limit (0.15s vs 0.3s)
#
# INCREMENTAL (NAME-BASED) ✅ RECOMMENDED:
#   --start-from       Start from this seed topic by NAME
#   --end-at           Stop after this seed topic by NAME
#   --append, -a       Merge into existing articles.json (don't overwrite)
#
# INCREMENTAL (INDEX-BASED) ⚠️ LEGACY:
#   --skip             Skip first N seeds by index (fragile after list changes)
#
# UTILITIES:
#   --list-seeds       Print all seeds with current indices
#   --find-seed        Find a seed by name and show its index


# ═══════════════════════════════════════════
# EXAMPLE WORKFLOWS
# ═══════════════════════════════════════════

# WORKFLOW 1: Fresh full scrape
python scraper.py --cosmos --per-seed 100
python embedder.py
python reduce.py
python context_engine.py

# WORKFLOW 2: Scrape by category (after adding new seeds)
# First, find where each category starts:
python scraper.py --find-seed "Physics"           # → SCIENCES starts here
python scraper.py --find-seed "Computer science"  # → TECHNOLOGY starts here
python scraper.py --find-seed "Ancient Egypt"     # → HISTORY starts here

# Then scrape one category at a time:
python scraper.py --cosmos --start-from "Physics" --end-at "Mathematical analysis" --per-seed 50 --append
python scraper.py --cosmos --start-from "Computer science" --end-at "Password manager" --per-seed 50 --append
# ... continue with other categories

# WORKFLOW 3: Add a hot new topic
python scraper.py --seed "ChatGPT" -t 500 --append
python embedder.py
python reduce.py