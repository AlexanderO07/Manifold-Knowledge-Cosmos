"""
Cluster Manager - Manually reassign nodes and fix misclassifications that can happen during the reduction process. 
This is a simple command-line tool to help maintain the quality of the galaxy clusters.

Usage:
  python cluster_manager.py --audit ENTERTAINMENT   # Show all nodes in a cluster
  python cluster_manager.py --find "cheese"         # Find nodes by keyword
  python cluster_manager.py --fix --apply           # Auto-fix misclassified nodes (use --apply to save changes AFTER --fix first)
  python cluster_manager.py --reassign "Apple Cheese" LIFESTYLE
  python cluster_manager.py --unknown               # List all unknown nodes
"""

import json
import argparse
import os
from collections import defaultdict


CATEGORY_MAP = {
    0: "SCIENCES",
    1: "TECHNOLOGY",
    2: "HISTORY",
    3: "GEOGRAPHY",
    4: "ARTS",
    5: "ENTERTAINMENT",
    6: "SPORTS",
    7: "SOCIETY",
    8: "PEOPLE",
    9: "LIFESTYLE",
    10: "HEALTH",
    99: "UNKNOWN"
}

NAME_TO_ID = {v: k for k, v in CATEGORY_MAP.items()}

# Keyword validation (same as reduce.py)
CATEGORY_KEYWORDS = {
    "SCIENCES": [
        "physics", "chemistry", "biology", "mathematics", "science", "scientific",
        "quantum", "atom", "molecule", "cell", "gene", "evolution", "theory",
        "experiment", "hypothesis", "research", "equation", "formula", "theorem",
        "particle", "energy", "force", "matter", "element", "compound", "reaction",
        "organism", "species", "ecosystem", "neuron", "protein", "dna", "rna",
        "astronomy", "planet", "star", "galaxy", "universe", "cosmology", "astrophysics", "geology", "meteorology", "oceanography", "paleontology",
        "genetics", "microbiology", "immunology", "neuroscience", "biochemistry", "biophysics", "biotechnology", "nanotechnology", "materials science",
        "climate change", "global warming", "sustainability", "renewable energy", "conservation", "ecology", "environmental science", "evolutionary biology", "molecular biology", "cell biology", "developmental biology", "systems biology", "synthetic biology", "astrobiology", "exobiology", "biogeography", "paleobiology", "bioinformatics", "computational biology" 
    ],
    "TECHNOLOGY": [
        "computer", "software", "hardware", "programming", "code", "algorithm",
        "internet", "web", "app", "application", "digital", "technology", "tech",
        "artificial intelligence", "machine learning", "ai", "robot", "automation",
        "data", "database", "server", "cloud", "network", "cybersecurity",
        "smartphone", "device", "electronics", "processor", "chip", "semiconductor",
        "virtual reality", "augmented reality", "blockchain", "cryptocurrency", "bitcoin", "ethereum", "decentralized finance", "defi", "non-fungible token", "nft",
        "internet of things", "iot", "5g", "6g", "edge computing", "quantum computing", "quantum supremacy", "quantum cryptography", "quantum teleportation", "quantum entanglement", "quantum algorithm", "quantum error correction", "quantum machine learning", "quantum simulation", "quantum annealing", "quantum hardware", "quantum software", "quantum programming", "quantum information theory", "quantum communication", "quantum sensing", "quantum metrology", "quantum control", "quantum optics", "quantum field theory", "quantum gravity", "quantum cosmology" 
    ],
    "HISTORY": [
        "history", "historical", "ancient", "medieval", "century", "era", "period",
        "war", "battle", "empire", "kingdom", "dynasty", "civilization", "emperor",
        "king", "queen", "revolution", "independence", "colonial", "conquest",
        "treaty", "alliance", "invasion", "occupation", "genocide", "holocaust",
        "renaissance", "enlightenment", "industrial revolution", "world war", "cold war", "american revolution", "french revolution", "russian revolution",
        "civil war", "reconstruction", "great depression", "roaring twenties", "age of exploration", "age of discovery", "age of imperialism", "age of nationalism", "age of globalization", "age of information", "age of technology", "age of artificial intelligence", "archaeology"
    ],
    "GEOGRAPHY": [
        "geography", "country", "nation", "continent", "region", "territory",
        "city", "capital", "population", "climate", "weather", "ocean", "sea",
        "river", "lake", "mountain", "desert", "forest", "island", "peninsula", "archipelago", "volcano",
        "earthquake", "tsunami", "hurricane", "tornado", "flood", "drought", "glacier", "savanna", "tundra", "wetland", 
        "estuary", "delta", "coral reef", "mangrove", "permafrost", "karst topography", "atoll", "isthmus", "strait", "fjord", "canyon", "valley", "plateau", "plain", "prairie", "steppe", "savanna", "tundra", "wetland",
        "climate change", "global warming", "deforestation", "desertification", "biodiversity loss", "ocean acidification", "sea level rise", "glacier retreat", "extreme weather", "sustainable development", "renewable energy", "conservation", "ecology", "environmental science"   
    ],
    "ARTS": [
        "art", "artist", "painting", "sculpture", "museum", "gallery", "exhibition",
        "music", "song", "album", "musician", "composer", "orchestra", "symphony",
        "literature", "novel", "poem", "poetry", "author", "writer", "book",
        "theater", "theatre", "play", "drama", "performance", "dance", "ballet", "opera",
        "cinema", "film", "movie", "director", "actor", "actress", "screenwriter", "animation", "documentary", "photography", "drawing", "sketching", "illustration", "graphic design", "ceramics", "pottery", "textile arts", "fashion design", "interior design",
        "abstract art", "impressionism", "expressionism", "surrealism", "cubism", "pop art", "renaissance art", "baroque", "gothic", "modern art",
        "contemporary art", "museum", "gallery", "curator", "art history"
    ],
    "ENTERTAINMENT": [
        "film", "movie", "television", "tv", "show", "series", "episode", "season",
        "actor", "actress", "director", "producer", "hollywood", "studio",
        "game", "video game", "gaming", "playstation", "xbox", "nintendo",
        "comic", "superhero", "marvel", "dc comics", "anime", "manga",
        "streaming", "netflix", "disney", "pixar", "animation", "cartoon",
        "batman", "superman", "spider-man", "avengers", "star wars", "harry potter",
        "character", "franchise", "sequel", "prequel", "blockbuster", "box office", "oscars", "emmys", "grammys", "tonys", "golden globes", "sag awards", "bafta", "cannes film festival", "sundance film festival", "venice film festival", "berlin film festival", "toronto film festival", "new york film festival", "sxsw film festival", "tribeca film festival", "african film festival", "asian film festival", "european film festival", "latin american film festival"
    ],
    "SPORTS": [
        "sport", "sports", "athlete", "player", "team", "league", "championship",
        "football", "soccer", "basketball", "baseball", "tennis", "golf", "hockey",
        "olympic", "olympics", "medal", "world cup", "tournament", "match", "game",
        "score", "coach", "referee", "stadium", "arena", "fan", "supporter", "rivalry", "record", "injury", "training", "fitness", "gym", "workout", "yoga", "pilates", "meditation", 
    ],
    "SOCIETY": [
        "society", "social", "culture", "cultural", "community", "population",
        "politics", "political", "government", "democracy", "election", "vote",
        "law", "legal", "court", "justice", "rights", "freedom", "liberty",
        "economy", "economic", "business", "market", "trade", "finance",
        "religion", "religious", "church", "temple", "mosque", "faith",
        "philosophy", "ethics", "psychology", "sociology", "education", "media", "journalism", 
        "news", "propaganda", "censorship", "activism", "protest", "movement", "civil rights", 
        "feminism", "human rights", "social justice", "globalization", "international relations", 
        "diplomacy", "war", "peace", "history", "historical", "ancient", "medieval", "modern", "contemporary", "century", "era", "period", "revolution", "independence", "colonial", "conquest",
        "treaty", "alliance", "invasion", "occupation", "philosophy", "ethics", "logic", "metaphysics", "epistemology", "aesthetics", "political philosophy", "existentialism", "nihilism",
        "stoicism", "utilitarianism", "deontology", "virtue ethics", "free will", "consciousness", "cognitive science", "behavioral economics", "macroeconomics", "microeconomics",
        "finance", "marketing", "management", "business", "entrepreneurship", "law", "justice", "crime", "punishment", "prison", "police",
        "government", "parliament", "congress", "senate", "president", "prime minister", "monarchy", "dictatorship", "authoritarianism", "totalitarianism", "anarchism",
        "socialism", "liberalism", "conservatism", "nationalism", "populism", "globalization", "international relations", "diplomacy", "war", "peace",
        "education", "university", "school", "teaching", "pedagogy", "journalism", "media", "news", "propaganda", "censorship", "freedom of speech",
        "judaism", "sikhism", "taoism", "shinto", "atheism", "agnosticism", "mythology", "phenomenology", "pragmatism", "rationalism", "empiricism", "skepticism",
        "determinism", "compatibilism", "moral relativism", "objectivism", "absurdism", "postmodernism", "structuralism", "deconstruction", "hermeneutics", "semiotics",
        "demography", "criminology", "geopolitics", "urban planning", "social work", "gender studies", "queer theory", "critical race theory", "intersectionality", "social justice", "cultural studies", "postcolonialism", "orientalism", "subaltern studies",
        "federalism", "republicanism", "theocracy", "oligarchy", "plutocracy", "meritocracy", "technocracy", "direct democracy", "representative democracy", "constitutional monarchy",
        "electoral system", "gerrymandering", "lobbying", "political action committee", "think tank", "keynesian economics", "monetarism", "supply-side economics", "cryptocurrency economics", "gig economy", "startup", "venture capital", "private equity", "stock market", "bond market", "inflation", "recession", "trade deficit", "fiscal policy", "monetary policy", "constitutional law", "criminal law", "civil law", "international law", "human rights law", "intellectual property", "patent", "copyright", "trademark", "contract law", "tort law", "corporate law", "environmental law", "immigration law", "protestantism", "catholicism", "orthodox christianity", "sunni islam", "shia islam", "sufism", "zen buddhism", "theravada buddhism", "mahayana buddhism", "jainism", "zoroastrianism", "bahá'í faith", "animism", "paganism", "wicca", "new age"
    ],
    "PEOPLE": [
        "born", "died", "biography", "life", "career", "award", "prize",
        "president", "leader", "politician", "celebrity", "famous", "notable",
        "founder", "ceo", "entrepreneur", "inventor", "scientist", "artist", "musician",
        "author", "actor", "athlete", "philosopher", "historian", "activist", "humanitarian", 
        "explorer", "pioneer", "visionary", "genius", "legend", "icon", "influencer", "youtuber", 
        "streamer", "influencer", "social media", "twitch", "vlogger", "podcaster", "public figure", 
        "royalty", "monarch", "king", "queen", "emperor", "empress", "dictator", "revolutionary", 
        "warrior", "hero", "villain", "saint", "pharaoh", "sultan", "caliph", "shogun", "czar", "tsar",
        "duke", "duchess", "marquis", "marquess", "count", "countess", "viscount", "viscountess", "baron", "baroness", "knight", "dame", "lord", "lady", "sir", "madam", "mister", "miss", "ms", "dr", "professor", "reverend", "father", "mother", "brother", "sister", "son", "daughter", "husband", "wife", "partner", "spouse", "child", "parent", "grandparent", "ancestor", "descendant", "relative", "family", "lineage", "dynasty", "clan", "tribe", "ethnicity", "nationality", "citizenship", "residence", "hometown", "birthplace", "deathplace", "education", "alma mater", "degree", "field of study", "occupation", "profession", "employer", "workplace", "notable work", "legacy", "contribution", "influence", "impact", "reputation", "character", "personality", "quirk", "trait", "habit", "hobby", "interest", "passion", "talent", "skill", "ability", "achievement", "failure", "controversy", "scandal", "tragedy", "comedy"
    ],
    "LIFESTYLE": [
        "food", "cuisine", "recipe", "cooking", "chef", "restaurant", "meal",
        "drink", "beverage", "coffee", "tea", "wine", "beer", "cocktail",
        "fashion", "clothing", "style", "design", "beauty", "cosmetics",
        "travel", "tourism", "vacation", "hotel", "home", "interior",
        "cheese", "fruit", "vegetable", "dessert", "bread", "cake", "chocolate", "pizza", "sushi", "burger", "pasta", "curry", "taco", "dim sum", "paella", "brunch",
        "haute couture", "ready-to-wear", "sustainable fashion", "vintage clothing", "thrift shopping", "athleisure", "workwear", "denim", "leather goods", "accessories",
        "eyewear", "sunglasses", "hats", "scarves", "belts", "smart home", "home automation", "tiny house", "van life", "sustainable living", "zero waste", "composting", "upcycling", "thrift store", "flea market", "antiques", "mid-century modern", "scandinavian design", "industrial design", "bohemian style",
        "bird watching", "stargazing", "geocaching", "metal detecting", "fishing", "hunting", "foraging", "mushroom hunting", "rock collecting", "coin collecting", "stamp collecting", "model building", "train spotting", "plane spotting",
        "book club", "wine tasting", "cheese tasting", "cigar", "pipe smoking", "spa", "massage therapy", "aromatherapy", "essential oils", "candles",
        "journaling", "bullet journal", "gratitude practice", "digital detox", "slow living", "hygge", "lagom", "wabi-sabi", "ikigai", "kaizen", "minimalism", "feng shui", "makeup", "skincare", "haircare", "perfume", "tattoo", "piercing", "sneakers", "streetwear", 
        "luxury goods", "watches", "handbags", "travel", "tourism", "backpacking", "camping", "hiking", "trekking", "hotel", "resort", "airbnb", "cruise", "aviation", "photography", "videography", "blogging", "vlogging", "podcasting", "DIY", "crafting", "knitting", "sewing", "woodworking", "metalworking", 
        "espresso", "latte", "cappuccino", "cold brew", "matcha", "craft beer", "IPA", "lager", "stout", "champagne", "prosecco", "tequila", "rum", "gin", "bourbon", "sake", "mezcal", "sushi", "ramen", "pizza", "tacos", "burgers", "pasta", "curry", "dim sum", "pho", "paella", "tapas", "brunch", "food truck", "haute couture",
        "ready-to-wear", "sustainable fashion", "vintage clothing", "thrift shopping", "athleisure", "workwear", "denim", "leather goods", "accessories", "memes", "viral", "trending", "influencer", "youtuber", "streamer", "twitch", "vlogger", "podcaster", "public figure", "dank memes", "wholesome memes", "dark memes", "edgy memes",
        "political memes", "celebrity memes", "sports memes", "gaming memes", "internet culture", "social media", "viral content", "meme culture", "dankness", "wholesomeness", "edginess", "darkness", "political correctness", "cancel culture", "influencer culture",  "dank memes", "funny memes", "relatable memes", "internet culture", "social media trends", "viral content", "influencer culture", "youtuber culture", "streamer culture", "twitch culture", "vlogger culture", "podcaster culture", "public figure culture", "meme culture", "dank meme culture", "wholesome meme culture",
        "dark meme culture", "edgy meme culture", "funny meme culture", "relatable meme culture", "internet culture trends", "social media trends", "viral content trends", "influencer culture trends", "youtuber culture trends", "streamer culture trends", "twitch culture trends", "vlogger culture trends", "podcaster culture trends",
        "public figure culture trends", "4chan", "reddit", "twitter", "facebook", "instagram", "tiktok", "snapchat", "youtube", "twitch", "discord", "memes", "viral", "trending", "influencer", "youtuber", "streamer", "vlogger", "podcaster", "femboy", "trap", "gamer", "weeb", "otaku", "thicc", "simp", "chad", "virgin", "incel", 
        "neckbeard", "fedora", "m'lady", "bae", "squad", "fam", "lit", "woke", "cancelled", "clout", "flexing", "ghosting", "catfishing", "doxxing", "trolling", "shitposting", "clowning", "roasting", "savage", "salty", "tea", "spill the tea", "throw shade", "shade", "receipts", "snitching", "snitch", "snitching culture", "snitching trends", 
        "snitching memes", "snitching jokes", "snitching humor", "snitching comedy", "snitching satire", "snitching parody", "snitching irony", "snitching sarcasm", "snitching wit", "snitching banter", "snitching slang", "snitching lingo", "snitching vernacular", "snitching jargon", "snitching buzzwords", "snitching catchphrases",
        "snitching idioms", "snitching expressions", "snitching sayings", "snitching proverbs", "snitching aphorisms", "snitching maxims", "snitching adages", "snitching mottos", "snitching slogans", "snitching taglines", "snitching mantras", "snitching chants", "snitching incantations", "snitching spells", "snitching rituals", 
        "snitching ceremonies", "snitching traditions", "snitching customs", "snitching practices", "snitching habits", "snitching behaviors", "snitching trends"
    ],
    "HEALTH": [
        "health", "medical", "medicine", "disease", "illness", "condition",
        "doctor", "physician", "hospital", "clinic", "patient", "treatment",
        "symptom", "diagnosis"  , "therapy", "surgery", "drug", "medication",
        "vaccine", "virus", "bacteria", "infection", "cancer", "diabetes", "mental health", "fitness", "nutrition", "exercise", "wellness", "public health",
        "epidemiology", "pandemic", "virus", "bacteria", "fungus", "parasite", "nutrition", "vitamin", "mineral", "supplement", "diet", "obesity",
        "fitness", "exercise", "gym", "workout", "yoga", "pilates", "meditation", "mindfulness", "sleep", "insomnia", "stress", "anxiety", "depression", "bipolar disorder", "schizophrenia",
        "therapy", "psychiatry", "psychology", "counseling", "rehabilitation", "pharmacy", "pharmacology", "drug", "medication", "painkiller", "anesthesia",
        "dentistry", "optometry", "dermatology", "cardiology", "neurology", "oncology", "pediatrics", "geriatrics", "sports medicine", "physical therapy",
        "pregnancy", "childbirth", "reproductive health", "sexual health", "aging", "longevity", "biohacking", "genetics", "stem cell", "radiology", "orthopedics", "gastroenterology", "pulmonology", "nephrology",
        "endocrinology", "rheumatology", "hematology", "urology", "gynecology", "obstetrics", "neonatology", "pathology", "anesthesiology", "palliative care",
        "heart disease", "stroke", "alzheimer's disease", "parkinson's disease", "multiple sclerosis", "epilepsy", "asthma", "copd", "arthritis", "osteoporosis",
        "hiv/aids", "hepatitis", "tuberculosis", "malaria", "influenza", "covid-19", "autoimmune disease", "lupus", "crohn's disease", "celiac disease", "fibromyalgia",
        "adhd", "autism spectrum disorder", "ptsd", "ocd", "eating disorder", "anorexia nervosa", "bulimia", "addiction", "substance abuse", "alcoholism",
        "borderline personality disorder", "narcissistic personality disorder", "dissociative disorder", "chemotherapy", "radiation therapy", "immunotherapy", "gene therapy", "car-t therapy",
        "organ transplant", "dialysis", "mri", "ct scan", "x-ray", "ultrasound", "endoscopy", "laparoscopy", "biopsy", "blood transfusion", "bone marrow transplant",
        "preventive medicine", "screening", "health insurance", "telemedicine", "telehealth", "holistic medicine", "alternative medicine", "acupuncture", "chiropractic", "naturopathy", "homeopathy", "ayurveda", "traditional chinese medicine", "herbal medicine",
        "immune system", "nervous system", "digestive system", "respiratory system", "circulatory system", "musculoskeletal system", "endocrine system", "lymphatic system", "metabolism", "hormones"  
    ]
}

def load_galaxy():
    """Load the galaxy data."""
    path = "public/galaxy.json"
    if not os.path.exists(path):
        path = "data/galaxy.json"
    
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_galaxy(data):
    """Save updated galaxy data."""
    with open("public/galaxy.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    with open("data/galaxy.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("✅ saved updated galaxy data to public/galaxy.json and data/galaxy.json")


def get_best_category(title, summary):
    """Determine best category from content."""
    content = f"{title} {summary}".lower()
    
    scores = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in title.lower():
                score += 3
            if kw in content:
                score += 1
        scores[category] = score
    
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "UNKNOWN"


def audit_cluster(cluster_name, galaxy):
    """Show all nodes in a specific cluster."""
    cluster_id = NAME_TO_ID.get(cluster_name.upper())
    if cluster_id is None:
        print(f"❌ Unknown cluster: {cluster_name}")
        print(f"   Available: {list(NAME_TO_ID.keys())}")
        return
    
    nodes = [n for n in galaxy if n.get("cluster") == cluster_id]
    
    print(f"\n{'='*70}")
    print(f"📊 AUDIT: {cluster_name} ({len(nodes)} nodes)")
    print(f"{'='*70}")
    
    # Check each node for potential misclassification
    misclassified = []
    correct = []
    
    for node in nodes:
        suggested = get_best_category(node["title"], node.get("summary", ""))
        if suggested != cluster_name.upper() and suggested != "UNKNOWN":
            misclassified.append((node, suggested))
        else:
            correct.append(node)
    
    print(f"\n✓ Likely Correct ({len(correct)}):")
    for node in correct[:20]:
        print(f"   • {node['title']}")
    if len(correct) > 20:
        print(f"   ... and {len(correct) - 20} more")
    
    if misclassified:
        print(f"\n⚠️  Potentially Misclassified ({len(misclassified)}):")
        for node, suggested in misclassified:
            print(f"   • {node['title']}")
            print(f"     → Should be: {suggested}")
            print(f"     Summary: {node.get('summary', '')[:100]}...")
            print()
    
    return misclassified


def find_nodes(keyword, galaxy):
    """Find nodes containing a keyword."""
    keyword = keyword.lower()
    matches = []
    
    for i, node in enumerate(galaxy):
        title = node.get("title", "").lower()
        summary = node.get("summary", "").lower()
        
        if keyword in title or keyword in summary:
            matches.append((i, node))
    
    print(f"\n🔍 Found {len(matches)} nodes matching '{keyword}':")
    for idx, node in matches[:30]:
        cluster_name = CATEGORY_MAP.get(node.get("cluster"), "UNKNOWN")
        print(f"   [{idx}] {node['title']}")
        print(f"       Cluster: {cluster_name} | Label: {node.get('label', 'N/A')}")
        suggested = get_best_category(node["title"], node.get("summary", ""))
        if suggested != cluster_name:
            print(f"       ⚠️  Suggested: {suggested}")
        print()
    
    if len(matches) > 30:
        print(f"   ... and {len(matches) - 30} more")


def reassign_node(title, new_category, galaxy):
    """Reassign a specific node to a new category."""
    new_id = NAME_TO_ID.get(new_category.upper())
    if new_id is None:
        print(f"❌ Unknown category: {new_category}")
        return False
    
    title_lower = title.lower()
    found = False
    
    for node in galaxy:
        if node.get("title", "").lower() == title_lower:
            old_cluster = CATEGORY_MAP.get(node.get("cluster"), "UNKNOWN")
            node["cluster"] = new_id
            node["label"] = new_category.upper()
            found = True
            print(f"✓ Reassigned '{node['title']}': {old_cluster} → {new_category.upper()}")
            break
    
    if not found:
        # Try partial match
        for node in galaxy:
            if title_lower in node.get("title", "").lower():
                old_cluster = CATEGORY_MAP.get(node.get("cluster"), "UNKNOWN")
                node["cluster"] = new_id
                node["label"] = new_category.upper()
                found = True
                print(f"✓ Reassigned '{node['title']}': {old_cluster} → {new_category.upper()}")
                break
    
    if not found:
        print(f"❌ Node not found: {title}")
    
    return found


def auto_fix(galaxy, dry_run=True):
    """Automatically fix obvious misclassifications."""
    fixes = []
    
    for i, node in enumerate(galaxy):
        current_cluster = node.get("cluster")
        current_name = CATEGORY_MAP.get(current_cluster, "UNKNOWN")
        
        suggested = get_best_category(node["title"], node.get("summary", ""))
        
        # Only fix if:
        # 1. Current is not UNKNOWN and suggested is different
        # 2. Suggested is not UNKNOWN
        if current_name != suggested and suggested != "UNKNOWN":
            fixes.append({
                "index": i,
                "title": node["title"],
                "from": current_name,
                "to": suggested
            })
    
    print(f"\n🔧 AUTO-FIX: Found {len(fixes)} potential fixes")
    
    if dry_run:
        print("\n[No changes made]")
        for fix in fixes[:50]:
            print(f"   • {fix['title']}")
            print(f"     {fix['from']} → {fix['to']}")
        if len(fixes) > 50:
            print(f"   ... and {len(fixes) - 50} more")
        print(f"\nRun with --fix --apply to make changes")
    else:
        for fix in fixes:
            node = galaxy[fix["index"]]
            node["cluster"] = NAME_TO_ID[fix["to"]]
            node["label"] = fix["to"]
        
        save_galaxy(galaxy)
        print(f"✅ Applied {len(fixes)} fixes!")
    
    return fixes


def list_unknown(galaxy):
    """List all unknown nodes."""
    unknown = [n for n in galaxy if n.get("cluster") == 99]
    
    print(f"\n❓ UNKNOWN NODES ({len(unknown)} total)")
    print("="*70)
    
    # Group by suggested category
    suggestions = defaultdict(list)
    for node in unknown:
        suggested = get_best_category(node["title"], node.get("summary", ""))
        suggestions[suggested].append(node)
    
    for category, nodes in sorted(suggestions.items(), key=lambda x: -len(x[1])):
        print(f"\n→ Could be {category} ({len(nodes)} nodes):")
        for node in nodes[:10]:
            print(f"   • {node['title']}")
        if len(nodes) > 10:
            print(f"   ... and {len(nodes) - 10} more")


def interactive_review(cluster_name, galaxy):
    """Interactively review and fix nodes in a cluster."""
    misclassified = audit_cluster(cluster_name, galaxy)
    
    if not misclassified:
        print("No misclassified nodes found!")
        return
    
    print(f"\n{'='*70}")
    print("INTERACTIVE REVIEW")
    print("Commands: y=reassign, n=keep, s=skip, q=quit")
    print(f"{'='*70}")
    
    changes = 0
    for node, suggested in misclassified:
        print(f"\n📄 {node['title']}")
        print(f"   Current: {cluster_name}")
        print(f"   Suggested: {suggested}")
        print(f"   Summary: {node.get('summary', '')[:150]}...")
        
        action = input("   Action [y/n/s/q]: ").strip().lower()
        
        if action == 'q':
            break
        elif action == 'y':
            node["cluster"] = NAME_TO_ID[suggested]
            node["label"] = suggested
            changes += 1
            print(f"   ✓ Reassigned to {suggested}")
        elif action == 'n':
            print("   ✓ Keeping in current cluster")
        else:
            print("   ⏭️  Skipped")
    
    if changes > 0:
        save = input(f"\nSave {changes} changes? [y/n]: ").strip().lower()
        if save == 'y':
            save_galaxy(galaxy)


def main():
    parser = argparse.ArgumentParser(description="Cluster Manager for json data")
    
    parser.add_argument("--audit", type=str, help="Audit a specific cluster (e.g., ENTERTAINMENT)")
    parser.add_argument("--find", type=str, help="Find nodes by keyword")
    parser.add_argument("--reassign", nargs=2, metavar=("TITLE", "CATEGORY"), 
                        help="Reassign a node to a new category")
    parser.add_argument("--fix", action="store_true", help="Auto-fix misclassifications (dry run)")
    parser.add_argument("--apply", action="store_true", help="Apply auto-fix changes")
    parser.add_argument("--unknown", action="store_true", help="List all unknown nodes")
    parser.add_argument("--review", type=str, help="Interactive review of a cluster")
    
    args = parser.parse_args()
    
    galaxy = load_galaxy()
    print(f"📂 Loaded {len(galaxy)} nodes")
    
    if args.audit:
        audit_cluster(args.audit, galaxy)
    
    elif args.find:
        find_nodes(args.find, galaxy)
    
    elif args.reassign:
        title, category = args.reassign
        if reassign_node(title, category, galaxy):
            save_galaxy(galaxy)
    
    elif args.fix:
        auto_fix(galaxy, dry_run=not args.apply)
    
    elif args.unknown:
        list_unknown(galaxy)
    
    elif args.review:
        interactive_review(args.review, galaxy)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()