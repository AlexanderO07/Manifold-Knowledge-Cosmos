"""
Quick script to fix the Entertainment (Batman) misclassification issue.
Run this once to clean up existing data.

Usage:
  python fix_clusters.py           # Preview changes
  python fix_clusters.py --apply   # Apply changes
"""

import json
import sys

CATEGORY_KEYWORDS = {
    "SCIENCES": ["physics", "chemistry", "biology", "quantum", "atom", "molecule", "science", "research"],
    "TECHNOLOGY": ["computer", "software", "internet", "digital", "algorithm", "programming", "tech"],
    "HISTORY": ["history", "war", "empire", "dynasty", "ancient", "medieval", "revolution"],
    "GEOGRAPHY": ["country", "city", "ocean", "river", "mountain", "climate", "region"],
    "ARTS": ["art", "music", "painting", "literature", "theater", "dance", "symphony"],
    "ENTERTAINMENT": ["film", "movie", "game", "comic", "superhero", "batman", "marvel", "tv", "show", "netflix", "anime"],
    "SPORTS": ["sport", "football", "basketball", "olympic", "athlete", "tennis", "golf"],
    "SOCIETY": ["politics", "law", "religion", "philosophy", "education", "economy", "culture"],
    "PEOPLE": ["biography", "born", "died", "president", "famous", "leader"],
    "LIFESTYLE": ["food", "cuisine", "cooking", "restaurant", "fashion", "travel", "coffee", "wine", "cheese", "fruit", "dessert"],
    "HEALTH": ["health", "medicine", "disease", "doctor", "hospital", "treatment", "therapy"]
}

NAME_TO_ID = {
    "SCIENCES": 0, "TECHNOLOGY": 1, "HISTORY": 2, "GEOGRAPHY": 3,
    "ARTS": 4, "ENTERTAINMENT": 5, "SPORTS": 6, "SOCIETY": 7,
    "PEOPLE": 8, "LIFESTYLE": 9, "HEALTH": 10, "UNKNOWN": 99
}


def get_best_category(title, summary):
    content = f"{title} {summary}".lower()
    scores = {}
    
    for cat, keywords in CATEGORY_KEYWORDS.items():
        score = sum(3 if kw in title.lower() else (1 if kw in content else 0) for kw in keywords)
        scores[cat] = score
    
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "UNKNOWN"


def main():
    apply = "--apply" in sys.argv
    
    # Load galaxy
    with open("public/galaxy.json", "r", encoding="utf-8") as f:
        galaxy = json.load(f)
    
    print(f"📂 Loaded {len(galaxy)} nodes")
    
    # Find Entertainment (Batman) nodes
    batman_nodes = [n for n in galaxy if "batman" in n.get("label", "").lower()]
    print(f"🦇 Found {len(batman_nodes)} nodes labeled with Batman")
    
    fixes = []
    
    for node in batman_nodes:
        suggested = get_best_category(node["title"], node.get("summary", ""))
        
        if suggested != "ENTERTAINMENT":
            fixes.append({
                "title": node["title"],
                "from": "ENTERTAINMENT (Batman)",
                "to": suggested,
                "node": node
            })
    
    print(f"\n⚠️  {len(fixes)} nodes should NOT be in Entertainment:")
    
    for fix in fixes:
        print(f"\n   • {fix['title']}")
        print(f"     → {fix['from']} → {fix['to']}")
        if apply:
            fix["node"]["cluster"] = NAME_TO_ID[fix["to"]]
            fix["node"]["label"] = fix["to"]
    
    if apply and fixes:
        with open("public/galaxy.json", "w", encoding="utf-8") as f:
            json.dump(galaxy, f, indent=2, ensure_ascii=False)
        with open("data/galaxy.json", "w", encoding="utf-8") as f:
            json.dump(galaxy, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Applied {len(fixes)} fixes!")
    elif fixes:
        print(f"\n💡 Run with --apply to fix these nodes")
    else:
        print(f"\n✅ All Batman nodes look correctly classified!")


if __name__ == "__main__":
    main()