"""
Cosmos Scraper - Recursive Wikipedia crawler for building a knowledge universe
Target: 10,000 - 50,000 articles for the "Hubble Deep Field" effect

This scraper uses breadth-first traversal starting from multiple seed topics
to build a diverse knowledge graph spanning many domains.

Modes:
  --quick       : 500 articles from single seed (testing)
  --seed X      : Deep dive into one topic
  --cosmos      : Round-robin ALL seeds for maximum diversity
  (default)     : BFS from all seeds until target reached
"""

import wikipedia
import time
import json
import os
import random
from collections import deque
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

TARGET_ARTICLES = 15000  # Aim for 15k, adjust up to 50k if you want
MAX_LINKS_PER_PAGE = 50  # How many links to follow from each page
SUMMARY_LENGTH = 800     # Characters of summary to keep (more context = better embeddings)
RATE_LIMIT_DELAY = 0.3   # Seconds between requests (be nice to Wikipedia)
CHECKPOINT_INTERVAL = 100  # Save progress every N articles
MAX_RETRIES = 3          # Retries for failed requests

# Default seed topics
SEED_TOPICS = [
    # ═══ SCIENCES ═══
    "Physics", "Chemistry", "Biology", "Mathematics", "Astronomy",
    "Quantum mechanics", "Evolution", "Genetics", "Neuroscience",
    "Geology", "Ecology", "Paleontology", "Biochemistry", "Astrophysics",
    "Particle physics", "Thermodynamics", "Organic chemistry", "Microbiology",
    "Botany", "Zoology", "Oceanography", "Meteorology", "Cosmology",
    
    # ═══ TECHNOLOGY ═══
    "Computer science", "Artificial intelligence", "Internet",
    "Robotics", "Cryptocurrency", "Space exploration",
    "Machine learning", "Cybersecurity", "Cloud computing",
    "Blockchain", "Virtual reality", "Nanotechnology",
    "Software engineering", "Data science", "Neural network",
    "Programming language", "Operating system", "Smartphone",
    
    # ═══ HISTORY ═══
    "World War II", "Ancient Rome", "Renaissance", "Industrial Revolution",
    "Ancient Egypt", "Ancient Greece", "Roman Empire", "Middle Ages",
    "World War I", "Cold War", "French Revolution", "American Revolution",
    "Byzantine Empire", "Mongol Empire", "Ottoman Empire", "British Empire",
    "Civil Rights Movement", "Holocaust", "Crusades", "Viking Age",
    
    # ═══ GEOGRAPHY ═══
    "Climate change", "Ecology", "Ocean", "Mountain",
    "Africa", "Asia", "Europe", "Americas",
    "Pacific Ocean", "Amazon rainforest", "Sahara", "Antarctica",
    "Himalayas", "Mediterranean Sea", "Great Barrier Reef",
    "Earthquake", "Volcano", "Tsunami", "Hurricane",
    "New York City", "London", "Tokyo", "Paris",
    
    # ═══ ARTS ═══
    "Art", "Painting", "Sculpture", "Architecture",
    "Classical music", "Rock music", "Hip hop", "Jazz",
    "Literature", "Poetry", "Novel", "Theatre",
    "Cinema", "Photography", "Dance", "Opera",
    "Impressionism", "Surrealism", "Renaissance art", "Modern art",
    "Symphony", "Ballet", "Graphic design", "Street art",
    
    # ═══ ENTERTAINMENT ═══
    "Cinema", "Television", "Video games",
    "Marvel Comics", "DC Comics", "Animation",
    "Batman", "Star Wars", "Harry Potter", "The Lord of the Rings",
    "Pokemon", "Disney", "Nintendo", "PlayStation",
    "Netflix", "Anime", "Manga", "Streaming service",
    "Minecraft", "Fortnite", "Grand Theft Auto",
    
    # ═══ SPORTS ═══
    "Sports", "Olympics", "Football", "Basketball",
    "FIFA World Cup", "Super Bowl", "Tennis", "Golf",
    "Cricket", "Rugby", "Boxing", "Mixed martial arts",
    "Formula One", "Swimming", "Athletics", "Cycling",
    "NBA", "NFL", "Premier League", "Esports",
    
    # ═══ SOCIETY ═══
    "Philosophy", "Psychology", "Sociology",
    "Human rights", "Economics", "Politics", "Religion",
    "Democracy", "Capitalism", "Communism", "Socialism",
    "Christianity", "Islam", "Buddhism", "Hinduism",
    "Ethics", "Law", "Education", "Journalism",
    "Feminism", "Civil rights", "Government", "International relations",
    
    # ═══ PEOPLE ═══
    "Albert Einstein", "Leonardo da Vinci", "William Shakespeare",
    "Napoleon", "Abraham Lincoln", "Mahatma Gandhi",
    "Steve Jobs", "Elon Musk", "Taylor Swift", "Beyoncé",
    "Cristiano Ronaldo", "Lionel Messi", "Michael Jackson",
    "The Beatles", "Picasso", "Martin Luther King Jr.",
    
    # ═══ LIFESTYLE ═══
    "Cuisine", "Coffee", "Wine", "Beer", "Chocolate",
    "Fashion", "Cooking", "Restaurant", "Travel", "Tourism",
    "Photography", "Gardening", "Interior design",
    "Vegetarianism", "Fast food", "Fine dining",
    "Yoga", "Meditation", "Camping", "Hiking",
    "Sneakers", "Streetwear", "Tattoo", "Perfume", "Luxury goods", "Internet Culture",
    
    # ═══ HEALTH ═══
    "Medicine", "Surgery", "Vaccine", "Antibiotic",
    "Disease", "Cancer", "Diabetes", "Mental health",
    "Human body", "Heart", "Brain", "DNA",
    "Public health", "Pandemic", "Nutrition", "Fitness",
    "Psychology", "Psychiatry", "Therapy", "Hospital",
    "Pharmacy", "Virus", "Bacteria", "Immune system",
]

# Extended seeds for --cosmos mode (to ensure max diversity)
COSMOS_SEEDS = [
    # ═══ SCIENCES ═══
    "Physics", "Quantum mechanics", "General relativity", "Thermodynamics",
    "Chemistry", "Organic chemistry", "Biochemistry",
    "Biology", "Evolution", "Genetics", "Cell biology", "Neuroscience",
    "Mathematics", "Calculus", "Statistics", "Number theory",
    "Astronomy", "Black hole", "Galaxy", "Solar System",
    "Geology", "Plate tectonics", "Volcano", "Particle physics", "String theory", "Dark matter", "Dark energy", "Antimatter",
        "Standard Model", "Higgs boson", "Nuclear physics", "Astrophysics", "Cosmology",
        "Inorganic chemistry", "Physical chemistry", "Analytical chemistry", "Molecular biology",
        "Microbiology", "Virology", "Immunology", "Botany", "Zoology", "Mycology",
        "Ecology", "Paleontology", "Meteorology", "Climatology", "Oceanography",
        "Algebra", "Geometry", "Trigonometry", "Topology", "Logic", "Set theory",
        "Game theory", "Chaos theory", "Fractal", "Algorithm", "Cryptography",
        "Theoretical physics", "Experimental physics", "Condensed matter physics",
        "Fluid dynamics", "Optics", "Acoustics", "Electromagnetism", "Gravity",
        "Periodic table", "Chemical bond", "Chemical reaction", "Atom", "Molecule",
        "Protein", "DNA", "RNA", "Enzyme", "Photosynthesis", "CRISPR",
        # ═══ NEW ADDITIONS (50+) ═══
        # Physics & Quantum
        "Superconductivity", "Superfluidity", "Plasma physics", "Laser physics", "Photonics",
        "Spintronics", "Quantum entanglement", "Quantum computing", "Wave function", "Heisenberg uncertainty principle",
        "Schrödinger equation", "Fermi paradox", "Multiverse", "Wormhole", "Event horizon",
        "Hawking radiation", "Neutron star", "Pulsar", "Quasar", "Exoplanet",
        # Chemistry
        "Electrochemistry", "Polymer chemistry", "Computational chemistry", "Green chemistry", "Spectroscopy",
        "Chromatography", "Mass spectrometry", "Catalysis", "Redox reaction", "Stoichiometry",
        "Stereochemistry", "Thermochemistry", "Photochemistry", "Coordination chemistry", "Supramolecular chemistry",
        # Biology & Life Sciences
        "Epigenetics", "Proteomics", "Genomics", "Bioinformatics", "Systems biology",
        "Developmental biology", "Structural biology", "Marine biology", "Entomology", "Ornithology",
        "Herpetology", "Primatology", "Ethology", "Evolutionary biology", "Synthetic biology",
        "Astrobiology", "Chronobiology", "Biomechanics", "Biophysics", "Biostatistics",
        # Earth & Space Sciences
        "Seismology", "Volcanology", "Geomorphology", "Hydrology", "Limnology",
        "Sedimentology", "Stratigraphy", "Geochemistry", "Geophysics", "Planetary science",
        "Heliophysics", "Stellar evolution", "Nebula", "Supernova", "Cosmic microwave background",
        # Mathematics
        "Linear algebra", "Differential equations", "Probability theory", "Combinatorics", "Graph theory",
        "Information theory", "Category theory", "Algebraic geometry", "Numerical analysis", "Mathematical analysis",
    
    # ═══ TECHNOLOGY ═══
    "Computer science", "Algorithm", "Data structure", "Programming language",
    "Artificial intelligence", "Machine learning", "Neural network", "Deep learning",
    "Internet", "World Wide Web", "Social media", "Cryptocurrency", "Blockchain",
    "Robotics", "Automation", "Space exploration", "NASA", "SpaceX",
    "Smartphone", "Personal computer", "Video game", "Youtube", "Streaming media",
    # Previous Expansion
        "Cloud computing", "Big data", "Data science", "Cybersecurity", "Hacking",
        "Virtual reality", "Augmented reality", "Mixed reality", "Metaverse",
        "Internet of Things", "5G", "6G", "Quantum computing", "Nanotechnology",
        "Biotechnology", "Genetic engineering", "3D printing", "Drone", "Autonomous vehicle",
        "Electric vehicle", "Renewable energy", "Solar power", "Wind power", "Nuclear power",
        "Fusion power", "Battery", "Semiconductor", "Microchip", "Transistor",
        "Operating system", "Linux", "Windows", "macOS", "Android", "iOS",
        "Software engineering", "Web development", "Mobile app development", "Database",
        "SQL", "NoSQL", "Python", "JavaScript", "C++", "Java", "Rust", "Go",
        "Open source", "GitHub", "Stack Overflow", "Reddit", "Twitter", "Facebook",
        "Instagram", "TikTok", "LinkedIn", "Twitch", "Discord", "Zoom",
        # ═══ NEW ADDITIONS (50+) ═══
        # AI & Machine Learning
        "Large language model", "GPT", "Transformer", "Natural language processing", "Computer vision",
        "Generative AI", "Diffusion model", "Reinforcement learning", "Supervised learning", "Unsupervised learning",
        "ChatGPT", "Claude AI", "Anthropic", "OpenAI", "DeepMind", "Midjourney", "Stable Diffusion", "DALL-E",
        "Prompt engineering", "AI alignment", "Artificial general intelligence", "Edge computing",
        # Web & Software
        "TypeScript", "Kotlin", "Swift", "React", "Angular", "Vue.js", "Node.js", "Docker",
        "Kubernetes", "Microservices", "API", "REST API", "GraphQL", "Serverless computing",
        "DevOps", "CI/CD", "Agile methodology", "Scrum", "Version control", "Git",
        # Hardware & Infrastructure
        "GPU", "NVIDIA", "AMD", "Intel", "Apple Silicon", "ARM processor", "RISC-V",
        "Solid state drive", "RAM", "Motherboard", "Server", "Data center", "Fiber optic",
        "WiFi", "Bluetooth", "NFC", "USB-C", "Thunderbolt",
        # Emerging Tech
        "Brain-computer interface", "Neuralink", "Smart home", "Wearable technology", "Smartwatch",
        "Fitness tracker", "Digital twin", "Low-code platform", "No-code platform", "Robotic process automation",
        "Computer-aided design", "CAD software", "3D modeling", "Simulation software",
        # Security & Privacy
        "Encryption", "Firewall", "VPN", "Zero trust security", "Penetration testing",
        "Ransomware", "Phishing", "Two-factor authentication", "Biometric authentication", "Password manager",
    
    # ═══ HISTORY ═══
    "Ancient Egypt", "Ancient Greece", "Roman Empire", "Byzantine Empire",
    "Middle Ages", "Renaissance", "Industrial Revolution",
    "World War I", "World War II", "Cold War",
    "French Revolution", "American Revolution", "Russian Revolution",
    "Ancient China", "Mongol Empire", "Ottoman Empire",
    # Previous Expansion
        "Prehistory", "Stone Age", "Bronze Age", "Iron Age", "Mesopotamia",
        "Sumer", "Babylonia", "Assyria", "Persian Empire", "Alexander the Great",
        "Hellenistic period", "Roman Republic", "Fall of Rome", "Dark Ages",
        "Vikings", "Crusades", "Black Death", "Hundred Years' War", "Reformation",
        "Age of Discovery", "Colonialism", "British Empire", "Spanish Empire",
        "Aztec Empire", "Inca Empire", "Maya civilization", "Ming Dynasty", "Qing Dynasty",
        "Meiji Restoration", "Victorian era", "American Civil War", "Great Depression",
        "Holocaust", "Atomic bombings of Hiroshima and Nagasaki", "Space Race",
        "Civil Rights Movement", "Apartheid", "Fall of the Berlin Wall", "Soviet Union",
        "Nazi Germany", "Fascism", "Communism", "Imperialism", "Feudalism",
        "Slavery", "Suffrage", "Magna Carta", "Declaration of Independence",
        "Constitution", "United Nations", "NATO", "European Union",
        # ═══ NEW ADDITIONS (50+) ═══
        # Ancient Civilizations
        "Indus Valley Civilization", "Phoenicia", "Carthage", "Nubia", "Aksumite Empire",
        "Han Dynasty", "Tang Dynasty", "Song Dynasty", "Maurya Empire", "Gupta Empire",
        "Khmer Empire", "Srivijaya", "Majapahit", "Kingdom of Kush", "Ancient Persia",
        # Medieval & Early Modern
        "Carolingian Empire", "Holy Roman Empire", "Hanseatic League", "Knights Templar", "Inquisition",
        "Reconquista", "Mughal Empire", "Safavid Empire", "Tokugawa shogunate", "Edo period",
        "Portuguese Empire", "Dutch Empire", "French colonial empire", "Thirty Years War", "War of the Roses",
        # Modern History
        "Napoleonic Wars", "Congress of Vienna", "Scramble for Africa", "Opium Wars", "Boxer Rebellion",
        "Russo-Japanese War", "Armenian Genocide", "Treaty of Versailles", "Weimar Republic", "Spanish Civil War",
        "D-Day", "Battle of Stalingrad", "Pearl Harbor", "Manhattan Project", "Nuremberg trials",
        # Post-WWII & Contemporary
        "Marshall Plan", "Korean War", "Vietnam War", "Cuban Missile Crisis", "Bay of Pigs invasion",
        "Prague Spring", "Iranian Revolution", "Gulf War", "Yugoslav Wars", "Rwandan genocide",
        "September 11 attacks", "War on Terror", "Iraq War", "Afghanistan War", "Arab Spring",
        # Historical Concepts
        "Enlightenment", "Age of Reason", "Gilded Age", "Progressive Era", "Roaring Twenties",
        "New Deal", "Decolonization", "Pan-Africanism", "Zionism", "Iron Curtain",
    
    # ═══ GEOGRAPHY & NATURE ═══
    "Climate change", "Global warming", "Ecology", "Biodiversity",
    "Ocean", "Amazon rainforest", "Sahara", "Antarctica",
    "Mountain", "River", "Island", "Desert",
    "Africa", "Asia", "Europe", "North America", "South America", "Australia",
    # Previous Expansion
        "Arctic", "Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Southern Ocean",
        "Mediterranean Sea", "Caribbean Sea", "Red Sea", "Black Sea", "Caspian Sea",
        "Nile", "Amazon River", "Yangtze", "Mississippi River", "Ganges",
        "Himalayas", "Andes", "Rockies", "Alps", "Mount Everest", "K2",
        "Grand Canyon", "Great Barrier Reef", "Galapagos Islands", "Madagascar",
        "Greenland", "Iceland", "New Zealand", "Japan", "United Kingdom",
        "Russia", "China", "India", "United States", "Brazil", "Canada",
        "Mexico", "Indonesia", "Nigeria", "Egypt", "South Africa", "Germany",
        "France", "Italy", "Spain", "Turkey", "Iran", "Saudi Arabia",
        "Tundra", "Taiga", "Savanna", "Rainforest", "Glacier", "Fjord",
        "Volcano", "Earthquake", "Tsunami", "Hurricane", "Tornado",
        # ═══ NEW ADDITIONS (50+) ═══
        # World Cities
        "New York City", "Los Angeles", "Chicago", "London", "Paris", "Tokyo", "Beijing",
        "Shanghai", "Mumbai", "Delhi", "Singapore", "Hong Kong", "Seoul", "Sydney",
        "Toronto", "Dubai", "Amsterdam", "Berlin", "Moscow", "São Paulo", "Buenos Aires",
        # Geographic Features
        "Mariana Trench", "Dead Sea", "Victoria Falls", "Niagara Falls", "Angel Falls",
        "Mount Kilimanjaro", "Mount Fuji", "Matterhorn", "Great Rift Valley", "Congo Basin",
        "Gobi Desert", "Kalahari Desert", "Atacama Desert", "Mojave Desert", "Arabian Desert",
        "Danube River", "Rhine River", "Mekong River", "Zambezi River", "Colorado River",
        # Regions & Territories
        "Siberia", "Patagonia", "Scandinavia", "Balkans", "Caucasus", "Central Asia",
        "Southeast Asia", "Middle East", "Horn of Africa", "Sahel", "Maghreb",
        "Caribbean", "Polynesia", "Melanesia", "Micronesia", "Oceania",
        # Countries
        "Pakistan", "Bangladesh", "Vietnam", "Thailand", "Philippines", "Malaysia",
        "Argentina", "Colombia", "Peru", "Chile", "Venezuela", "Ecuador",
        "Kenya", "Ethiopia", "Tanzania", "Morocco", "Algeria", "Ghana",
        "Poland", "Ukraine", "Sweden", "Norway", "Finland", "Denmark", "Netherlands",
        # Environmental Geography
        "Wetland", "Estuary", "Delta", "Coral reef", "Mangrove", "Permafrost",
        "Karst topography", "Atoll", "Archipelago", "Peninsula", "Isthmus", "Strait",
    
    # ═══ ARTS & CULTURE ═══
    "Art", "Painting", "Sculpture", "Architecture",
    "Music", "Classical music", "Rock music", "Hip hop", "Jazz",
    "Literature", "Poetry", "Novel", "Theatre",
    "Cinema", "Film director", "Animation", "Documentary film",
    "Photography", "Dance", "Opera",
    # Previous Expansion
        "Drawing", "Sketching", "Illustration", "Graphic design", "Typography",
        "Ceramics", "Pottery", "Textile arts", "Fashion design", "Interior design",
        "Abstract art", "Impressionism", "Expressionism", "Surrealism", "Cubism",
        "Pop art", "Renaissance art", "Baroque", "Gothic", "Modern art",
        "Contemporary art", "Museum", "Gallery", "Curator", "Art history",
        "Symphony", "Concerto", "Sonata", "Orchestra", "Choir", "Band",
        "Blues", "Soul music", "R&B", "Funk", "Disco", "Techno", "House music",
        "EDM", "Country music", "Folk music", "Reggae", "Heavy metal", "Punk rock",
        "Musical theatre", "Ballet", "Contemporary dance", "Tap dance", "Choreography",
        "Screenwriting", "Playwriting", "Short story", "Essay", "Biography",
        "Haiku", "Sonnet", "Epic poetry", "Science fiction", "Fantasy", "Horror",
        "Mystery", "Thriller", "Romance", "Comedy", "Tragedy", "Satire",
        # ═══ NEW ADDITIONS (50+) ═══
        # Visual Arts Movements
        "Minimalism", "Post-impressionism", "Fauvism", "Dadaism", "Art Nouveau",
        "Art Deco", "Bauhaus", "Constructivism", "Futurism", "Neo-expressionism",
        "Realism", "Naturalism", "Romanticism", "Neoclassicism", "Rococo",
        # Fine Arts Techniques
        "Watercolor", "Acrylic painting", "Oil painting", "Fresco", "Mosaic",
        "Printmaking", "Lithography", "Etching", "Woodcut", "Screen printing",
        "Collage", "Mixed media", "Installation art", "Performance art", "Land art",
        "Street art", "Graffiti", "Mural", "Digital art", "Pixel art", "Generative art",
        # Music Genres & Terms
        "Indie music", "Alternative rock", "Grunge", "Post-punk", "Shoegaze",
        "Ambient music", "Chillwave", "Lo-fi", "Trap music", "Drill music",
        "K-pop", "J-pop", "Afrobeats", "Latin music", "Bossa nova", "Salsa",
        "Gospel music", "Gregorian chant", "World music", "Experimental music",
        # Literary Forms & Movements
        "Modernist literature", "Postmodern literature", "Magical realism", "Beat generation", "Harlem Renaissance",
        "Gothic fiction", "Noir fiction", "Dystopian fiction", "Young adult fiction", "Memoir",
        "Graphic memoir", "Flash fiction", "Prose poetry", "Free verse", "Narrative poetry",
        # Performing Arts
        "Improv comedy", "Stand-up comedy", "Sketch comedy", "Mime", "Puppetry",
        "Circus arts", "Burlesque", "Cabaret", "Vaudeville", "Commedia dell'arte",
        "Method acting", "Stanislavski system", "Broadway", "West End theatre", "Off-Broadway",
    
    # ═══ ENTERTAINMENT ═══
    "Marvel Cinematic Universe", "DC Extended Universe", 
    "Star Wars", "Star Trek", "Doctor Who",
    "Harry Potter", "The Lord of the Rings", "Game of Thrones",
    "Batman", "Spider-Man", "Superman", "X-Men",
    "Disney", "Pixar", "Studio Ghibli", "Nintendo", "PlayStation",
    "Pokemon", "Mario", "The Legend of Zelda",
    # Previous Expansion
        "Netflix", "HBO", "Hulu", "Amazon Prime Video", "Streaming service",
        "Anime", "Manga", "Otaku", "Cosplay", "Comic book", "Graphic novel",
        "The Avengers", "Iron Man", "Captain America", "Thor", "Hulk", "Black Panther",
        "Wonder Woman", "The Flash", "Aquaman", "Joker", "Harley Quinn",
        "James Bond", "Indiana Jones", "Jurassic Park", "The Matrix", "Avatar",
        "Titanic", "The Godfather", "Pulp Fiction", "Inception", "Interstellar",
        "Stranger Things", "Breaking Bad", "The Sopranos", "The Wire", "Friends",
        "The Office", "Seinfeld", "Simpsons", "South Park", "Rick and Morty",
        "SpongeBob SquarePants", "Minecraft", "Fortnite", "Roblox", "Call of Duty",
        "Grand Theft Auto", "League of Legends", "Dota 2", "Counter-Strike",
        "Overwatch", "World of Warcraft", "Final Fantasy", "Sonic the Hedgehog",
        "Board game", "Card game", "Chess", "Poker", "Dungeons & Dragons", "Magic: The Gathering",
        # ═══ NEW ADDITIONS (50+) ═══
        # Streaming & Media
        "Disney Plus", "Apple TV Plus", "Paramount Plus", "Peacock", "Max",
        "Crunchyroll", "Funimation", "Spotify", "Apple Music", "Audible",
        # Recent Popular Shows
        "Squid Game", "Wednesday", "The Mandalorian", "House of the Dragon", "The Last of Us",
        "Yellowstone", "Ted Lasso", "Succession", "The Crown", "Bridgerton",
        "Peaky Blinders", "Money Heist", "Dark", "Black Mirror", "The Boys",
        "Arcane", "One Piece live action", "Cobra Kai", "Ozark", "Better Call Saul",
        # Films & Franchises
        "Oppenheimer", "Barbie", "Top Gun Maverick", "Everything Everywhere All at Once", "Dune",
        "John Wick", "Fast and Furious", "Mission Impossible", "Transformers", "Godzilla",
        "King Kong", "Pacific Rim", "Blade Runner", "Mad Max", "The Hunger Games",
        "Twilight", "Divergent", "Maze Runner", "Percy Jackson", "Narnia",
        # Gaming
        "Elden Ring", "Hogwarts Legacy", "Baldur's Gate 3", "Cyberpunk 2077", "Red Dead Redemption",
        "God of War", "Horizon Zero Dawn", "The Witcher", "Assassin's Creed", "Far Cry",
        "Resident Evil", "Silent Hill", "Dark Souls", "Halo", "Destiny",
        "Apex Legends", "Valorant", "Genshin Impact", "Animal Crossing", "Stardew Valley",
        "Among Us", "Fall Guys", "Rocket League", "FIFA", "Madden NFL", "NBA 2K",
        # Anime & Manga
        "Dragon Ball", "Naruto", "One Piece", "Attack on Titan", "Demon Slayer",
        "My Hero Academia", "Jujutsu Kaisen", "Death Note", "Fullmetal Alchemist", "Hunter x Hunter",
        "Spy x Family", "Chainsaw Man", "Bleach", "One Punch Man", "Cowboy Bebop",
    
    # ═══ SPORTS ═══
    "Olympic Games", "FIFA World Cup", "Super Bowl",
    "Football", "Basketball", "Baseball", "Tennis", "Golf",
    "Cricket", "Rugby", "Ice hockey", "Boxing", "Mixed martial arts",
    "Formula One", "Tour de France", "Marathon",
    # Previous Expansion
        "Volleyball", "Beach volleyball", "Table tennis", "Badminton", "Squash",
        "Swimming", "Diving", "Synchronized swimming", "Water polo", "Rowing",
        "Canoeing", "Kayaking", "Sailing", "Surfing", "Skateboarding",
        "Skiing", "Snowboarding", "Figure skating", "Speed skating", "Curling",
        "Bobsleigh", "Luge", "Skeleton", "Biathlon", "Triathlon",
        "Athletics", "Track and field", "Gymnastics", "Weightlifting", "Powerlifting",
        "CrossFit", "Bodybuilding", "Wrestling", "Judo", "Karate", "Taekwondo",
        "Kung Fu", "Jiu-jitsu", "Muay Thai", "Kickboxing", "UFC",
        "NFL", "NBA", "MLB", "NHL", "Premier League", "La Liga", "Bundesliga",
        "Serie A", "Ligue 1", "Champions League", "Europa League", "World Series",
        "NASCAR", "IndyCar", "MotoGP", "Rallying", "Horse racing", "Cycling",
        # ═══ NEW ADDITIONS (50+) ═══
        # Combat Sports
        "Brazilian jiu-jitsu", "Kendo", "Fencing", "Sumo wrestling", "Greco-Roman wrestling",
        "Freestyle wrestling", "Sambo", "Capoeira", "Aikido", "Wing Chun",
        # Team Sports
        "Lacrosse", "Field hockey", "Handball", "Australian rules football", "Gaelic football",
        "Hurling", "Netball", "Softball", "Futsal", "Beach soccer",
        # Individual Sports
        "Archery", "Shooting sports", "Darts", "Bowling", "Billiards", "Snooker",
        "Rock climbing", "Bouldering", "Mountaineering", "Parkour", "Freerunning",
        "Ultramarathon", "Ironman triathlon", "Decathlon", "Heptathlon", "Pentathlon",
        # Water Sports
        "Kitesurfing", "Windsurfing", "Wakeboarding", "Jet skiing", "Scuba diving",
        "Freediving", "Cliff diving", "Open water swimming", "Paddle boarding", "Rafting",
        # Winter Sports
        "Cross-country skiing", "Alpine skiing", "Freestyle skiing", "Ski jumping", "Nordic combined",
        "Ice climbing", "Snowmobiling", "Dog sled racing", "Ice dancing",
        # Motorsports
        "Drag racing", "Drifting", "Monster truck", "Motocross", "Supercross",
        "Enduro racing", "Rally Dakar", "Le Mans", "F2", "F3",
        # Extreme Sports
        "BASE jumping", "Skydiving", "Bungee jumping", "Wingsuit flying", "Paragliding",
        "Hang gliding", "BMX", "Mountain biking", "Downhill mountain biking",
        # Esports
        "Esports", "Professional gaming", "Twitch streaming", "LAN tournament", "Battle royale",
    
    # ═══ SOCIETY ═══
    "Philosophy", "Ethics", "Logic", "Metaphysics",
    "Psychology", "Sociology", "Anthropology", "Economics",
    "Politics", "Democracy", "Communism", "Capitalism",
    "Religion", "Christianity", "Islam", "Buddhism", "Hinduism",
    "Human rights", "Feminism", "Civil rights movement",
    # Previous Expansion
        "Epistemology", "Aesthetics", "Political philosophy", "Existentialism", "Nihilism",
        "Stoicism", "Utilitarianism", "Deontology", "Virtue ethics", "Free will",
        "Consciousness", "Cognitive science", "Behavioral economics", "Macroeconomics", "Microeconomics",
        "Finance", "Marketing", "Management", "Business", "Entrepreneurship",
        "Law", "Justice", "Crime", "Punishment", "Prison", "Police",
        "Government", "Parliament", "Congress", "Senate", "President", "Prime Minister",
        "Monarchy", "Dictatorship", "Authoritarianism", "Totalitarianism", "Anarchism",
        "Socialism", "Liberalism", "Conservatism", "Nationalism", "Populism",
        "Globalization", "International relations", "Diplomacy", "War", "Peace",
        "Education", "University", "School", "Teaching", "Pedagogy",
        "Journalism", "Media", "News", "Propaganda", "Censorship", "Freedom of speech",
        "Judaism", "Sikhism", "Taoism", "Shinto", "Atheism", "Agnosticism", "Mythology",
        # ═══ NEW ADDITIONS (50+) ═══
        # Philosophy
        "Phenomenology", "Pragmatism", "Rationalism", "Empiricism", "Skepticism",
        "Determinism", "Compatibilism", "Moral relativism", "Objectivism", "Absurdism",
        "Postmodernism", "Structuralism", "Deconstruction", "Hermeneutics", "Semiotics",
        # Social Sciences
        "Demography", "Criminology", "Geopolitics", "Urban planning", "Social work",
        "Gender studies", "Queer theory", "Critical race theory", "Intersectionality", "Social justice",
        "Cultural studies", "Postcolonialism", "Orientalism", "Subaltern studies",
        # Politics & Governance
        "Federalism", "Republicanism", "Theocracy", "Oligarchy", "Plutocracy",
        "Meritocracy", "Technocracy", "Direct democracy", "Representative democracy", "Constitutional monarchy",
        "Electoral system", "Gerrymandering", "Lobbying", "Political action committee", "Think tank",
        # Economics & Business
        "Keynesian economics", "Monetarism", "Supply-side economics", "Cryptocurrency economics", "Gig economy",
        "Startup", "Venture capital", "Private equity", "Stock market", "Bond market",
        "Inflation", "Recession", "Trade deficit", "Fiscal policy", "Monetary policy",
        # Law & Justice
        "Constitutional law", "Criminal law", "Civil law", "International law", "Human rights law",
        "Intellectual property", "Patent", "Copyright", "Trademark", "Contract law",
        "Tort law", "Corporate law", "Environmental law", "Immigration law",
        # Religion & Spirituality
        "Protestantism", "Catholicism", "Orthodox Christianity", "Sunni Islam", "Shia Islam",
        "Sufism", "Zen Buddhism", "Theravada Buddhism", "Mahayana Buddhism", "Jainism",
        "Zoroastrianism", "Bahá'í Faith", "Animism", "Paganism", "Wicca", "New Age",
    
    # ═══ PEOPLE ═══
    "Albert Einstein", "Isaac Newton", "Charles Darwin", "Marie Curie",
    "Leonardo da Vinci", "Michelangelo", "William Shakespeare", "Mozart",
    "Napoleon", "Alexander the Great", "Julius Caesar", "Cleopatra",
    "Abraham Lincoln", "Winston Churchill", "Mahatma Gandhi", "Nelson Mandela",
    "Steve Jobs", "Elon Musk", "Bill Gates", "Mark Zuckerberg", "Jeff Bezos", 
        "Oprah Winfrey", "Taylor Swift", "Beyoncé", "Leonardo DiCaprio", "Cristiano Ronaldo", "Lionel Messi", 
        "Serena Williams", "Roger Federer", "Usain Bolt", "Michael Phelps", "Simone Biles", "LeBron James", "Stephen Curry", "Tom Brady", 
        "Virat Kohli", "Rafael Nadal", "Novak Djokovic", "Ellen DeGeneres", "Dwayne Johnson", "Donald Trump",
    # Previous Expansion
        "Martin Luther King Jr.", "Malcolm X", "Rosa Parks", "Harriet Tubman", "Frederick Douglass",
        "Susan B. Anthony", "Emmeline Pankhurst", "Mother Teresa", "Dalai Lama", "Pope Francis",
        "Barack Obama", "Joe Biden", "Kamala Harris", "George W. Bush", "Bill Clinton",
        "Ronald Reagan", "John F. Kennedy", "Franklin D. Roosevelt", "Theodore Roosevelt", "George Washington",
        "Thomas Jefferson", "Benjamin Franklin", "Queen Elizabeth II", "Princess Diana", "Margaret Thatcher",
        "Vladimir Putin", "Xi Jinping", "Kim Jong Un", "Angela Merkel", "Emmanuel Macron",
        "Socrates", "Plato", "Aristotle", "Confucius", "Laozi", "Sun Tzu",
        "Jesus", "Muhammad", "Moses", "Buddha", "Krishna", "Ram",
        "Galileo Galilei", "Nicolaus Copernicus", "Johannes Kepler", "Nikola Tesla", "Thomas Edison",
        "Alexander Graham Bell", "Wright brothers", "Henry Ford", "Alan Turing", "Tim Berners-Lee",
        "Ada Lovelace", "Grace Hopper", "Katherine Johnson", "Rosalind Franklin", "Jane Goodall",
        "Stephen Hawking", "Neil deGrasse Tyson", "Carl Sagan", "Richard Feynman", "Oppenheimer",
        "Picasso", "Van Gogh", "Rembrandt", "Monet", "Dali", "Frida Kahlo",
        "Beethoven", "Bach", "Chopin", "Tchaikovsky", "Stravinsky", "Gershwin",
        "Elvis Presley", "The Beatles", "Bob Dylan", "Michael Jackson", "Madonna", "Prince",
        "David Bowie", "Freddie Mercury", "Elton John", "Whitney Houston", "Aretha Franklin",
        "Marilyn Monroe", "Audrey Hepburn", "Charlie Chaplin", "Walt Disney", "Alfred Hitchcock",
        "Steven Spielberg", "George Lucas", "Martin Scorsese", "Stanley Kubrick", "Christopher Nolan",
        "J.K. Rowling", "George R.R. Martin", "Tolkien", "Stephen King", "Agatha Christie",
        "Hemingway", "Orwell", "Twain", "Dickens", "Austen", "Bronte",
        "Youtuber", "Streamer", "Influencer", "PewDiePie", "MrBeast", "Markiplier",
        # ═══ NEW ADDITIONS (50+) ═══
        # Tech Leaders & Innovators
        "Sam Altman", "Satya Nadella", "Sundar Pichai", "Tim Cook", "Jensen Huang",
        "Larry Page", "Sergey Brin", "Jack Dorsey", "Reed Hastings", "Brian Chesky",
        "Travis Kalanick", "Daniel Ek", "Palmer Luckey", "Demis Hassabis", "Yann LeCun",
        # Modern Politicians & Leaders
        "Narendra Modi", "Rishi Sunak", "Justin Trudeau", "Jair Bolsonaro", "Volodymyr Zelenskyy",
        "Boris Johnson", "Olaf Scholz", "Pedro Sánchez", "Benjamin Netanyahu", "Mohammed bin Salman",
        "Jacinda Ardern", "Greta Thunberg", "Alexandria Ocasio-Cortez", "Bernie Sanders",
        # Musicians & Artists (Contemporary)
        "Drake", "Kendrick Lamar", "Bad Bunny", "Ed Sheeran", "Adele",
        "Rihanna", "Lady Gaga", "Billie Eilish", "Dua Lipa", "The Weeknd",
        "BTS", "Blackpink", "Ariana Grande", "Post Malone", "Travis Scott",
        "Kanye West", "Jay-Z", "Eminem", "Snoop Dogg", "Dr. Dre",
        # Actors & Filmmakers
        "Tom Hanks", "Meryl Streep", "Robert Downey Jr.", "Scarlett Johansson", "Chris Hemsworth",
        "Margot Robbie", "Timothée Chalamet", "Zendaya", "Florence Pugh", "Pedro Pascal",
        "Quentin Tarantino", "Denis Villeneuve", "Greta Gerwig", "Jordan Peele", "Bong Joon-ho",
        # Athletes (Contemporary)
        "Kylian Mbappé", "Erling Haaland", "Mohamed Salah", "Neymar", "Kevin Durant",
        "Giannis Antetokounmpo", "Patrick Mahomes", "Shohei Ohtani", "Lewis Hamilton", "Max Verstappen",
        "Naomi Osaka", "Emma Raducanu", "Carlos Alcaraz", "Coco Gauff",
        # Historical Figures (Additional)
        "Genghis Khan", "Attila the Hun", "Charlemagne", "Saladin", "Richard the Lionheart",
        "Queen Victoria", "Catherine the Great", "Peter the Great", "Ivan the Terrible", "Otto von Bismarck",
    
    # ═══ FOOD & LIFESTYLE ═══
    "Cuisine", "Coffee", "Wine", "Beer", "Chocolate",
    "Agriculture", "Cooking", "Restaurant",
    "Fashion", "Clothing", "Jewelry",
    # Previous Expansion
        "Tea", "Soda", "Juice", "Cocktail", "Whiskey", "Vodka",
        "Baking", "Grilling", "Barbecue", "Fast food", "Street food", "Fine dining",
        "Vegetarianism", "Veganism", "Pescatarianism", "Keto diet", "Paleo diet", "Mediterranean diet",
        "Gardening", "Horticulture", "Farming", "Permaculture", "Homesteading",
        "Interior design", "Furniture", "Decor", "Minimalism", "Feng shui",
        "Makeup", "Skincare", "Haircare", "Perfume", "Tattoo", "Piercing",
        "Sneakers", "Streetwear", "Luxury goods", "Watches", "Handbags",
        "Travel", "Tourism", "Backpacking", "Camping", "Hiking", "Trekking",
        "Hotel", "Resort", "Airbnb", "Cruise", "Aviation",
        "Photography", "Videography", "Blogging", "Vlogging", "Podcasting",
        "DIY", "Crafting", "Knitting", "Sewing", "Woodworking", "Metalworking",
        # ═══ NEW ADDITIONS (50+) ═══
        # Food & Beverages
        "Espresso", "Latte", "Cappuccino", "Cold brew", "Matcha",
        "Craft beer", "IPA", "Lager", "Stout", "Champagne", "Prosecco",
        "Tequila", "Rum", "Gin", "Bourbon", "Sake", "Mezcal",
        "Sushi", "Ramen", "Pizza", "Tacos", "Burgers", "Pasta", "Curry",
        "Dim sum", "Pho", "Paella", "Tapas", "Brunch", "Food truck",
        # Fashion & Style
        "Haute couture", "Ready-to-wear", "Sustainable fashion", "Vintage clothing", "Thrift shopping",
        "Athleisure", "Workwear", "Denim", "Leather goods", "Accessories",
        "Eyewear", "Sunglasses", "Hats", "Scarves", "Belts",
        # Home & Living
        "Smart home", "Home automation", "Tiny house", "Van life", "Sustainable living",
        "Zero waste", "Composting", "Upcycling", "Thrift store", "Flea market",
        "Antiques", "Mid-century modern", "Scandinavian design", "Industrial design", "Bohemian style",
        # Hobbies & Leisure
        "Bird watching", "Stargazing", "Geocaching", "Metal detecting", "Fishing",
        "Hunting", "Foraging", "Mushroom hunting", "Rock collecting", "Coin collecting",
        "Stamp collecting", "Model building", "Train spotting", "Plane spotting",
        "Book club", "Wine tasting", "Cheese tasting", "Cigar", "Pipe smoking",
        # Wellness & Self-care
        "Spa", "Massage therapy", "Aromatherapy", "Essential oils", "Candles",
        "Journaling", "Bullet journal", "Gratitude practice", "Digital detox", "Slow living",
        "Hygge", "Lagom", "Wabi-sabi", "Ikigai", "Kaizen", "Mindset", "Personal development", "Self-improvement", "Motivation", "Productivity"
    
    # ═══ HEALTH & MEDICINE ═══
    "Medicine", "Surgery", "Vaccine", "Antibiotic",
    "Disease", "Cancer", "Diabetes", "Mental health",
    "Human body", "Heart", "Brain", "DNA",
    # Previous Expansion
        "Public health", "Epidemiology", "Pandemic", "Virus", "Bacteria", "Fungus", "Parasite",
        "Nutrition", "Vitamin", "Mineral", "Supplement", "Diet", "Obesity",
        "Fitness", "Exercise", "Gym", "Workout", "Yoga", "Pilates", "Meditation", "Mindfulness",
        "Sleep", "Insomnia", "Stress", "Anxiety", "Depression", "Bipolar disorder", "Schizophrenia",
        "Therapy", "Psychiatry", "Psychology", "Counseling", "Rehabilitation",
        "Pharmacy", "Pharmacology", "Drug", "Medication", "Painkiller", "Anesthesia",
        "Doctor", "Nurse", "Hospital", "Clinic", "Ambulance", "Emergency room",
        "Dentistry", "Optometry", "Dermatology", "Cardiology", "Neurology", "Oncology",
        "Pediatrics", "Geriatrics", "Sports medicine", "Physical therapy",
        "Pregnancy", "Childbirth", "Reproductive health", "Sexual health",
        "Aging", "Longevity", "Biohacking", "Genetics", "Stem cell",
        # ═══ NEW ADDITIONS (50+) ═══
        # Medical Specialties
        "Radiology", "Orthopedics", "Gastroenterology", "Pulmonology", "Nephrology",
        "Endocrinology", "Rheumatology", "Hematology", "Urology", "Gynecology",
        "Obstetrics", "Neonatology", "Pathology", "Anesthesiology", "Palliative care",
        # Diseases & Conditions
        "Heart disease", "Stroke", "Alzheimer's disease", "Parkinson's disease", "Multiple sclerosis",
        "Epilepsy", "Asthma", "COPD", "Arthritis", "Osteoporosis",
        "HIV/AIDS", "Hepatitis", "Tuberculosis", "Malaria", "Influenza", "COVID-19",
        "Autoimmune disease", "Lupus", "Crohn's disease", "Celiac disease", "Fibromyalgia",
        # Mental Health
        "ADHD", "Autism spectrum disorder", "PTSD", "OCD", "Eating disorder",
        "Anorexia nervosa", "Bulimia", "Addiction", "Substance abuse", "Alcoholism",
        "Borderline personality disorder", "Narcissistic personality disorder", "Dissociative disorder",
        # Treatments & Procedures
        "Chemotherapy", "Radiation therapy", "Immunotherapy", "Gene therapy", "CAR-T therapy",
        "Organ transplant", "Dialysis", "MRI", "CT scan", "X-ray", "Ultrasound",
        "Endoscopy", "Laparoscopy", "Biopsy", "Blood transfusion", "Bone marrow transplant",
        # Wellness & Prevention
        "Preventive medicine", "Screening", "Health insurance", "Telemedicine", "Telehealth",
        "Holistic medicine", "Alternative medicine", "Acupuncture", "Chiropractic", "Naturopathy",
        "Homeopathy", "Ayurveda", "Traditional Chinese medicine", "Herbal medicine",
        # Body Systems & Functions
        "Immune system", "Nervous system", "Digestive system", "Respiratory system", "Circulatory system",
        "Musculoskeletal system", "Endocrine system", "Lymphatic system", "Metabolism", "Hormones",
]


# ═══════════════════════════════════════════════════════════════════════════════
# STANDARD BFS SCRAPER (default mode)
# ═══════════════════════════════════════════════════════════════════════════════

def scrape_cosmos(target_count=TARGET_ARTICLES, seed_topics=None):
    """
    Breadth-first recursive scraper that builds a knowledge cosmos.
    
    Strategy:
    1. Start with diverse seed topics
    2. For each page, collect links and add to queue
    3. Continue until target reached
    4. Checkpoint frequently to avoid losing progress
    """
    
    if seed_topics is None:
        seed_topics = SEED_TOPICS
    
    print("=" * 70)
    print("COSMOS SCRAPER")
    print("=" * 70)
    print(f"Target: {target_count:,} articles")
    print(f"Seeds: {len(seed_topics)} diverse topics")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}") #show start time
    print("=" * 70)
    
    # Data structures
    articles = []
    visited = set()  # Track visited titles to avoid duplicates
    queue = deque()  # BFS queue of titles to visit
    
    # Initialize queue with seed topics
    for topic in seed_topics:
        queue.append(topic)
    
    # Also add some random starting points for diversity
    random.shuffle(list(queue))
    
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    
    # Check for existing checkpoint
    checkpoint_path = os.path.join("data", "scrape_checkpoint.json")
    if os.path.exists(checkpoint_path):
        print("\n📂 Found checkpoint, resuming...")
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)
            articles = checkpoint.get("articles", [])
            visited = set(checkpoint.get("visited", []))
            queue = deque(checkpoint.get("queue", list(queue)))
        print(f"   Resumed with {len(articles):,} articles, {len(queue):,} in queue")
    
    # Stats
    start_time = time.time()
    errors = 0
    
    try:
        while len(articles) < target_count and queue:
            title = queue.popleft()
            
            # Skip if already visited
            if title in visited:
                continue
            
            visited.add(title)
            
            # Progress display
            progress = len(articles) / target_count * 100
            elapsed = time.time() - start_time
            rate = len(articles) / elapsed if elapsed > 0 else 0
            eta = (target_count - len(articles)) / rate / 60 if rate > 0 else 0
            
            print(f"\r[{progress:5.1f}%] {len(articles):,}/{target_count:,} | "
                  f"Queue: {len(queue):,} | "
                  f"Rate: {rate:.1f}/s | "
                  f"ETA: {eta:.0f}m | "
                  f"Fetching: {title[:40]}...", end="", flush=True)
            
            # Fetch the page
            for attempt in range(MAX_RETRIES):
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    
                    primary_seed = seed_topics[0] if seed_topics and len(seed_topics) == 1 else "Multi-Seed"
                    # Store article data
                    articles.append({
                        "title": page.title,
                        "summary": page.summary[:SUMMARY_LENGTH],
                        "url": page.url,
                        "seed": primary_seed,  
                        "categories": page.categories[:10] if hasattr(page, 'categories') else [],
                    })
                    
                    # Add links to queue (randomize to get diverse coverage)
                    new_links = page.links[:MAX_LINKS_PER_PAGE]
                    random.shuffle(new_links)
                    for link in new_links:
                        if link not in visited:
                            queue.append(link)
                    
                    break  # Success, exit retry loop
                    
                except wikipedia.exceptions.DisambiguationError as e:
                    # Add disambiguation options to queue
                    for option in e.options[:5]:
                        if option not in visited:
                            queue.append(option)
                    break
                    
                except wikipedia.exceptions.PageError:
                    break  # Page doesn't exist, skip
                    
                except Exception as e:
                    errors += 1
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(1)  # Wait before retry
                    continue
            
            # Rate limiting
            time.sleep(RATE_LIMIT_DELAY)
            
            # Checkpoint save
            if len(articles) % CHECKPOINT_INTERVAL == 0 and len(articles) > 0:
                save_checkpoint(articles, visited, queue, checkpoint_path)
                print(f"\n   💾 Checkpoint saved at {len(articles):,} articles")
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted! Saving progress...")
    
    # Final save
    finalize_scrape(articles, start_time, errors, checkpoint_path, seed_topics)
    return articles


def save_checkpoint(articles, visited, queue, path):
    """Save scraping progress for resume capability."""
    checkpoint = {
        "articles": articles,
        "visited": list(visited),
        "queue": list(queue)[:10000],  # Limit queue size in checkpoint
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f)


def finalize_scrape(articles, start_time, errors, checkpoint_path, seed_topics):
    """Save final results and clean up."""
    print(f"\n\n{'=' * 70}")
    print("✅ SCRAPING COMPLETE!")
    print(f"{'=' * 70}")
    print(f"Total articles: {len(articles):,}")
    print(f"Total time: {(time.time() - start_time) / 60:.1f} minutes")
    print(f"Errors encountered: {errors}")
    
    # Save final output
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "articles.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"Saved to: {output_path}")
    
    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    
    # Save metadata
    metadata = {
        "total_articles": len(articles),
        "scrape_date": datetime.now().isoformat(),
        "seed_topics": seed_topics,
        "unique_titles": len(set(a["title"] for a in articles)),
    }
    with open(os.path.join("data", "scrape_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# COSMOS MODE - Round-robin multi-seed for maximum diversity
# ═══════════════════════════════════════════════════════════════════════════════

def scrape_cosmos_mode(articles_per_seed=200, seeds=None, rate_delay=0.15):
    """
    Round-robin scraper that ensures even coverage across ALL seed topics.
    
    Instead of BFS from a single queue (which can get dominated by one topic),
    this maintains separate queues per seed and cycles through them evenly.
    
    Args:
        articles_per_seed: How many articles to collect per seed topic
        seeds: List of seed topics (defaults to COSMOS_SEEDS)
        rate_delay: Seconds between requests (faster than default)
    """
    
    if seeds is None:
        seeds = COSMOS_SEEDS
        
    target_total = len(seeds) * articles_per_seed
    
    print("=" * 70)
    print("🌌 COSMOS MODE - Full Universe Coverage")
    print("=" * 70)
    print(f"Seeds: {len(seeds)} topics")
    print(f"Articles per seed: {articles_per_seed}")
    print(f"Target total: {target_total:,} articles")
    print(f"Rate delay: {rate_delay}s")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Data structures - separate queue per seed
    articles = []
    visited = set()
    seed_queues = {seed: deque([seed]) for seed in seeds}
    seed_counts = {seed: 0 for seed in seeds}
    
    os.makedirs("data", exist_ok=True)
    checkpoint_path = os.path.join("data", "scrape_cosmos_checkpoint.json")
    
    # Resume from checkpoint if exists
    if os.path.exists(checkpoint_path):
        print("\n📂 Found cosmos checkpoint, resuming...")
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            cp = json.load(f)
            articles = cp.get("articles", [])
            visited = set(cp.get("visited", []))
            seed_counts = cp.get("seed_counts", seed_counts)
            seed_queues = {k: deque(v) for k, v in cp.get("seed_queues", {}).items()}
        print(f"   Resumed with {len(articles):,} articles")
    
    start_time = time.time()
    errors = 0
    
    try:
        while len(articles) < target_total:
            # Find seeds that still need articles and have items in queue
            active_seeds = [
                s for s in seeds 
                if seed_counts.get(s, 0) < articles_per_seed and seed_queues.get(s)
            ]
            
            if not active_seeds:
                print("\n✓ All seeds exhausted!")
                break
            
            # Pick seed with fewest articles (balance coverage)
            seed = min(active_seeds, key=lambda s: seed_counts.get(s, 0))
            
            # Get next unvisited title from this seed's queue
            title = None
            while seed_queues[seed]:
                candidate = seed_queues[seed].popleft()
                if candidate not in visited:
                    title = candidate
                    visited.add(title)
                    break
                    
            if title is None:
                continue
            
            # Progress display
            pct = len(articles) / target_total * 100
            elapsed = time.time() - start_time
            rate = len(articles) / elapsed if elapsed > 0 else 0
            eta = (target_total - len(articles)) / rate / 60 if rate > 0 else 0
            done_seeds = sum(1 for s in seeds if seed_counts.get(s, 0) >= articles_per_seed)
            
            print(f"\r[{pct:5.1f}%] {len(articles):,}/{target_total:,} | "
                  f"Seeds: {done_seeds}/{len(seeds)} | "
                  f"Rate: {rate:.1f}/s | "
                  f"ETA: {eta:.0f}m | "
                  f"[{seed[:15]}] {title[:30]}...", end="", flush=True)
            
            # Fetch page
            try:
                page = wikipedia.page(title, auto_suggest=False)
                
                articles.append({
                    "title": page.title,
                    "summary": page.summary[:SUMMARY_LENGTH],
                    "seed": seed,
                    "url": page.url,
                })
                
                seed_counts[seed] = seed_counts.get(seed, 0) + 1
                
                # Add links to THIS seed's queue
                links = page.links[:30]
                random.shuffle(links)
                for link in links:
                    if link not in visited:
                        seed_queues[seed].append(link)
                        
            except wikipedia.exceptions.DisambiguationError as e:
                for opt in e.options[:3]:
                    if opt not in visited:
                        seed_queues[seed].append(opt)
                        
            except (wikipedia.exceptions.PageError, Exception) as e:
                errors += 1
            
            # Rate limiting
            time.sleep(rate_delay)
            
            # Checkpoint
            if len(articles) % CHECKPOINT_INTERVAL == 0 and len(articles) > 0:
                save_cosmos_checkpoint(articles, visited, seed_queues, seed_counts, checkpoint_path)
                print(f"\n   💾 Checkpoint: {len(articles):,} articles, {done_seeds}/{len(seeds)} seeds done")
                
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted! Saving progress...")
    
    # Final save
    finalize_cosmos_scrape(articles, seed_counts, start_time, errors, checkpoint_path, seeds)
    return articles


def save_cosmos_checkpoint(articles, visited, seed_queues, seed_counts, path):
    """Save cosmos mode progress."""
    checkpoint = {
        "articles": articles,
        "visited": list(visited),
        "seed_queues": {k: list(v)[:500] for k, v in seed_queues.items()},
        "seed_counts": seed_counts,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f)


def finalize_cosmos_scrape(articles, seed_counts, start_time, errors, checkpoint_path, seeds):
    """Save final cosmos results."""
    print(f"\n\n{'=' * 70}")
    print("✅ COSMOS SCRAPING COMPLETE!")
    print(f"{'=' * 70}")
    print(f"Total articles: {len(articles):,}")
    print(f"Seeds covered: {len([s for s in seed_counts if seed_counts[s] > 0])}/{len(seeds)}")
    print(f"Total time: {(time.time() - start_time) / 60:.1f} minutes")
    print(f"Errors: {errors}")
    
    # Save
    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "articles.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    print(f"Saved to: {output_path}")
    
    # Coverage stats
    print(f"\n📊 Top seeds by coverage:")
    for seed, count in sorted(seed_counts.items(), key=lambda x: -x[1])[:15]:
        bar = "█" * (count // 10)
        print(f"   {seed[:28]:<28} {count:>4} {bar}")
    
    remaining = len([s for s in seed_counts if seed_counts[s] > 0]) - 15
    if remaining > 0:
        print(f"   ... and {remaining} more seeds")
    
    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    
    # Metadata
    metadata = {
        "total_articles": len(articles),
        "mode": "cosmos",
        "scrape_date": datetime.now().isoformat(),
        "seeds_used": len(seeds),
        "seed_counts": seed_counts,
    }
    with open(os.path.join("data", "scrape_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# QUICK SCRAPE
# ═══════════════════════════════════════════════════════════════════════════════

def quick_scrape(target=500, seed="Artificial Intelligence"):
    """Quick scrape for testing - single seed, fewer articles."""
    print(f"🚀 Quick scrape: {target} articles from '{seed}'")
    return scrape_cosmos(target_count=target, seed_topics=[seed])

def find_seed_by_name(seed_name, seed_list):
    """
    Find a seed's index by name (case-insensitive).
    Returns (index, exact_name) or (None, None) if not found.
    """
    seed_lower = seed_name.lower().strip()
    
    # First try exact match
    for i, seed in enumerate(seed_list):
        if seed.lower() == seed_lower:
            return i, seed
    
    # Then try partial match
    for i, seed in enumerate(seed_list):
        if seed_lower in seed.lower():
            return i, seed
    
    return None, None


def list_seeds_with_indices(seed_list, start=0, end=None):
    """Print seeds with their current indices."""
    if end is None:
        end = len(seed_list)
    
    print(f"\n{'IDX':<6} {'SEED TOPIC'}")
    print("-" * 60)
    for i in range(start, min(end, len(seed_list))):
        print(f"{i:<6} {seed_list[i]}")
    print("-" * 60)
    print(f"Showing {end - start} of {len(seed_list)} total seeds\n")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import sys
    
    parser = argparse.ArgumentParser(
        description="Cosmos Scraper - Build your knowledge universe",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scraper.py --quick                    # Test: 500 articles from AI
  python scraper.py --seed Batman -t 1000      # 1000 articles from Batman
  python scraper.py --cosmos                   # Full: all seeds × 200
  python scraper.py --cosmos --per-seed 100    # Lighter: all seeds × 100

Incremental scraping (NAME-BASED - SAFE after seed list changes):
  python scraper.py --cosmos --start-from "Computer science"
  python scraper.py --cosmos --start-from "History" --end-at "Ottoman Empire"
  python scraper.py --seed Cooking -t 500 --append

Utilities:
  python scraper.py --list-seeds               # Show all seeds with indices
  python scraper.py --find-seed "quantum"      # Find seeds matching "quantum"

Legacy (INDEX-BASED - may break after seed list changes):
  python scraper.py --cosmos --skip 50         # Skip first 50 seeds
        """
    )
    
    # Basic options
    parser.add_argument("--target", "-t", type=int, default=TARGET_ARTICLES,
                        help=f"Target articles for default mode (default: {TARGET_ARTICLES})")
    parser.add_argument("--quick", "-q", action="store_true",
                        help="Quick test: 500 articles from AI topic")
    parser.add_argument("--seed", "-s", type=str, default=None,
                        help="Single seed topic for deep dive")
    
    # Cosmos mode options
    parser.add_argument("--cosmos", "-c", action="store_true",
                        help="Cosmos mode: round-robin all seeds for max diversity")
    parser.add_argument("--per-seed", "-n", type=int, default=200,
                        help="Articles per seed in cosmos mode (default: 200)")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Limit number of seeds to process")
    parser.add_argument("--fast", "-f", action="store_true",
                        help="Faster rate limit (0.15s vs 0.3s)")
    
    # Incremental scraping - NAME-BASED (NEW!)
    parser.add_argument("--start-from", type=str, default=None,
                        help="Start from this seed topic by NAME (safe after list changes)")
    parser.add_argument("--end-at", type=str, default=None,
                        help="Stop after this seed topic by NAME")
    
    # Incremental scraping - INDEX-BASED (legacy)
    parser.add_argument("--skip", type=int, default=0,
                        help="[LEGACY] Skip first N seeds by index (may break after list changes)")
    parser.add_argument("--append", "-a", action="store_true",
                        help="Append to existing articles.json instead of overwriting")
    
    # Utilities (NEW!)
    parser.add_argument("--list-seeds", action="store_true",
                        help="List all seeds with current indices and exit")
    parser.add_argument("--find-seed", type=str, default=None,
                        help="Find a seed by name and show its index")
    
    args = parser.parse_args()
    
    # ═══════════════════════════════════════════════════════════════════════════
    # UTILITY COMMANDS
    # ═══════════════════════════════════════════════════════════════════════════
    
    if args.list_seeds:
        print("=" * 60)
        print("COSMOS SEEDS - Current Index Map")
        print("=" * 60)
        list_seeds_with_indices(COSMOS_SEEDS)
        sys.exit(0)
    
    if args.find_seed:
        idx, name = find_seed_by_name(args.find_seed, COSMOS_SEEDS)
        if idx is not None:
            print(f"✅ Found: '{name}' at index {idx}")
            print(f"   Use: python scraper.py --cosmos --skip {idx}")
            print(f"   Or:  python scraper.py --cosmos --start-from \"{name}\"")
        else:
            print(f"❌ No seed found matching '{args.find_seed}'")
            print("   Use --list-seeds to see all available seeds")
        sys.exit(0)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # NAME-TO-INDEX CONVERSION (the key fix!)
    # ═══════════════════════════════════════════════════════════════════════════
    
    if args.start_from:
        idx, name = find_seed_by_name(args.start_from, COSMOS_SEEDS)
        if idx is None:
            print(f"❌ Seed '{args.start_from}' not found!")
            print("   Use --list-seeds to see all available seeds")
            sys.exit(1)
        
        print(f"📍 Starting from: '{name}' (index {idx})")
        args.skip = idx  # Convert name to skip value
    
    if args.end_at:
        end_idx, end_name = find_seed_by_name(args.end_at, COSMOS_SEEDS)
        if end_idx is None:
            print(f"❌ Seed '{args.end_at}' not found!")
            sys.exit(1)
        
        print(f"🏁 Ending at: '{end_name}' (index {end_idx})")
        start = args.skip if args.skip else 0
        args.seeds = end_idx - start + 1
    # ═══════════════════════════════════════════════════════════════════════════
    # AUTO-CLEAR STALE CHECKPOINTS
    # When using --append or --seed, clear old checkpoints to avoid confusion
    # ═══════════════════════════════════════════════════════════════════════════
    
    checkpoint_files = [
        os.path.join("data", "scrape_checkpoint.json"),
        os.path.join("data", "scrape_cosmos_checkpoint.json"),
    ]
    
    # Clear checkpoints if: using --append, or starting a new --seed run
    should_clear_checkpoints = args.append or args.seed
    
    if should_clear_checkpoints:
        for cp_file in checkpoint_files:
            if os.path.exists(cp_file):
                os.remove(cp_file)
                print(f"🧹 Cleared stale checkpoint: {cp_file}")
    
    # Handle --append: load existing articles first
    existing_articles = []
    existing_titles = set()
    if args.append:
        articles_path = os.path.join("data", "articles.json")
        if os.path.exists(articles_path):
            with open(articles_path, "r", encoding="utf-8") as f:
                existing_articles = json.load(f)
                existing_titles = set(a["title"] for a in existing_articles)
            print(f"📂 Append mode: loaded {len(existing_articles):,} existing articles")
        else:
            print("⚠️  No existing articles.json found, starting fresh")
    
    if args.quick:
        quick_scrape()
    elif args.cosmos:
        # Cosmos mode with optional skip
        all_seeds = COSMOS_SEEDS[args.skip:args.seeds] if args.seeds else COSMOS_SEEDS[args.skip:]
        
        if args.skip > 0:
            print(f"⏭️  Skipping first {args.skip} seeds, starting from: {all_seeds[0]}")
        
        new_articles = scrape_cosmos_mode(
            articles_per_seed=args.per_seed,
            seeds=all_seeds,
            rate_delay=0.15
        )
        
        # Merge if append mode
        if args.append and existing_articles:
            # Deduplicate by title
            new_unique = [a for a in new_articles if a["title"] not in existing_titles]
            combined = existing_articles + new_unique
            
            print(f"\n🔗 Merging: {len(existing_articles):,} old + {len(new_unique):,} new = {len(combined):,} total")
            
            output_path = os.path.join("data", "articles.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(combined, f, indent=2, ensure_ascii=False)
            print(f"✅ Saved merged dataset to {output_path}")
            
    elif args.seed:
        # Single seed deep dive
        new_articles = scrape_cosmos(target_count=args.target, seed_topics=[args.seed])
        
        # Merge if append mode
        if args.append and existing_articles:
            new_unique = [a for a in new_articles if a["title"] not in existing_titles]
            combined = existing_articles + new_unique
            
            print(f"\n🔗 Merging: {len(existing_articles):,} old + {len(new_unique):,} new = {len(combined):,} total")
            
            output_path = os.path.join("data", "articles.json")
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(combined, f, indent=2, ensure_ascii=False)
            print(f"✅ Saved merged dataset to {output_path}")
    else:
        # Default BFS mode
        scrape_cosmos(target_count=args.target)