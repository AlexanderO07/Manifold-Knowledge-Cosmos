import json
import numpy as np
import umap
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import StandardScaler
import re

# ==========================================
# 1. THE CATEGORY MAP
# ==========================================
CATEGORY_MAP = {
    "SCIENCES": [
        "Physics", "Quantum mechanics", "General relativity", "Thermodynamics",
        "Chemistry", "Organic chemistry", "Biochemistry",
        "Biology", "Evolution", "Genetics", "Cell biology", "Neuroscience",
        "Mathematics", "Calculus", "Statistics", "Number theory",
        "Astronomy", "Black hole", "Galaxy", "Solar System",
        "Geology", "Plate tectonics", "Volcano",
        "Particle physics", "String theory", "Dark matter", "Dark energy", "Antimatter",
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
        "Superconductivity", "Superfluidity", "Plasma physics", "Laser physics", "Photonics",
        "Spintronics", "Quantum entanglement", "Quantum computing", "Wave function", "Heisenberg uncertainty principle",
        "Schrödinger equation", "Fermi paradox", "Multiverse", "Wormhole", "Event horizon",
        "Hawking radiation", "Neutron star", "Pulsar", "Quasar", "Exoplanet",
        "Electrochemistry", "Polymer chemistry", "Computational chemistry", "Green chemistry", "Spectroscopy",
        "Chromatography", "Mass spectrometry", "Catalysis", "Redox reaction", "Stoichiometry",
        "Stereochemistry", "Thermochemistry", "Photochemistry", "Coordination chemistry", "Supramolecular chemistry",
        "Epigenetics", "Proteomics", "Genomics", "Bioinformatics", "Systems biology",
        "Developmental biology", "Structural biology", "Marine biology", "Entomology", "Ornithology",
        "Herpetology", "Primatology", "Ethology", "Evolutionary biology", "Synthetic biology",
        "Astrobiology", "Chronobiology", "Biomechanics", "Biophysics", "Biostatistics",
        "Seismology", "Volcanology", "Geomorphology", "Hydrology", "Limnology",
        "Sedimentology", "Stratigraphy", "Geochemistry", "Geophysics", "Planetary science",
        "Heliophysics", "Stellar evolution", "Nebula", "Supernova", "Cosmic microwave background",
        "Linear algebra", "Differential equations", "Probability theory", "Combinatorics", "Graph theory",
        "Information theory", "Category theory", "Algebraic geometry", "Numerical analysis", "Mathematical analysis"
    ],
    "TECHNOLOGY": [
        "Computer science", "Algorithm", "Data structure", "Programming language",
        "Artificial intelligence", "Machine learning", "Neural network", "Deep learning",
        "Internet", "World Wide Web", "Social media", "Cryptocurrency", "Blockchain",
        "Robotics", "Automation", "Space exploration", "NASA", "SpaceX",
        "Smartphone", "Personal computer", "Video games", "Youtube",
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
        "Large language model", "GPT", "Transformer", "Natural language processing", "Computer vision",
        "Generative AI", "Diffusion model", "Reinforcement learning", "Supervised learning", "Unsupervised learning",
        "ChatGPT", "Claude AI", "Anthropic", "OpenAI", "DeepMind", "Midjourney", "Stable Diffusion", "DALL-E",
        "Prompt engineering", "AI alignment", "Artificial general intelligence", "Edge computing",
        "TypeScript", "Kotlin", "Swift", "React", "Angular", "Vue.js", "Node.js", "Docker",
        "Kubernetes", "Microservices", "API", "REST API", "GraphQL", "Serverless computing",
        "DevOps", "CI/CD", "Agile methodology", "Scrum", "Version control", "Git",
        "GPU", "NVIDIA", "AMD", "Intel", "Apple Silicon", "ARM processor", "RISC-V",
        "Solid state drive", "RAM", "Motherboard", "Server", "Data center", "Fiber optic",
        "WiFi", "Bluetooth", "NFC", "USB-C", "Thunderbolt",
        "Brain-computer interface", "Neuralink", "Smart home", "Wearable technology", "Smartwatch",
        "Fitness tracker", "Digital twin", "Low-code platform", "No-code platform", "Robotic process automation",
        "Computer-aided design", "CAD software", "3D modeling", "Simulation software",
        "Encryption", "Firewall", "VPN", "Zero trust security", "Penetration testing",
        "Ransomware", "Phishing", "Two-factor authentication", "Biometric authentication", "Password manager"
    ],
    "HISTORY": [
        "Ancient Egypt", "Ancient Greece", "Roman Empire", "Byzantine Empire",
        "Middle Ages", "Renaissance", "Industrial Revolution",
        "World War I", "World War II", "Cold War",
        "French Revolution", "American Revolution", "Russian Revolution",
        "Ancient China", "Mongol Empire", "Ottoman Empire",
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
        "Indus Valley Civilization", "Phoenicia", "Carthage", "Nubia", "Aksumite Empire",
        "Han Dynasty", "Tang Dynasty", "Song Dynasty", "Maurya Empire", "Gupta Empire",
        "Khmer Empire", "Srivijaya", "Majapahit", "Kingdom of Kush", "Ancient Persia",
        "Carolingian Empire", "Holy Roman Empire", "Hanseatic League", "Knights Templar", "Inquisition",
        "Reconquista", "Mughal Empire", "Safavid Empire", "Tokugawa shogunate", "Edo period",
        "Portuguese Empire", "Dutch Empire", "French colonial empire", "Thirty Years War", "War of the Roses",
        "Napoleonic Wars", "Congress of Vienna", "Scramble for Africa", "Opium Wars", "Boxer Rebellion",
        "Russo-Japanese War", "Armenian Genocide", "Treaty of Versailles", "Weimar Republic", "Spanish Civil War",
        "D-Day", "Battle of Stalingrad", "Pearl Harbor", "Manhattan Project", "Nuremberg trials",
        "Marshall Plan", "Korean War", "Vietnam War", "Cuban Missile Crisis", "Bay of Pigs invasion",
        "Prague Spring", "Iranian Revolution", "Gulf War", "Yugoslav Wars", "Rwandan genocide",
        "September 11 attacks", "War on Terror", "Iraq War", "Afghanistan War", "Arab Spring",
        "Enlightenment", "Age of Reason", "Gilded Age", "Progressive Era", "Roaring Twenties",
        "New Deal", "Decolonization", "Pan-Africanism", "Zionism", "Iron Curtain"
    ],
    "GEOGRAPHY": [
        "Climate change", "Global warming", "Ecology", "Biodiversity",
        "Ocean", "Amazon rainforest", "Sahara", "Antarctica",
        "Mountain", "River", "Island", "Desert",
        "Africa", "Asia", "Europe", "North America", "South America", "Australia",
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
        "New York City", "Los Angeles", "Chicago", "London", "Paris", "Tokyo", "Beijing",
        "Shanghai", "Mumbai", "Delhi", "Singapore", "Hong Kong", "Seoul", "Sydney",
        "Toronto", "Dubai", "Amsterdam", "Berlin", "Moscow", "São Paulo", "Buenos Aires",
        "Mariana Trench", "Dead Sea", "Victoria Falls", "Niagara Falls", "Angel Falls",
        "Mount Kilimanjaro", "Mount Fuji", "Matterhorn", "Great Rift Valley", "Congo Basin",
        "Gobi Desert", "Kalahari Desert", "Atacama Desert", "Mojave Desert", "Arabian Desert",
        "Danube River", "Rhine River", "Mekong River", "Zambezi River", "Colorado River",
        "Siberia", "Patagonia", "Scandinavia", "Balkans", "Caucasus", "Central Asia",
        "Southeast Asia", "Middle East", "Horn of Africa", "Sahel", "Maghreb",
        "Caribbean", "Polynesia", "Melanesia", "Micronesia", "Oceania",
        "Pakistan", "Bangladesh", "Vietnam", "Thailand", "Philippines", "Malaysia",
        "Argentina", "Colombia", "Peru", "Chile", "Venezuela", "Ecuador",
        "Kenya", "Ethiopia", "Tanzania", "Morocco", "Algeria", "Ghana",
        "Poland", "Ukraine", "Sweden", "Norway", "Finland", "Denmark", "Netherlands",
        "Wetland", "Estuary", "Delta", "Coral reef", "Mangrove", "Permafrost",
        "Karst topography", "Atoll", "Archipelago", "Peninsula", "Isthmus", "Strait"
    ],
    "ARTS": [
        "Art", "Painting", "Sculpture", "Architecture",
        "Music", "Classical music", "Rock music", "Hip hop", "Jazz",
        "Literature", "Poetry", "Novel", "Theatre",
        "Cinema", "Film director", "Animation", "Documentary film",
        "Photography", "Dance", "Opera",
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
        "Minimalism", "Post-impressionism", "Fauvism", "Dadaism", "Art Nouveau",
        "Art Deco", "Bauhaus", "Constructivism", "Futurism", "Neo-expressionism",
        "Realism", "Naturalism", "Romanticism", "Neoclassicism", "Rococo",
        "Watercolor", "Acrylic painting", "Oil painting", "Fresco", "Mosaic",
        "Printmaking", "Lithography", "Etching", "Woodcut", "Screen printing",
        "Collage", "Mixed media", "Installation art", "Performance art", "Land art",
        "Street art", "Graffiti", "Mural", "Digital art", "Pixel art", "Generative art",
        "Indie music", "Alternative rock", "Grunge", "Post-punk", "Shoegaze",
        "Ambient music", "Chillwave", "Lo-fi", "Trap music", "Drill music",
        "K-pop", "J-pop", "Afrobeats", "Latin music", "Bossa nova", "Salsa",
        "Gospel music", "Gregorian chant", "World music", "Experimental music",
        "Modernist literature", "Postmodern literature", "Magical realism", "Beat generation", "Harlem Renaissance",
        "Gothic fiction", "Noir fiction", "Dystopian fiction", "Young adult fiction", "Memoir",
        "Graphic memoir", "Flash fiction", "Prose poetry", "Free verse", "Narrative poetry",
        "Improv comedy", "Stand-up comedy", "Sketch comedy", "Mime", "Puppetry",
        "Circus arts", "Burlesque", "Cabaret", "Vaudeville", "Commedia dell'arte",
        "Method acting", "Stanislavski system", "Broadway", "West End theatre", "Off-Broadway"
    ],
    "ENTERTAINMENT": [
        "Marvel Cinematic Universe", "DC Extended Universe", 
        "Star Wars", "Star Trek", "Doctor Who",
        "Harry Potter", "The Lord of the Rings", "Game of Thrones",
        "Batman", "Spider-Man", "Superman", "X-Men",
        "Disney", "Pixar", "Studio Ghibli", "Nintendo", "PlayStation",
        "Pokemon", "Mario", "The Legend of Zelda",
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
        "Disney Plus", "Apple TV Plus", "Paramount Plus", "Peacock", "Max",
        "Crunchyroll", "Funimation", "Spotify", "Apple Music", "Audible",
        "Squid Game", "Wednesday", "The Mandalorian", "House of the Dragon", "The Last of Us",
        "Yellowstone", "Ted Lasso", "Succession", "The Crown", "Bridgerton",
        "Peaky Blinders", "Money Heist", "Dark", "Black Mirror", "The Boys",
        "Arcane", "One Piece live action", "Cobra Kai", "Ozark", "Better Call Saul",
        "Oppenheimer", "Barbie", "Top Gun Maverick", "Everything Everywhere All at Once", "Dune",
        "John Wick", "Fast and Furious", "Mission Impossible", "Transformers", "Godzilla",
        "King Kong", "Pacific Rim", "Blade Runner", "Mad Max", "The Hunger Games",
        "Twilight", "Divergent", "Maze Runner", "Percy Jackson", "Narnia",
        "Elden Ring", "Hogwarts Legacy", "Baldur's Gate 3", "Cyberpunk 2077", "Red Dead Redemption",
        "God of War", "Horizon Zero Dawn", "The Witcher", "Assassin's Creed", "Far Cry",
        "Resident Evil", "Silent Hill", "Dark Souls", "Halo", "Destiny",
        "Apex Legends", "Valorant", "Genshin Impact", "Animal Crossing", "Stardew Valley",
        "Among Us", "Fall Guys", "Rocket League", "FIFA", "Madden NFL", "NBA 2K",
        "Dragon Ball", "Naruto", "One Piece", "Attack on Titan", "Demon Slayer",
        "My Hero Academia", "Jujutsu Kaisen", "Death Note", "Fullmetal Alchemist", "Hunter x Hunter",
        "Spy x Family", "Chainsaw Man", "Bleach", "One Punch Man", "Cowboy Bebop"
    ],
    "SPORTS": [
        "Olympic Games", "FIFA World Cup", "Super Bowl",
        "Football", "Basketball", "Baseball", "Tennis", "Golf",
        "Cricket", "Rugby", "Ice hockey", "Boxing", "Mixed martial arts",
        "Formula One", "Tour de France", "Marathon",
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
        "Brazilian jiu-jitsu", "Kendo", "Fencing", "Sumo wrestling", "Greco-Roman wrestling",
        "Freestyle wrestling", "Sambo", "Capoeira", "Aikido", "Wing Chun",
        "Lacrosse", "Field hockey", "Handball", "Australian rules football", "Gaelic football",
        "Hurling", "Netball", "Softball", "Futsal", "Beach soccer",
        "Archery", "Shooting sports", "Darts", "Bowling", "Billiards", "Snooker",
        "Rock climbing", "Bouldering", "Mountaineering", "Parkour", "Freerunning",
        "Ultramarathon", "Ironman triathlon", "Decathlon", "Heptathlon", "Pentathlon",
        "Kitesurfing", "Windsurfing", "Wakeboarding", "Jet skiing", "Scuba diving",
        "Freediving", "Cliff diving", "Open water swimming", "Paddle boarding", "Rafting",
        "Cross-country skiing", "Alpine skiing", "Freestyle skiing", "Ski jumping", "Nordic combined",
        "Ice climbing", "Snowmobiling", "Dog sled racing", "Ice dancing",
        "Drag racing", "Drifting", "Monster truck", "Motocross", "Supercross",
        "Enduro racing", "Rally Dakar", "Le Mans", "F2", "F3",
        "BASE jumping", "Skydiving", "Bungee jumping", "Wingsuit flying", "Paragliding",
        "Hang gliding", "BMX", "Mountain biking", "Downhill mountain biking",
        "Esports", "Professional gaming", "Twitch streaming", "LAN tournament", "Battle royale"
    ],
    "SOCIETY": [
        "Philosophy", "Ethics", "Logic", "Metaphysics",
        "Psychology", "Sociology", "Anthropology", "Economics",
        "Politics", "Democracy", "Communism", "Capitalism",
        "Religion", "Christianity", "Islam", "Buddhism", "Hinduism",
        "Human rights", "Feminism", "Civil rights movement",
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
        "Phenomenology", "Pragmatism", "Rationalism", "Empiricism", "Skepticism",
        "Determinism", "Compatibilism", "Moral relativism", "Objectivism", "Absurdism",
        "Postmodernism", "Structuralism", "Deconstruction", "Hermeneutics", "Semiotics",
        "Demography", "Criminology", "Geopolitics", "Urban planning", "Social work",
        "Gender studies", "Queer theory", "Critical race theory", "Intersectionality", "Social justice",
        "Cultural studies", "Postcolonialism", "Orientalism", "Subaltern studies",
        "Federalism", "Republicanism", "Theocracy", "Oligarchy", "Plutocracy",
        "Meritocracy", "Technocracy", "Direct democracy", "Representative democracy", "Constitutional monarchy",
        "Electoral system", "Gerrymandering", "Lobbying", "Political action committee", "Think tank",
        "Keynesian economics", "Monetarism", "Supply-side economics", "Cryptocurrency economics", "Gig economy",
        "Startup", "Venture capital", "Private equity", "Stock market", "Bond market",
        "Inflation", "Recession", "Trade deficit", "Fiscal policy", "Monetary policy",
        "Constitutional law", "Criminal law", "Civil law", "International law", "Human rights law",
        "Intellectual property", "Patent", "Copyright", "Trademark", "Contract law",
        "Tort law", "Corporate law", "Environmental law", "Immigration law",
        "Protestantism", "Catholicism", "Orthodox Christianity", "Sunni Islam", "Shia Islam",
        "Sufism", "Zen Buddhism", "Theravada Buddhism", "Mahayana Buddhism", "Jainism",
        "Zoroastrianism", "Bahá'í Faith", "Animism", "Paganism", "Wicca", "New Age"
    ],
    "PEOPLE": [
        "Albert Einstein", "Isaac Newton", "Charles Darwin", "Marie Curie",
        "Leonardo da Vinci", "Michelangelo", "William Shakespeare", "Mozart",
        "Napoleon", "Alexander the Great", "Julius Caesar", "Cleopatra",
        "Abraham Lincoln", "Winston Churchill", "Mahatma Gandhi", "Nelson Mandela",
        "Steve Jobs", "Elon Musk", "Bill Gates", "Mark Zuckerberg", "Jeff Bezos", 
        "Oprah Winfrey", "Taylor Swift", "Beyoncé", "Leonardo DiCaprio", "Cristiano Ronaldo", "Lionel Messi", 
        "Serena Williams", "Roger Federer", "Usain Bolt", "Michael Phelps", "Simone Biles", "LeBron James", "Stephen Curry", "Tom Brady", 
        "Virat Kohli", "Rafael Nadal", "Novak Djokovic", "Ellen DeGeneres", "Dwayne Johnson", "Donald Trump",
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
        "PewDiePie", "MrBeast", "Markiplier",
        "Sam Altman", "Satya Nadella", "Sundar Pichai", "Tim Cook", "Jensen Huang",
        "Larry Page", "Sergey Brin", "Jack Dorsey", "Reed Hastings", "Brian Chesky",
        "Travis Kalanick", "Daniel Ek", "Palmer Luckey", "Demis Hassabis", "Yann LeCun",
        "Narendra Modi", "Rishi Sunak", "Justin Trudeau", "Jair Bolsonaro", "Volodymyr Zelenskyy",
        "Boris Johnson", "Olaf Scholz", "Pedro Sánchez", "Benjamin Netanyahu", "Mohammed bin Salman",
        "Jacinda Ardern", "Greta Thunberg", "Alexandria Ocasio-Cortez", "Bernie Sanders",
        "Drake", "Kendrick Lamar", "Bad Bunny", "Ed Sheeran", "Adele",
        "Rihanna", "Lady Gaga", "Billie Eilish", "Dua Lipa", "The Weeknd",
        "BTS", "Blackpink", "Ariana Grande", "Post Malone", "Travis Scott", 
        "Kanye West", "Jay-Z", "Eminem", "Snoop Dogg", "Dr. Dre",
        "Tom Hanks", "Meryl Streep", "Robert Downey Jr.", "Scarlett Johansson", "Chris Hemsworth",
        "Margot Robbie", "Timothée Chalamet", "Zendaya", "Florence Pugh", "Pedro Pascal",
        "Quentin Tarantino", "Denis Villeneuve", "Greta Gerwig", "Jordan Peele", "Bong Joon-ho",
        "Kylian Mbappé", "Erling Haaland", "Mohamed Salah", "Neymar", "Kevin Durant",
        "Giannis Antetokounmpo", "Patrick Mahomes", "Shohei Ohtani", "Lewis Hamilton", "Max Verstappen",
        "Naomi Osaka", "Emma Raducanu", "Carlos Alcaraz", "Coco Gauff",
        "Genghis Khan", "Attila the Hun", "Charlemagne", "Saladin", "Richard the Lionheart",
        "Queen Victoria", "Catherine the Great", "Peter the Great", "Ivan the Terrible", "Otto von Bismarck", "Playboi Carti", "Kobe Bryant",
    ],
    "LIFESTYLE": [
        "Cuisine", "Coffee", "Wine", "Beer", "Chocolate",
        "Agriculture", "Cooking", "Restaurant",
        "Fashion", "Clothing", "Jewelry",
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
        "Espresso", "Latte", "Cappuccino", "Cold brew", "Matcha",
        "Craft beer", "IPA", "Lager", "Stout", "Champagne", "Prosecco",
        "Tequila", "Rum", "Gin", "Bourbon", "Sake", "Mezcal",
        "Sushi", "Ramen", "Pizza", "Tacos", "Burgers", "Pasta", "Curry",
        "Dim sum", "Pho", "Paella", "Tapas", "Brunch", "Food truck",
        "Haute couture", "Ready-to-wear", "Sustainable fashion", "Vintage clothing", "Thrift shopping",
        "Athleisure", "Workwear", "Denim", "Leather goods", "Accessories",
        "Eyewear", "Sunglasses", "Hats", "Scarves", "Belts",
        "Smart home", "Home automation", "Tiny house", "Van life", "Sustainable living",
        "Zero waste", "Composting", "Upcycling", "Thrift store", "Flea market",
        "Antiques", "Mid-century modern", "Scandinavian design", "Industrial design", "Bohemian style",
        "Bird watching", "Stargazing", "Geocaching", "Metal detecting", "Fishing",
        "Hunting", "Foraging", "Mushroom hunting", "Rock collecting", "Coin collecting",
        "Stamp collecting", "Model building", "Train spotting", "Plane spotting",
        "Book club", "Wine tasting", "Cheese tasting", "Cigar", "Pipe smoking",
        "Spa", "Massage therapy", "Aromatherapy", "Essential oils", "Candles",
        "Journaling", "Bullet journal", "Gratitude practice", "Digital detox", "Slow living", 
        "Hygge", "Lagom", "Wabi-sabi", "Ikigai", "Kaizen", "Mindset", "Personal development", "Self-improvement", "Motivation", "Productivity","Youtuber", "Streamer", "Influencer", "Social media", "Instagram", "TikTok", "YouTube", "Twitter", "Facebook", "LinkedIn", "Reddit", "Snapchat", "Pinterest", "Clubhouse", "Discord", "Twitch", "Substack", "OnlyFans", "Patreon", "Ko-fi", "Buy Me a Coffee", "Etsy", "Shopify", "Amazon", "eBay", "Craigslist", "Groupon", "LivingSocial", "Airbnb", "VRBO", "Expedia", "Booking.com", "TripAdvisor", "Kayak", "Skyscanner", "Hopper", "Trivago", "Agoda", "Hostelworld", "Couchsurfing", "Lonely Planet",
    ],
    "HEALTH": [
        "Medicine", "Surgery", "Vaccine", "Antibiotic",
        "Disease", "Cancer", "Diabetes", "Mental health",
        "Human body", "Heart", "Brain", "DNA",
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
        "Radiology", "Orthopedics", "Gastroenterology", "Pulmonology", "Nephrology",
        "Endocrinology", "Rheumatology", "Hematology", "Urology", "Gynecology",
        "Obstetrics", "Neonatology", "Pathology", "Anesthesiology", "Palliative care",
        "Heart disease", "Stroke", "Alzheimer's disease", "Parkinson's disease", "Multiple sclerosis",
        "Epilepsy", "Asthma", "COPD", "Arthritis", "Osteoporosis",
        "HIV/AIDS", "Hepatitis", "Tuberculosis", "Malaria", "Influenza", "COVID-19",
        "Autoimmune disease", "Lupus", "Crohn's disease", "Celiac disease", "Fibromyalgia",
        "ADHD", "Autism spectrum disorder", "PTSD", "OCD", "Eating disorder",
        "Anorexia nervosa", "Bulimia", "Addiction", "Substance abuse", "Alcoholism",
        "Borderline personality disorder", "Narcissistic personality disorder", "Dissociative disorder",
        "Chemotherapy", "Radiation therapy", "Immunotherapy", "Gene therapy", "CAR-T therapy",
        "Organ transplant", "Dialysis", "MRI", "CT scan", "X-ray", "Ultrasound",
        "Endoscopy", "Laparoscopy", "Biopsy", "Blood transfusion", "Bone marrow transplant",
        "Preventive medicine", "Screening", "Health insurance", "Telemedicine", "Telehealth",
        "Holistic medicine", "Alternative medicine", "Acupuncture", "Chiropractic", "Naturopathy",
        "Homeopathy", "Ayurveda", "Traditional Chinese medicine", "Herbal medicine",
        "Immune system", "Nervous system", "Digestive system", "Respiratory system", "Circulatory system",
        "Musculoskeletal system", "Endocrine system", "Lymphatic system", "Metabolism", "Hormones",
    ]
}

# ==========================================
# 2. KEYWORD VALIDATION MAP
# ==========================================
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
        "symptom", "diagnosis", "therapy", "surgery", "drug", "medication",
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

# ==========================================
# 3. BUILD LOOKUP TABLES
# ==========================================
# Reverse map for fast lookup
SEED_TO_ID = {}
ID_TO_LABEL = {}

for idx, (category, seeds) in enumerate(CATEGORY_MAP.items()):
    ID_TO_LABEL[idx] = category
    for seed in seeds:
        SEED_TO_ID[seed] = idx

# ==========================================
# 3. CONTENT VALIDATION FUNCTION
# ==========================================

def validate_category(article, seed_category_id):
    """
    Validate if an article actually belongs to its assigned category
    based on keyword matching in title and summary.
    
    Returns:
        - The validated category ID if keywords match
        - A better matching category ID if found
        - 99 (Unknown) if no good match
    """
    title = article.get("title", "").lower()
    summary = article.get("summary", "").lower()
    content = f"{title} {summary}"
    
    # Score each category based on keyword matches
    category_scores = {}
    
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            # Title matches are worth more
            if keyword in title:
                score += 3
            if keyword in summary:
                score += 1
        category_scores[category] = score
    
    # Find the best matching category
    best_category = max(category_scores, key=category_scores.get)
    best_score = category_scores[best_category]
    
    # Get the seed's category name
    seed_category_name = ID_TO_LABEL.get(seed_category_id, "UNKNOWN")
    seed_score = category_scores.get(seed_category_name, 0)
    
    # Validation logic:
    # 1. If seed category has good score (>=2), keep it
    # 2. If another category has much better score, use that instead
    # 3. If no good matches, mark as unknown
    
    if seed_score >= 2:
        return seed_category_id
    elif best_score >= 3:
        # Find the ID for the best category
        for idx, name in ID_TO_LABEL.items():
            if name == best_category:
                return idx
        return 99
    elif best_score >= 1:
        # Weak match - use best category but mark as uncertain
        for idx, name in ID_TO_LABEL.items():
            if name == best_category:
                return idx
        return 99
    else:
        # No good match - unknown
        return 99


def get_category_from_content(article):
    """
    Determine category purely from content, ignoring seed.
    Used for reassigning unknown nodes.
    """
    title = article.get("title", "").lower()
    summary = article.get("summary", "").lower()
    content = f"{title} {summary}"
    
    category_scores = {}
    
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if keyword in title:
                score += 3
            if keyword in summary:
                score += 1
        category_scores[category] = score
    
    best_category = max(category_scores, key=category_scores.get)
    best_score = category_scores[best_category]
    
    if best_score >= 2:
        for idx, name in ID_TO_LABEL.items():
            if name == best_category:
                return idx, best_category
    
    return 99, "UNKNOWN"

# ==========================================
# 4. LOAD DATA
# ==========================================
print("📂 Loading data...")
try:
    with open("data/articles.json", "r", encoding="utf-8") as f:
        articles = json.load(f)
    
    embeddings = np.load("data/embeddings.npy")
    print(f"   Loaded {len(articles)} articles and embeddings")

except FileNotFoundError:
    print("❌ Error: Missing data files. Run scraper.py and embedder.py first.")
    exit()

# ==========================================
# 5. ASSIGN CLUSTERS WITH VALIDATION
# ==========================================
print("🏷️  Assigning Categories with content validation...")

clusters = []
labels = []
validation_stats = {"kept": 0, "reassigned": 0, "unknown": 0}

for article in articles:
    seed = article.get("seed", "Unknown")
    
    # Get initial category from seed
    seed_cluster_id = SEED_TO_ID.get(seed, 99)
    
    # Validate using content
    validated_cluster_id = validate_category(article, seed_cluster_id)
    
    clusters.append(validated_cluster_id)
    
    # Track stats
    if validated_cluster_id == seed_cluster_id and seed_cluster_id != 99:
        validation_stats["kept"] += 1
    elif validated_cluster_id == 99:
        validation_stats["unknown"] += 1
    else:
        validation_stats["reassigned"] += 1
    
    # Create label
    if validated_cluster_id == 99:
        labels.append(f"UNKNOWN ({seed})")
    else:
        main_cat = ID_TO_LABEL[validated_cluster_id]
        # Only show seed if it matches the validated category
        if SEED_TO_ID.get(seed) == validated_cluster_id:
            labels.append(f"{main_cat} ({seed})")
        else:
            labels.append(f"{main_cat}")

print(f"   ✓ Kept original: {validation_stats['kept']}")
print(f"   ↻ Reassigned: {validation_stats['reassigned']}")
print(f"   ? Unknown: {validation_stats['unknown']}")

# ==========================================
# 6. DIMENSIONALITY REDUCTION (3D)
# ==========================================
print("🗺️  Reducing dimensions (UMAP)...")
reducer = umap.UMAP(
    n_components=3, 
    n_neighbors=15, 
    min_dist=0.1, 
    metric='cosine',
    random_state=42
)
u = reducer.fit_transform(embeddings)

scaler = StandardScaler()
u_scaled = scaler.fit_transform(u)
u_scaled *= 400

# ==========================================
# 7. EXPORT GALAXY
# ==========================================
print("💾 Saving Galaxy...")
galaxy_data = []

for i, article in enumerate(articles):
    galaxy_data.append({
        "title": article["title"],
        "summary": article.get("summary", ""),
        "seed": article.get("seed", "Unknown"),  # Keep original seed for reference
        "x": float(u_scaled[i, 0]),
        "y": float(u_scaled[i, 1]),
        "z": float(u_scaled[i, 2]),
        "cluster": int(clusters[i]),
        "label": labels[i],
        "is_dynamic": False
    })

with open("public/galaxy.json", "w", encoding="utf-8") as f:
    json.dump(galaxy_data, f)

with open("data/galaxy.json", "w", encoding="utf-8") as f:
    json.dump(galaxy_data, f)

print(f"✅ Galaxy built with {len(galaxy_data)} nodes!")
print(f"   Categories Mapped: {len(CATEGORY_MAP)}")