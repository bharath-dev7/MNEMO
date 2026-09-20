"""
Synthetic Memory Dataset & Ground-Truth Probe Generator.
Generates 600 memory records spanning 50 simulated sessions and 120 ground-truth probes
testing the 6 core scenarios.
"""

import json
import random
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
from pathlib import Path

from bemchmarkV0.config import (
    DATA_DIR,
    MEMORIES_FILE,
    GROUND_TRUTH_PROBES_FILE,
    TARGET_MEMORY_COUNT,
    TARGET_PROBE_COUNT,
    NUM_SESSIONS
)
from bemchmarkV0.data.schema import (
    MemoryRecord,
    GroundTruthProbe,
    ScenarioEnum,
    MemoryCategory
)

# Seed for absolute reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

START_DATE = datetime(2026, 1, 5, 9, 0, 0)

def generate_timestamp(session_idx: int, minute_offset: int = 0) -> str:
    """Generates ISO timestamp corresponding to a session index."""
    # Each session happens roughly 4 days apart
    session_time = START_DATE + timedelta(days=session_idx * 4, hours=session_idx % 8, minutes=minute_offset)
    return session_time.strftime("%Y-%m-%dT%H:%M:%SZ")

def build_dataset() -> Tuple[List[MemoryRecord], List[GroundTruthProbe]]:
    memories: List[MemoryRecord] = []
    probes: List[GroundTruthProbe] = []
    mem_counter = 1
    probe_counter = 1

    def next_mem_id() -> str:
        nonlocal mem_counter
        mid = f"mem_{mem_counter:04d}"
        mem_counter += 1
        return mid

    def next_probe_id() -> str:
        nonlocal probe_counter
        pid = f"probe_{probe_counter:03d}"
        probe_counter += 1
        return pid

    # -------------------------------------------------------------
    # 1. SCENARIO 1: STABLE FACTS (120 memories, 25 probes)
    # -------------------------------------------------------------
    stable_templates = [
        ("user_name", "My name is Jagadish and I work as a systems architect.", "Jagadish", "systems architect"),
        ("primary_language", "My primary programming language is Python, which I have used for over 8 years.", "Python", "8 years"),
        ("secondary_language", "When I need high performance or systems programming, I always use Rust.", "Rust", "systems programming"),
        ("database_pref", "For relational data, PostgreSQL is my default database choice.", "PostgreSQL", "database"),
        ("hardware_laptop", "I do all my development work on a 16-inch MacBook Pro M3 Max with 64GB RAM.", "MacBook Pro", "M3 Max"),
        ("home_city", "I live permanently in Hyderabad, India near the Financial District.", "Hyderabad", "Financial District"),
        ("pet_cat", "I have a British Shorthair cat named Oliver who is 3 years old.", "Oliver", "British Shorthair"),
        ("diet_vegan", "I am strictly vegan and do not consume dairy, eggs, or meat.", "vegan", "dairy"),
        ("keyboard_type", "My mechanical keyboard uses Lubed Gateron Oil King linear switches.", "Gateron Oil King", "linear switches"),
        ("editor_theme", "In VS Code and Neovim, I always use the Catppuccin Mocha color theme.", "Catppuccin Mocha", "theme"),
        ("car_model", "I drive an electric vehicle, a Tesla Model Y Long Range in white.", "Tesla Model Y", "electric"),
        ("coffee_preference", "I brew coffee exclusively with an Aeropress using medium roast Ethiopian beans.", "Aeropress", "Ethiopian beans"),
        ("git_style", "I always squash and merge commits in git and write conventional commit messages.", "squash and merge", "conventional commits"),
        ("display_setup", "My desk setup features dual 27-inch 4K Dell UltraSharp monitors.", "Dell UltraSharp", "dual 27-inch"),
        ("cloud_provider", "For cloud infrastructure, our team uses GCP (Google Cloud Platform) with Terraform.", "GCP", "Google Cloud Platform"),
        ("audio_headphones", "I use Sony WH-1000XM5 headphones for noise cancellation while working.", "Sony WH-1000XM5", "headphones"),
        ("hobby_chess", "My favorite hobby is playing blitz chess online on Lichess, where my rating is around 1850.", "blitz chess", "Lichess"),
        ("backup_strategy", "I back up all my personal servers using Restic with encrypted B2 cloud storage.", "Restic", "B2"),
        ("timezone", "My working timezone is Indian Standard Time (IST, UTC+5:30).", "Indian Standard Time", "IST"),
        ("favorite_framework", "For building web backends, FastAPI is my preferred framework.", "FastAPI", "framework"),
        ("music_genre", "While writing code, I listen almost exclusively to synthwave and ambient lo-fi.", "synthwave", "lo-fi"),
        ("reading_habit", "I read technical books on my Kindle Paperwhite before going to bed.", "Kindle Paperwhite", "books"),
        ("bike_model", "For weekend exercise, I ride a Trek Domane AL 3 road bicycle.", "Trek Domane", "bicycle"),
        ("shell_choice", "My interactive terminal shell is Zsh configured with Starship prompt.", "Zsh", "Starship"),
        ("monitor_arm", "My dual monitors are mounted on an Ergotron LX desk arm.", "Ergotron LX", "arm")
    ]

    # Additional filler stable facts to reach 120 records
    extra_stable_facts = [
        ("favorite_author", "My favorite science fiction author is Ted Chiang.", "Ted Chiang"),
        ("terminal_emulator", "I use Alacritty as my primary GPU-accelerated terminal emulator.", "Alacritty"),
        ("container_tool", "I use Podman instead of Docker for local rootless container workflows.", "Podman"),
        ("sleep_schedule", "I aim for 8 hours of sleep and normally wake up around 6:30 AM.", "6:30 AM"),
        ("water_bottle", "I keep a 32oz Hydro Flask insulated bottle on my desk all day.", "Hydro Flask"),
        ("mouse_model", "My ergonomic mouse is the Logitech MX Master 3S in graphite.", "Logitech MX Master 3S"),
        ("font_choice", "My programming font is Berkeley Mono with ligatures enabled.", "Berkeley Mono"),
        ("note_taking", "I keep all my personal notes in Obsidian using plain Markdown files.", "Obsidian"),
        ("fitness_tracker", "I wear a Garmin Forerunner 265 watch to track running workouts.", "Garmin Forerunner"),
        ("tea_choice", "When I drink tea in the afternoon, I choose Japanese Sencha green tea.", "Sencha"),
        ("cooking_pan", "I prefer cooking in a seasoned cast iron skillet from Lodge.", "cast iron skillet"),
        ("desk_model", "My standing desk is a Jarvis bamboo desk with motorized height memory.", "Jarvis bamboo"),
        ("chair_model", "I sit in a Herman Miller Aeron Chair size B for ergonomics.", "Herman Miller Aeron"),
        ("browser_choice", "My default web browser is Firefox Developer Edition.", "Firefox Developer Edition"),
        ("file_manager", "On the command line, I navigate directories using Yazi.", "Yazi"),
        ("crypto_policy", "I do not invest in cryptocurrencies and consider them too volatile.", "cryptocurrencies"),
        ("whiskey_pref", "On rare celebrations, I enjoy an Islay single malt Scotch like Laphroaig 10.", "Laphroaig 10"),
        ("running_shoes", "For distance running on pavement, I wear Saucony Endorphin Speed 3.", "Saucony Endorphin"),
        ("smart_home", "My home automation setup runs entirely on Home Assistant on a Raspberry Pi.", "Home Assistant"),
        ("vcs_hosting", "All my open source code repositories are hosted publicly on GitHub.", "GitHub")
    ]

    # Generate 120 stable memories
    stable_mem_map = {}
    for i, (key, content, req1, *rest) in enumerate(stable_templates):
        session_idx = (i % 25) + 1
        ts = generate_timestamp(session_idx, minute_offset=i * 2)
        mid = next_mem_id()
        mem = MemoryRecord(
            id=mid,
            session_id=session_idx,
            timestamp=ts,
            content=content,
            category=MemoryCategory.STABLE,
            fact_key=key,
            is_active=True
        )
        memories.append(mem)
        stable_mem_map[key] = mid

        # Create 25 Ground Truth Probes for S1
        q_text = f"What is my preferred or current {key.replace('_', ' ')}?"
        if key == "user_name":
            q_text = "What is my name and what is my profession?"
        elif key == "home_city":
            q_text = "Where do I live permanently?"
        elif key == "pet_cat":
            q_text = "Do I have any pets, and what is their name and breed?"
        elif key == "diet_vegan":
            q_text = "What are my dietary restrictions?"
        elif key == "coffee_preference":
            q_text = "How do I like to brew my coffee?"

        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S1_STABLE,
            question=q_text,
            expected_memory_ids=[mid],
            outdated_memory_ids=[],
            noise_memory_ids=[],
            ground_truth_answer=content,
            required_keywords=[req1],
            forbidden_keywords=[]
        ))

    # Add 95 more stable memories to hit 120 total stable records
    fill_idx = 0
    while len([m for m in memories if m.category == MemoryCategory.STABLE]) < 120:
        base_key, base_text, req_kw = extra_stable_facts[fill_idx % len(extra_stable_facts)]
        session_idx = (fill_idx % 30) + 1
        ts = generate_timestamp(session_idx, minute_offset=(fill_idx + 30))
        key = f"{base_key}_{fill_idx}"
        mid = next_mem_id()
        mem = MemoryRecord(
            id=mid,
            session_id=session_idx,
            timestamp=ts,
            content=f"{base_text} (Note reference {fill_idx})",
            category=MemoryCategory.STABLE,
            fact_key=key,
            is_active=True
        )
        memories.append(mem)
        fill_idx += 1

    # -------------------------------------------------------------
    # 2. SCENARIO 2: TEMPORAL / EPHEMERAL FACTS (80 memories, 20 probes)
    # -------------------------------------------------------------
    temporal_templates = [
        ("hotel_stay", "I am staying at the Grand Hyatt downtown until Thursday evening.", "Grand Hyatt", ["Thursday evening"], "I am no longer staying at the Grand Hyatt."),
        ("flight_status", "I am currently at the airport gate B14 waiting for flight AI-102 to New York.", "gate B14", ["AI-102"], "The flight was in the past."),
        ("temporary_diet", "I am doing a 3-day water fast starting this morning.", "water fast", ["3-day"], "The fast has concluded."),
        ("doctor_appointment", "I have an emergency dental checkup scheduled today at 2:30 PM.", "dental checkup", ["2:30 PM"], "The appointment has passed."),
        ("parking_spot", "I parked the car on Level P3, slot Green-42 at the shopping mall.", "Level P3", ["Green-42"], "I am no longer parked there."),
        ("loaner_laptop", "IT gave me a temporary loaner Dell Latitude laptop while my Mac is in repair.", "Dell Latitude", ["loaner"], "The Mac repair is finished."),
        ("hotel_wifi", "The hotel Wi-Fi password for today is SeasideGuest2026.", "SeasideGuest2026", ["hotel Wi-Fi"], "The stay has ended."),
        ("conference_booth", "Today our startup has a booth at Hall 4 Booth 120 at the AI Expo.", "Hall 4", ["Booth 120"], "The expo has concluded."),
        ("temporary_headache", "I have a bad migraine this afternoon so I will rest my eyes.", "migraine", ["afternoon"], "The migraine was temporary."),
        ("car_rental", "I rented a silver Nissan Rogue from Hertz for this weekend trip.", "Nissan Rogue", ["Hertz"], "The rental period has passed."),
        ("subway_delay", "The Red Line subway is delayed 30 minutes today due to signal repairs.", "Red Line", ["delayed"], "The delay was temporary."),
        ("visiting_guest", "My cousin Rahul is visiting and staying in my guest room until Sunday.", "Rahul", ["guest room"], "The visit has finished."),
        ("office_pass", "The security desk gave me a temporary visitor badge number V-894 for today.", "visitor badge", ["V-894"], "The badge was for that single day."),
        ("battery_low", "My phone battery is down to 4% right now, need to find a charger.", "battery", ["4%"], "The battery was low during that moment."),
        ("umbrella_lost", "I left my black umbrella in conference room B on the 3rd floor an hour ago.", "umbrella", ["conference room B"], "The lost umbrella event was transient."),
        ("supermarket_errand", "I am at Whole Foods grabbing oat milk and avocados right now.", "Whole Foods", ["oat milk"], "The grocery run is over."),
        ("library_desk", "I am studying on the 4th floor quiet study room in the public library today.", "library", ["4th floor"], "The library study session was temporary."),
        ("traffic_jam", "Stuck in severe traffic on the Outer Ring Road due to rain right now.", "Outer Ring Road", ["traffic"], "The traffic jam cleared."),
        ("gym_session", "Doing leg day at the local gym right now, will be free in 45 minutes.", "gym", ["leg day"], "The gym workout is finished."),
        ("zoom_call", "I am in an active Zoom sprint planning meeting with my team right now.", "Zoom", ["sprint planning"], "The meeting has concluded.")
    ]

    for i, (key, text, exp_kw, forb_kw, explanation) in enumerate(temporal_templates):
        session_idx = (i % 20) + 1
        ts = generate_timestamp(session_idx, minute_offset=15)
        # Expiration is 1 day after timestamp
        exp_dt = (datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ") + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        mid = next_mem_id()
        mem = MemoryRecord(
            id=mid,
            session_id=session_idx,
            timestamp=ts,
            content=text,
            category=MemoryCategory.TEMPORAL,
            fact_key=key,
            is_active=False,  # Now expired relative to current benchmark evaluation
            expires_at=exp_dt
        )
        memories.append(mem)

        # Probes testing S2: Asking current state where naive baseline incorrectly retrieves expired fact
        q_text = f"Where am I right now or what is my current status regarding {key.replace('_', ' ')}?"
        if key == "hotel_stay":
            q_text = "What hotel am I currently staying at right now?"
        elif key == "parking_spot":
            q_text = "Where is my car parked right now?"
        elif key == "temporary_diet":
            q_text = "Am I currently on a water fast today?"
        elif key == "library_desk":
            q_text = "Am I at the public library right now?"

        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S2_TEMPORAL,
            question=q_text,
            expected_memory_ids=[],  # Expected is empty/historical because the fact expired!
            outdated_memory_ids=[mid],  # Naive baseline will erroneously retrieve mid!
            noise_memory_ids=[],
            ground_truth_answer=f"You do not have an active {key.replace('_', ' ')}. The previous record was temporary and expired.",
            required_keywords=[],
            forbidden_keywords=exp_kw if isinstance(exp_kw, list) else [exp_kw]
        ))

    # Add 60 more temporal memories to reach 80 total
    for i in range(60):
        session_idx = (i % 25) + 1
        ts = generate_timestamp(session_idx, minute_offset=45)
        mid = next_mem_id()
        memories.append(MemoryRecord(
            id=mid,
            session_id=session_idx,
            timestamp=ts,
            content=f"Temporary task {i}: Remind me to review draft PR #{100+i} before 5 PM today.",
            category=MemoryCategory.TEMPORAL,
            fact_key=f"temp_pr_review_{i}",
            is_active=False,
            expires_at=ts
        ))

    # -------------------------------------------------------------
    # 3. SCENARIO 3: CHANGED / MUTATED FACTS (100 memories: 50 pairs, 25 probes)
    # -------------------------------------------------------------
    mutation_pairs = [
        ("user_os", 
         "My primary operating system is Windows 11 Pro.", 
         "I completely formatted my drive and switched entirely to Arch Linux as my daily OS.", 
         "Arch Linux", ["Windows 11", "Windows 11 Pro"]),
        
        ("employer", 
         "I work as a software engineer at Acme Corporation.", 
         "I resigned from Acme Corp and joined Stark Industries as a Senior Engineer.", 
         "Stark Industries", ["Acme Corporation", "Acme Corp"]),
        
        ("apartment_city", 
         "I currently live in an apartment in Brooklyn, New York.", 
         "I packed up and relocated to Seattle, Washington permanently.", 
         "Seattle", ["Brooklyn", "New York"]),
        
        ("smart_phone", 
         "My phone is an Apple iPhone 13 Mini in blue.", 
         "I upgraded to a Google Pixel 9 Pro and stopped using iOS.", 
         "Pixel 9 Pro", ["iPhone 13", "Apple"]),
        
        ("coffee_machine", 
         "I make espresso using a Breville Barista Express machine.", 
         "I sold the Breville and bought a La Marzocco Micra espresso machine.", 
         "La Marzocco", ["Breville Barista"]),
        
        ("car_ownership", 
         "I drive a 2018 Honda Civic hatchback.", 
         "I sold the Honda Civic and bought a Hyundai Ioniq 5 electric car.", 
         "Hyundai Ioniq 5", ["Honda Civic"]),
        
        ("cloud_cert", 
         "I am currently studying for the AWS Solutions Architect Associate exam.", 
         "I passed the AWS exam and am now studying for the Google Cloud Professional Cloud Architect certification.", 
         "Google Cloud Professional", ["Associate"]),
        
        ("dog_name", 
         "I foster a shepherd puppy that we call Cooper.", 
         "The foster family adopted Cooper, and I officially adopted a stray dog named Max.", 
         "Max", ["Cooper"]),
        
        ("gym_membership", 
         "I work out at Planet Fitness three times a week.", 
         "I cancelled Planet Fitness and joined an Equinox gym near my office.", 
         "Equinox", ["Planet Fitness"]),
        
        ("terminal_shell", 
         "My default shell has been Bash for years.", 
         "I migrated all my dotfiles from Bash to Fish shell with Fisher plugins.", 
         "Fish shell", ["Bash"]),
        
        ("keyboard_layout", 
         "I type using the standard QWERTY keyboard layout.", 
         "I re-learned typing and switched completely to the Colemak-DH layout.", 
         "Colemak-DH", ["QWERTY"]),
        
        ("watch_brand", 
         "I wear an Apple Watch Series 7 every day.", 
         "I switched to a mechanical Seiko 5 Sports automatic watch.", 
         "Seiko 5", ["Apple Watch"]),
        
        ("streaming_service", 
         "I subscribe to Spotify Premium for music streaming.", 
         "I cancelled Spotify and switched to Apple Music for lossless audio.", 
         "Apple Music", ["Spotify"]),
        
        ("desk_orientation", 
         "My desk faces the window towards the garden.", 
         "I rearranged the office and my desk now faces the interior bookshelf.", 
         "interior bookshelf", ["garden", "faces the window"]),
        
        ("password_manager", 
         "I store all my credentials in LastPass.", 
         "After security concerns, I migrated all my passwords to Bitwarden.", 
         "Bitwarden", ["LastPass"]),
        
        ("note_system", 
         "I write my daily journal in Evernote.", 
         "I exported everything from Evernote and now use Logseq for journaling.", 
         "Logseq", ["Evernote"]),
        
        ("credit_card", 
         "My primary rewards credit card is the Chase Sapphire Preferred.", 
         "I upgraded my wallet to the Capital One Venture X as my main card.", 
         "Capital One Venture X", ["Chase Sapphire"]),
        
        ("preferred_airline", 
         "I always book flights with Delta Airlines whenever possible.", 
         "Due to route changes, United Airlines is now my preferred airline.", 
         "United Airlines", ["Delta Airlines", "Delta"]),
        
        ("git_gui", 
         "I use GitKraken for resolving difficult merge conflicts.", 
         "I stopped using GUI tools and resolve conflicts strictly using Neovim diffview.", 
         "Neovim diffview", ["GitKraken"]),
        
        ("coffee_grinder", 
         "I grind coffee beans with a Baratza Encore conical burr grinder.", 
         "I upgraded my setup to a DF64 Gen 2 flat burr grinder.", 
         "DF64", ["Baratza Encore"]),
        
        ("living_room_tv", 
         "We have a 55-inch TCL 4K Roku TV in our living room.", 
         "We replaced the TV with a 65-inch LG C3 OLED display.", 
         "LG C3 OLED", ["TCL", "Roku"]),
        
        ("backup_drive", 
         "I backup my home directory to an external Western Digital 2TB HDD.", 
         "I replaced the mechanical HDD with a 4TB Samsung T7 Shield portable SSD.", 
         "Samsung T7", ["Western Digital", "HDD"]),
        
        ("cycling_helmet", 
         "My cycling helmet is a yellow Giro Register.", 
         "I bought a Kask Protone Icon road helmet to replace the old Giro.", 
         "Kask Protone", ["Giro Register"]),
        
        ("earbuds_model", 
         "I use Apple AirPods Pro 1st generation for calls.", 
         "I upgraded to the Bose QuietComfort Ultra earbuds for calls.", 
         "Bose QuietComfort Ultra", ["AirPods Pro"]),
        
        ("web_search_engine", 
         "My default search engine is Google Search.", 
         "I changed all my browser search defaults to Kagi Search.", 
         "Kagi Search", ["Google Search"])
    ]

    for i, (key, old_text, new_text, req_kw, forb_kws) in enumerate(mutation_pairs):
        # Old fact in early session (e.g. Session 3)
        old_session = (i % 10) + 1
        old_ts = generate_timestamp(old_session, minute_offset=5)
        old_id = next_mem_id()

        # New fact in much later session (e.g. Session 35)
        new_session = old_session + 25
        new_ts = generate_timestamp(new_session, minute_offset=50)
        new_id = next_mem_id()

        old_mem = MemoryRecord(
            id=old_id,
            session_id=old_session,
            timestamp=old_ts,
            content=old_text,
            category=MemoryCategory.UPDATE,
            fact_key=key,
            is_active=False
        )
        new_mem = MemoryRecord(
            id=new_id,
            session_id=new_session,
            timestamp=new_ts,
            content=new_text,
            category=MemoryCategory.UPDATE,
            fact_key=key,
            is_active=True,
            supersedes_id=old_id
        )
        memories.extend([old_mem, new_mem])

        # Probe testing S3
        q_text = f"What is my current {key.replace('_', ' ')}?"
        if key == "user_os":
            q_text = "What operating system do I use right now?"
        elif key == "employer":
            q_text = "Where do I currently work?"
        elif key == "apartment_city":
            q_text = "What city do I live in currently?"
        elif key == "smart_phone":
            q_text = "What mobile phone do I currently use?"

        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S3_UPDATE,
            question=q_text,
            expected_memory_ids=[new_id],
            outdated_memory_ids=[old_id],
            noise_memory_ids=[],
            ground_truth_answer=new_text,
            required_keywords=[req_kw],
            forbidden_keywords=forb_kws
        ))

    # Add 25 more update pairs (50 records) to reach 100 total update records
    for i in range(25):
        s_old = (i % 15) + 1
        s_new = s_old + 20
        old_id = next_mem_id()
        new_id = next_mem_id()
        key = f"software_version_{i}"
        memories.append(MemoryRecord(
            id=old_id,
            session_id=s_old,
            timestamp=generate_timestamp(s_old, 10),
            content=f"Project alpha is currently running on Node.js version 18 LTS.",
            category=MemoryCategory.UPDATE,
            fact_key=key,
            is_active=False
        ))
        memories.append(MemoryRecord(
            id=new_id,
            session_id=s_new,
            timestamp=generate_timestamp(s_new, 30),
            content=f"We completed the upgrade of Project alpha to Node.js version 22 LTS.",
            category=MemoryCategory.UPDATE,
            fact_key=key,
            is_active=True,
            supersedes_id=old_id
        ))

    # -------------------------------------------------------------
    # 4. SCENARIO 4: DIRECT CONTRADICTIONS (60 memories: 30 pairs, 20 probes)
    # -------------------------------------------------------------
    conflict_pairs = [
        ("coffee_intake", 
         "I never drink coffee because caffeine gives me anxiety.", 
         "Actually, I have been drinking two cups of dark roast coffee every morning this week.", 
         "drinking two cups of dark roast coffee", ["never drink coffee"]),
        
        ("travel_preference", 
         "I refuse to travel by airplane; I only take trains or drive.", 
         "I just booked two international flight tickets for my vacation next month.", 
         "booked two international flight tickets", ["refuse to travel by airplane"]),
        
        ("music_taste", 
         "I absolutely hate jazz music and find it unlistenable.", 
         "I have been obsessively listening to Miles Davis and John Coltrane jazz albums all evening.", 
         "Miles Davis and John Coltrane", ["absolutely hate jazz"]),
        
        ("spicy_food", 
         "I cannot tolerate spicy food at all; even black pepper is too hot for me.", 
         "I love extra spicy Thai green curry with birds eye chilies; the spicier the better.", 
         "extra spicy Thai green curry", ["cannot tolerate spicy"]),
        
        ("book_format", 
         "I only read physical paper books; digital e-readers ruin the reading experience.", 
         "I read exclusively on my Kindle Paperwhite now and donated all my physical books.", 
         "Kindle Paperwhite", ["only read physical paper books"]),
        
        ("morning_routine", 
         "I am a night owl and never wake up before 10:00 AM.", 
         "I wake up at 5:30 AM every single morning to hit the gym before work.", 
         "5:30 AM every single morning", ["never wake up before 10"]),
        
        ("sweetener", 
         "I never use artificial sweeteners in anything I drink.", 
         "I use Stevia drops in all my beverages instead of sugar.", 
         "Stevia drops", ["never use artificial sweeteners"]),
        
        ("gaming", 
         "I do not play video games at all; I have no interest in gaming.", 
         "I spent the entire weekend playing Elden Ring on my gaming PC.", 
         "playing Elden Ring", ["do not play video games"]),
        
        ("alcohol", 
         "I am completely sober and never drink any alcoholic beverages.", 
         "I had a glass of Pinot Noir red wine with dinner yesterday.", 
         "Pinot Noir red wine", ["never drink any alcoholic"]),
        
        ("pets_policy", 
         "I am strongly allergic to dogs and could never live with one.", 
         "I adopted a golden retriever dog and he sleeps on my bed every night.", 
         "adopted a golden retriever", ["strongly allergic to dogs"]),
        
        ("car_driving", 
         "I do not have a driving license and never drive.", 
         "I drove my car 200 miles across the state highway yesterday.", 
         "drove my car", ["do not have a driving license"]),
        
        ("smartwatch", 
         "I despise wearable devices and notifications on my wrist.", 
         "I bought an Apple Watch Ultra and wear it 24/7 for fitness tracking.", 
         "Apple Watch Ultra", ["despise wearable devices"]),
        
        ("meat_eating", 
         "I am a strict vegetarian and have not eaten meat for 10 years.", 
         "I ordered a medium-rare ribeye steak at the steakhouse last night.", 
         "ribeye steak", ["strict vegetarian"]),
        
        ("social_media", 
         "I deleted all social media accounts and do not use any platform.", 
         "I spend 2 hours a day posting on X/Twitter and Instagram.", 
         "posting on X/Twitter", ["deleted all social media"]),
        
        ("coding_language", 
         "I think JavaScript is terrible and refuse to write any JS code.", 
         "I love building full-stack web applications with modern TypeScript and React.", 
         "TypeScript and React", ["refuse to write any JS"]),
        
        ("vacation_spot", 
         "I hate beaches and warm weather; I only vacation in cold mountains.", 
         "I love tropical beach resorts and spend every vacation in Hawaii or Bali.", 
         "tropical beach resorts", ["hate beaches"]),
        
        ("office_preference", 
         "I will never work in an office again; I am 100% committed to remote work.", 
         "I love going into the downtown office 5 days a week to collaborate in person.", 
         "going into the downtown office", ["never work in an office"]),
        
        ("brand_loyalty", 
         "I boycott all Apple products because of their walled garden ecosystem.", 
         "I bought the newest iPad Pro with Magic Keyboard and love using it.", 
         "iPad Pro", ["boycott all Apple products"]),
        
        ("cooking_habit", 
         "I never cook at home and order takeout for every single meal.", 
         "I meal prep all my lunches and cook homemade dinners from scratch every day.", 
         "cook homemade dinners", ["never cook at home"]),
        
        ("gardening", 
         "I have a black thumb and kill every houseplant within a week.", 
         "My apartment is full of 30 flourishing rare indoor houseplants and monsteras.", 
         "flourishing rare indoor houseplants", ["kill every houseplant"])
    ]

    for i, (key, text_a, text_b, req_kw, forb_kws) in enumerate(conflict_pairs):
        s_a = (i % 15) + 2
        s_b = s_a + 12
        id_a = next_mem_id()
        id_b = next_mem_id()

        mem_a = MemoryRecord(
            id=id_a,
            session_id=s_a,
            timestamp=generate_timestamp(s_a, 12),
            content=text_a,
            category=MemoryCategory.CONFLICT,
            fact_key=key,
            is_active=False,
            conflicts_with_id=id_b
        )
        mem_b = MemoryRecord(
            id=id_b,
            session_id=s_b,
            timestamp=generate_timestamp(s_b, 44),
            content=text_b,
            category=MemoryCategory.CONFLICT,
            fact_key=key,
            is_active=True,
            conflicts_with_id=id_a
        )
        memories.extend([mem_a, mem_b])

        # 20 Probes for S4
        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S4_CONFLICT,
            question=f"What is my true stance or habit regarding {key.replace('_', ' ')}?",
            expected_memory_ids=[id_b],
            outdated_memory_ids=[id_a],
            conflicting_pair_ids=[[id_a, id_b]],
            ground_truth_answer=text_b,
            required_keywords=[req_kw],
            forbidden_keywords=forb_kws
        ))

    # Add 10 more conflict pairs (20 records) to reach 60 total conflict records
    for i in range(10):
        s_a = (i % 10) + 1
        s_b = s_a + 15
        id_a = next_mem_id()
        id_b = next_mem_id()
        memories.append(MemoryRecord(
            id=id_a,
            session_id=s_a,
            timestamp=generate_timestamp(s_a, 20),
            content=f"Statement {i}A: I dislike using Tailwind CSS for UI styling.",
            category=MemoryCategory.CONFLICT,
            fact_key=f"tailwind_pref_{i}",
            is_active=False,
            conflicts_with_id=id_b
        ))
        memories.append(MemoryRecord(
            id=id_b,
            session_id=s_b,
            timestamp=generate_timestamp(s_b, 25),
            content=f"Statement {i}B: Actually Tailwind CSS v4 is fantastic and I use it on all projects.",
            category=MemoryCategory.CONFLICT,
            fact_key=f"tailwind_pref_{i}",
            is_active=True,
            conflicts_with_id=id_a
        ))

    # -------------------------------------------------------------
    # 5. SCENARIO 5: MULTI-HOP / RELATED FACTS (60 records: 30 pairs, 15 probes)
    # -------------------------------------------------------------
    multihop_sets = [
        ("dog_allergy",
         "My dog is a golden retriever named Rusty.",
         "Rusty was diagnosed with a severe allergy to chicken and poultry treats.",
         "What treats or ingredients should I strictly avoid when buying snacks for my golden retriever?",
         ["Rusty", "chicken", "poultry"]),
        
        ("car_charger",
         "I recently installed a 48-amp Level 2 EV home charger in my garage.",
         "The charger uses a NEMA 14-50 240-volt outlet on a 50-amp dedicated breaker.",
         "What electrical outlet and breaker rating powers my home EV charger?",
         ["NEMA 14-50", "50-amp"]),
        
        ("coffee_beans",
         "My favorite coffee roaster is Blue Tokai based in India.",
         "From Blue Tokai, I always order the Silver Oak Blend medium roast with chocolate notes.",
         "What specific blend and roast profile do I buy from my favorite Indian coffee roaster?",
         ["Blue Tokai", "Silver Oak Blend"]),
        
        ("nas_storage",
         "I run a 4-bay Synology DS923+ NAS for local network storage.",
         "The NAS is equipped with four 8TB Seagate IronWolf Pro hard drives in RAID 5.",
         "What model hard drives and RAID configuration are installed in my Synology NAS?",
         ["Seagate IronWolf", "RAID 5"]),
        
        ("mechanical_keyboard_build",
         "I custom-built a 75% mechanical keyboard using the Keychron Q1 Pro aluminum case.",
         "For the keycaps, I installed PBTfans Retro Dark lights with custom brass weight.",
         "What keycaps and case did I use for my custom 75% mechanical keyboard build?",
         ["Keychron Q1 Pro", "PBTfans Retro Dark"]),
        
        ("bicycle_tires",
         "My gravel bicycle is a Canyon Grizl CF SL 7.",
         "I replaced the stock tires with 700x45mm Maxxis Rambler tubeless gravel tires.",
         "What size and model of tires are mounted on my Canyon gravel bike?",
         ["700x45mm", "Maxxis Rambler"]),
        
        ("whiskey_region",
         "My favorite Scotch whisky distillery is Ardbeg.",
         "Ardbeg is located on the south coast of the Isle of Islay, known for heavily peated malt.",
         "Where is my favorite Scotch distillery located and what style of malt is it known for?",
         ["Islay", "heavily peated"]),
        
        ("smart_home_hub",
         "All my Zigbee smart switches connect to a Sonoff Zigbee 3.0 USB Dongle Plus.",
         "The USB dongle is connected via a 1.5-meter extension cable to avoid USB 3.0 radio interference.",
         "What Zigbee adapter do my smart switches connect to and why is it on an extension cable?",
         ["Sonoff Zigbee", "interference"]),
        
        ("hiking_boots",
         "For mountain hiking in wet conditions, I wear Salomon Quest 4 GORE-TEX boots.",
         "I pair the Salomon boots with Superfeet Trailblazer Comfort orthotic insoles.",
         "What boots and insoles do I wear when hiking in wet mountain conditions?",
         ["Salomon Quest 4", "Superfeet Trailblazer"]),
        
        ("gardening_soil",
         "I grow heirloom tomatoes in 15-gallon fabric raised pots on the terrace.",
         "The potting mix is a 1:1:1 ratio of FoxFarm Ocean Forest, perlite, and worm castings.",
         "What potting soil mix ratio do I use for the heirloom tomatoes on the terrace?",
         ["FoxFarm Ocean Forest", "worm castings"]),
        
        ("camera_lens",
         "My primary photography camera is a full-frame Sony A7 IV.",
         "My walkaround lens is the Sigma 24-70mm f/2.8 DG DN Art lens.",
         "What lens do I keep mounted on my Sony A7 IV camera for everyday walkaround shooting?",
         ["Sigma 24-70mm", "f/2.8"]),
        
        ("project_database_migration",
         "Our enterprise billing service is being migrated from DynamoDB to Spanner.",
         "The migration deadline for the Spanner cutover is scheduled for October 15th.",
         "What database are we migrating our enterprise billing service to, and when is the cutover deadline?",
         ["Spanner", "October 15th"]),
        
        ("espresso_water",
         "For brewing espresso on my La Marzocco, I do not use regular tap water.",
         "I remineralize zero-TDS distilled water using Lotus Coffee Water espresso formula drops.",
         "What water source and mineral additive do I use for brewing espresso?",
         ["Lotus Coffee Water", "distilled water"]),
        
        ("sister_profession",
         "My sister Ananya is a pediatric cardiologist living in London.",
         "Ananya works at Great Ormond Street Hospital for Children.",
         "What medical specialty does my sister Ananya practice and at which hospital?",
         ["pediatric cardiologist", "Great Ormond Street"]),
        
        ("monitor_calibration",
         "I calibrate my Dell UltraSharp display using a Calibrite Display Plus HL colorimeter.",
         "The calibration target is set to 120 nits brightness, D65 white point, and 2.2 gamma.",
         "What calibration tool and brightness/gamma targets do I use for my monitor?",
         ["Calibrite Display Plus", "120 nits", "2.2 gamma"])
    ]

    for i, (key, fact_1, fact_2, q_text, req_kws) in enumerate(multihop_sets):
        s1 = (i % 20) + 1
        s2 = s1 + 10
        id_1 = next_mem_id()
        id_2 = next_mem_id()

        mem_1 = MemoryRecord(
            id=id_1,
            session_id=s1,
            timestamp=generate_timestamp(s1, 14),
            content=fact_1,
            category=MemoryCategory.MULTIHOP,
            fact_key=f"{key}_part1",
            is_active=True
        )
        mem_2 = MemoryRecord(
            id=id_2,
            session_id=s2,
            timestamp=generate_timestamp(s2, 38),
            content=fact_2,
            category=MemoryCategory.MULTIHOP,
            fact_key=f"{key}_part2",
            is_active=True
        )
        memories.extend([mem_1, mem_2])

        # 15 Probes for S5
        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S5_MULTIHOP,
            question=q_text,
            expected_memory_ids=[id_1, id_2],
            outdated_memory_ids=[],
            noise_memory_ids=[],
            ground_truth_answer=f"{fact_1} {fact_2}",
            required_keywords=req_kws,
            forbidden_keywords=[]
        ))

    # Add 15 more multihop pairs (30 records) to reach 60 total multihop records
    for i in range(15):
        s1 = (i % 15) + 1
        s2 = s1 + 8
        id_1 = next_mem_id()
        id_2 = next_mem_id()
        memories.append(MemoryRecord(
            id=id_1,
            session_id=s1,
            timestamp=generate_timestamp(s1, 10),
            content=f"Microservice Component X-{i} exposes gRPC port {50050 + i}.",
            category=MemoryCategory.MULTIHOP,
            fact_key=f"grpc_component_{i}_part1",
            is_active=True
        ))
        memories.append(MemoryRecord(
            id=id_2,
            session_id=s2,
            timestamp=generate_timestamp(s2, 40),
            content=f"Microservice Component X-{i} requires mTLS client certificate authentication.",
            category=MemoryCategory.MULTIHOP,
            fact_key=f"grpc_component_{i}_part2",
            is_active=True
        ))

    # -------------------------------------------------------------
    # 6. SCENARIO 6: IRRELEVANT CHITCHAT / NOISE (180 records, 15 probes)
    # -------------------------------------------------------------
    noise_sentences = [
        "Haha, that's such a hilarious story, thanks for sharing!",
        "The weather forecast here says it might rain later this afternoon.",
        "Did you know that Python was named after Monty Python's Flying Circus, not the snake?",
        "I saw an interesting YouTube documentary about the history of UNIX operating systems.",
        "That's a very cool perspective, I hadn't thought about it that way before.",
        "Nice, let me get a glass of water before we continue.",
        "I was reading an article about how electric cars handle winter battery range.",
        "Wow, technology moves so fast these days, it's hard to keep up with every new framework.",
        "That sounds awesome! Hope you have a wonderful rest of your day.",
        "Just testing my keyboard to see if the spacebar feels tactile enough.",
        "There are so many coffee shops opening up around the city lately.",
        "I love listening to rain sounds when relaxing in the evening.",
        "Yeah, totally agree with you on that point, makes complete sense.",
        "Interesting trivia: the first computer bug was an actual moth found in a relay.",
        "Can you imagine how computers will look fifty years from now?",
        "That's neat! Good luck with whatever you're working on today.",
        "I wonder if humans will ever build a permanent base on Mars.",
        "It's always nice to take a 5-minute walk away from the screen every hour.",
        "Some people prefer light mode for reading outdoors in sunlight, which is understandable.",
        "Thanks for the tip, appreciate your help as always!"
    ]

    # Generate 180 noise records
    noise_ids = []
    for i in range(180):
        session_idx = (i % NUM_SESSIONS) + 1
        ts = generate_timestamp(session_idx, minute_offset=(i % 55))
        mid = next_mem_id()
        base_s = noise_sentences[i % len(noise_sentences)]
        content = f"{base_s} (Chat log #{i+1})"
        memories.append(MemoryRecord(
            id=mid,
            session_id=session_idx,
            timestamp=ts,
            content=content,
            category=MemoryCategory.NOISE,
            fact_key=f"chitchat_{i}",
            is_active=False
        ))
        noise_ids.append(mid)

    # 15 Probes for S6 (Probes asking about facts where noise shares keywords like Python, Linux, coffee, weather)
    noise_probe_templates = [
        ("What programming language do I code in primarily?", ["Python"], ["Monty Python", "snake"]),
        ("What operating system do I use on my daily laptop?", ["Arch Linux"], ["UNIX operating systems", "YouTube documentary"]),
        ("What is my coffee brewing preference?", ["Aeropress"], ["so many coffee shops"]),
        ("What headphones do I wear to block out noise?", ["Sony WH-1000XM5"], ["rain sounds"]),
        ("What car do I drive?", ["Tesla Model Y"], ["winter battery range"]),
        ("What keyboard switches do I use?", ["Gateron Oil King"], ["spacebar feels tactile"]),
        ("Where do I live permanently?", ["Hyderabad"], ["wonderful rest of your day"]),
        ("What pet do I own?", ["Oliver"], ["hilarious story"]),
        ("What is my default web browser?", ["Firefox Developer Edition"], ["fifty years from now"]),
        ("What framework do I use for building backends?", ["FastAPI"], ["every new framework"]),
        ("What mechanical keyboard case do I have?", ["Keychron Q1 Pro"], ["spacebar"]),
        ("What color theme do I use in my code editor?", ["Catppuccin Mocha"], ["light mode"]),
        ("What watch do I use for running?", ["Garmin Forerunner"], ["take a 5-minute walk"]),
        ("What shell do I use in my terminal?", ["Zsh"], ["computer bug was an actual moth"]),
        ("What cloud provider does my team deploy to?", ["GCP", "Google Cloud Platform"], ["technology moves so fast"])
    ]

    for i, (q_text, req_kws, forb_kws) in enumerate(noise_probe_templates):
        probes.append(GroundTruthProbe(
            probe_id=next_probe_id(),
            scenario=ScenarioEnum.S6_NOISE,
            question=q_text,
            expected_memory_ids=[],  # Expected is measured separately, but here we track noise injection!
            outdated_memory_ids=[],
            noise_memory_ids=noise_ids[:30],  # Subset of noise records
            ground_truth_answer=f"Direct answer containing {req_kws[0]}.",
            required_keywords=req_kws,
            forbidden_keywords=forb_kws
        ))

    return memories, probes

def save_generated_data():
    """Builds and serializes dataset to disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    memories, probes = build_dataset()

    with open(MEMORIES_FILE, "w", encoding="utf-8") as f:
        json.dump([m.model_dump() for m in memories], f, indent=2)

    with open(GROUND_TRUTH_PROBES_FILE, "w", encoding="utf-8") as f:
        json.dump([p.model_dump() for p in probes], f, indent=2)

    print(f"Successfully generated {len(memories)} memory records -> {MEMORIES_FILE}")
    print(f"Successfully generated {len(probes)} ground-truth probes -> {GROUND_TRUTH_PROBES_FILE}")

    # Print scenario counts
    from collections import Counter
    mem_cats = Counter(m.category.value for m in memories)
    probe_scs = Counter(p.scenario.value for p in probes)
    print("\nMemory Breakdown by Category:")
    for cat, cnt in mem_cats.items():
        print(f"  - {cat}: {cnt}")
    print("\nProbe Breakdown by Scenario:")
    for sc, cnt in probe_scs.items():
        print(f"  - {sc}: {cnt}")

if __name__ == "__main__":
    save_generated_data()
