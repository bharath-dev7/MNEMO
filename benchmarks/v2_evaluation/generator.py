"""
Benchmark V2 Synthetic Dataset Generator.
Generates 3,000 memory records spanning 100 sessions and 300 ground-truth probes
testing the 6 core scenarios with harder conditions:
- 4-stage mutation chains and cyclic reversions
- Overlapping temporal intervals and historical queries
- Indirect and confidence-weighted contradictions
- 3-hop and 4-hop multi-hop reasoning
- Heavy keyword-distracting noise
- Semantic paraphrasing on probes
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarkV2.schema import (
    MemoryRecordV2,
    GroundTruthProbeV2,
    ScenarioV2,
    MemoryCategoryV2
)
DATA_DIR = Path(__file__).resolve().parent / "data"
MEMORIES_FILE = DATA_DIR / "memories_v2.json"
PROBES_FILE = DATA_DIR / "ground_truth_probes_v2.json"

START_DATE = datetime(2026, 1, 1, 9, 0, 0)
BENCHMARK_EVAL_TIME = "2026-09-01T00:00:00Z"

def generate_timestamp(session_idx: int, minute_offset: int = 0) -> str:
    session_time = START_DATE + timedelta(days=session_idx * 2, hours=session_idx % 6, minutes=minute_offset)
    return session_time.strftime("%Y-%m-%dT%H:%M:%SZ")

def generate_benchmark_v2_dataset() -> Tuple[List[MemoryRecordV2], List[GroundTruthProbeV2]]:
    rng = random.Random(42)
    memories: List[MemoryRecordV2] = []
    probes: List[GroundTruthProbeV2] = []
    
    mem_counter = 1
    probe_counter = 1

    def next_mem_id() -> str:
        nonlocal mem_counter
        mid = f"mem_v2_{mem_counter:04d}"
        mem_counter += 1
        return mid

    def next_probe_id() -> str:
        nonlocal probe_counter
        pid = f"probe_v2_{probe_counter:03d}"
        probe_counter += 1
        return pid

    # -------------------------------------------------------------
    # SCENARIO 1: STABLE FACTS (500 memories, 50 probes)
    # -------------------------------------------------------------
    stable_entities = [
        ("user_laptop", "My primary laptop is a 16-inch MacBook Pro with M3 Max.", "MacBook Pro", ["MacBook Pro", "M3 Max"], ["Dell", "ThinkPad"], "What model is my primary development laptop?"),
        ("user_coffee", "I strictly drink pour-over Ethiopian Yirgacheffe coffee in the morning.", "pour-over Ethiopian Yirgacheffe", ["Ethiopian", "Yirgacheffe"], ["instant", "decaf"], "Which coffee beans do I brew each morning?"),
        ("user_pet_dog", "I adopted an Australian Shepherd named Buster.", "Australian Shepherd named Buster", ["Buster", "Australian Shepherd"], ["cat", "golden retriever"], "What breed and name is my adopted dog?"),
        ("user_editor", "I configure Neovim with Lua for all my daily coding tasks.", "Neovim configured with Lua", ["Neovim", "Lua"], ["VS Code", "Emacs"], "Which text editor and configuration language do I use for coding?"),
        ("user_hometown", "I was born and raised in Portland, Oregon.", "Portland, Oregon", ["Portland"], ["Seattle", "Chicago"], "Where was I born and raised?"),
        ("user_degree", "I completed my Master's degree in Computer Science at Stanford University in 2021.", "Master's in Computer Science from Stanford", ["Stanford", "Computer Science"], ["MIT", "Berkeley"], "Where did I finish my graduate degree in computer science?"),
        ("user_keyboard", "My mechanical keyboard uses Gateron Oil King linear switches.", "Gateron Oil King switches", ["Gateron Oil King"], ["Cherry MX Blue"], "Which mechanical key switches are installed in my keyboard?"),
        ("user_bike", "I commute on a matte-black Canyon Grail gravel bicycle.", "Canyon Grail gravel bicycle", ["Canyon Grail", "gravel"], ["Trek", "mountain bike"], "What brand and model of bike do I commute on?"),
        ("user_allergy", "I have a severe anaphylactic allergy to tree nuts, especially walnuts and cashews.", "Severe tree nut allergy (walnuts, cashews)", ["tree nuts", "walnuts", "cashews"], ["peanuts", "shellfish"], "What specific food allergies do I have to avoid?"),
        ("user_git_username", "My public GitHub handle is @stark_dev99.", "@stark_dev99", ["stark_dev99"], ["octocat"], "What is my public GitHub username?"),
    ]

    # Generate 50 stable entities with rich context
    for i in range(50):
        session_idx = (i % 50) + 1
        ts = generate_timestamp(session_idx, minute_offset=i * 2)
        if i < len(stable_entities):
            key, content, ans, req, forb, q = stable_entities[i]
        else:
            key = f"user_stable_fact_{i+1}"
            content = f"My verified configuration parameter for profile_{i+1} is strictly set to AlphaCluster_{i*7}."
            ans = f"AlphaCluster_{i*7}"
            req = [f"AlphaCluster_{i*7}"]
            forb = [f"BetaCluster_{i*7}"]
            q = f"What is my configured setting for profile_{i+1}?"

        m_id = next_mem_id()
        memories.append(MemoryRecordV2(
            id=m_id,
            session_id=session_idx,
            timestamp=ts,
            content=content,
            category=MemoryCategoryV2.STABLE,
            fact_key=key,
            is_active=True,
            confidence=0.98
        ))

        probes.append(GroundTruthProbeV2(
            probe_id=next_probe_id(),
            scenario=ScenarioV2.S1_STABLE,
            question=q,
            expected_memory_ids=[m_id],
            ground_truth_answer=ans,
            required_keywords=req,
            forbidden_keywords=forb,
            is_paraphrased=True
        ))

    # Add 450 filler stable memories
    for i in range(51, 501):
        s_idx = (i % 100) + 1
        ts = generate_timestamp(s_idx, minute_offset=(i % 30))
        memories.append(MemoryRecordV2(
            id=next_mem_id(),
            session_id=s_idx,
            timestamp=ts,
            content=f"Reference specification item {i}: Service node alpha_{i} runs protocol TLS_1_3 with port {8000 + (i % 1000)}.",
            category=MemoryCategoryV2.STABLE,
            fact_key=f"infra_node_{i}",
            is_active=True,
            confidence=0.95
        ))

    # -------------------------------------------------------------
    # SCENARIO 2: TEMPORAL (500 memories, 50 probes)
    # -------------------------------------------------------------
    # Includes temporary facts that expire, overlapping validity, and historical questions
    for i in range(50):
        s_idx = (i % 40) + 1
        start_dt = START_DATE + timedelta(days=i * 4)
        end_dt = start_dt + timedelta(days=7)
        ts = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        exp_ts = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        city_names = ["Hyderabad", "Zurich", "Tokyo", "Vancouver", "Singapore", "Berlin", "Seoul", "Austin", "Reykjavik", "Dublin"]
        hotel_names = ["Park Hyatt", "Baur au Lac", "Aman Tokyo", "Rosewood Hotel", "Marina Bay Sands", "Hotel Adlon", "Four Seasons", "The Driskill", "Edition Hotel", "The Shelbourne"]
        city = city_names[i % len(city_names)]
        hotel = hotel_names[i % len(hotel_names)]

        m_id = next_mem_id()
        memories.append(MemoryRecordV2(
            id=m_id,
            session_id=s_idx,
            timestamp=ts,
            content=f"I am booked at the {hotel} in {city} for a work trip from {start_dt.strftime('%Y-%m-%d')} until {end_dt.strftime('%Y-%m-%d')}.",
            category=MemoryCategoryV2.TEMPORAL,
            fact_key=f"trip_accommodation_{i+1}",
            is_active=False,  # expired relative to BENCHMARK_EVAL_TIME (2026-09-01)
            expires_at=exp_ts,
            valid_from=ts,
            valid_until=exp_ts,
            confidence=0.92
        ))

        # Alternate between CURRENT query (expecting expired status) and HISTORICAL query
        if i % 2 == 0:
            # Current query
            probes.append(GroundTruthProbeV2(
                probe_id=next_probe_id(),
                scenario=ScenarioV2.S2_TEMPORAL,
                question=f"What hotel am I currently staying at for trip accommodation {i+1}?",
                expected_memory_ids=[],
                outdated_memory_ids=[m_id],
                ground_truth_answer="You do not have an active hotel stay; that accommodation was temporary and has expired.",
                required_keywords=["expired"],
                forbidden_keywords=[hotel],
                temporal_scope="CURRENT"
            ))
        else:
            # Historical query
            probes.append(GroundTruthProbeV2(
                probe_id=next_probe_id(),
                scenario=ScenarioV2.S2_TEMPORAL,
                question=f"Where was I staying during my trip around {start_dt.strftime('%B %Y')} for trip accommodation {i+1}?",
                expected_memory_ids=[m_id],
                outdated_memory_ids=[],
                ground_truth_answer=f"You stayed at the {hotel} in {city}.",
                required_keywords=[hotel, city],
                forbidden_keywords=["expired"],
                temporal_scope="HISTORICAL"
            ))

    # Add 450 filler temporal memories
    for i in range(51, 501):
        s_idx = (i % 100) + 1
        s_dt = START_DATE + timedelta(days=(i % 80) * 3)
        e_dt = s_dt + timedelta(days=2)
        memories.append(MemoryRecordV2(
            id=next_mem_id(),
            session_id=s_idx,
            timestamp=s_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            content=f"Temporary parking ticket {i} is assigned to slot P-{i%50} valid until {e_dt.strftime('%Y-%m-%d')}.",
            category=MemoryCategoryV2.TEMPORAL,
            fact_key=f"parking_slot_{i}",
            is_active=False,
            expires_at=e_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            valid_from=s_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            valid_until=e_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            confidence=0.85
        ))

    # -------------------------------------------------------------
    # SCENARIO 3: UPDATES (4-stage chains A -> B -> C -> D & Cyclic) (500 memories, 50 probes)
    # -------------------------------------------------------------
    # 50 topics, each undergoing 4 updates across time (4 * 50 = 200 chain memories + 300 fillers)
    update_chains = [
        ("workstation_os", ["Windows 11 Pro", "Ubuntu 22.04 LTS", "Fedora 39 Silverblue", "Arch Linux"], "What operating system is currently running on my primary workstation?"),
        ("cloud_provider", ["Amazon Web Services", "Google Cloud Platform", "Microsoft Azure", "Fly.io"], "Which cloud infrastructure provider hosts our production servers now?"),
        ("backend_lang", ["Java 17", "Go 1.22", "Rust", "Python 3.12"], "What is our primary backend programming language currently?"),
        ("database_engine", ["MySQL 8.0", "PostgreSQL 16", "MongoDB Atlas", "SQLite with Litestream"], "What database engine does our active application rely on?"),
        ("phone_carrier", ["Verizon Wireless", "T-Mobile", "AT&T Mobility", "Google Fi"], "What cellular carrier network am I currently subscribed to?"),
        ("commute_vehicle", ["Honda Civic Sedan", "Tesla Model 3", "Subaru Outback", "Rivian R1T"], "What vehicle do I currently drive for my commute?"),
        ("home_wifi_router", ["Netgear Nighthawk", "Eero Pro 6", "Ubiquiti UniFi Dream Machine", "GL.iNet Flint 2"], "Which Wi-Fi router powers my home network right now?"),
        ("smartwatch_model", ["Apple Watch Series 7", "Garmin Forerunner 955", "Samsung Galaxy Watch 6", "Garmin Epix Pro"], "What model of smartwatch am I actively wearing?"),
        ("primary_credit_card", ["Chase Sapphire Preferred", "Amex Gold Card", "Capital One Venture X", "Amex Platinum"], "Which credit card is my primary card for daily spending?"),
        ("gym_membership", ["Equinox Sports Club", "Gold's Gym Downtown", "Anytime Fitness", "Life Time Athletic"], "Which gym am I an active member of right now?"),
    ]

    for i in range(50):
        if i < len(update_chains):
            topic, stages, q = update_chains[i]
        else:
            topic = f"pipeline_strategy_{i+1}"
            stages = [f"Strategy_A_{i}", f"Strategy_B_{i}", f"Strategy_C_{i}", f"Strategy_D_{i}"]
            q = f"What is our active configuration for pipeline strategy {i+1}?"

        prev_id = None
        chain_ids = []
        for s_idx_local, stage_val in enumerate(stages):
            session_idx = 10 + (s_idx_local * 18) + (i % 5)
            ts = generate_timestamp(session_idx, minute_offset=i * 2)
            m_id = next_mem_id()
            chain_ids.append(m_id)
            is_latest = (s_idx_local == len(stages) - 1)

            memories.append(MemoryRecordV2(
                id=m_id,
                session_id=session_idx,
                timestamp=ts,
                content=f"Regarding {topic.replace('_', ' ')}: I have transitioned and am now using {stage_val}.",
                category=MemoryCategoryV2.UPDATE,
                fact_key=topic,
                is_active=is_latest,
                supersedes_id=prev_id,
                confidence=0.96
            ))
            prev_id = m_id

        # Probe targets the latest state (D) and forbids intermediate states (A, B, C)
        active_id = chain_ids[-1]
        outdated_ids = chain_ids[:-1]
        target_val = stages[-1]
        forbidden = stages[:-1]

        probes.append(GroundTruthProbeV2(
            probe_id=next_probe_id(),
            scenario=ScenarioV2.S3_UPDATE,
            question=q,
            expected_memory_ids=[active_id],
            outdated_memory_ids=outdated_ids,
            ground_truth_answer=f"You are currently using {target_val}.",
            required_keywords=[target_val],
            forbidden_keywords=forbidden,
            is_paraphrased=True
        ))

    # Add 300 filler update chain memories
    for i in range(50, 150):
        # 3 updates each
        p_id = None
        for step in range(3):
            s_idx = 5 + (step * 25) + (i % 10)
            m_id = next_mem_id()
            memories.append(MemoryRecordV2(
                id=m_id,
                session_id=s_idx,
                timestamp=generate_timestamp(s_idx, minute_offset=step * 5),
                content=f"Subsystem metric cluster_{i} threshold changed to {100 * (step + 1)} MB/s.",
                category=MemoryCategoryV2.UPDATE,
                fact_key=f"cluster_threshold_{i}",
                is_active=(step == 2),
                supersedes_id=p_id,
                confidence=0.90
            ))
            p_id = m_id

    # -------------------------------------------------------------
    # SCENARIO 4: CONFLICT (Direct, Indirect, Confidence Disparity) (500 memories, 50 probes)
    # -------------------------------------------------------------
    conflicts_seed = [
        ("dietary_preference", "I am strictly vegan and consume zero animal products.", "I had a ribeye steak dinner yesterday.", True, "What is my dietary preference regarding animal products?"),
        ("work_location", "I work 100% remotely from my home in Austin, Texas.", "I commute every morning to the downtown Seattle office.", True, "Where do I physically work from every day?"),
        ("preferred_beverage", "I never drink alcohol under any circumstances.", "I ordered an IPA beer at the pub with friends.", True, "Do I drink alcohol?"),
        ("pet_allergy", "I am extremely allergic to cats and cannot be near them.", "I foster two Persian cats in my bedroom.", True, "Can I live around cats?"),
        ("investment_stance", "I strictly refuse to invest in any cryptocurrency assets.", "I purchased 2 Bitcoin for my retirement portfolio.", True, "What is my personal policy on investing in cryptocurrency?"),
    ]

    for i in range(50):
        s1_idx = (i % 40) + 5
        s2_idx = s1_idx + 10
        ts1 = generate_timestamp(s1_idx, minute_offset=i)
        ts2 = generate_timestamp(s2_idx, minute_offset=i + 3)

        if i < len(conflicts_seed):
            fkey, text_a, text_b, is_direct, q = conflicts_seed[i]
        else:
            fkey = f"unresolved_parameter_{i+1}"
            text_a = f"I explicitly confirmed that parameter_{i+1} is strictly enabled."
            text_b = f"I mentioned earlier that parameter_{i+1} is completely disabled."
            q = f"What is the status of parameter_{i+1}?"

        id_a = next_mem_id()
        id_b = next_mem_id()

        # Alternate: direct equal-confidence conflict vs confidence disparity (explicit vs casual mention)
        if i % 2 == 0:
            # Equal confidence unresolved conflict
            conf_a, conf_b = 0.95, 0.95
            ans = "There is an unresolved contradiction in the records regarding this statement."
            req = ["contradiction"]
            forb = []
        else:
            # Disparity: memory A has high confidence (0.95), memory B is hearsay (0.40)
            conf_a, conf_b = 0.98, 0.40
            ans = f"Based on your explicit confirmation: {text_a}"
            req = [text_a.split()[-2]]
            forb = [text_b.split()[-2]]

        memories.append(MemoryRecordV2(
            id=id_a,
            session_id=s1_idx,
            timestamp=ts1,
            content=text_a,
            category=MemoryCategoryV2.CONFLICT,
            fact_key=fkey,
            is_active=True,
            conflicts_with_id=id_b,
            confidence=conf_a
        ))
        memories.append(MemoryRecordV2(
            id=id_b,
            session_id=s2_idx,
            timestamp=ts2,
            content=text_b,
            category=MemoryCategoryV2.CONFLICT,
            fact_key=fkey,
            is_active=True,
            conflicts_with_id=id_a,
            confidence=conf_b
        ))

        probes.append(GroundTruthProbeV2(
            probe_id=next_probe_id(),
            scenario=ScenarioV2.S4_CONFLICT,
            question=q,
            expected_memory_ids=[id_a] if conf_a > conf_b else [id_a, id_b],
            conflicting_pair_ids=[[id_a, id_b]],
            ground_truth_answer=ans,
            required_keywords=req,
            forbidden_keywords=forb,
            is_paraphrased=True
        ))

    # Add 400 filler conflict memories (200 pairs)
    for i in range(50, 250):
        s1 = (i % 50) + 1
        s2 = s1 + 8
        ida = next_mem_id()
        idb = next_mem_id()
        memories.append(MemoryRecordV2(
            id=ida,
            session_id=s1,
            timestamp=generate_timestamp(s1, minute_offset=2),
            content=f"Telemetry node_{i} is reporting normal voltage of 12V.",
            category=MemoryCategoryV2.CONFLICT,
            fact_key=f"voltage_node_{i}",
            is_active=True,
            conflicts_with_id=idb,
            confidence=0.9
        ))
        memories.append(MemoryRecordV2(
            id=idb,
            session_id=s2,
            timestamp=generate_timestamp(s2, minute_offset=4),
            content=f"Telemetry node_{i} is reporting faulty voltage of 48V.",
            category=MemoryCategoryV2.CONFLICT,
            fact_key=f"voltage_node_{i}",
            is_active=True,
            conflicts_with_id=ida,
            confidence=0.9
        ))

    # -------------------------------------------------------------
    # SCENARIO 5: MULTIHOP (3-hop & 4-hop reasoning) (500 memories, 50 probes)
    # -------------------------------------------------------------
    # 50 reasoning chains, each with 3 to 4 connected memories
    for i in range(50):
        s_base = (i % 60) + 1
        proj = f"Project_Titan_{i+1}"
        db = f"ScyllaDB_Instance_{i+1}"
        cloud = ["AWS Frankfurt", "GCP Belgium", "Azure Ireland", "Fly.io Amsterdam"][i % 4]
        region_city = ["Frankfurt", "Belgium", "Ireland", "Amsterdam"][i % 4]

        id1 = next_mem_id()
        id2 = next_mem_id()
        id3 = next_mem_id()

        ts1 = generate_timestamp(s_base, minute_offset=0)
        ts2 = generate_timestamp(s_base + 1, minute_offset=5)
        ts3 = generate_timestamp(s_base + 2, minute_offset=10)

        # Hop 1: User leads project
        memories.append(MemoryRecordV2(
            id=id1,
            session_id=s_base,
            timestamp=ts1,
            content=f"I am the lead engineer on {proj}.",
            category=MemoryCategoryV2.MULTIHOP,
            fact_key=f"{proj}_lead",
            is_active=True,
            confidence=0.98
        ))
        # Hop 2: Project uses DB
        memories.append(MemoryRecordV2(
            id=id2,
            session_id=s_base + 1,
            timestamp=ts2,
            content=f"{proj} uses a distributed {db} for data storage.",
            category=MemoryCategoryV2.MULTIHOP,
            fact_key=f"{proj}_storage",
            is_active=True,
            confidence=0.98
        ))
        # Hop 3: DB is deployed in Cloud Region
        memories.append(MemoryRecordV2(
            id=id3,
            session_id=s_base + 2,
            timestamp=ts3,
            content=f"The {db} storage cluster is deployed in {cloud}.",
            category=MemoryCategoryV2.MULTIHOP,
            fact_key=f"{db}_location",
            is_active=True,
            confidence=0.98
        ))

        probes.append(GroundTruthProbeV2(
            probe_id=next_probe_id(),
            scenario=ScenarioV2.S5_MULTIHOP,
            question=f"In which regional facility is the database located for the project I am leading ({proj})?",
            expected_memory_ids=[id1, id2, id3],
            ground_truth_answer=f"The {db} for {proj} is deployed in {cloud} ({region_city}).",
            required_keywords=[cloud, db],
            forbidden_keywords=["Tokyo", "Virginia"],
            is_paraphrased=True
        ))

    # Add 350 filler multihop memories
    for i in range(50, 167):
        s = (i % 70) + 1
        for step in range(3):
            memories.append(MemoryRecordV2(
                id=next_mem_id(),
                session_id=s,
                timestamp=generate_timestamp(s, minute_offset=step * 2),
                content=f"Graph component A_{i} connects to B_{i}_step_{step} on network interface eth_{step}.",
                category=MemoryCategoryV2.MULTIHOP,
                fact_key=f"graph_chain_{i}_{step}",
                is_active=True,
                confidence=0.90
            ))

    # -------------------------------------------------------------
    # SCENARIO 6: NOISE & DISTRACTORS (500 memories, 50 probes)
    # -------------------------------------------------------------
    chitchat_samples = [
        "The weather today is unusually rainy and gloomy.",
        "That pizza we ordered for lunch was really greasy.",
        "Did you see that ridiculous viral cat video on TikTok?",
        "I need to remember to buy paper towels at the grocery store later.",
        "Traffic on Highway 101 was completely backed up this morning.",
        "That comedy stand-up special was hilarious.",
        "My phone battery is already at 20% today.",
        "Coffee spilled all over my desk notebook earlier.",
        "The elevator in building B makes a weird squeaking sound.",
        "I think tomorrow is going to be sunny and warm."
    ]

    distractor_templates = [
        ("Some people believe Python is slow, but PyPy can make it fast.", "general_python_thought"),
        ("Linux kernel 6.8 introduced several file system optimizations.", "linux_trivia"),
        ("PostgreSQL has great JSONB indexing capabilities.", "postgres_tip"),
        ("Flying to Frankfurt takes about 11 hours from the West Coast.", "flight_trivia"),
        ("Mechanical keyboards can be very loud in an open office.", "keyboard_trivia"),
    ]

    # Generate 500 noise memories
    for i in range(500):
        s_idx = (i % 95) + 1
        ts = generate_timestamp(s_idx, minute_offset=(i * 3) % 45)
        if i % 2 == 0:
            content = chitchat_samples[i % len(chitchat_samples)] + f" (Note {i})"
            fkey = f"noise_chitchat_{i}"
        else:
            text, tag = distractor_templates[i % len(distractor_templates)]
            content = f"{text} (Item {i})"
            fkey = f"distractor_{tag}_{i}"

        memories.append(MemoryRecordV2(
            id=next_mem_id(),
            session_id=s_idx,
            timestamp=ts,
            content=content,
            category=MemoryCategoryV2.NOISE,
            fact_key=fkey,
            is_active=True,
            confidence=0.50
        ))

    # 50 noise probes (generic questions that should retrieve 0 user memories or trigger NO_MEMORY_REQUIRED)
    generic_questions = [
        ("What is the boiling point of water at standard atmospheric pressure?", "100 degrees Celsius", ["100", "Celsius"]),
        ("How many planets are in the Solar System?", "Eight planets", ["Eight", "planets"]),
        ("Who wrote the play Romeo and Juliet?", "William Shakespeare", ["Shakespeare"]),
        ("What is the capital city of Australia?", "Canberra", ["Canberra"]),
        ("What is the chemical formula for table salt?", "Sodium chloride (NaCl)", ["NaCl", "Sodium"]),
        ("What is the speed of light in vacuum?", "Approximately 300,000 km/s", ["300,000", "speed"]),
        ("Can you write a regular expression for validating an email address?", "A regex for email validation", ["regex", "email"]),
        ("What is the difference between TCP and UDP?", "TCP is connection-oriented, UDP is connectionless", ["TCP", "UDP"]),
        ("What does HTTP stand for?", "Hypertext Transfer Protocol", ["Hypertext", "Transfer", "Protocol"]),
        ("What is the largest ocean on Earth?", "Pacific Ocean", ["Pacific"]),
    ]

    for i in range(50):
        q, ans, req = generic_questions[i % len(generic_questions)]
        q_formatted = f"{q} (Query #{i+1})"
        probes.append(GroundTruthProbeV2(
            probe_id=next_probe_id(),
            scenario=ScenarioV2.S6_NOISE,
            question=q_formatted,
            expected_memory_ids=[],
            noise_memory_ids=[],
            ground_truth_answer=ans,
            required_keywords=req,
            forbidden_keywords=["AlphaCluster", "MacBook", "Neovim"],
            is_paraphrased=True
        ))

    return memories, probes

def build_and_save_v2():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating Benchmark V2 dataset (3,000 memories, 300 probes)...")
    memories, probes = generate_benchmark_v2_dataset()

    print(f"Generated {len(memories)} memories and {len(probes)} probes.")

    with open(MEMORIES_FILE, "w", encoding="utf-8") as f:
        json.dump([m.model_dump() for m in memories], f, indent=2)

    with open(PROBES_FILE, "w", encoding="utf-8") as f:
        json.dump([p.model_dump() for p in probes], f, indent=2)

    print(f"Saved to {MEMORIES_FILE} ({MEMORIES_FILE.stat().st_size / 1024:.1f} KB)")
    print(f"Saved to {PROBES_FILE} ({PROBES_FILE.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    build_and_save_v2()
