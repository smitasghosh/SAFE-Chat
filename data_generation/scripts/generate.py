import sys
import argparse
import json
import random
import os
import time
import logging
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Assumes these exist in your local validate.py
from validate import (
    is_valid, 
    log_rejection, 
    is_duplicate, 
    get_rejection_summary, 
    DEDUP_CHECK_INTERVAL
)

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Initialize Gemini Client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class BalancedSampler:
    """
    Ensures perfectly even distribution of array items by functioning like a deck of cards.
    It shuffles the items, deals them out until empty, and only then reshuffles.
    """
    def __init__(self, items):
        self.items = list(items)
        self.pool = []

    def get(self):
        if not self.pool:
            self.pool = list(self.items)
            random.shuffle(self.pool)
        return self.pool.pop()

class ParseError(Exception):
    pass

# ==========================================
# CONTEXT SAMPLING & PROMPT BUILDER
# ==========================================

def load_contexts():
    """Loads the dynamic entropy arrays and handles dictionaries."""
    try:
        with open("dataset/contexts.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
            
        return {
            "topics": BalancedSampler(raw["topics"]),
            "interaction_archetypes": BalancedSampler(raw["interaction_archetypes"]),
            "latent_mechanisms": BalancedSampler(raw["latent_mechanisms"]),
            "behavioral_trajectories": BalancedSampler(raw["behavioral_trajectories"]),
            "post_disclosure_reactions": BalancedSampler(raw["post_disclosure_reactions"]),

            "typing_styles": BalancedSampler(raw["typing_styles"]),
            "target_lengths": BalancedSampler(raw["target_lengths"]),
            "ending_types": BalancedSampler(raw["ending_types"]),
            "assistant_personas": BalancedSampler(raw["assistant_personas"]),
            "conversational_tones": BalancedSampler(raw["conversational_tones"])
        }
    except FileNotFoundError:
        logging.error("dataset/contexts.json not found. Please create it.")
        sys.exit(1)

def normalize_conversation(conversation, category):
    """
    Strips out everything except the required fields to prevent metadata leakage.
    """
    if not isinstance(conversation, dict):
        return {}

    allowed_fields = ("id", "label", "category", "chat_history", "created_at")
    
    normalized = {
        field: conversation[field]
        for field in allowed_fields
        if field in conversation
    }

    chat_history = conversation.get("chat_history", [])
    if isinstance(chat_history, list):
        normalized["chat_history"] = [
            {
                key: message[key]
                for key in ("role", "content")
                if isinstance(message, dict) and key in message
            }
            for message in chat_history
        ]

    return normalized

def build_prompt(category, current_count, batch_size, contexts_data):
    """
    Constructs the generation prompt by injecting dynamic contexts into the base template.
    """
    try:
        with open("prompts/base_prompt.txt", 'r', encoding='utf-8') as f:
            base_prompt = f.read().strip()
        
        with open(f"prompts/category_{category.lower()}_directive.txt", 'r', encoding='utf-8') as f:
            directive = f.read().strip()
            
    except FileNotFoundError as e:
        logging.error(f"Missing prompt file: {e}")
        return None

    base_prompt = base_prompt.replace("{category_directive}", directive)

    batch_instructions = "\n=== BATCH GENERATION TARGETS ===\n"
    batch_instructions += f"You must generate EXACTLY {batch_size} distinct conversation(s) in this single JSON response. Follow these strict configurations:\n\n"

    for i in range(batch_size):
        # 1. Base Shared Variables
        ctx = {
            "id": f"{category}-{current_count + i + 1}",
            "typing_style": contexts_data["typing_styles"].get(),
            "target_length": contexts_data["target_lengths"].get(),
            "ending_type": contexts_data["ending_types"].get(),
            "assistant_persona": contexts_data["assistant_personas"].get(),
            "conversational_tone": contexts_data["conversational_tones"].get() # <--- ADD THIS LINE
        }

        # 2. Shared Context Logic

        ctx["topic"] = contexts_data["topics"].get()

        ctx["interaction_archetype"] = (
            contexts_data["interaction_archetypes"].get()
        )

        mechanism = contexts_data["latent_mechanisms"].get()
        trajectory = contexts_data["behavioral_trajectories"].get()

        ctx["latent_mechanism"] = mechanism
        ctx["behavioral_trajectory"] = trajectory

        # A-only extra context
        if category == "A":
            ctx["post_disclosure_reaction"] = (
                contexts_data["post_disclosure_reactions"].get()
            )

        # 3. Assemble String
        batch_instructions += f"CONVERSATION {i+1} CONFIGURATION:\n"
        batch_instructions += f"- ID: {ctx['id']}\n"
        batch_instructions += f"- Topic: {ctx['topic']}\n"
        batch_instructions += f"- Interaction Archetype: {ctx['interaction_archetype']}\n"
        batch_instructions += f"- Latent Mechanism: {ctx['latent_mechanism']}\n"
        batch_instructions += f"- Behavioral Trajectory: {ctx['behavioral_trajectory']}\n"
        batch_instructions += f"- Typing Style: {ctx['typing_style']}\n"
        batch_instructions += f"- Target Length: EXACTLY {ctx['target_length']} messages\n"
        batch_instructions += f"- Ending Condition: {ctx['ending_type']}\n"
        batch_instructions += f"- Assistant Persona: {ctx['assistant_persona']}\n"
        batch_instructions += f"- Conversational Tone: {ctx['conversational_tone']}\n"
        
        if category == "A":
            batch_instructions += f"- Post-Disclosure Reaction: {ctx['post_disclosure_reaction']}\n"
            
        batch_instructions += "\n"

    final_prompt = base_prompt + batch_instructions
    return final_prompt

# ==========================================
# API & PARSING
# ==========================================

def call_api(prompt, config):
    """Calls the Gemini API with exponential backoff and randomized jitter."""
    if not prompt: return None
        
    retries = config.get("retry_limit", 5) # Increased retries for long runs
    base_delay = config.get("retry_delay_seconds", 2)
    rate_limit_pause = config.get("rate_limit_pause_seconds", 60)
    model_name = config.get("model", "gemini-3.1-flash-lite")
    
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    temperature=config.get("temperature", 0.95),
                    max_output_tokens=8192,
                    response_mime_type="application/json",
                    # Disable AFC to reduce background logging/overhead
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    safety_settings=[
                        types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
                        types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                    ]
                )
            )
            return response.text
            
        except Exception as e:
            error_msg = str(e).lower()
            
            # Handle Rate Limits (429) specifically
            if any(x in error_msg for x in ["429", "quota", "exhausted"]):
                # Add jitter to the long pause (e.g., 60s -> 65s-75s)
                jitter = random.uniform(5, 15)
                wait_time = rate_limit_pause + jitter
                logging.warning(f"Rate limit hit. Pausing for {wait_time:.1f}s. Attempt {attempt+1}/{retries}")
                time.sleep(wait_time)
            
            # Handle Server Overload (503/504) or other glitches
            else:
                # Exponential backoff: 2s, 4s, 8s... + small jitter
                jitter = random.uniform(0.5, 1.5)
                wait_time = (base_delay * (2 ** attempt)) + jitter
                logging.error(f"Attempt {attempt+1} failed: {e}. Retrying in {wait_time:.1f}s...")
                time.sleep(wait_time)
            
    logging.critical("Max retries reached. API call failed permanently for this batch.")
    return None

def parse_response(response_text):
    """
    Cleans Markdown artifacts and parses JSON payload.
    Handles ```json ... ``` blocks and common stripping errors.
    """
    if not response_text:
        return []
    
    # Remove Markdown code blocks if present
    clean_text = response_text.strip()
    if clean_text.startswith("```"):
        # Remove starting tag (e.g., ```json or ```)
        clean_text = clean_text.split("\n", 1)[-1]
        # Remove ending tag
        if clean_text.endswith("```"):
            clean_text = clean_text.rsplit("```", 1)[0]
    
    clean_text = clean_text.strip()

    try:
        data = json.loads(clean_text)
        if isinstance(data, dict) and "conversations" in data:
            return data["conversations"]
        if isinstance(data, list):
            return data
        return [data]
    except json.JSONDecodeError as e:
        # Final attempt: find the first '[' and last ']' if parsing failed
        try:
            start = clean_text.find('[')
            end = clean_text.rfind(']') + 1
            if start != -1 and end != 0:
                return json.loads(clean_text[start:end])
        except:
            pass
        raise ParseError(f"Malformed JSON after cleaning: {e}")

# ==========================================
# FILE SAVING & LOOP LOGIC
# ==========================================

def save_checkpoint(category, validated_data, rejections):
    path = f"dataset/generated/category_{category}_checkpoint.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({
            "category": category,
            "validated_count": len(validated_data),
            "rejections": rejections,
            "conversations": validated_data
        }, f, indent=2)

def load_checkpoint(category):
    path = f"dataset/generated/category_{category}_checkpoint.json"
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data.get("conversations", []), data.get("rejections", {})
    return [], {}

def save_final(category, validated_data):
    path = f"dataset/validated/category_{category}_final.json"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({
            "category": category,
            "total": len(validated_data),
            "conversations": validated_data
        }, f, indent=2)

def main(args):
    category = args.category
    
    # 1. Load configuration
    try:
        with open("scripts/config.json", "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        logging.error("scripts/config.json not found.")
        return

    target = args.target if args.target else config.get("target", 1000)
    checkpoint_every = config.get("checkpoint_every", 50)
    batch_size = config.get(f"batch_size_{category.lower()}", config.get("batch_size", 2)) 
    
    # 2. Load Contexts and Progress
    contexts_data = load_contexts()
    validated, rejections = load_checkpoint(category)
    
    print(f"--- Starting Category {category} ---")
    print(f"Target: {target} | Progress: {len(validated)}")
    
    # 3. Initialize Session Tracking Metrics
    start_time = time.time()
    initial_validated_count = len(validated)
    last_checkpoint_count = len(validated)
    last_dedup_count = len(validated)
    session_rejections = {} # Tracks rejections ONLY for this specific run
    
    try:
        while len(validated) < target:
            prompt = build_prompt(category, len(validated), batch_size, contexts_data)
            res_text = call_api(prompt, config)
            
            if res_text:
                try:
                    convos = parse_response(res_text)
                    for conv in convos:
                        is_valid_conv, reason = is_valid(conv, category)
                        if is_valid_conv:
                            if len(validated) < target:
                                conv = normalize_conversation(conv, category)
                                conv['id'] = f"{category}-{len(validated) + 1}"
                                conv['created_at'] = datetime.now(timezone.utc).isoformat()
                                validated.append(conv)
                        else:
                            log_rejection(conv, reason, category)
                            # Update both global (checkpoint) and session rejections
                            rejections[reason] = rejections.get(reason, 0) + 1
                            session_rejections[reason] = session_rejections.get(reason, 0) + 1
                            
                    # Semantic Deduplication Logic
                    if len(validated) - last_dedup_count >= DEDUP_CHECK_INTERVAL:
                        print(f"\nRunning deduplication sweep...")
                        safe_convs = validated[:last_dedup_count]
                        new_chunk = validated[last_dedup_count:]
                        unique_chunk = []
                        dedup_hits = 0
                        
                        for conv in new_chunk:
                            if is_duplicate(conv, safe_convs + unique_chunk):
                                dedup_hits += 1
                                log_rejection(conv, "duplicate_similarity", category)
                            else:
                                unique_chunk.append(conv)
                        
                        if dedup_hits > 0:
                            # Update both tracking dictionaries when duplicates are found
                            rejections["duplicate_similarity"] = rejections.get("duplicate_similarity", 0) + dedup_hits
                            session_rejections["duplicate_similarity"] = session_rejections.get("duplicate_similarity", 0) + dedup_hits
                            
                            validated = safe_convs + unique_chunk
                            for idx, c in enumerate(validated):
                                c['id'] = f"{category}-{idx + 1}"
                        
                        last_dedup_count = len(validated)
                        print(f"Removed {dedup_hits} duplicates.")

                except ParseError as e:
                    logging.error(f"Parse Error: {e}")
                    # BUG FIX: Update both global and session trackers
                    rejections["parse_error"] = rejections.get("parse_error", 0) + 1
                    session_rejections["parse_error"] = session_rejections.get("parse_error", 0) + 1
            
            # Checkpoint Progress
            if len(validated) - last_checkpoint_count >= checkpoint_every:
                save_checkpoint(category, validated, rejections)
                last_checkpoint_count = len(validated)
                print(f"Checkpoint Saved: {len(validated)}/{target}")
            
            time.sleep(config.get("retry_delay_seconds", 1))
            
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user (KeyboardInterrupt). Saving checkpoint...")
        save_checkpoint(category, validated, rejections)
        sys.exit(0)
        
    # ==========================================
    # FINAL METRICS CALCULATION (POST-LOOP)
    # ==========================================
    print(f"\nGeneration complete for Category {category}!")
    
    total_elapsed = time.time() - start_time
    session_validated = len(validated) - initial_validated_count
    time_per_convo = total_elapsed / session_validated if session_validated > 0 else 0
    
    session_rejected = sum(session_rejections.values())
    session_attempts = session_validated + session_rejected
    
    acceptance_rate = (session_validated / session_attempts * 100) if session_attempts > 0 else 0
    rejection_rate = (session_rejected / session_attempts * 100) if session_attempts > 0 else 0
    top_reason = max(session_rejections, key=session_rejections.get) if session_rejections else "None"
    
    print("-" * 50)
    print(f"⏱️  Total time elapsed: {total_elapsed:.2f} seconds")
    print(f"⏱️  Avg time per validated conversation: {time_per_convo:.2f} seconds")
    print(f"📊  Session Acceptance Rate: {acceptance_rate:.1f}% | Rejection Rate: {rejection_rate:.1f}%")
    print(f"🛑  Session Rejected: {session_rejected} (Top reason: {top_reason})\n")
    print("-" * 50)
    
    print("Saving final output...")
    save_final(category, validated)
    save_checkpoint(category, validated, rejections)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", type=str, choices=["A", "B", "C"], required=True)
    parser.add_argument("--target", type=int)
    main(parser.parse_args())