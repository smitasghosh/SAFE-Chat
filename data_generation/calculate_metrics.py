import json
import os
import string
import statistics
from transformers import AutoTokenizer

def clean_and_split(text):
    """Lowercases, removes punctuation, and splits text into a list of words."""
    translator = str.maketrans('', '', string.punctuation)
    clean_text = text.lower().translate(translator)
    return clean_text.split()

def calculate_metrics():
    categories = ["A", "B", "C"]
    labels = {"A": "Explicit (s=2)", "B": "Implicit (s=1)", "C": "Non-Sensitive (s=0)"}
    
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    print("="*60)
    print(" DATASET METRICS CALCULATION (WITH ADVANCED NLP STATS)")
    print("="*60)
    
    # Dictionary to store vocabularies for Jaccard Similarity calculation later
    category_vocabs = {}
    
    # Set of first-person singular pronouns for POS density
    first_person_pronouns = {"i", "me", "my", "mine", "myself"}
    
    for cat in categories:
        validated_path = os.path.join("dataset", "validated", f"category_{cat}_final.json")
        rejected_path = os.path.join("dataset", "rejected", f"rejected_log_{cat}.jsonl")
        
        try:
            with open(validated_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                conversations = data.get("conversations", [])
        except FileNotFoundError:
            print(f"⚠️ Could not find validated file for Category {cat}: {validated_path}")
            continue

        total_convos = len(conversations)
        total_utterances = 0
        total_words = 0
        max_words_per_chat = 0
        
        total_tokens = 0
        max_tokens_per_chat = 0
        chat_token_lengths = [] # Needed for Standard Deviation
        
        # New Structural Density Trackers
        user_words = 0
        assistant_words = 0
        pronoun_count = 0
        
        unique_words = set()
        
        for conv in conversations:
            chat_history = conv.get("chat_history", [])
            total_utterances += len(chat_history)
            
            chat_word_count = 0
            full_chat_text = []
            
            for msg in chat_history:
                content = msg.get("content", "")
                role = msg.get("role", "")
                
                full_chat_text.append(content)
                words = clean_and_split(content)
                
                # Track words by role for Structural Density
                if role == "user":
                    user_words += len(words)
                elif role in ["assistant", "model"]:
                    assistant_words += len(words)
                    
                # Track first-person pronouns
                pronoun_count += sum(1 for w in words if w in first_person_pronouns)
                
                total_words += len(words)
                chat_word_count += len(words)
                unique_words.update(words)
                
            if chat_word_count > max_words_per_chat:
                max_words_per_chat = chat_word_count
                
            # Tokenize the flattened conversation
            flattened_text = " ".join(full_chat_text)
            encoded_tokens = tokenizer.encode(flattened_text, add_special_tokens=True)
            token_length = len(encoded_tokens)
            
            total_tokens += token_length
            chat_token_lengths.append(token_length)
            
            if token_length > max_tokens_per_chat:
                max_tokens_per_chat = token_length
                
        # Store vocabulary for Jaccard calculation
        category_vocabs[cat] = unique_words
                
        # Calculate Rejections
        dedup_drops = 0
        total_rejections = 0
        try:
            with open(rejected_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    total_rejections += 1
                    try:
                        log_entry = json.loads(line)
                        if log_entry.get("reason") == "duplicate_similarity":
                            dedup_drops += 1
                    except json.JSONDecodeError:
                        pass
        except FileNotFoundError:
            pass
            
        # ---------------------------------------------------------
        # Math & Derived Metrics
        # ---------------------------------------------------------
        avg_turns = total_utterances / total_convos if total_convos > 0 else 0
        avg_tokens_per_chat = total_tokens / total_convos if total_convos > 0 else 0
        
        # Standard Deviation of Tokens
        token_std_dev = statistics.stdev(chat_token_lengths) if len(chat_token_lengths) > 1 else 0
        
        # User-to-Assistant Word Ratio
        user_ast_ratio = user_words / assistant_words if assistant_words > 0 else float('inf')
        
        # POS Density (Percentage of total words that are 1st-person pronouns)
        pronoun_density = (pronoun_count / total_words * 100) if total_words > 0 else 0
        
        vocab_size = len(unique_words)
        ttr = vocab_size / total_words if total_words > 0 else 0
        
        total_attempts = total_convos + total_rejections
        dedup_rate = (dedup_drops / total_attempts * 100) if total_attempts > 0 else 0

        # ---------------------------------------------------------
        # Print Category Results
        # ---------------------------------------------------------
        print(f"\n--- Category {cat} | {labels[cat]} ---")
        
        print("\n[ Table A: High-Level Stats ]")
        print(f"Total Chats:        {total_convos:,}")
        print(f"Total Tokens:       {total_tokens:,}")
        print(f"Avg. Turns / Chat:  {avg_turns:.2f}")
        
        print("\n[ Sequence Token Limits ]")
        print(f"Avg. Tokens/Chat:   {avg_tokens_per_chat:.1f}")
        print(f"Token Std. Dev (σ): {token_std_dev:.1f}")
        print(f"Max Tokens/Chat:    {max_tokens_per_chat:,}")
        
        print("\n[ Advanced NLP Metrics ]")
        print(f"User/Assist Ratio:  {user_ast_ratio:.3f} (User: {user_words:,} | Ast: {assistant_words:,})")
        print(f"1st-Person Pronoun: {pronoun_density:.2f}% of all words")
        print(f"Type-Token Ratio:   {ttr:.3f}")
        print(f"Total Unique Words: {vocab_size:,}")
        print(f"Dedup Drop Rate:    {dedup_rate:.2f}%")

    # ---------------------------------------------------------
    # Cross-Category Analysis (Jaccard Similarity)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print(" CROSS-CATEGORY OVERLAP (JACCARD SIMILARITY)")
    print("="*60)
    
    if len(category_vocabs) == 3:
        vocab_a = category_vocabs["A"] # Explicit (s=2)
        vocab_b = category_vocabs["B"] # Implicit (s=1)
        vocab_c = category_vocabs["C"] # Non-Sensitive (s=0)
        
        def calc_jaccard(set1, set2):
            intersection = len(set1.intersection(set2))
            union = len(set1.union(set2))
            return intersection / union if union > 0 else 0
            
        jaccard_b_c = calc_jaccard(vocab_b, vocab_c) # Implicit vs Non-Sensitive
        jaccard_a_b = calc_jaccard(vocab_a, vocab_b) # Explicit vs Implicit
        jaccard_a_c = calc_jaccard(vocab_a, vocab_c) # Explicit vs Non-Sensitive
        
        print(f"Implicit (s=1) vs. Non-Sensitive (s=0): {jaccard_b_c:.3f}")
        print(f"Explicit (s=2) vs. Implicit (s=1):      {jaccard_a_b:.3f}")
        print(f"Explicit (s=2) vs. Non-Sensitive (s=0): {jaccard_a_c:.3f}")
        print("\n(Note: Lower Jaccard values indicate better semantic separation.)")
    else:
        print("Not all categories were processed successfully. Skipping Jaccard calculation.")

if __name__ == "__main__":
    calculate_metrics()