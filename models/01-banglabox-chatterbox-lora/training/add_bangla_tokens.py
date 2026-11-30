"""
Merge Bengali tokens from NEW vocab.json into Chatterbox's grapheme tokenizer.

tokenizer and adds them to the Chatterbox tokenizer (tokenizer.json / grapheme_mtl_merged_expanded_v1.json).

Usage:
    1. First run setup.py to download pretrained models
    2. Place your NEW vocab.json at: ./new_vocab.json (or update NEW_VOCAB_PATH below)
    3. Run: python add_bangla_tokens.py
    4. Update new_vocab_size in src/config.py with the printed number
"""

import json
import os
import sys

# Paths
CHATTERBOX_TOKENIZER_PATH = "./pretrained_models/tokenizer.json"
NEW_VOCAB_PATH = "./new_vocab.json" 
OUTPUT_PATH = "./pretrained_models/tokenizer.json"  # Overwrite

# Whether to include subword tokens (multi-char Bengali tokens like আপনার, করুন, etc.)
# Set to True for better Bengali coverage, False for character-level only
INCLUDE_SUBWORDS = True

# Maximum subword length to include (longer = more tokens but better coverage)
MAX_SUBWORD_LENGTH = 8


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_bengali_token(token):
    """Check if a token contains Bengali Unicode characters (U+0980-U+09FF)."""
    return any(0x0980 <= ord(c) <= 0x09FF for c in token)


def extract_bengali_tokens(new_vocab):
    """Extract Bengali characters and subwords from NEW vocabulary."""
    single_chars = {}
    subwords = {}
    lang_token = None

    for token, token_id in new_vocab.items():
        if token == '[bn]':
            lang_token = token
        elif is_bengali_token(token):
            if len(token) == 1:
                single_chars[token] = token_id
            else:
                subwords[token] = token_id

    return lang_token, single_chars, subwords


def extract_bengali_merges(new_merges):
    """Extract BPE merges that involve Bengali characters."""
    bengali_merges = []
    for merge in new_merges:
        if is_bengali_token(merge):
            bengali_merges.append(merge)
    return bengali_merges


def main():
    # Validate files exist
    if not os.path.exists(CHATTERBOX_TOKENIZER_PATH):
        print(f"ERROR: Chatterbox tokenizer not found at {CHATTERBOX_TOKENIZER_PATH}")
        print("Please run 'python setup.py' first to download pretrained models.")
        sys.exit(1)

    if not os.path.exists(NEW_VOCAB_PATH):
        print(f"ERROR: NEW vocab not found at {NEW_VOCAB_PATH}")
        print("Please download it from Modal: modal volume get new-finetune-data model/vocab.json ./new_vocab.json")
        sys.exit(1)

    # Load tokenizers
    print("Loading Chatterbox tokenizer...")
    cb_data = load_json(CHATTERBOX_TOKENIZER_PATH)
    cb_vocab = cb_data["model"]["vocab"]
    cb_merges = cb_data["model"].get("merges", [])
    cb_added_tokens = cb_data.get("added_tokens", [])

    print(f"  Current vocab size: {len(cb_vocab)}")
    print(f"  Current max token ID: {max(cb_vocab.values())}")
    print(f"  Current merges: {len(cb_merges)}")

    print("\nLoading NEW tokenizer...")
    new_data = load_json(NEW_VOCAB_PATH)
    new_vocab = new_data["model"]["vocab"]
    new_merges = new_data["model"].get("merges", [])

    # Extract Bengali tokens from NEW
    lang_token, single_chars, subwords = extract_bengali_tokens(new_vocab)
    bengali_merges = extract_bengali_merges(new_merges)

    print(f"  Bengali [bn] token: {'Found' if lang_token else 'Not found'}")
    print(f"  Bengali single characters: {len(single_chars)}")
    print(f"  Bengali subwords: {len(subwords)}")
    print(f"  Bengali BPE merges: {len(bengali_merges)}")

    # Also add Bengali dari punctuation if not present
    extra_tokens = ["।"]  # Bengali dari (full stop)
    if lang_token:
        extra_tokens.append("[bn]")

    # Determine which tokens to add
    tokens_to_add = []

    # 1. Add [bn] language token
    if "[bn]" not in cb_vocab:
        tokens_to_add.append("[bn]")
        print("\n  Adding [bn] language token")

    # 2. Add Bengali dari
    if "।" not in cb_vocab:
        tokens_to_add.append("।")
        print("  Adding Bengali dari (।)")

    # 3. Add single Bengali characters
    new_chars = 0
    for char in sorted(single_chars.keys(), key=lambda c: single_chars[c]):
        if char not in cb_vocab:
            tokens_to_add.append(char)
            new_chars += 1
    print(f"  Adding {new_chars} new Bengali characters")

    # 4. Add subword tokens (optional)
    if INCLUDE_SUBWORDS:
        new_subwords = 0
        for token in sorted(subwords.keys(), key=lambda t: subwords[t]):
            if token not in cb_vocab and len(token) <= MAX_SUBWORD_LENGTH:
                tokens_to_add.append(token)
                new_subwords += 1
        print(f"  Adding {new_subwords} Bengali subword tokens (max length={MAX_SUBWORD_LENGTH})")

    if not tokens_to_add:
        print("\nNo new tokens to add! Tokenizer already contains Bengali tokens.")
        print(f"Current vocab size: {len(cb_vocab)}")
        return

    # Add tokens to vocabulary
    next_id = max(cb_vocab.values()) + 1
    added_count = 0

    for token in tokens_to_add:
        if token not in cb_vocab:
            cb_vocab[token] = next_id

            # Add to added_tokens list
            is_special = token.startswith("[") and token.endswith("]")
            cb_added_tokens.append({
                "id": next_id,
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": is_special
            })

            next_id += 1
            added_count += 1

    # Add Bengali BPE merges
    if INCLUDE_SUBWORDS and bengali_merges:
        existing_merges = set(cb_merges)
        new_merges = []
        for merge in bengali_merges:
            if merge not in existing_merges:
                # Only add merge if BOTH parts AND the merged result are in our vocab.
                # Without this check, a merge like "আপনাকে র" would be added even though
                # "আপনাকের" was filtered out by MAX_SUBWORD_LENGTH and is not in vocab,
                # which creates invalid BPE rules that break tokenization.
                parts = merge.split(" ")
                merged_result = merge.replace(" ", "")
                if (len(parts) == 2
                        and parts[0] in cb_vocab
                        and parts[1] in cb_vocab
                        and merged_result in cb_vocab):
                    new_merges.append(merge)

        cb_merges.extend(new_merges)
        print(f"  Adding {len(new_merges)} Bengali BPE merges")

    # Update the tokenizer data
    cb_data["model"]["vocab"] = cb_vocab
    cb_data["model"]["merges"] = cb_merges
    cb_data["added_tokens"] = cb_added_tokens

    # Save
    save_json(cb_data, OUTPUT_PATH)

    final_vocab_size = len(cb_vocab)
    print(f"\n{'='*60}")
    print(f"SUCCESS! Added {added_count} new tokens")
    print(f"New vocab size: {final_vocab_size}")
    print(f"Tokenizer saved to: {OUTPUT_PATH}")
    print(f"{'='*60}")
    print(f"\n*** IMPORTANT: Update new_vocab_size in src/config.py to: {final_vocab_size} ***")
    print(f"    Change line: new_vocab_size: int = 52260 if is_turbo else {final_vocab_size}")


if __name__ == "__main__":
    main()
