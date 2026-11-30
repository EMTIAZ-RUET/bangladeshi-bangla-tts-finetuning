#!/usr/bin/env python3
"""
Create Bengali/Bangla tokenizer for Chatterbox TTS
Based on research from:
- https://github.com/gokhaneraslan/chatterbox-finetuning
- https://huggingface.co/ResembleAI/chatterbox
"""

import json
from pathlib import Path
from collections import Counter
import unicodedata

def get_bangla_characters():
    """Get all Bangla/Bengali Unicode characters"""

    # Bangla Unicode blocks:
    # - Basic Bangla: U+0980 to U+09FF
    # - Additional characters for proper rendering

    bangla_chars = set()

    # Main Bangla block (U+0980 to U+09FF)
    for code_point in range(0x0980, 0x0A00):
        char = chr(code_point)
        # Only include assigned characters
        if unicodedata.category(char) != 'Cn':  # Cn = unassigned
            bangla_chars.add(char)

    # Essential ASCII characters for punctuation and numbers
    ascii_chars = set()
    # Digits
    for i in range(ord('0'), ord('9') + 1):
        ascii_chars.add(chr(i))

    # Common punctuation
    punctuation = ".,!?;:'\"-()[]{}। ॥"
    for char in punctuation:
        ascii_chars.add(char)

    return bangla_chars, ascii_chars


def analyze_training_data(csv_path):
    """Analyze what characters are actually used in training data"""

    all_chars = Counter()

    with open(csv_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) == 2:
                text = parts[1]
                for char in text:
                    all_chars[char] += 1

    return all_chars


def create_bangla_tokenizer(output_path, include_multilingual=False):
    """
    Create a tokenizer.json for Bangla

    Args:
        output_path: Where to save the tokenizer.json
        include_multilingual: If True, include characters from existing multilingual tokenizer
    """

    print("=" * 70)
    print("  Creating Bangla Tokenizer for Chatterbox TTS")
    print("=" * 70)

    # Special tokens (required by Chatterbox)
    special_tokens = ["[START]", "[STOP]", "[UNK]", "[SPACE]", "[PAD]", "[SEP]", "[CLS]", "[MASK]"]

    # Get Bangla characters
    bangla_chars, ascii_chars = get_bangla_characters()

    print(f"\n✓ Found {len(bangla_chars)} Bangla characters")
    print(f"✓ Including {len(ascii_chars)} ASCII characters")

    # Analyze actual usage in training data
    if Path("audio_mapping_merged.csv").exists():
        print("\n📊 Analyzing training data...")
        char_usage = analyze_training_data("audio_mapping_merged.csv")

        print(f"✓ Found {len(char_usage)} unique characters in training data")
        print(f"✓ Total characters: {sum(char_usage.values()):,}")

        # Show top 20 most common characters
        print("\nTop 20 most common characters:")
        for char, count in char_usage.most_common(20):
            char_display = char if char != ' ' else '[SPACE]'
            print(f"  '{char_display}': {count:,} times")

        # Use characters from training data
        training_chars = set(char_usage.keys())

        # Combine: training data + full Bangla block + ASCII
        all_chars = training_chars | bangla_chars | ascii_chars
    else:
        # If no training data, use full Bangla + ASCII
        all_chars = bangla_chars | ascii_chars
        print("\n⚠️  Training data not found, using full Bangla Unicode block")

    # Build vocabulary
    vocab = {}

    # Add special tokens first (IDs 0-7)
    for i, token in enumerate(special_tokens):
        vocab[token] = i

    # Add all characters
    sorted_chars = sorted(all_chars)
    for i, char in enumerate(sorted_chars, start=len(special_tokens)):
        vocab[char] = i

    print(f"\n✓ Total vocabulary size: {len(vocab)}")
    print(f"  - Special tokens: {len(special_tokens)}")
    print(f"  - Characters: {len(sorted_chars)}")

    # Create tokenizer structure compatible with Hugging Face tokenizers
    # Use character-level tokenization (not WordPiece) for proper Bangla support
    tokenizer_data = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": i, "content": token, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
            for i, token in enumerate(special_tokens)
        ],
        "normalizer": None,
        "pre_tokenizer": None,  # No pre-tokenization for character-level
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,  # Character-level: no merges
            "vocab": vocab,
            "merges": []  # Empty merges for character-level
        }
    }

    # Save tokenizer
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Saved tokenizer to: {output_path}")

    # Create vocab size config file
    config_path = Path(output_path).parent / "bangla_vocab_config.txt"
    with open(config_path, 'w') as f:
        f.write(f"NEW_VOCAB_SIZE={len(vocab)}\n")
        f.write(f"# Use this value in src/config.py and inference.py\n")
        f.write(f"# Total tokens: {len(vocab)}\n")
        f.write(f"# Special tokens: {len(special_tokens)}\n")
        f.write(f"# Characters: {len(sorted_chars)}\n")

    print(f"✓ Saved config to: {config_path}")

    return vocab, len(vocab)


def test_tokenizer(tokenizer_path, test_sentences):
    """Test the tokenizer with sample Bangla sentences"""
    from tokenizers import Tokenizer

    print("\n" + "=" * 70)
    print("  Testing Bangla Tokenizer")
    print("=" * 70)

    tokenizer = Tokenizer.from_file(tokenizer_path)

    for i, sentence in enumerate(test_sentences, 1):
        print(f"\n[{i}] Text: {sentence}")

        # Tokenize
        encoded = tokenizer.encode(sentence.replace(' ', '[SPACE]'))

        print(f"    Tokens: {encoded.tokens}")
        print(f"    IDs: {encoded.ids}")
        print(f"    Length: {len(encoded.ids)} tokens")

        # Check for unknown tokens
        unk_count = sum(1 for token in encoded.tokens if token == '[UNK]')
        if unk_count > 0:
            print(f"    ⚠️  {unk_count} unknown tokens!")
        else:
            print(f"    ✓ All characters recognized")


if __name__ == "__main__":
    import sys

    # Output path
    output_dir = Path("bangla_tokenizer")
    output_dir.mkdir(exist_ok=True)

    tokenizer_path = output_dir / "tokenizer.json"

    # Create tokenizer
    vocab, vocab_size = create_bangla_tokenizer(tokenizer_path)

    # Test sentences
    test_sentences = [
        "আপনি কি আমাকে সাহায্য করতে পারবেন?",
        "আমি বাংলায় কথা বলতে পারি।",
        "আপনার নাম কি?",
        "আজকের আবহাওয়া কেমন?",
        "ধন্যবাদ।"
    ]

    # Test tokenizer
    test_tokenizer(str(tokenizer_path), test_sentences)

    print("\n" + "=" * 70)
    print("  ✅ Bangla Tokenizer Created Successfully!")
    print("=" * 70)
    print(f"\nTokenizer file: {tokenizer_path}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"\nNext steps:")
    print(f"1. Use NEW_VOCAB_SIZE={vocab_size} in your training config")
    print(f"2. Update finetune script to use this tokenizer")
    print(f"3. The model will resize embeddings automatically during training")
