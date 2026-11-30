#!/usr/bin/env python3
"""
Prepare XTTS dataset from audio_output and audio_mapping_merged.csv
Creates proper directory structure with metadata files
"""

import os
import shutil
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Configuration
AUDIO_SOURCE_DIR = "/home/bs00728/TTSdata-Generation/audio_output"
MAPPING_FILE = "/home/bs00728/TTSdata-Generation/audio_mapping_merged.csv"
OUTPUT_DIR = "/home/bs00728/TTSdata-Generation/xtts-dataset-prepared"
EVAL_SPLIT = 0.01  # 1% for evaluation (about 1100 samples)

def main():
    print("="*80)
    print("XTTS Dataset Preparation")
    print("="*80)

    # Create output directory
    output_path = Path(OUTPUT_DIR)
    wavs_path = output_path / "wavs"
    wavs_path.mkdir(parents=True, exist_ok=True)

    print(f"\n1. Reading mapping file: {MAPPING_FILE}")

    # Read mapping file
    data = []
    with open(MAPPING_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '|' not in line:
                continue
            parts = line.split('|')
            if len(parts) >= 2:
                audio_file = parts[0].strip()
                text = parts[1].strip()
                data.append({'audio_file': audio_file, 'text': text})

    print(f"✅ Found {len(data)} entries in mapping file")

    # Find all batch directories
    print(f"\n2. Finding audio files in: {AUDIO_SOURCE_DIR}")
    batch_dirs = sorted([d for d in Path(AUDIO_SOURCE_DIR).iterdir() if d.is_dir() and d.name.startswith('batch_')])
    print(f"✅ Found {len(batch_dirs)} batch directories")

    # Create mapping of audio filenames to full paths
    audio_file_map = {}
    for batch_dir in batch_dirs:
        for audio_file in batch_dir.glob("*.wav"):
            audio_file_map[audio_file.name] = audio_file

    print(f"✅ Found {len(audio_file_map)} audio files")

    # Match mapping with audio files
    print(f"\n3. Matching mapping with audio files...")
    matched_data = []
    missing_count = 0

    for entry in tqdm(data):
        audio_filename = entry['audio_file']
        if audio_filename in audio_file_map:
            matched_data.append({
                'source_path': audio_file_map[audio_filename],
                'audio_filename': audio_filename,
                'text': entry['text']
            })
        else:
            missing_count += 1

    print(f"✅ Matched {len(matched_data)} audio files")
    if missing_count > 0:
        print(f"⚠️  {missing_count} files in mapping not found in audio_output")

    # Copy audio files and create metadata
    print(f"\n4. Copying audio files to {wavs_path}")
    successful_entries = []

    for entry in tqdm(matched_data):
        dest_path = wavs_path / entry['audio_filename']
        try:
            shutil.copy2(entry['source_path'], dest_path)
            successful_entries.append({
                'audio_file': f"wavs/{entry['audio_filename']}",
                'text': entry['text'],
                'speaker_name': '@BanglaAgent'
            })
        except Exception as e:
            print(f"Error copying {entry['audio_filename']}: {e}")

    print(f"✅ Copied {len(successful_entries)} audio files")

    # Split into train and eval
    print(f"\n5. Splitting into train and eval sets...")
    total_samples = len(successful_entries)
    eval_size = int(total_samples * EVAL_SPLIT)
    train_size = total_samples - eval_size

    # Shuffle
    import random
    random.seed(42)
    random.shuffle(successful_entries)

    train_data = successful_entries[:train_size]
    eval_data = successful_entries[train_size:]

    print(f"✅ Train set: {len(train_data)} samples")
    print(f"✅ Eval set: {len(eval_data)} samples")

    # Write metadata files
    print(f"\n6. Writing metadata files...")

    # metadata_train.csv
    train_path = output_path / "metadata_train.csv"
    with open(train_path, 'w', encoding='utf-8') as f:
        f.write("audio_file|text|speaker_name\n")
        for entry in train_data:
            f.write(f"{entry['audio_file']}|{entry['text']}|{entry['speaker_name']}\n")
    print(f"✅ Created: {train_path}")

    # metadata_eval.csv
    eval_path = output_path / "metadata_eval.csv"
    with open(eval_path, 'w', encoding='utf-8') as f:
        f.write("audio_file|text|speaker_name\n")
        for entry in eval_data:
            f.write(f"{entry['audio_file']}|{entry['text']}|{entry['speaker_name']}\n")
    print(f"✅ Created: {eval_path}")

    # Summary
    print(f"\n" + "="*80)
    print("Dataset Preparation Complete!")
    print("="*80)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Total samples: {total_samples}")
    print(f"Train samples: {len(train_data)}")
    print(f"Eval samples: {len(eval_data)}")

    # Calculate duration estimate
    avg_duration = 5  # seconds per audio (estimate)
    total_hours = (total_samples * avg_duration) / 3600
    print(f"\nEstimated dataset duration: ~{total_hours:.1f} hours")

    print(f"\nNext steps:")
    print(f"1. Upload dataset to Modal:")
    print(f"   modal volume put xtts-bangla-volume {OUTPUT_DIR} /data/dataset-bangla")
    print(f"2. Start training:")
    print(f"   modal run modal_xtts_complete_training.py")

if __name__ == "__main__":
    main()
