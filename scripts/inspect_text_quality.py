"""Detailed text quality and token analysis script."""

import csv
import re
from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw/data/all_data_en")

for task in ["informativeness", "humanitarian"]:
    print(f"\n================ {task.upper()} TEXT QUALITY ================")
    dfs = [
        pd.read_csv(
            raw_dir / f"crisis_consolidated_{task}_filtered_lang_en_{s}.tsv",
            sep="\t",
            quoting=csv.QUOTE_NONE,
            dtype=str,
            keep_default_na=False,
        )
        for s in ["train", "dev", "test"]
    ]
    df = pd.concat(dfs, ignore_index=True)
    texts = df["text"].tolist()
    total = len(texts)

    char_lens = [len(t) for t in texts]
    word_lens = [len(t.split()) for t in texts]

    url_pat = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    mention_pat = re.compile(r"@\w+")
    hashtag_pat = re.compile(r"#\w+")
    repeated_pat = re.compile(r"(.)\1{2,}")

    def count_emojis(text):
        return sum(1 for c in text if ord(c) > 0x1F000 and ord(c) < 0x1FA00)

    urls_count = 0
    mentions_count = 0
    hashtags_count = 0
    emojis_count = 0
    repeated_count = 0
    empty_count = 0
    short_count = 0
    long_count = 0  # > 280 chars (old twitter limit was 140, new is 280)

    for t in texts:
        t_clean = t.strip()
        if not t_clean:
            empty_count += 1
        if len(t_clean) < 15:
            short_count += 1
        if len(t_clean) > 280:
            long_count += 1
        if url_pat.search(t):
            urls_count += 1
        if mention_pat.search(t):
            mentions_count += 1
        if hashtag_pat.search(t):
            hashtags_count += 1
        if repeated_pat.search(t):
            repeated_count += 1
        if count_emojis(t) > 0:
            emojis_count += 1

    mean_chars = sum(char_lens) / total
    sorted_chars = sorted(char_lens)
    median_chars = sorted_chars[total // 2]

    mean_words = sum(word_lens) / total
    sorted_words = sorted(word_lens)
    median_words = sorted_words[total // 2]

    print(f"Total samples:           {total:,}")
    print(f"Empty texts:             {empty_count:,} ({empty_count/total*100:.2f}%)")
    print(f"Short texts (<15 chars): {short_count:,} ({short_count/total*100:.2f}%)")
    print(f"Long texts (>280 chars):  {long_count:,} ({long_count/total*100:.2f}%)")
    print(f"Char length:             Mean={mean_chars:.1f}, Median={median_chars}, Min={min(char_lens)}, Max={max(char_lens)}")
    print(f"Word count:              Mean={mean_words:.1f}, Median={median_words}, Min={min(word_lens)}, Max={max(word_lens)}")
    print(f"Posts with URLs:         {urls_count:,} ({urls_count/total*100:.2f}%)")
    print(f"Posts with @mentions:    {mentions_count:,} ({mentions_count/total*100:.2f}%)")
    print(f"Posts with #hashtags:    {hashtags_count:,} ({hashtags_count/total*100:.2f}%)")
    print(f"Posts with Emojis:       {emojis_count:,} ({emojis_count/total*100:.2f}%)")
    print(f"Posts with repeated chr: {repeated_count:,} ({repeated_count/total*100:.2f}%)")
