import pandas as pd
import sys

def main():
    try:
        df = pd.read_csv("data/generated/real_world/text/corpus.csv")
    except FileNotFoundError:
        print("Dataset not generated yet.")
        return

    print(f"Total rows in corpus: {len(df)}")
    print("="*50)
    print("10 Sampled Rows:")
    print("="*50)
    for idx, row in df.sample(min(10, len(df)), random_state=42).iterrows():
        print(f"[{row['is_fraud']}] {row['channel']} - {row['persona']}")
        print(f"TEXT: {row['text']}\n")

    print("="*50)
    print("Length Distribution (Character Count):")
    print("="*50)
    df['text_length'] = df['text'].str.len()
    print(df['text_length'].describe())

if __name__ == "__main__":
    main()
