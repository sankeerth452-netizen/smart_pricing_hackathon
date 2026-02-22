# eda_terminal.py

import pandas as pd
import numpy as np
import re
from collections import Counter

# -----------------------
# Load dataset
# -----------------------
df = pd.read_csv(r'C:\Users\sanke\PycharmProjects\smart_pricing_hackathon\dataset\train.csv')

# -----------------------
# Dataset overview
# -----------------------
print("===== Dataset Info =====")
print(df.info())
print("\n===== First 5 rows =====")
print(df.head())
print("\n===== Basic Statistics =====")
print(df.describe())

# -----------------------
# Price summary
# -----------------------
print("\n===== Price Summary =====")
print(df['price'].describe())
print("Top 5 highest prices:", df['price'].nlargest(5).values)
print("Top 5 lowest prices:", df['price'].nsmallest(5).values)

# -----------------------
# Text length analysis
# -----------------------
df['text_length'] = df['catalog_content'].apply(lambda x: len(str(x).split()))
print("\n===== Text Length Summary =====")
print(df['text_length'].describe())
print("Top 5 longest descriptions:", df['text_length'].nlargest(5).values)
print("Top 5 shortest descriptions:", df['text_length'].nsmallest(5).values)

# -----------------------
# Item Pack Quantity (IPQ) extraction
# -----------------------
def extract_ipq(text):
    match = re.search(r'(\d+)\s*(pcs|pieces|pack|kg|g|ml)?', str(text), re.IGNORECASE)
    return int(match.group(1)) if match else 1

df['IPQ'] = df['catalog_content'].apply(extract_ipq)
print("\n===== Item Pack Quantity (IPQ) Summary =====")
print(df['IPQ'].describe())
print("Top 5 largest IPQ:", df['IPQ'].nlargest(5).values)
print("Top 5 smallest IPQ:", df['IPQ'].nsmallest(5).values)

# -----------------------
# Common words in catalog_content
# -----------------------
all_text = " ".join(df['catalog_content'].astype(str).tolist())
words = all_text.lower().split()
most_common_words = Counter(words).most_common(20)
print("\n===== Top 20 words in catalog_content =====")
for word, count in most_common_words:
    print(f"{word}: {count}")

# -----------------------
# Price vs IPQ & Text Length summary
# -----------------------
print("\n===== Average price by IPQ =====")
print(df.groupby('IPQ')['price'].mean().sort_values(ascending=False).head(10))

print("\n===== Average price by text length (bucketed by 10 words) =====")
df['text_length_bucket'] = (df['text_length']//10)*10
print(df.groupby('text_length_bucket')['price'].mean().sort_values(ascending=False).head(10))

# -----------------------
# Missing / invalid image links
# -----------------------
print("\n===== Image Links Summary =====")
print("Missing image links:", df['image_link'].isnull().sum())
print("Invalid Amazon image URLs (not containing 'amazon.com'):", (df['image_link'].str.contains('amazon.com')==False).sum())
