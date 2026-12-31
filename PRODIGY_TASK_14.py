
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from collections import Counter
from wordcloud import WordCloud

# Create output folder
os.makedirs("output", exist_ok=True)

# Load dataset
print("Loading dataset...")

df = pd.read_csv(
    "twitter_training.csv",
    header=None,
    names=["ID", "Topic", "Sentiment", "Text"],
    encoding="utf-8",
    on_bad_lines="skip"
)

# Data cleaning
df.dropna(subset=["Sentiment", "Text"], inplace=True)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nSentiment counts:")
print(df["Sentiment"].value_counts())

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

df["Clean_Text"] = df["Text"].apply(clean_text)

# 1. Sentiment Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Sentiment")
plt.title("Sentiment Distribution")
plt.savefig("output/sentiment_distribution.png")
plt.show()

# 2. Sentiment Pie Chart
counts = df["Sentiment"].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(counts, labels=counts.index, autopct="%1.1f%%")
plt.title("Sentiment Percentage")
plt.savefig("output/sentiment_pie_chart.png")
plt.show()

# 3. Topic-wise Sentiment
top_topics = df["Topic"].value_counts().head(10).index

plt.figure(figsize=(12, 6))
sns.countplot(
    data=df[df["Topic"].isin(top_topics)],
    x="Topic",
    hue="Sentiment"
)
plt.xticks(rotation=45)
plt.title("Topic-wise Sentiment Analysis")
plt.tight_layout()
plt.savefig("output/topic_sentiment.png")
plt.show()

# 4. Word Frequency
all_words = " ".join(df["Clean_Text"]).split()
word_counts = Counter(all_words)
common_words = word_counts.most_common(15)

words = [x[0] for x in common_words]
frequencies = [x[1] for x in common_words]

plt.figure(figsize=(10, 6))
sns.barplot(x=frequencies, y=words)
plt.title("Top 15 Frequent Words")
plt.tight_layout()
plt.savefig("output/word_frequency.png")
plt.show()

# 5. Word Cloud
text_data = " ".join(df["Clean_Text"])

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="white"
).generate(text_data)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Social Media Word Cloud")
plt.savefig("output/wordcloud.png")
plt.show()

# Save cleaned dataset
df.to_csv("output/cleaned_sentiment_data.csv", index=False)

print("\nSentiment Analysis Completed Successfully!")
print("All graphs saved in output folder.")
