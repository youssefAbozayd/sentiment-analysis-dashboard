import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Sentiment Dashboard",
    layout="wide"
)

# ---------------- TITLE ----------------
st.title("📊 Product Review Sentiment Dashboard")

st.markdown("Analyze Amazon product reviews using NLP and Data Visualization")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products (1).csv")

# ---------------- CLEAN DATA ----------------
df = df[['reviews.text', 'reviews.rating']].dropna()

df.columns = ['text', 'rating']

df['text'] = df['text'].str.lower()

# ---------------- SENTIMENT FUNCTION ----------------
def label_sentiment(rating):
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"

df['sentiment'] = df['rating'].apply(label_sentiment)

# ---------------- TEXT LENGTH ----------------
df['text_length'] = df['text'].apply(len)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔍 Filter Reviews")

selected_sentiment = st.sidebar.selectbox(
    "Choose Sentiment",
    ["All", "positive", "neutral", "negative"]
)

if selected_sentiment != "All":
    filtered_df = df[df['sentiment'] == selected_sentiment]
else:
    filtered_df = df

# ---------------- KPI CARDS ----------------
st.subheader("📌 Dashboard Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(filtered_df))

col2.metric(
    "Positive Reviews",
    len(filtered_df[filtered_df['sentiment'] == 'positive'])
)

col3.metric(
    "Negative Reviews",
    len(filtered_df[filtered_df['sentiment'] == 'negative'])
)

# ---------------- SENTIMENT COUNTS ----------------
st.subheader("📈 Sentiment Counts")

st.write(filtered_df['sentiment'].value_counts())

# ---------------- PIE CHART ----------------
st.subheader("🥧 Sentiment Distribution")

fig1, ax1 = plt.subplots(figsize=(6,6))

filtered_df['sentiment'].value_counts().plot(
    kind='pie',
    autopct='%1.1f%%',
    ax=ax1
)

ax1.set_ylabel("")

st.pyplot(fig1)

# ---------------- BAR CHART ----------------
st.subheader("⭐ Ratings Distribution")

fig2, ax2 = plt.subplots(figsize=(8,5))

filtered_df['rating'].value_counts().sort_index().plot(
    kind='bar',
    ax=ax2
)

ax2.set_xlabel("Rating")
ax2.set_ylabel("Count")

st.pyplot(fig2)

# ---------------- REVIEW LENGTH ----------------
st.subheader("📏 Average Review Length")

fig3, ax3 = plt.subplots(figsize=(8,5))

filtered_df.groupby('sentiment')['text_length'].mean().plot(
    kind='bar',
    ax=ax3
)

ax3.set_ylabel("Average Length")

st.pyplot(fig3)

# ---------------- POSITIVE WORDCLOUD ----------------
st.subheader("☁️ Positive Reviews WordCloud")

positive_text = " ".join(
    filtered_df[filtered_df['sentiment'] == 'positive']['text']
)

if positive_text:

    wc = WordCloud(
        width=800,
        height=400,
        background_color='white'
    ).generate(positive_text)

    fig4, ax4 = plt.subplots(figsize=(12,5))

    ax4.imshow(wc, interpolation='bilinear')

    ax4.axis('off')

    st.pyplot(fig4)

# ---------------- NEGATIVE WORDCLOUD ----------------
st.subheader("☁️ Negative Reviews WordCloud")

negative_text = " ".join(
    filtered_df[filtered_df['sentiment'] == 'negative']['text']
)

if negative_text:

    wc2 = WordCloud(
        width=800,
        height=400,
        background_color='black',
        colormap='Reds'
    ).generate(negative_text)

    fig5, ax5 = plt.subplots(figsize=(12,5))

    ax5.imshow(wc2, interpolation='bilinear')

    ax5.axis('off')

    st.pyplot(fig5)

# ---------------- SAMPLE REVIEWS ----------------
st.subheader("📝 Sample Reviews")

st.dataframe(
    filtered_df[['text', 'rating', 'sentiment']].head(10)
)

# ---------------- INSIGHTS ----------------
st.subheader("🧠 Key Insights")

st.info("""
✔ Most reviews are positive.

✔ Customers frequently use words like:
love, great, easy, amazing.

✔ Negative reviews contain words related to product issues.

✔ Positive sentiment dominates the dataset.
""")

# ---------------- DOWNLOAD BUTTON ----------------
st.subheader("📥 Download Cleaned Dataset")

csv = filtered_df.to_csv(index=False)

st.download_button(
    label="Download CSV File",
    data=csv,
    file_name='cleaned_reviews.csv',
    mime='text/csv'
)

# ---------------- FOOTER ----------------
st.markdown("---")

st.caption("Created by Data Analyst يوسف محمد عبد التواب")