import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS
import helper  # your helper.py
import io
import zipfile
from collections import Counter
import emoji
import string
import nltk

# Make sure NLTK stopwords are downloaded
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

from nltk.corpus import stopwords

# Streamlit config
st.set_page_config(layout="wide")
st.title("📱 WhatsApp Chat Analyzer")

uploaded_file = st.file_uploader("Upload WhatsApp Chat (.txt or .zip)", type=['txt', 'zip'])

if uploaded_file is not None:
    # Extract ZIP or read TXT
    if uploaded_file.name.endswith('.zip'):
        with zipfile.ZipFile(uploaded_file, 'r') as zip_ref:
            for name in zip_ref.namelist():
                if name.endswith('.txt'):
                    with zip_ref.open(name) as file:
                        raw_text = file.read().decode("utf-8")
                    break
    else:
        raw_text = uploaded_file.read().decode("utf-8")

    # Preprocess using helper
    df = helper.preprocess(raw_text)

    if df.empty:
        st.error("❌ Failed to parse messages. Please check your file format.")
    else:
        st.success(f"✅ Chat parsed successfully! Total messages: {df.shape[0]}")

        # User selection
        users = df['sender'].unique().tolist()
        users.sort()
        users.insert(0, "Overall")
        selected_user = st.selectbox("👤 Analyze messages for", users)

        # Top statistics
        st.header("📊 Top Statistics")
        if selected_user != "Overall":
            df = df[df['sender'] == selected_user]

        num_messages = df.shape[0]
        num_words = df['message'].apply(lambda x: len(x.split())).sum()
        num_media = df[df['message'] == '<Media omitted>'].shape[0]
        num_links = df['message'].str.contains(r'http[s]?://').sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Messages", num_messages)
        col2.metric("Words", num_words)
        col3.metric("Media", num_media)
        col4.metric("Links", num_links)

        # Monthly timeline
        st.header("🗓️ Monthly Timeline")
        monthly = df.groupby(df['month_year']).count()['message'].reset_index()
        fig, ax = plt.subplots()
        ax.plot(monthly['month_year'], monthly['message'], marker='o')
        plt.xticks(rotation=45)
        st.pyplot(fig)

        # Daily timeline
        st.header("📅 Daily Timeline")
        daily = df.groupby(df['datetime'].dt.date).count()['message'].reset_index()
        fig, ax = plt.subplots()
        ax.plot(daily['datetime'], daily['message'], color='green')
        plt.xticks(rotation=45)
        st.pyplot(fig)

        # Activity maps
        st.header("📈 Activity Maps")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Most Busy Day")
            busy_day = df['day_name'].value_counts()
            fig, ax = plt.subplots()
            ax.bar(busy_day.index, busy_day.values, color='skyblue')
            plt.xticks(rotation=45)
            st.pyplot(fig)

        with col2:
            st.subheader("Most Busy Month")
            busy_month = df['month'].value_counts()
            fig, ax = plt.subplots()
            ax.bar(busy_month.index, busy_month.values, color='salmon')
            plt.xticks(rotation=45)
            st.pyplot(fig)

        # Weekly heatmap
        st.header("🔥 Weekly Activity Heatmap")
        heatmap_data = df.pivot_table(index='day_name', columns=df['datetime'].dt.hour, values='message', aggfunc='count').fillna(0)
        fig, ax = plt.subplots(figsize=(12, 4))
        sns.heatmap(heatmap_data, cmap='YlGnBu', ax=ax)
        st.pyplot(fig)

        # Most active users (for overall only)
        if selected_user == "Overall":
            st.header("🏅 Most Active Users")
            top_users = df['sender'].value_counts().head(10)
            fig, ax = plt.subplots()
            ax.barh(top_users.index[::-1], top_users.values[::-1])
            st.pyplot(fig)

        # Word Cloud
        st.header("☁️ Word Cloud")
        text = ' '.join(df['message'])
        wc = WordCloud(width=800, height=400, background_color='white', stopwords=STOPWORDS).generate(text)
        fig, ax = plt.subplots()
        ax.imshow(wc, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)

        # Most common words
        st.header("💬 Most Common Words")
        stop_words = set(stopwords.words('english')) | STOPWORDS
        words = []

        for msg in df['message']:
            for word in msg.lower().split():
                word = word.strip(string.punctuation)
                if word and word not in stop_words and not word.startswith("http"):
                    words.append(word)

        most_common = pd.DataFrame(Counter(words).most_common(20), columns=['Word', 'Count'])
        fig, ax = plt.subplots()
        ax.barh(most_common['Word'][::-1], most_common['Count'][::-1], color='purple')
        st.pyplot(fig)

        # Emoji analysis
        st.header("😊 Emoji Analysis")
        emojis = []

        for msg in df['message']:
            emojis.extend([c for c in msg if c in emoji.EMOJI_DATA])

        emoji_df = pd.DataFrame(Counter(emojis).most_common(15), columns=['Emoji', 'Count'])

        col1, col2 = st.columns(2)
        with col1:
            st.dataframe(emoji_df)

        with col2:
            fig, ax = plt.subplots()
            ax.pie(emoji_df['Count'], labels=emoji_df['Emoji'], autopct='%1.1f%%')
            st.pyplot(fig)
