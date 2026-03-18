import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from datetime import datetime
import pytz

# 1. Page Config
st.set_page_config(page_title="Qatar Cultural Explorer", layout="wide", page_icon="🇶🇦")

# 2. Refined Culture-First Database
@st.cache_data
def load_cultural_db():
    return [
        {
            "title": "Museum of Islamic Art (MIA)",
            "category": "Culture",
            "content": "A masterpiece designed by I.M. Pei, housing 1,400 years of Islamic history through metalwork, ceramics, and jewelry.",
            "image": "https://images.unsplash.com",
            "open_time": 9, "close_time": 19,
            "hours_text": "09:00 AM - 07:00 PM",
            "phone": "+974 4422 4444",
            "lat": 25.2954, "lon": 51.5392,
            "highlight": "World-class collection from 3 continents."
        },
        {
            "title": "National Museum of Qatar (NMoQ)",
            "category": "Heritage",
            "content": "Known as the 'Desert Rose,' this Jean Nouvel architectural marvel tells the story of Qatar's people from ancient times to the modern day.",
            "image": "https://images.unsplash.com",
            "open_time": 9, "close_time": 19,
            "hours_text": "09:00 AM - 07:00 PM",
            "phone": "+974 4452 5555",
            "lat": 25.2851, "lon": 51.5492,
            "highlight": "Immersive 360-degree digital galleries."
        },
        {
            "title": "Souq Waqif",
            "category": "Culture & Shopping",
            "content": "The vibrant heart of Doha, featuring traditional Qatari architecture, spice markets, and the famous Falcon Hospital.",
            "image": "https://images.unsplash.com",
            "open_time": 8, "close_time": 22,
            "hours_text": "08:00 AM - 10:00 PM",
            "phone": "+974 4433 6444",
            "lat": 25.2867, "lon": 51.5333,
            "highlight": "Authentic majlis-style outdoor dining."
        },
        {
            "title": "Katara Cultural Village",
            "category": "Art & Performance",
            "content": "A multi-dimensional cultural project featuring amphitheatres, galleries, and workshops that promote global heritage.",
            "image": "https://images.unsplash.com",
            "open_time": 0, "close_time": 24,
            "hours_text": "Public areas open 24/7",
            "phone": "+974 182",
            "lat": 25.3582, "lon": 51.5248,
            "highlight": "Greco-Roman style Open-Air Amphitheatre."
        }
    ]

culture_db = load_cultural_db()

# 3. Time Logic for Doha
def get_status(open_h, close_h):
    doha_tz = pytz.timezone('Asia/Qatar')
    now = datetime.now(doha_tz).hour
    if open_h <= now < close_h or (open_h == 0 and close_h == 24):
        return '● OPEN', "#2ecc71"
    return '○ CLOSED', "#e74c3c"

# 4. Model Loading
@st.cache_resource
def get_model():
    return SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

model = get_model()

# 5. UI Layout
st.title("🇶🇦 Qatar Discovery AI")
st.markdown("### Discover the soul of Qatar through art, heritage, and tradition.")

# Sidebar Search
with st.sidebar:
    st.image("https://images.unsplash.com", use_container_width=True)
    st.markdown("### 🔍 Semantic Search")
    user_search = st.text_input("Describe what you want to see...", placeholder="e.g., ancient artifacts or traditional markets")
    st.info("The AI understands context. Searching 'history' will find museums, while 'souvenirs' will find the Souq.")

# Main Processing
if user_search:
    db_texts = [f"{item['title']} {item['content']} {item['category']}" for item in culture_db]
    db_embeddings = model.encode(db_texts)
    query_embedding = model.encode(user_search)
    hits = util.semantic_search(query_embedding, db_embeddings, top_k=2)
    results = [culture_db[hit['corpus_id']] for hit in hits[0]]
else:
    results = culture_db

# Cultural Grid Display
for item in results:
    status_text, status_color = get_status(item['open_time'], item['close_time'])
    
    with st.container():
        col1, col2 = st.columns([1, 1.5], gap="large")
        
        with col1:
            st.image(item['image'], use_container_width=True, caption=item['title'])
            
        with col2:
            st.markdown(f"## {item['title']}")
            st.markdown(f"<span style='color:{status_color}; font-weight:bold;'>{status_text}</span> | **{item['category']}**", unsafe_allow_html=True)
            
            st.write(item['content'])
            
            # Information Card Overlay
            st.markdown(f"""
            <div style="background: #fdf2f2; padding: 15px; border-radius: 10px; border-left: 5px solid #8A1538;">
                <b>✨ Highlight:</b> {item['highlight']}<br>
                <b>🕒 Hours:</b> {item['hours_text']}<br>
                <b>📞 Contact:</b> {item['phone']}
            </div>
            """, unsafe_allow_html=True)
            
            if st.button(f"Locate {item['title']}", key=item['title']):
                st.map(pd.DataFrame({'lat': [item['lat']], 'lon': [item['lon']]}), zoom=13)
        
    st.divider()

