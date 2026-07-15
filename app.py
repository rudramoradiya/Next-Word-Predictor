import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------------------------------------
# Page Configurations & Ultra-Premium Dark Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Next-Word Engine",
    page_icon="🔮",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom High-End Minimalist Cyberpunk Aesthetic
st.markdown("""
    <style>
    /* Main Layout Glassmorphism */
    .stApp {
        background: linear-gradient(135deg, #0b0f19 0%, #111827 50%, #1e1b4b 100%);
        color: #f1f5f9;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Container styling */
    .title-container {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.75rem;
    }
    .subtitle {
        color: #94a3b8;
        font-size: 1.15rem;
        font-weight: 400;
    }
    
    /* Elegant Prediction Glow-Card Output */
    .prediction-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(129, 140, 248, 0.2);
        padding: 1.75rem;
        border-radius: 20px;
        text-align: center;
        backdrop-filter: blur(12px);
        margin-top: 2rem;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.7), 0 0 20px 0 rgba(99, 102, 241, 0.05);
        transition: all 0.3s ease;
    }
    .prediction-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.15em;
        color: #38bdf8;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .prediction-word {
        font-size: 2.6rem;
        font-weight: 800;
        color: #ffffff;
        text-shadow: 0 0 25px rgba(129, 140, 248, 0.4);
    }
    
    /* Custom Sub-text Context */
    .footer {
        text-align: center;
        margin-top: 6rem;
        color: #475569;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Resource Caching Engine (Prevents Reloading on Every Keystroke)
# ---------------------------------------------------------
@st.cache_resource
def load_deep_learning_assets():
    # Dynamic Load of LSTM Architecture
    model = tf.keras.models.load_model('lstm_model.h5')
        
    # Read the Max Sequence Padding constraint
    with open('max_len.pkl', 'rb') as f:
        max_len = pickle.load(f)
        
    # Read custom spelled Tokenizer mapping matrix
    with open('tokenizier.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
        
    # Create the immediate reverse translation map (ID -> Text)
    index_to_word = {index: word for word, index in tokenizer.word_index.items()}
    
    return model, max_len, tokenizer, index_to_word

# Safety execution block wrapper
try:
    model, max_len, tokenizer, index_to_word = load_deep_learning_assets()
except Exception as e:
    st.error(f"🚨 Dependency Error: Verification failed. Confirm that 'lstm_model.h5', 'max_len.pkl', and 'tokenizier.pkl' are placed inside the project folder root.")
    st.exception(e)
    st.stop()

# ---------------------------------------------------------
# Interface Visual Header
# ---------------------------------------------------------
st.markdown("""
    <div class="title-container">
        <div class="main-title">🔮 LSTM Next-Word Matrix</div>
        <div class="subtitle">Provide a contextual sequence and see the recurring deep model forecast.</div>
    </div>
""", unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------
# Real-Time Processing Pipeline
# ---------------------------------------------------------
# Capturing text input interactively
user_input = st.text_input(
    label="Context Entry Field",
    placeholder="Start typing your phrase here (e.g., what are you)...",
    label_visibility="collapsed"
)

if user_input.strip():
    with st.spinner("Processing token vectors..."):
        # 1. Cleanse string features
        clean_text = user_input.lower()
        
        # 2. Text -> Sequence Integers
        sequence = tokenizer.texts_to_sequences([clean_text])[0]
        
        # 3. Apply front Pre-Padding to line up execution
        padded_sequence = pad_sequences([sequence], maxlen=max_len, padding='pre')
        
        # 4. Predict probabilities across matrix index
        prediction_matrix = model.predict(padded_sequence, verbose=0)
        
        # 5. Extract dominant structural index arg max
        predicted_idx = np.argmax(prediction_matrix)
        
        # 6. Lookup index position safely
        next_predicted_word = index_to_word.get(predicted_idx, "...")

    # Display high-end presentation card output UI
    st.markdown(f"""
        <div class="prediction-card">
            <div class="prediction-label">Mathematical Matrix Output</div>
            <div class="prediction-word">{next_predicted_word}</div>
        </div>
    """, unsafe_allow_html=True)
    
    # In-line interactive visualization layout help block
    st.write("")
    st.markdown(f"<div style='text-align: center; color: #94a3b8;'>Complete Context String: <span style='color: #818cf8; font-weight: 600;'>{user_input}</span> <span style='color: #38bdf8; font-weight: bold; text-decoration: underline;'>{next_predicted_word}</span></div>", unsafe_allow_html=True)

else:
    # Empty entry state card
    st.info("💡 Real-Time System Engine Standby. Enter a fragment string to initialize neural processing loops.")

# Layout Footer Branding
st.markdown('<div class="footer">Deep Learning Engine Powered by Streamlit • TensorFlow Native App</div>', unsafe_allow_html=True)