import streamlit as st
import numpy as np
import librosa
import librosa.display
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import io

# ============================================
# LOAD MODEL AND ENCODER
# ============================================

# Load the trained model
model = load_model("emotion_recognition_model.h5")

# Recreate the label encoder (this should match the training labels)
emotion_dict = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Create encoder and fit with the emotions present in the model
emotions = list(emotion_dict.values())
encoder = LabelEncoder()
encoder.fit(emotions)

# ============================================
# FEATURE EXTRACTION FUNCTION
# ============================================

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled
    except Exception as e:
        st.error(f"Error processing file: {e}")
        return None

# ============================================
# PREDICTION FUNCTION
# ============================================

def predict_emotion(audio_file):
    feature = extract_features(audio_file)
    if feature is None:
        return None

    feature = feature.reshape(1, feature.shape[0], 1)
    prediction = model.predict(feature)
    predicted_index = np.argmax(prediction)
    predicted_emotion = encoder.inverse_transform([predicted_index])
    confidence = np.max(prediction) * 100

    return predicted_emotion[0], confidence

# ============================================
# STREAMLIT UI
# ============================================

st.title("🎵 Emotion Recognition from Speech")
st.markdown("Upload a WAV audio file to predict the emotion.")

uploaded_file = st.file_uploader("Choose a WAV file", type=["wav"])

if uploaded_file is not None:
    # Save uploaded file temporarily
    with open("temp_audio.wav", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.audio(uploaded_file, format="audio/wav")

    if st.button("Predict Emotion"):
        with st.spinner("Analyzing audio..."):
            emotion, confidence = predict_emotion("temp_audio.wav")

        if emotion:
            st.success(f"Predicted Emotion: **{emotion.upper()}**")
            st.info(f"Confidence: {confidence:.2f}%")

            # Display waveform
            st.subheader("Audio Waveform")
            audio, sr = librosa.load("temp_audio.wav")
            fig, ax = plt.subplots(figsize=(10, 4))
            librosa.display.waveshow(audio, sr=sr, ax=ax)
            ax.set_title("Waveform")
            st.pyplot(fig)

            # Display MFCC
            st.subheader("MFCC Features")
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            librosa.display.specshow(mfcc, sr=sr, x_axis='time', ax=ax2)
            ax2.set_title("MFCC")
            st.pyplot(fig2)
        else:
            st.error("Could not process the audio file.")

st.markdown("---")
st.markdown("**Note:** This model was trained on synthetic data. For better results, use real RAVDESS dataset.")