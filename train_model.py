import os
import numpy as np
import librosa
import librosa.display
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# ============================================
# LOAD DATASET
# ============================================

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfcc_scaled = np.mean(mfcc.T, axis=0)
        return mfcc_scaled
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Load dataset
dataset_path = sys.argv[1] if len(sys.argv) > 1 else "RAVDESS"

features = []
labels = []

if os.path.exists(dataset_path):
    for file in os.listdir(dataset_path):
        if file.endswith('.wav'):
            file_path = os.path.join(dataset_path, file)
            feature = extract_features(file_path)
            if feature is not None:
                features.append(feature)
                # Extract emotion from filename (RAVDESS format)
                emotion_code = file.split('-')[2]
                labels.append(emotion_code)

# Convert to numpy arrays
X = np.array(features)
y = np.array(labels)

print(f"Total Audio Files: {len(X)}")
print(f"Feature Shape: {X.shape}")
print(f"Labels Shape: {y.shape}")

# ============================================
# ENCODE LABELS
# ============================================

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

encoder = LabelEncoder()
encoder.fit(list(emotion_dict.values()))

y_encoded = encoder.transform([emotion_dict[label] for label in y])

# Convert to categorical
y_categorical = to_categorical(y_encoded)

# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, test_size=0.25, random_state=42
)

# Reshape for CNN
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"X Train Shape: {X_train.shape}")
print(f"X Test Shape: {X_test.shape}")

# ============================================
# BUILD MODEL
# ============================================

model = Sequential([
    Conv1D(256, kernel_size=5, strides=1, padding='same', activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=5, strides=2, padding='same'),
    Conv1D(128, kernel_size=5, strides=1, padding='same', activation='relu'),
    MaxPooling1D(pool_size=5, strides=2, padding='same'),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(len(emotion_dict), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================
# TRAIN MODEL
# ============================================

history = model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# ============================================
# SAVE MODEL
# ============================================

print("Saving model...")
model.save("emotion_recognition_model.h5")
print("Model saved to emotion_recognition_model.h5")
print("\nModel Saved Successfully!")