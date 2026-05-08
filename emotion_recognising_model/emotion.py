# ============================================
# Emotion Recognition from Speech using CNN
# ============================================

# Install Required Libraries
# pip install numpy pandas librosa matplotlib seaborn scikit-learn tensorflow

# ============================================
# IMPORT LIBRARIES
# ============================================

import os
import sys
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dropout
from tensorflow.keras.utils import to_categorical

# ============================================
# DATASET PATH
# ============================================

# Change this path to your dataset location, or pass it as first argument:
# python emotion.py C:\path\to\RAVDESS
DATASET_PATH = sys.argv[1] if len(sys.argv) > 1 else "RAVDESS"

# ============================================
# EMOTION LABELS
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

# ============================================
# FEATURE EXTRACTION FUNCTION
# ============================================

def extract_features(file_path):

    try:
        audio, sample_rate = librosa.load(
            file_path,
            duration=3,
            offset=0.5
        )

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        )

        mfcc_scaled = np.mean(mfcc.T, axis=0)

        return mfcc_scaled

    except Exception as e:
        print("Error processing file:", file_path)
        print(e)
        return None

# ============================================
# LOAD DATASET
# ============================================

paths = []
labels = []

for root, dirs, files in os.walk(DATASET_PATH):

    for file in files:

        if file.endswith(".wav"):

            file_path = os.path.join(root, file)

            emotion_code = file.split("-")[2]

            emotion = emotion_dict.get(emotion_code)

            if emotion is not None:

                paths.append(file_path)
                labels.append(emotion)

print("Total Audio Files:", len(paths))

if len(paths) == 0:
    print("No audio files found in dataset path:", DATASET_PATH)
    print("Please update DATASET_PATH to a folder containing RAVDESS .wav files.")
    sys.exit(1)

# ============================================
# EXTRACT FEATURES
# ============================================

features = []

for path in paths:

    data = extract_features(path)

    if data is not None:
        features.append(data)

# Convert to NumPy Array
X = np.array(features)

# Labels
y = np.array(labels)

print("Feature Shape:", X.shape)
print("Labels Shape:", y.shape)

if X.size == 0 or y.size == 0:
    print("No features or labels were extracted. Verify the dataset files and feature extraction.")
    sys.exit(1)

# ============================================
# LABEL ENCODING
# ============================================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

# Convert to categorical
y_categorical = to_categorical(y_encoded)

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_categorical,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# ============================================
# RESHAPE FOR CNN
# ============================================

X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

print("X Train Shape:", X_train.shape)
print("X Test Shape:", X_test.shape)

# ============================================
# BUILD CNN MODEL
# ============================================

model = Sequential()

# First CNN Layer
model.add(
    Conv1D(
        256,
        kernel_size=5,
        padding='same',
        activation='relu',
        input_shape=(X_train.shape[1], 1)
    )
)

model.add(MaxPooling1D(pool_size=5))

# Second CNN Layer
model.add(
    Conv1D(
        128,
        kernel_size=5,
        padding='same',
        activation='relu'
    )
)

model.add(MaxPooling1D(pool_size=5))

# Flatten Layer
model.add(Flatten())

# Dense Layer
model.add(Dense(128, activation='relu'))

# Dropout
model.add(Dropout(0.5))

# Output Layer
model.add(
    Dense(
        y_categorical.shape[1],
        activation='softmax'
    )
)

# ============================================
# MODEL SUMMARY
# ============================================

model.summary()

# ============================================
# COMPILE MODEL
# ============================================

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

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
# SAVE MODEL EARLY
# ============================================

model.save("emotion_recognition_model.h5")
print("\nModel Saved Successfully!")

# ============================================
# EVALUATE MODEL
# ============================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy * 100)

# ============================================
# PREDICTIONS
# ============================================

y_pred = model.predict(X_test)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# ============================================
# CLASSIFICATION REPORT
# ============================================

unique_labels = np.unique(y_true)
label_names = [encoder.classes_[i] for i in unique_labels]

print("\nClassification Report:\n")

try:
    print(
        classification_report(
            y_true,
            y_pred_classes,
            labels=unique_labels,
            target_names=label_names,
            zero_division=0
        )
    )
except ValueError as e:
    print(f"Error in classification report: {e}")
    print("Falling back to basic report...")
    print(
        classification_report(
            y_true,
            y_pred_classes,
            zero_division=0
        )
    )

# ============================================
# CONFUSION MATRIX
# ============================================

unique_labels = np.unique(y_true)
cm = confusion_matrix(y_true, y_pred_classes, labels=unique_labels)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=[encoder.classes_[i] for i in unique_labels],
    yticklabels=[encoder.classes_[i] for i in unique_labels]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

# ============================================
# ACCURACY GRAPH
# ============================================

plt.figure(figsize=(10, 5))

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])

plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# ============================================
# LOSS GRAPH
# ============================================

plt.figure(figsize=(10, 5))

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])

plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.legend(['Train', 'Validation'])

plt.show()

# ============================================
# SAVE MODEL
# ============================================

model.save("emotion_recognition_model.h5")

print("\nModel Saved Successfully!")

# ============================================
# LOAD MODEL FOR PREDICTION
# ============================================

from tensorflow.keras.models import load_model

loaded_model = load_model("emotion_recognition_model.h5")

# ============================================
# SINGLE AUDIO PREDICTION
# ============================================

def predict_emotion(audio_path):

    feature = extract_features(audio_path)

    feature = feature.reshape(1, feature.shape[0], 1)

    prediction = loaded_model.predict(feature)

    predicted_index = np.argmax(prediction)

    predicted_emotion = encoder.inverse_transform(
        [predicted_index]
    )

    print("\nPredicted Emotion:", predicted_emotion[0])

# ============================================
# TEST AUDIO FILE
# ============================================

# Optionally pass a second argument for a single audio file to predict:
# python emotion.py C:\path\to\RAVDESS C:\path\to\test.wav
TEST_AUDIO_PATH = sys.argv[2] if len(sys.argv) > 2 else "test.wav"

if os.path.exists(TEST_AUDIO_PATH):
    predict_emotion(TEST_AUDIO_PATH)
else:
    print("\nTest audio file not found:", TEST_AUDIO_PATH)

# ============================================
# END OF PROJECT
# ============================================