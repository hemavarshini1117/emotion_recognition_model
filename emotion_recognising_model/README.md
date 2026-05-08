# Emotion Recognition Project

This project includes a speech emotion recognition model and a Streamlit UI for predicting emotions from WAV audio files.

## Files

- `emotion.py` - Training and evaluation script for the CNN model using RAVDESS-style WAV files.
- `app.py` - Streamlit app for uploading WAV files and predicting emotions.
- `requirements.txt` - Python dependencies.
- `emotion_recognition_model.h5` - Saved trained model file.
- `RAVDESS/` - Folder containing the sample audio dataset.
- `test.wav` - Example audio test file.

## Setup

1. Activate the project virtual environment:

   ```powershell
   cd "c:\Users\HomePC\Downloads\task 2"
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Train the model

Run the training script to extract features, train the CNN, evaluate performance, and save the model.

```powershell
.\.venv\Scripts\python.exe emotion.py
```

If you already have `emotion_recognition_model.h5`, you can skip training.

## Run the Streamlit UI

Launch the app with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the URL shown in the terminal (typically `http://localhost:8501`).

## Usage

- Upload a `.wav` speech audio file.
- Click `Predict Emotion`.
- The app displays the predicted emotion, confidence score, audio waveform, and MFCC plot.

## Notes

- The current model is trained on synthetic demo data and may not generalize to real speech recordings.
- For best results, use a dataset with real emotion-labeled speech audio.
