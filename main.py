import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
import pyttsx3
import matplotlib.pyplot as plt
from transformers import pipeline
import os
from datetime import datetime

# ===============================
# STEP 0: Ensure data folder exists
# ===============================
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# ===============================
# STEP 1: Record audio from mic
# ===============================
def record_audio(duration=10, fs=16000):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(DATA_DIR, f"input_{timestamp}.wav")
    print("🎙️ Recording... Speak now (10 seconds)...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="float32")
    sd.wait()
    write(filename, fs, (recording * 32767).astype(np.int16))
    print("✅ Recording finished and saved as", filename)
    return filename, timestamp

# ===============================
# STEP 2: Load HuggingFace Emotion Model (PyTorch only)
# ===============================
def load_emotion_model():
    return pipeline(
        "audio-classification",
        model="superb/wav2vec2-base-superb-er",
        framework="pt"  # force PyTorch, avoids TensorFlow/Keras
    )

# ===============================
# STEP 3: Predict Emotion + Distribution
# ===============================
def predict_emotion_distribution(model, wav_file):
    results = model(wav_file, top_k=None)  # get all labels
    return {r["label"]: r["score"] for r in results}

# ===============================
# STEP 4: Speak out result
# ===============================
def speak_text(text):
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

# ===============================
# STEP 5: Plot distribution
# ===============================
def plot_distribution(emotion_probs):
    labels = list(emotion_probs.keys())
    values = [p * 100 for p in emotion_probs.values()]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color="skyblue", edgecolor="black")
    plt.title("🎭 Emotion Distribution", fontsize=14)
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.show()

# ===============================
# STEP 6: Save results for future training
# ===============================
def save_results(timestamp, emotion_probs):
    result_file = os.path.join(DATA_DIR, f"input_{timestamp}_results.txt")
    with open(result_file, "w") as f:
        for emo, prob in emotion_probs.items():
            f.write(f"{emo}: {prob*100:.2f}%\n")
    print(f"💾 Results saved as {result_file}")

# ===============================
# MAIN PROGRAM
# ===============================
if __name__ == "__main__":
    wav_file, timestamp = record_audio()
    model = load_emotion_model()
    emotion_probs = predict_emotion_distribution(model, wav_file)

    # Pick top emotion
    top_emotion = max(emotion_probs, key=emotion_probs.get)
    top_value = emotion_probs[top_emotion] * 100

    print(f"🧠 Detected Emotion: {top_emotion} ({top_value:.2f}%)")
    print("\n📊 Full Distribution:")
    for emo, prob in emotion_probs.items():
        print(f" - {emo}: {prob*100:.2f}%")

    speak_text(f"I detected that you sound {top_emotion}")
    plot_distribution(emotion_probs)
    save_results(timestamp, emotion_probs)
