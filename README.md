# 🎙️ Voice Emotion Detector

Voice Emotion Detector is a Python app that records 10 seconds of your voice, detects emotions like happy, sad, angry, or neutral using a HuggingFace model, displays a probability chart, speaks the top emotion aloud, and saves recordings. Useful for analyzing customer calls, meetings, or personal mood, and even in recording/filming.  

---

## 🚀 Features
- Records your voice via microphone (10 seconds per recording).  
- Uses [HuggingFace's `superb/wav2vec2-base-superb-er`](https://huggingface.co/superb/wav2vec2-base-superb-er) for emotion recognition.  
- Detects emotions like *angry, happy, sad, neutral, etc.*  
- Prints the detected emotion with probability percentages.  
- Speaks the detected top emotion aloud using text-to-speech.  
- Displays a **bar chart** of emotion distribution.  
- Stores recordings and results in `data/` folder for future training.

---

## 📦 Installation

Clone the repo:

```bash
git clone https://github.com/YOUR-USERNAME/voice-emotion-detector.git
cd voice-emotion-detector
pip install torch torchaudio torchvision sounddevice scipy pyttsx3 matplotlib transformers datasets
```

## ▶️ Usage

Run the program:

```bash
python main.py
```

Steps:

Speak into your microphone for 10 seconds.

The program will:

Save your voice to data/input_YYYYMMDD_HHMMSS.wav.

Detect your emotion.

Print percentages in the terminal.

Speak the top emotion using text-to-speech.

Show a bar chart of all detected emotions.

Save results as data/input_YYYYMMDD_HHMMSS_results.txt. 



## 📌 Example Output

🎙️ Recording... Speak now (10 seconds)...
✅ Recording finished and saved as data/input_20250830_233045.wav
🧠 Detected Emotion: happy (83.45%)

📊 Full Distribution:
 - angry: 5.21%
 - sad: 3.14%
 - neutral: 8.20%
 - happy: 83.45%
💾 Results saved as data/input_20250830_233045_results.txt


## 🛠 Requirements

Python 3.8+

Microphone

Works on Windows, macOS, and Linux

 
## 📂 Data Storage

All recordings and results are saved in the data/ folder with timestamped filenames:

input_YYYYMMDD_HHMMSS.wav → your voice recording

input_YYYYMMDD_HHMMSS_results.txt → emotion probabilities

This allows you to collect data for future training or analysis. 

## 🔮 Future Enhancements
- **Real-time emotion detection** during conversations or meetings.  
- **Multi-language support** to recognize emotions in various languages.  
- **Integration with chatbots or virtual assistants** for responsive AI interaction.  
- **Emotion trend tracking** over time for personal or organizational analytics.  
- **Improved model accuracy** using custom fine-tuned datasets.

---

## 📜 Proprietary Copyright & Commercial Rights Notice

> [!IMPORTANT]
> **Copyright © 2026 Imam Ud Doula (imamshadin004@gmail.com). All Rights Reserved.**
> 
> **CONFIDENTIAL & PROPRIETARY INTELLECTUAL PROPERTY.**
> 
> This software, its architecture, algorithms, and associated assets are the exclusive intellectual property of **Imam Ud Doula**.
> Unauthorized copying, replication, redistribution, or commercial deployment is strictly prohibited without prior written permission. Contact: `imamshadin004@gmail.com`.
