# Helpify — Multilingual Emergency Voice Alert System

A real-time, security-hardened multilingual emergency SOS voice detection system powered by frozen **Microsoft WavLM Base Plus** (`1,536-D` speech representations) and an **RBF Support Vector Classifier (`C=8`)** trained on 2,900 multilingual clips (`98.4%` held-out test accuracy), paired with an animated dark-themed Web Dashboard and About page.

**Live Demo:** <https://helpify-voice-alert-system.onrender.com> *(Render Free Tier — first wake-up after idle may take ~45–60s)*  
**Repository:** <https://github.com/Kunalkatamble/Helpify-Voice-Alert-System>

## Team & Credits

- **Kunal Katamble** — Project Lead & Developer
- **Abhishek Bhat** — Core Team Member
- **Harsh Deep Saa S** — Core Team Member
- **Jayashri** — Core Team Member

## Supported Languages & Classes

| Class Folder | Language | Example SOS Distress Calls |
| :--- | :--- | :--- |
| `English_SOS` | English | *"Help!"*, *"Help me!"*, *"Save me!"*, *"Emergency!"*, *"SOS!"* |
| `Kannada_SOS` | Kannada (`ಕನ್ನಡ`) | *"ಕಾಪಾಡಿ!" (Kapadi)*, *"ಸಹಾಯ ಮಾಡಿ!" (Sahaya madi)*, *"ಅಮ್ಮಾ ಕಾಪಾಡಿ!"* |
| `Hindi_SOS` | Hindi (`हिन्दी`) | *"बचाओ!" (Bachao)*, *"मेरी मदद करो!" (Meri madad karo)*, *"कोई बचाओ!"* |
| `Marathi_SOS` | Marathi (`मराठी`) | *"वाचवा!" (Wachwa)*, *"मला मदत करा!" (Mala madat kara)*, *"धावा वाचवा!"* |
| `Normal_Background` | Safe / Ambient | Everyday non-SOS speech across all 4 languages, room tone, fan/street noise, silence |

## Quick Start

### 1. Launch the Helpify Web Dashboard
```powershell
python src/server.py --port 8080
```
Open **http://127.0.0.1:8080** in your browser (and **http://127.0.0.1:8080/about** for the About page):
- **Live 16 kHz Microphone SOS Monitoring** with audio-reactive spectrum & waveform visualizer
- **Animated Emergency SOS Banner** showing detected language & confidence
- **5 Selectable Emergency Alert Sounds** (Dual-Tone Siren, Emergency Sweep, SOS Morse, Klaxon Hazard Horn, Urgent Tri-Chime) with instant preview
- **Audio File Check & One-Click Multilingual Test Clips**
- **Timestamped SOS Incident Log** with formula-safe CSV export

### 2. Run Verification & Security Audit Suites
```powershell
python tests/verify_e2e.py
python tests/security_audit.py
```

### 3. CLI Training & Single-File Prediction (Offline Admin)
```powershell
python src/train.py --data data --output models/sos_wavlm
python src/predict_file.py data/Hindi_SOS/seed_clean_001.wav --model models/sos_wavlm
```

---
&copy; 2026 Helpify · Multilingual Emergency Voice Alert System. All Rights Reserved.
