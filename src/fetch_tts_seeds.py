"""Fetch multilingual spoken SOS & conversational seed clips in English, Kannada, Hindi, and Marathi."""
from __future__ import annotations

import asyncio
import urllib.parse
from pathlib import Path

import httpx

SEED_SPEC = {
    "English_SOS": {
        "tl": "en",
        "edge_voices": ["en-IN-NeerjaNeural", "en-IN-PrabhatNeural", "en-US-AriaNeural", "en-US-GuyNeural"],
        "phrases": [
            "Help!",
            "Help me!",
            "Please help me!",
            "Save me!",
            "Somebody help me!",
            "Emergency! Help!",
            "SOS! Please help!",
            "Help! I am in danger!",
            "Help! Help!",
            "Please save me!",
        ],
    },
    "Kannada_SOS": {
        "tl": "kn",
        "edge_voices": ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"],
        "phrases": [
            "ಕಾಪಾಡಿ!",
            "ಕಾಪಾಡಿ ಕಾಪಾಡಿ!",
            "ಸಹಾಯ ಮಾಡಿ!",
            "ದಯವಿಟ್ಟು ಕಾಪಾಡಿ!",
            "ನನ್ನನ್ನು ಕಾಪಾಡಿ!",
            "ದಯವಿಟ್ಟು ಸಹಾಯ ಮಾಡಿ!",
            "ಅಪಾಯ! ಕಾಪಾಡಿ!",
            "ಯಾರಾದರೂ ಸಹಾಯ ಮಾಡಿ!",
            "ಅಮ್ಮಾ ಕಾಪಾಡಿ!",
            "ಬೇಗ ಸಹಾಯ ಮಾಡಿ!",
        ],
    },
    "Hindi_SOS": {
        "tl": "hi",
        "edge_voices": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
        "phrases": [
            "बचाओ!",
            "बचाओ बचाओ!",
            "मेरी मदद करो!",
            "कोई बचाओ!",
            "मुझे बचाओ!",
            "प्लीज मेरी मदद कीजिए!",
            "मदद करो! बचाओ!",
            "अरे कोई बचाओ!",
            "खतरा है, बचाओ!",
            "कृपया मेरी मदद करें!",
            "जल्दी बचाओ!",
            "हेल्प! मुझे बचाओ!",
        ],
    },
    "Marathi_SOS": {
        "tl": "mr",
        "edge_voices": ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"],
        "phrases": [
            "वाचवा!",
            "वाचवा वाचवा!",
            "मला मदत करा!",
            "कोणीतरी वाचवा!",
            "कृपया मला वाचवा!",
            "मदत करा! वाचवा!",
            "धावा! वाचवा!",
            "कृपया मदत करा!",
            "संकट आहे, वाचवा!",
            "अरे कोणीतरी मदत करा!",
            "लवकर वाचवा!",
            "मला वाचवा!",
        ],
    },
    "Normal_Background": {
        "conversational": [
            ("en", ["en-IN-NeerjaNeural", "en-US-GuyNeural"], [
                "Hello, how are you doing today?",
                "Good morning everyone.",
                "Thank you very much.",
                "Everything is completely fine here.",
                "What time is the meeting scheduled?",
                "Okay, see you tomorrow.",
            ]),
            ("kn", ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"], [
                "ನಮಸ್ಕಾರ ಹೇಗಿದ್ದೀರಾ",
                "ಶುಭೋದಯ ಎಲ್ಲರಿಗೂ",
                "ತುಂಬಾ ಧನ್ಯವಾದಗಳು",
                "ಇಲ್ಲಿ ಎಲ್ಲವೂ ಚೆನ್ನಾಗಿದೆ",
                "ಊಟ ಆಯ್ತಾ",
                "ಸರಿ ನಾಳೆ ಸಿಗೋಣ",
            ]),
            ("hi", ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"], [
                "नमस्ते आप कैसे हैं",
                "सुप्रभात सब ठीक है",
                "बहुत बहुत धन्यवाद",
                "आज मौसम बहुत अच्छा है",
                "हाँ सब ठीक चल रहा है",
                "ठीक है कल मिलते हैं",
            ]),
            ("mr", ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"], [
                "नमस्कार तुम्ही कसे आहात",
                "शुभ सकाळ सगळं ठीक आहे",
                "खूप खूप धन्यवाद",
                "आज हवामान छान आहे",
                "जेवण झालं का",
                "बरं उद्या भेटूया",
            ]),
        ]
    },
}

EXTRA_SEED_SPEC = {
    "English_SOS": {
        "tl": "en",
        "phrases": [
            "Please somebody help me!",
            "Call an ambulance right now!",
            "I need help immediately!",
            "Help, there is a fire!",
            "Stop! Please help me!",
            "Someone is chasing me, help!",
            "SOS emergency! Come fast!",
            "Please save us!",
            "Help! Call the police!",
            "Emergency help needed here!",
            "Danger! Help me!",
            "Mayday! Please save me!",
        ],
    },
    "Kannada_SOS": {
        "tl": "kn",
        "phrases": [
            "ಬೇಗ ಬನ್ನಿ ಕಾಪಾಡಿ!",
            "ತುರ್ತು ಪರಿಸ್ಥಿತಿ ಸಹಾಯ ಮಾಡಿ!",
            "ಅಯ್ಯೋ ಯಾರಾದರೂ ಕಾಪಾಡಿ!",
            "ನಮಗೆ ಸಹಾಯ ಬೇಕು!",
            "ಪೊಲೀಸ್ ಕರೆಯಿರಿ ಕಾಪಾಡಿ!",
            "ಆಂಬ್ಯುಲೆನ್ಸ್ ಕರೆಯಿರಿ!",
            "ರಕ್ಷಿಸಿ ರಕ್ಷಿಸಿ!",
            "ದಯವಿಟ್ಟು ಬೇಗ ಬನ್ನಿ!",
            "ಯಾರಾದರೂ ಇದ್ದೀರಾ ಕಾಪಾಡಿ!",
            "ನನ್ನನ್ನು ರಕ್ಷಿಸಿ!",
            "ಸಹಾಯ ಮಾಡಿ ಬೇಗ!",
            "ಅಪಾಯದಲ್ಲಿದ್ದೇನೆ ಕಾಪಾಡಿ!",
        ],
    },
    "Hindi_SOS": {
        "tl": "hi",
        "phrases": [
            "मदद करो कोई जल्दी!",
            "बचाओ मेरी जान खतरे में है!",
            "जल्दी मदद भेजो!",
            "एम्बुलेंस बुलाओ जल्दी!",
            "पुलिस को बुलाओ बचाओ!",
            "हाय कोई बचाओ मुझे!",
            "आग लग गई बचाओ!",
            "अरे भाई मदद करो!",
            "मुझे सहायता चाहिए!",
            "खतरा है जल्दी आओ!",
            "बचा लीजिए प्लीज!",
            "इमरजेंसी है मदद करो!",
        ],
    },
    "Marathi_SOS": {
        "tl": "mr",
        "phrases": [
            "लवकर मदत करा कोणीतरी!",
            "पोलीसांना बोलवा वाचवा!",
            "अॅम्ब्युलन्स बोलवा लवकर!",
            "माझा जीव धोक्यात आहे वाचवा!",
            "कोणीतरी धावा वाचवा!",
            "आग लागली वाचवा!",
            "मदत करा लवकर या!",
            "मला वाचवा प्लीज!",
            "अरे कोणी आहे का वाचवा!",
            "संकट आलंय धावा लवकर!",
            "कृपया लवकर मदत पाठवा!",
            "बचाव करा मदत करा!",
        ],
    },
    "Normal_Background": {
        "conversational": [
            ("en", [
                "Right", "Left", "Yes", "No", "Stop", "Wait a minute", "Turn right here",
                "Go straight ahead", "Please pass the water bottle", "I am studying in the library",
                "What is for lunch today?", "Let us start the presentation", "Can you hear me clearly?",
                "Check the microphone volume", "The weather looks pleasant today", "Call me in the evening",
            ]),
            ("kn", [
                "ಹೌದು", "ಇಲ್ಲ", "ಸರಿ", "ಬಲಗಡೆ ತಿರುಗಿ", "ಎಡಗಡೆ ಹೋಗಿ",
                "ಇಂದು ಕಾಲೇಜು ಇದೆಯಾ", "ಒಂದು ಲೋಟ ನೀರು ಕೊಡಿ", "ನಾನು ಮನೆಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ",
                "ನಾಳೆ ಪರೀಕ್ಷೆ ಇದೆ", "ಕೆಲಸ ಚೆನ್ನಾಗಿ ನಡೆಯುತ್ತಿದೆ", "ಚಹಾ ಕುಡಿಯೋಣ ಬನ್ನಿ", "ಎಲ್ಲಾ ಆರಾಮಾಗಿದೆ",
            ]),
            ("hi", [
                "हाँ", "नहीं", "ठीक है", "दाएँ मुड़ो", "बाएँ जाओ",
                "आज कॉलेज में क्लास है", "एक गिलास पानी दीजिए", "मैं घर जा रहा हूँ",
                "कल सुबह मिलते हैं", "काम बहुत अच्छा चल रहा है", "चाय पीते हैं", "सब बिल्कुल सही है",
            ]),
            ("mr", [
                "हो", "नाही", "ठीक आहे", "उजवीकडे वळा", "डावीकडे जा",
                "आज कॉलेजला सुट्टी आहे का", "एक ग्लास पाणी द्या", "मी घरी जात आहे",
                "उद्या सकाळी भेटू", "काम छान चालू आहे", "चहा प्यायला जाऊया", "सगळं अगदी व्यवस्थित आहे",
                "पुस्तक टेबलावर ठेवा", "तुम्ही कुठे निघालात", "वेळ काय झाली आहे", "खूप छान वाटलं",
            ]),
        ]
    },
}


async def _try_edge_tts(seed_root: Path) -> int:
    import edge_tts  # type: ignore

    tasks = []
    for cls_name, spec in SEED_SPEC.items():
        cls_dir = seed_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        if "conversational" in spec:
            idx = 0
            for _tl, voices, phrases in spec["conversational"]:
                for voice in voices:
                    for phrase in phrases:
                        idx += 1
                        out = cls_dir / f"edge_norm_{idx:03d}.mp3"
                        if not out.exists() or out.stat().st_size < 200:
                            tasks.append((phrase, voice, "+0%", out))
        else:
            idx = 0
            rates = ["+0%", "+18%"]
            for voice in spec["edge_voices"]:
                for rate in rates:
                    for phrase in spec["phrases"]:
                        idx += 1
                        out = cls_dir / f"edge_sos_{idx:03d}.mp3"
                        if not out.exists() or out.stat().st_size < 200:
                            tasks.append((phrase, voice, rate, out))

    # Also synthesize EXTRA_SEED_SPEC across Male + Female Indian neural voices
    extra_norm_voices = {
        "en": ["en-IN-NeerjaNeural", "en-IN-PrabhatNeural"],
        "kn": ["kn-IN-SapnaNeural", "kn-IN-GaganNeural"],
        "hi": ["hi-IN-SwaraNeural", "hi-IN-MadhurNeural"],
        "mr": ["mr-IN-AarohiNeural", "mr-IN-ManoharNeural"],
    }
    for cls_name, spec in EXTRA_SEED_SPEC.items():
        cls_dir = seed_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        if "conversational" in spec:
            idx = 0
            for tl, phrases in spec["conversational"]:
                for voice in extra_norm_voices[tl]:
                    for phrase in phrases:
                        idx += 1
                        out = cls_dir / f"edge_v2_norm_{idx:03d}.mp3"
                        if not out.exists() or out.stat().st_size < 200:
                            tasks.append((phrase, voice, "+0%", out))
        else:
            voices = SEED_SPEC[cls_name]["edge_voices"][:2]  # Indian Female + Male voices
            idx = 0
            for voice in voices:
                for rate in ["+0%", "+16%"]:
                    for phrase in spec["phrases"]:
                        idx += 1
                        out = cls_dir / f"edge_v2_sos_{idx:03d}.mp3"
                        if not out.exists() or out.stat().st_size < 200:
                            tasks.append((phrase, voice, rate, out))

    sem = asyncio.Semaphore(6)

    async def _one(text: str, voice: str, rate: str, out_file: Path):
        async with sem:
            for attempt in range(3):
                try:
                    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                    await comm.save(str(out_file))
                    return
                except Exception:
                    if attempt == 2:
                        return
                    await asyncio.sleep(0.5 * (attempt + 1))

    if tasks:
        print(f"Synthesizing {len(tasks)} new neural clips via edge-tts...")
        await asyncio.gather(*[_one(t, v, r, o) for t, v, r, o in tasks])
    return sum(1 for _ in seed_root.rglob("*.mp3"))


def _fetch_google_tts(seed_root: Path) -> int:
    """Zero-install fallback using Google Translate TTS endpoints across slow/normal speeds & regional TLDs."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    tlds = ["com", "co.in"]
    saved = 0
    with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
        for cls_name, spec in SEED_SPEC.items():
            cls_dir = seed_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            if "conversational" in spec:
                idx = 0
                for tl, _voices, phrases in spec["conversational"]:
                    for phrase in phrases:
                        idx += 1
                        out = cls_dir / f"gtts_norm_{tl}_{idx:03d}.mp3"
                        if out.exists() and out.stat().st_size > 200:
                            saved += 1
                            continue
                        q = urllib.parse.quote(phrase)
                        url = f"https://translate.google.co.in/translate_tts?ie=UTF-8&client=tw-ob&tl={tl}&q={q}"
                        resp = client.get(url)
                        if resp.status_code == 200 and len(resp.content) > 200:
                            out.write_bytes(resp.content)
                            saved += 1
            else:
                tl = spec["tl"]
                idx = 0
                variants = [("co.in", "false"), ("com", "true")] if tl == "en" else [("co.in", "false"), ("co.in", "true")]
                for tld, slow in variants:
                    for phrase in spec["phrases"]:
                        idx += 1
                        out = cls_dir / f"gtts_{tl}_{idx:03d}.mp3"
                        if out.exists() and out.stat().st_size > 200:
                            saved += 1
                            continue
                        lang_param = "en-IN" if (tl == "en" and tld == "co.in") else tl
                        q = urllib.parse.quote(phrase)
                        url = f"https://translate.google.{tld}/translate_tts?ie=UTF-8&client=tw-ob&tl={lang_param}&ttsspeed={'0.24' if slow == 'true' else '1'}&q={q}"
                        resp = client.get(url)
                        if resp.status_code == 200 and len(resp.content) > 200:
                            out.write_bytes(resp.content)
                            saved += 1

        # Expanded V2 diverse seeds
        for cls_name, spec in EXTRA_SEED_SPEC.items():
            cls_dir = seed_root / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            if "conversational" in spec:
                for tl, phrases in spec["conversational"]:
                    for idx, phrase in enumerate(phrases, start=1):
                        for v_idx, (tld, lang_code) in enumerate(
                            [("co.in", "en-IN" if tl == "en" else tl), ("com", "en-GB" if tl == "en" else tl)],
                            start=1,
                        ):
                            if tl != "en" and v_idx == 2:
                                continue
                            out = cls_dir / f"gtts_v2_norm_{tl}_{idx:03d}_v{v_idx}.mp3"
                            if out.exists() and out.stat().st_size > 200:
                                saved += 1
                                continue
                            q = urllib.parse.quote(phrase)
                            url = f"https://translate.google.{tld}/translate_tts?ie=UTF-8&client=tw-ob&tl={lang_code}&q={q}"
                            resp = client.get(url)
                            if resp.status_code == 200 and len(resp.content) > 200:
                                out.write_bytes(resp.content)
                                saved += 1
            else:
                tl = spec["tl"]
                idx = 0
                variants = [("co.in", "en-IN", "1"), ("com", "en-US", "1"), ("co.uk", "en-GB", "0.24")] if tl == "en" else [("co.in", tl, "1"), ("com", tl, "0.24")]
                for tld, lang_param, speed in variants:
                    for phrase in spec["phrases"]:
                        idx += 1
                        out = cls_dir / f"gtts_v2_{tl}_{idx:03d}.mp3"
                        if out.exists() and out.stat().st_size > 200:
                            saved += 1
                            continue
                        q = urllib.parse.quote(phrase)
                        url = f"https://translate.google.{tld}/translate_tts?ie=UTF-8&client=tw-ob&tl={lang_param}&ttsspeed={speed}&q={q}"
                        resp = client.get(url)
                        if resp.status_code == 200 and len(resp.content) > 200:
                            out.write_bytes(resp.content)
                            saved += 1
    return saved


def main():
    project_root = Path(__file__).resolve().parent.parent
    seed_root = project_root / "data_seeds_mp3"
    seed_root.mkdir(parents=True, exist_ok=True)

    try:
        count = asyncio.run(_try_edge_tts(seed_root))
        print(f"Total neural + fallback MP3 seeds after edge-tts: {count}")
    except Exception as exc:
        print(f"edge-tts failed ({exc}); continuing with Google TTS HTTP fallback...")

    count = _fetch_google_tts(seed_root)
    print(f"Total multilingual MP3 seeds verified: {count}")


if __name__ == "__main__":
    main()
