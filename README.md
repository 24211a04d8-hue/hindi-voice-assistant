# Real-Time Hindi Voice Assistant Using Wav2Vec2

> A Python-based voice assistant that listens in Hindi, transcribes speech with a pretrained Wav2Vec2 model, and replies in spoken Hindi.

![Language](https://img.shields.io/badge/Language-Python-3776AB) ![Speech](https://img.shields.io/badge/Speech-Hindi-FF9933) ![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C) ![STT Model](https://img.shields.io/badge/STT_Model-Wav2Vec2_XLSR-0A66C2) ![TTS](https://img.shields.io/badge/TTS-gTTS-4285F4) ![Audio](https://img.shields.io/badge/Audio-PyAudio-6F42C1) ![Status](https://img.shields.io/badge/Status-Prototype-blue)

---

## Table of Contents

- [Overview](#overview)
- [The Problem](#the-problem)
- [Architecture](#architecture)
- [Voice Activity Detection](#voice-activity-detection)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Module Interface](#module-interface)
- [Configuration Parameters](#configuration-parameters)
- [Test Cases](#test-cases)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)
- [Team](#team)
- [References](#references)

---

## Overview

This project implements a voice-controlled assistant that understands **spoken Hindi**. A microphone stream is split into utterances using a simple volume-based detector. Each utterance is transcribed by the `theainerd/Wav2Vec2-large-xlsr-hindi` model, matched against a set of command keywords, and answered with synthesized Hindi speech.

The assistant currently supports five intents: **greeting/name**, **how are you**, **current time**, **today's date**, and **goodbye**. Anything else receives a polite "I did not understand" reply.

---

## The Problem

Most mainstream voice assistants are built around English first, and Hindi support is often limited or tied to cloud services. A Hindi-first assistant that can be run, inspected and modified by students is useful for learning how a speech pipeline actually works end to end.

This project builds that pipeline from open components so that every stage (capture, recognition, decision, speech output) is visible in a few hundred lines of Python.

---

## Architecture

### System Block Diagram

The system is divided into four stages:

```
┌─────────────────┐    ┌──────────────────────┐    ┌───────────────────┐
│  AUDIO INPUT    │    │  SPEECH-TO-TEXT      │    │  COMMAND LOGIC    │
│  (Capture Loop) │───▶│  (The Ears)          │───▶│  (The Brain)      │
│                 │    │                      │    │                   │
│ • PyAudio 16 kHz│    │ • Wav2Vec2 XLSR      │    │ • Keyword match   │
│ • Volume gate   │    │   (Hindi)            │    │ • Time / date     │
│ • Silence = end │    │ • Greedy CTC decode  │    │ • Fallback reply  │
└─────────────────┘    └──────────────────────┘    └─────────┬─────────┘
                                                             │
                                                             ▼
                                                   ┌───────────────────┐
                                                   │  SPEECH OUTPUT    │
                                                   │  gTTS + pygame    │
                                                   │  (mic is paused)  │
                                                   └───────────────────┘
```

### Pipeline Stages

| Stage | Description |
|---|---|
| **Capture** | PyAudio reads 1024-sample chunks of 16 kHz, 16-bit mono audio. |
| **Voice activity** | Chunks louder than a threshold are buffered as speech; a run of quiet chunks marks the end of the utterance. |
| **Recognition** | The buffered audio is normalised to floats and passed to Wav2Vec2. The most likely character at each step (`argmax`) is decoded into Hindi text. |
| **Decision** | `auto_reply_logic()` checks the transcription for command keywords and returns a reply string. |
| **Speech output** | gTTS converts the reply to Hindi audio, pygame plays it, and the temporary MP3 is deleted. The microphone stream is paused during playback so the assistant does not hear itself. |

### Command Logic

Checks run in this order, and the first match wins:

| Priority | Intent | Keywords | Reply |
|---|---|---|---|
| 1 | Name / greeting | `नाम` | नमस्ते! मेरा नाम हिंदी एआई है। |
| 2 | How are you | `कै`, `हाल` | मैं बहुत अच्छी हूँ। आप कैसे हैं? |
| 3 | Time | `सम`, `टाइ` | अभी समय है *HH:MM* |
| 4 | Date | `ता`, `डेट` | आज की तारीख है *DD Month YYYY* |
| 5 | Goodbye | `ब` and `य` | अलविदा! फिर मिलेंगे। |
| – | Anything else | – | मुझे समझ नहीं आया |

---

## Voice Activity Detection

Speech is separated from silence with a simple average-amplitude check on every chunk:

```python
volume = np.abs(audio_int16).mean()

if volume > THRESHOLD:          # speech: keep the chunk
    audio_buffer.append(audio_int16.astype(np.float32) / 32768.0)
    silence_counter = 0
else:                           # quiet: count it
    silence_counter += 1

# End of utterance: enough silence after enough speech
if silence_counter > 20 and len(audio_buffer) > 12:
    ...  # transcribe, reply, reset buffers
```

With a 1024-sample chunk at 16 kHz, each chunk is **64 ms**. An utterance therefore ends after more than 20 quiet chunks (about **1.3 s** of silence), and it is only processed if at least 12 speech chunks (about **0.8 s**) were captured. This filters out short clicks and background bumps.

---

## Key Features

- **Hindi speech recognition** using a pretrained Wav2Vec2 XLSR model from Hugging Face.
- **Hindi spoken replies** using gTTS and pygame.
- **Automatic end-of-speech detection** with no button press needed.
- **Echo prevention**: the microphone stream is paused while the assistant speaks.
- **Substring keyword matching**, so commands are still caught when the transcription is slightly wrong.
- **Standalone recognition test** (`speech_recognition_test.py`) to check the microphone and model separately.

---

## Repository Structure

```
.
├── src/
│   ├── voice_assistant.py             # Full assistant (listen → understand → reply)
│   └── speech_recognition_test.py     # Speech-to-text only, for testing
├── docs/
│   ├── description.pdf                # Project description
│   ├── diagrams.pdf                   # Block diagrams
│   └── code.pdf                       # Source-code appendix from the report
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3** with `pip`
- A working **microphone** and speakers
- **Internet access** (to download the model on first run and for gTTS speech output)
- PortAudio, needed by PyAudio (macOS: `brew install portaudio`)

### Running the Assistant

1. **Clone the repository:**

   ```bash
   git clone https://github.com/24211a04d8-hue/hindi-voice-assistant.git
   cd hindi-voice-assistant
   ```

2. **Create a virtual environment and install dependencies:**

   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the assistant:**

   ```bash
   python src/voice_assistant.py
   ```

   The first run downloads the Wav2Vec2 model, which can take a while.

4. **Speak in Hindi** after the "READY" message appears. Watch the terminal for the transcription (`AI Heard`) and the reply (`AI`).

5. **Stop** with `Ctrl+C`.

To check recognition only, run `python src/speech_recognition_test.py`.

---

## Module Interface

The assistant is a single script (`src/voice_assistant.py`) built around two functions and one pretrained model. Their interfaces are:

```python
# ---- Speech output ----------------------------------------------------------
def speak(text):               # text: Hindi reply string
                               # Prints the reply, builds Hindi audio with gTTS (lang="hi"),
                               # plays it with pygame, then deletes the temporary response.mp3

# ---- Command logic ----------------------------------------------------------
def auto_reply_logic(text):    # text: transcription produced by Wav2Vec2
                               # Returns the Hindi reply for the matched keyword
                               # (name, how are you, time, date, goodbye) or the fallback reply

# ---- Speech recognition (loaded once at start-up) ---------------------------
MODEL_NAME = "theainerd/Wav2Vec2-large-xlsr-hindi"
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)   # Normalises and prepares the audio
model     = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)      # Outputs character scores per audio frame
```

Audio input is opened with these settings:

```python
CHUNK, RATE = 1024, 16000      # Samples per read, sample rate in Hz (64 ms per chunk)
THRESHOLD   = 80               # Mean absolute amplitude above which a chunk counts as speech

stream = p.open(
    format=pyaudio.paInt16,    # 16-bit samples
    channels=1,                # Mono microphone input
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK,
)
```

---

## Configuration Parameters

| Parameter | Value | Description |
|---|---|---|
| Sample Rate | 16,000 Hz | Required input rate for the Wav2Vec2 model |
| Chunk Size | 1024 samples | 64 ms of audio per read |
| Volume Threshold | 80 | Mean absolute amplitude (16-bit scale) above which a chunk counts as speech |
| Silence to End Utterance | > 20 chunks | About 1.3 s of quiet |
| Minimum Speech Length | > 12 chunks | About 0.8 s of speech |
| STT Model | `theainerd/Wav2Vec2-large-xlsr-hindi` | Hindi speech recognition |
| TTS Language | `hi` | gTTS language code |

The volume threshold was tuned for a laptop microphone. Change `THRESHOLD` in `src/voice_assistant.py` if the assistant ignores you or reacts to background noise.

---

## Test Cases

Each command is tested by speaking it clearly in Hindi and checking the reply printed and spoken by the assistant.

| # | Intent | Spoken input (example) | Expected reply | Result |
|---|---|---|---|---|
| 1 | Name / greeting | "आपका नाम क्या है" | Introduces itself | ⬜ To be verified |
| 2 | How are you | "आप कैसे हैं" | Replies that it is well | ⬜ To be verified |
| 3 | Time | "समय क्या हुआ है" | Current time in HH:MM | ⬜ To be verified |
| 4 | Date | "आज की तारीख क्या है" | Today's date | ⬜ To be verified |
| 5 | Goodbye | "बाय" | Goodbye message | ⬜ To be verified |
| 6 | Unknown phrase | Any unrelated sentence | "मुझे समझ नहीं आया" | ⬜ To be verified |

> Replace each ⬜ with ✅ or ❌, and add a note on recognition accuracy, after testing.

---

## Known Limitations

- **Speech output needs the internet.** gTTS calls an online service, so the assistant is not fully offline.
- **Keyword matching is loose.** Short keywords such as `ता`, `सम` and `ब`/`य` appear inside many ordinary Hindi words and can trigger the wrong reply. Because checks run in priority order, an earlier intent can also hide a later one.
- **Accuracy depends on the microphone, noise and speaking pace.** Slow, clear speech close to the microphone works best.
- **The speech model is large**, so loading it takes time and memory.
- **Tested only on a laptop microphone**, not on embedded hardware.

---

## Future Work

1. **Offline speech output**: replace gTTS with an offline text-to-speech engine that supports Hindi.
2. **Better intent detection**: use whole-word matching or a small intent classifier instead of short substrings.
3. **Wake word**: respond only after a wake phrase, instead of to any sound above the threshold.
4. **Embedded deployment**: port to a Raspberry Pi and measure latency and memory use.
5. **More commands**: weather, reminders, device control.

---

## Team

**B.V. Raju Institute of Technology** — Department of Electronics & Communication Engineering  
*(Affiliated to JNTU, Hyderabad)*

**Project Title:** Development of a Localized Hindi Voice Assistant Using Raspberry Pi  

| Name | Roll Number |
|---|---|
| Marka Balu | 24211A04D8 |
| Mohammed Soniya | 24211A04F0 |
| Penmetsa Bindu Satya Sri | 24211A04J4 |

**Project Guide:** Mr. T P Kausalya Nandan, M.Tech (Ph.D) (Assistant Professor, Department of ECE)  
**HOD:** Dr. B R Sanjeeva Reddy, B.E, M.Tech, PhD  
**Academic Year:** 2025–2026

---

## References

1. A. Baevski et al., "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," NeurIPS, 2020.
2. A. Conneau et al., "Unsupervised Cross-lingual Representation Learning for Speech Recognition," 2020.
3. Hugging Face model: [theainerd/Wav2Vec2-large-xlsr-hindi](https://huggingface.co/theainerd/Wav2Vec2-large-xlsr-hindi)
4. [gTTS documentation](https://gtts.readthedocs.io)
5. [PyAudio documentation](https://people.csail.mit.edu/hubert/pyaudio/)
6. [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
7. [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers)
8. [pygame documentation](https://www.pygame.org/docs/)
9. [NumPy documentation](https://numpy.org/doc/)
10. Project report: *Development of a Localized Hindi Voice Assistant Using Raspberry Pi* (see [`docs/`](docs/)).
