"""Hindi Voice Assistant - main program.

Pipeline: microphone -> Wav2Vec2 (Hindi speech-to-text) -> keyword matching
-> reply text -> gTTS (Hindi text-to-speech) -> speaker.
"""

import os
import datetime

import numpy as np
import pyaudio
import pygame
import torch
from gtts import gTTS
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# 1. Initialize audio player
pygame.mixer.init()


def speak(text):
    """Generate and play Hindi audio (gTTS needs an internet connection)."""
    print(f"🤖 AI: {text}")
    try:
        tts = gTTS(text=text, lang="hi")
        filename = "response.mp3"
        tts.save(filename)

        pygame.mixer.music.load(filename)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)

        pygame.mixer.music.unload()
        if os.path.exists(filename):
            os.remove(filename)
    except Exception as e:
        print("Speech output error:", e)


# 2. Load speech recognition model (downloaded from Hugging Face on first run)
MODEL_NAME = "theainerd/Wav2Vec2-large-xlsr-hindi"
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)


def auto_reply_logic(text):
    """Keyword matching to catch commands even if transcribed slightly wrong."""
    text = text.lower().strip()
    print("DEBUG TEXT:", text)

    # Name / greeting
    if "नाम" in text:
        return "नमस्ते! मेरा नाम हिंदी एआई है।"

    # How are you
    if "कै" in text or "हाल" in text:
        return "मैं बहुत अच्छी हूँ। आप कैसे हैं?"

    # Time
    if "सम" in text or "टाइ" in text:
        now = datetime.datetime.now().strftime("%H:%M")
        return f"अभी समय है {now}"

    # Date
    if "ता" in text or "डेट" in text:
        today = datetime.datetime.now().strftime("%d %B %Y")
        return f"आज की तारीख है {today}"

    # Goodbye
    if "ब" in text and "य" in text:
        return "अलविदा! फिर मिलेंगे।"

    return "मुझे समझ नहीं आया"


# 3. Audio loop
CHUNK, RATE = 1024, 16000
p = pyaudio.PyAudio()

stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK,
)

print("\n🚀 HINDI VOICE ASSISTANT READY!")
print("💡 Tip: Speak slowly and stay close to the microphone.")

audio_buffer = []
silence_counter = 0
THRESHOLD = 80  # Volume threshold; tuned for a laptop internal mic

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_int16 = np.frombuffer(data, dtype=np.int16)
        volume = np.abs(audio_int16).mean()

        if volume > THRESHOLD:
            # Capture speech and normalize volume
            audio_float = audio_int16.astype(np.float32) / 32768.0
            audio_buffer.append(audio_float)
            silence_counter = 0
        else:
            silence_counter += 1

        # Process after 20 chunks of silence (~1 second)
        if silence_counter > 20 and len(audio_buffer) > 12:
            print("🔍 Analyzing sound...")
            combined = np.concatenate(audio_buffer)

            inputs = processor(
                combined, sampling_rate=RATE, return_tensors="pt", padding=True
            )
            with torch.no_grad():
                logits = model(inputs.input_values).logits

            transcription = processor.batch_decode(
                torch.argmax(logits, dim=-1)
            )[0].strip()

            if transcription:
                print(f"📝 AI Heard: '{transcription}'")
                reply = auto_reply_logic(transcription)

                stream.stop_stream()  # Pause mic so it doesn't hear itself
                speak(reply)
                stream.start_stream()  # Resume mic
            else:
                print("❓ (Silence or noise only)")

            # Reset buffers
            audio_buffer = []
            silence_counter = 0

except KeyboardInterrupt:
    print("\nShutting down...")

stream.stop_stream()
stream.close()
p.terminate()
