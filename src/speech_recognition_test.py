"""Standalone speech recognition test.

Captures microphone audio in ~2-3 second blocks and prints the Hindi
transcription from the pretrained Wav2Vec2 model.
"""

import numpy as np
import pyaudio
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# Load Hindi Wav2Vec2 model
MODEL_NAME = "theainerd/Wav2Vec2-large-xlsr-hindi"

print("Loading Hindi speech model...")
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
print("Model loaded successfully!")

# Audio parameters
RATE = 16000
CHUNK = 1024

p = pyaudio.PyAudio()
stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK,
)

print("🎤 Speak Hindi... Press CTRL+C to stop")

audio_buffer = []

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio = np.frombuffer(data, dtype=np.int16)
        audio = audio.astype(np.float32) / 32768.0
        audio_buffer.append(audio)

        if len(audio_buffer) > 40:  # about 2-3 seconds of audio
            speech = np.concatenate(audio_buffer)

            inputs = processor(
                speech,
                sampling_rate=RATE,
                return_tensors="pt",
                padding=True,
            )

            with torch.no_grad():
                logits = model(inputs.input_values).logits

            predicted_ids = torch.argmax(logits, dim=-1)
            transcription = processor.batch_decode(predicted_ids)[0]

            print("You said:", transcription)
            audio_buffer = []

except KeyboardInterrupt:
    print("Stopping...")

stream.stop_stream()
stream.close()
p.terminate()
