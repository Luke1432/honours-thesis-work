from kokoro import KPipeline
import soundfile as sf

# 'a' = American English, 'b' = British English
pipeline = KPipeline(lang_code='a')

generator = pipeline(
    "Hello, this is a test of the Kokoro TTS model.",
    voice='af_sarah',  # see full voice list below
    speed=1.0
)

# Collect and save audio
import numpy as np
audio_chunks = []
for chunk in generator:
    audio_chunks.append(chunk.audio)

audio = np.concatenate(audio_chunks)
sf.write("output.wav", audio, 24000)
print("Saved to output.wav")