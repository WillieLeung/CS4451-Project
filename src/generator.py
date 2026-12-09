# Turns a (genre, intensity) choice into an actual audio clip.
#
# LyriaGenerator calls Google's Lyria 3 Clip model through the Gemini API (costs money).
# FakeGenerator makes simple synthetic beeps locally (free), for testing the session flow.
# Both have the same generate() method, so the rest of the code doesn't care which one it gets.

import math
import os
import random
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from space import GENRES, INTENSITIES

LYRIA_MODEL = "lyria-3-clip-preview"  # always makes 30 second clips

# Attemps and wait time for Lyria API calls  
ATTEMPTS = 2
RETRY_WAIT_SECONDS = 2

# Intensity means perceived energy, not just speed or loudness
INTENSITY_PHRASES = {
    "low": "subdued, low-energy, restrained, sparse arrangement, soft dynamics",
    "medium": "moderate energy, steady groove, balanced arrangement",
    "high": "forceful, high-energy, driving, dense arrangement, strong dynamics",
}

# Tone and vocals are held fixed for now
TONE_PHRASE = "Neutral emotional tone, neither dark nor bright"
VOCAL_PHRASE = "Instrumental only, no vocals."  # Google's docs recommend this exact wording


# Build the text prompt sent to the generator.
# Only musical instructions go in here, never the listener's personal description.
def build_prompt(genre, intensity):
    if genre not in GENRES or intensity not in INTENSITIES:
        raise ValueError(f"unknown choice: {genre}, {intensity}")
    if intensity not in INTENSITY_PHRASES:
        raise ValueError(f"no prompt wording for intensity '{intensity}', add it to INTENSITY_PHRASES")
    return (f"A 30-second {genre} track. {INTENSITY_PHRASES[intensity].capitalize()}. "
            f"{TONE_PHRASE}. {VOCAL_PHRASE}")


# One generated clip, plus what was requested, so we always know what the listener heard
@dataclass
class Clip:
    path: Path
    genre: str
    intensity: str
    prompt: str
    model: str
    seconds_to_generate: float
    structure_text: str = ""  # Lyria also describes the song structure it made


class GenerationError(Exception):
    pass


# When Lyria sends back no audio, collect whatever Google says about why
def describe_empty(response, text_parts):
    info = []
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None:
        info.append(f"prompt_feedback={feedback}")
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        info.append("no candidates")
    for i, c in enumerate(candidates):
        info.append(f"candidate {i}: finish_reason={getattr(c, 'finish_reason', None)}")
        msg = getattr(c, "finish_message", None)
        if msg:
            info.append(f"finish_message={msg}")
        ratings = getattr(c, "safety_ratings", None)
        if ratings:
            info.append(f"safety_ratings={ratings}")
    if text_parts:
        info.append("text=" + " | ".join(t[:200] for t in text_parts))
    return "; ".join(info) or "nothing (empty response)"


class LyriaGenerator:

    def __init__(self, model=LYRIA_MODEL):
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()  # reads GEMINI_API_KEY from the .env file in the repo root
        if not os.environ.get("GEMINI_API_KEY"):
            raise GenerationError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client = genai.Client(http_options={"api_version": "v1beta"})
        self.model = model

    def generate(self, genre, intensity, out_path):
        prompt = build_prompt(genre, intensity)
        start = time.time()
        response = None
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self.client.models.generate_content(model=self.model, contents=prompt)
                break
            except Exception as e:  # billing, quota, wrong model name, network...
                if attempt == ATTEMPTS:
                    raise GenerationError(f"Lyria API error: {e}") from e
                print(f"  (Lyria call failed, retrying: {e})")
                time.sleep(RETRY_WAIT_SECONDS)

        audio, text = None, []
        for part in response.parts or []:  # don't assume an order, check each part
            if part.text is not None:
                text.append(part.text)
            elif part.inline_data is not None:
                audio = part.inline_data.data
        if audio is None:
            raise GenerationError("Lyria returned no audio. Details from Google: " + describe_empty(response, text))

        out_path = Path(out_path).with_suffix(".mp3")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(audio)
        return Clip(out_path, genre, intensity, prompt, self.model,
                    round(time.time() - start, 1), "\n".join(text))


class FakeGenerator:
    """Free stand-in for testing. Higher intensity = more notes per second.
    Each genre gets its own base pitch so clips are at least distinguishable."""

    model = "fake"

    def __init__(self, seconds=5):
        self.seconds = seconds  # short, so testing the flow is quick

    def generate(self, genre, intensity, out_path):
        prompt = build_prompt(genre, intensity)
        start = time.time()
        sr = 22050
        base = 220 * 2 ** (GENRES.index(genre) / 5)
        notes_per_s = {"low": 1.5, "medium": 3, "high": 6}.get(intensity, 3)
        rng = random.Random()
        samples = []
        note_len = int(sr / notes_per_s)
        for _ in range(int(self.seconds * notes_per_s)):
            f = base * rng.choice([1, 1.25, 1.5, 2])
            for n in range(note_len):
                env = math.exp(-n / note_len * 4)
                samples.append(0.3 * env * math.sin(2 * math.pi * f * n / sr))

        out_path = Path(out_path).with_suffix(".wav")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(b"".join(struct.pack("<h", int(s * 32767)) for s in samples))
        return Clip(out_path, genre, intensity, prompt, self.model, round(time.time() - start, 1))