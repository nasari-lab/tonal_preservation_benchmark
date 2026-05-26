"""
Tonal Preservation Rate (TPR) Benchmark — Runner

Loads test set, runs audio through each model, scores TPR, produces table.

Will be converted to a Jupyter notebook for the final GitHub repo,
but starts here as a clean Python script for clarity.

Usage:
    python run_benchmark.py

Requires:
    - data/audio/*.wav   (FLEURS audio files)
    - data/fleurs_selected.json   (sentence metadata)
    - env vars: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, NASARI_TTS_API_KEY
"""

import os
import json
import asyncio
import base64
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).parent
DATA_DIR = REPO_ROOT / "data"
AUDIO_DIR = DATA_DIR / "audio"
OUTPUTS_DIR = REPO_ROOT / "outputs"
RESULTS_DIR = REPO_ROOT / "results"

for d in [OUTPUTS_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def load_test_set():
    """Load the FLEURS-selected sentences as our benchmark test set."""
    with open(DATA_DIR / "fleurs_selected.json") as f:
        return json.load(f)


# ────────────────────────────────────────────────────────────────────
# Model 1: GPT-4o Realtime via Azure AI Foundry (WebSocket)
# ────────────────────────────────────────────────────────────────────

async def transcribe_via_gpt4o_realtime(audio_path: str) -> str:
    """
    Send audio through Azure GPT-4o Realtime WebSocket and return transcription.

    The Realtime API streams audio in PCM16 chunks and returns
    `conversation.item.input_audio_transcription.completed` events
    with the transcribed text.
    """
    import websockets
    import soundfile as sf
    import numpy as np

    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]  # e.g. https://yourname.openai.azure.com
    api_key = os.environ["AZURE_OPENAI_KEY"]
    deployment = os.environ.get("AZURE_GPT4O_REALTIME_DEPLOYMENT", "gpt-4o-realtime-preview")

    # Build WS URL
    ws_url = (
        f"{endpoint.replace('https://', 'wss://')}/openai/realtime"
        f"?api-version=2024-10-01-preview&deployment={deployment}"
    )

    # Load audio, resample to 24kHz mono PCM16 if needed
    audio, sr = sf.read(audio_path, dtype="int16")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != 24000:
        # Simple resample using soxr or librosa
        try:
            import librosa
            audio_float = audio.astype(np.float32) / 32768.0
            audio_float = librosa.resample(audio_float, orig_sr=sr, target_sr=24000)
            audio = (audio_float * 32768).astype(np.int16)
            sr = 24000
        except ImportError:
            raise RuntimeError("Need librosa or soxr for resampling")

    transcription = ""

    async with websockets.connect(
        ws_url,
        extra_headers={"api-key": api_key},
        max_size=10 * 1024 * 1024,
    ) as ws:
        # Configure session for transcription
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": "You are a transcription system. Just transcribe.",
                "input_audio_format": "pcm16",
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": None,  # We push the audio manually
            }
        }))

        # Stream audio in chunks
        CHUNK_SIZE = 24000  # 1 second
        for i in range(0, len(audio), CHUNK_SIZE):
            chunk = audio[i:i+CHUNK_SIZE].tobytes()
            await ws.send(json.dumps({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(chunk).decode(),
            }))

        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        # Collect transcription events
        timeout_count = 0
        while timeout_count < 5:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                evt = json.loads(msg)
                if evt.get("type") == "conversation.item.input_audio_transcription.completed":
                    transcription = evt.get("transcript", "")
                    break
                elif evt.get("type") == "error":
                    print(f"  GPT-4o error: {evt}")
                    break
            except asyncio.TimeoutError:
                timeout_count += 1

    return transcription


# ────────────────────────────────────────────────────────────────────
# Model 2: Whisper-large-v3 (local via faster-whisper)
# ────────────────────────────────────────────────────────────────────

_whisper_model = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        _whisper_model = WhisperModel("large-v3", device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_via_whisper(audio_path: str) -> str:
    """Whisper-large-v3 in Yoruba mode."""
    model = get_whisper_model()
    segments, info = model.transcribe(audio_path, language="yo", task="transcribe")
    return " ".join(seg.text.strip() for seg in segments)


# ────────────────────────────────────────────────────────────────────
# Model 3: Nasari Yoruba STT (your endpoint)
# ────────────────────────────────────────────────────────────────────

def transcribe_via_nasari(audio_path: str) -> str:
    """Send audio to your existing Yoruba STT endpoint."""
    import requests
    endpoint = os.environ.get("NASARI_YORUBA_STT_URL", "https://your-nasari-stt-endpoint.example/transcribe")
    api_key = os.environ.get("NASARI_TTS_API_KEY", "")

    with open(audio_path, "rb") as f:
        resp = requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            files={"audio": f},
            data={"language": "yo"},
            timeout=60,
        )
    resp.raise_for_status()
    return resp.json().get("text", "")


# ────────────────────────────────────────────────────────────────────
# Main benchmark loop
# ────────────────────────────────────────────────────────────────────

async def run_model(model_name: str, transcribe_fn, test_set, is_async=False):
    """Run one model across all test sentences, save outputs."""
    out_path = OUTPUTS_DIR / f"{model_name}.json"
    print(f"\n=== Running {model_name} ===")
    results = []
    for i, item in enumerate(test_set):
        audio_path = AUDIO_DIR / f"{item['fleurs_id']}.wav"
        if not audio_path.exists():
            print(f"  [{i+1}/{len(test_set)}] SKIP — audio missing for {item['fleurs_id']}")
            results.append({"fleurs_id": item["fleurs_id"], "transcription": None, "error": "audio missing"})
            continue
        try:
            if is_async:
                text = await transcribe_fn(str(audio_path))
            else:
                text = transcribe_fn(str(audio_path))
            print(f"  [{i+1}/{len(test_set)}] ✓ {text[:80]}")
            results.append({"fleurs_id": item["fleurs_id"], "transcription": text})
        except Exception as e:
            print(f"  [{i+1}/{len(test_set)}] ERR {type(e).__name__}: {e}")
            results.append({"fleurs_id": item["fleurs_id"], "transcription": None, "error": str(e)})

    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"  saved → {out_path}")
    return results


async def main():
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test sentences")

    # Convert FLEURS-selected schema to TPR scorer schema
    scorer_test_set = [{
        "id": item["fleurs_id"],
        "yoruba": item["yoruba"],
        "trap_word": item["trap_word"],
        "wrong_readings": [item["wrong_reading"]] if item.get("wrong_reading") else [],
    } for item in test_set]

    # ── Run each model ──
    whisper_results = await run_model("whisper_large_v3", transcribe_via_whisper, test_set, is_async=False)
    nasari_results = await run_model("nasari_yoruba_stt", transcribe_via_nasari, test_set, is_async=False)
    gpt4o_results = await run_model("gpt4o_realtime", transcribe_via_gpt4o_realtime, test_set, is_async=True)

    # ── Score ──
    from scoring.tpr_calculator import calculate_tpr

    models = {
        "GPT-4o Realtime": gpt4o_results,
        "Whisper-large-v3": whisper_results,
        "Nasari Yoruba STT": nasari_results,
    }

    scores = {}
    for name, results in models.items():
        scored = calculate_tpr(scorer_test_set, results)
        scores[name] = scored
        print(f"\n{name}: TPR = {scored['tpr_percent']:.1f}%  "
              f"(high-tone recall: {scored['high_tone_recall']:.1f}%, "
              f"low-tone recall: {scored['low_tone_recall']:.1f}%)")

    # ── Save final results ──
    with open(RESULTS_DIR / "comparison.json", "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'per_sentence'}
                   for k, v in scores.items()}, f, indent=2)

    # ── Generate chart ──
    try:
        import matplotlib.pyplot as plt
        names = list(scores.keys())
        tprs = [scores[n]['tpr_percent'] for n in names]
        plt.figure(figsize=(8, 5))
        bars = plt.bar(names, tprs, color=['#e74c3c', '#3498db', '#2ecc71'])
        plt.ylabel("Tonal Preservation Rate (%)")
        plt.title("TPR on FLEURS Yoruba Minimal-Pair Subset (n=18)")
        plt.ylim(0, 100)
        for bar, tpr in zip(bars, tprs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f"{tpr:.1f}%", ha='center', fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "tpr_comparison.png", dpi=150)
        print(f"\nSaved chart → {RESULTS_DIR / 'tpr_comparison.png'}")
    except ImportError:
        print("matplotlib not available; skipped chart")

    print("\n✓ Benchmark complete.")


if __name__ == "__main__":
    asyncio.run(main())
