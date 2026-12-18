"""Local-only WAV diagnostics. Prints counts, never audio or transcript content."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.prosody_analysis import source_pitch
from app.voice import MAX_AUDIO_BYTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, help="16kHz mono PCM16 WAV, 1–20 seconds")
    args = parser.parse_args()
    if args.wav.stat().st_size > MAX_AUDIO_BYTES:
        parser.error("WAV is larger than 20 seconds")
    diagnostics = {}
    source_pitch(args.wav.read_bytes(), diagnostics=diagnostics)
    print(json.dumps(diagnostics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
