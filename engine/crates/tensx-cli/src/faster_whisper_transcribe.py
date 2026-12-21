"""Transcreve um arquivo local usando um modelo faster-whisper já instalado."""

import sys

from faster_whisper import WhisperModel


def main():
    audio_path, model_path = sys.argv[1:]
    model = WhisperModel(
        model_path,
        device="cpu",
        compute_type="int8",
        cpu_threads=8,
        local_files_only=True,
    )
    segments, _ = model.transcribe(
        audio_path,
        language="pt",
        beam_size=5,
        temperature=0.0,
        vad_filter=True,
    )
    print(" ".join(segment.text.strip() for segment in segments).strip())


if __name__ == "__main__":
    main()
