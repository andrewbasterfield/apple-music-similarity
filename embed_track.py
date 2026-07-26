#!/usr/bin/env python3
"""
Generate CLAP audio embeddings suitable for clustering or similarity search.

Uses the Hugging Face implementation of LAION CLAP.

Install:

    pip install torch transformers librosa soundfile ffmpeg-python numpy

Requires FFmpeg to be installed and available on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

MODEL_NAME = "laion/clap-htsat-fused"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model: ClapModel | None = None
_processor: ClapProcessor | None = None


def get_model(download: bool = False) -> tuple[ClapModel, ClapProcessor]:
    global _model, _processor

    if _model is None:
        print(
            f"Loading CLAP model '{MODEL_NAME}' on {DEVICE} (download={download})...",
            file=sys.stderr,
            flush=True,
        )


        _processor = ClapProcessor.from_pretrained(
            MODEL_NAME,
            local_files_only=not download,
        )

        _model = (
            ClapModel.from_pretrained(
                MODEL_NAME,
                use_safetensors=True,
                local_files_only=not download,
            )
            .to(DEVICE)
            .eval()
        )

    return _model, _processor


def load_audio(path: str) -> np.ndarray:
    """
    Decode any audio file to mono 48 kHz float32 using FFmpeg.

    Returns a float32 numpy array in the range [-1, 1].
    """

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        "48000",
        "-",
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    waveform = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    )

    if waveform.size == 0:
        raise RuntimeError("Decoded audio is empty.")

    return waveform


def embed_track(path: str, download: bool = False) -> np.ndarray:
    model, processor = get_model(download)

    waveform = load_audio(path)

    inputs = processor(
        audio=waveform,
        sampling_rate=48000,
        return_tensors="pt",
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model.get_audio_features(**inputs)

    # get_audio_features returns a BaseModelOutputWithPooling.
    # We want pooler_output (the 1D projected embedding), not last_hidden_state.
    embedding = outputs.pooler_output[0].cpu().numpy()

    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding /= norm

    return embedding.astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed audio tracks using CLAP.")
    parser.add_argument("--download", action="store_true", help="Download the model from Hugging Face if not present locally.")
    parser.add_argument("files", nargs="+", help="Audio files to embed.")
    args = parser.parse_args()

    files = args.files
    total = len(files)

    for i, path in enumerate(files, start=1):
        print(
            f"[{i}/{total}] Embedding: {path}",
            file=sys.stderr,
            flush=True,
        )

        start = time.time()

        try:
            vec = embed_track(path, args.download)

            output = {
                "file": path,
                "embedding": vec.tolist(),
                "dim": int(vec.shape[0]),
            }

        except Exception as exc:
            output = {
                "file": path,
                "error": str(exc),
            }

        elapsed = time.time() - start

        print(
            f"[{i}/{total}] Completed in {elapsed:.2f}s",
            file=sys.stderr,
            flush=True,
        )

        print(json.dumps(output), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())