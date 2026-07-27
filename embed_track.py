#!/usr/bin/env python3
"""
Generate CLAP or MERT audio embeddings suitable for clustering or similarity search.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor, AutoModel, Wav2Vec2FeatureExtractor

CLAP_MODEL_NAME = "laion/clap-htsat-fused"
MERT_MODEL_NAME = "m-a-p/MERT-v1-330M"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_model = None
_processor = None
_model_type = None

def get_model(model_type: str, download: bool = False):
    global _model, _processor, _model_type

    if _model is not None and _model_type == model_type:
        return _model, _processor

    _model_type = model_type
    
    if model_type == "clap":
        print(f"Loading CLAP model '{CLAP_MODEL_NAME}' on {DEVICE} (download={download})...", file=sys.stderr, flush=True)
        _processor = ClapProcessor.from_pretrained(CLAP_MODEL_NAME, local_files_only=not download)
        _model = ClapModel.from_pretrained(CLAP_MODEL_NAME, use_safetensors=True, local_files_only=not download).to(DEVICE).eval()
    elif model_type == "mert":
        print(f"Loading MERT model '{MERT_MODEL_NAME}' on {DEVICE} (download={download})...", file=sys.stderr, flush=True)
        _processor = Wav2Vec2FeatureExtractor.from_pretrained(MERT_MODEL_NAME, trust_remote_code=True, local_files_only=not download)
        _model = AutoModel.from_pretrained(MERT_MODEL_NAME, trust_remote_code=True, local_files_only=not download).to(DEVICE).eval()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return _model, _processor

def load_audio(path: str, target_sr: int, duration_s: int = 180) -> np.ndarray:
    """
    Decode audio file to mono float32 using FFmpeg, limited to duration_s.
    We cap at 3 minutes (180s) by default.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-t", str(duration_s), "-i", path,
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(target_sr), "-"
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    waveform = np.frombuffer(result.stdout, dtype=np.float32)
    if waveform.size == 0:
        raise RuntimeError("Decoded audio is empty.")
    return waveform

def embed_track(path: str, model_type: str = "clap", download: bool = False) -> np.ndarray:
    with contextlib.redirect_stdout(sys.stderr):
        return _embed_track(path, model_type, download)

def _embed_track(path: str, model_type: str, download: bool) -> np.ndarray:
    model, processor = get_model(model_type, download)

    if model_type == "clap":
        waveform = load_audio(path, target_sr=48000)
        inputs = processor(audio=waveform, sampling_rate=48000, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.get_audio_features(**inputs)
            
        embedding = outputs.pooler_output[0].cpu().numpy()
        
    elif model_type == "mert":
        # MERT uses 24000 Hz, cap at 600s (overrides load_audio's 180s default)
        waveform = load_audio(path, target_sr=24000, duration_s=600)
        
        inputs = processor(waveform, sampling_rate=24000, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        # MERT outputs last_hidden_state of shape [batch, sequence_length, hidden_size]
        # We mean-pool across the sequence dimension to get a single vector per track
        last_hidden = outputs.last_hidden_state[0] # shape [seq_len, 1024]
        embedding = last_hidden.mean(dim=0).cpu().numpy()
        
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding /= norm

    return embedding.astype(np.float32)

def main() -> int:
    parser = argparse.ArgumentParser(description="Embed audio tracks using CLAP or MERT.")
    parser.add_argument("--model", choices=["clap", "mert"], default="clap", help="The model architecture to use (default: clap).")
    parser.add_argument("--download", action="store_true", help="Download the model from Hugging Face if not present locally.")
    parser.add_argument("--download-only", action="store_true", help="Download the model from Hugging Face and exit, without embedding any files.")
    parser.add_argument("files", nargs="*", help="Audio files to embed.")
    args = parser.parse_args()

    if args.download_only:
        get_model(args.model, download=True)
        print(f"'{args.model}' model downloaded and cached.", file=sys.stderr)
        return 0

    if not args.files:
        parser.error("the following arguments are required: files")

    files = args.files
    total = len(files)

    for i, path in enumerate(files, start=1):
        print(f"[{i}/{total}] Embedding ({args.model}): {path}", file=sys.stderr, flush=True)
        start = time.time()
        try:
            vec = embed_track(path, args.model, args.download)
            output = {
                "file": path,
                "embedding": vec.tolist(),
                "dim": int(vec.shape[0]),
                "model": args.model
            }
        except Exception as exc:
            output = {
                "file": path,
                "error": str(exc),
            }
        elapsed = time.time() - start
        print(f"[{i}/{total}] Completed in {elapsed:.2f}s", file=sys.stderr, flush=True)
        print(json.dumps(output), flush=True)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())