"""Generate clean male/female training audio with CosyVoice2 zero-shot cloning.

Usage: PYTHONPATH=downloads/CosyVoice python3 gen_cosyvoice_data.py
       --out_dir data/cosyvoice/{male,female} --num 200
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "downloads", "CosyVoice"))

import torch


def load_transcripts():
    """utt_id -> hanzi from AiShell-3 content.txt."""
    import re
    texts = {}
    with open(os.path.join(ROOT, "data", "aishell3_hf", "content.txt"),
              encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            utt = parts[0].replace(".wav", "")
            hanzi = re.sub(r"[a-z0-9]+", "", parts[1]).replace(" ", "")
            texts[utt] = hanzi
    return texts


def load_texts(limit=None):
    """Load training texts from our AiShell-3 filelist."""
    texts = []
    with open(os.path.join(ROOT, "filelists_bigvgan_a3", "train.txt"),
              encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 4:
                texts.append(parts[3])
    random.seed(42)
    random.shuffle(texts)
    return texts[:limit] if limit else texts


def pick_prompt(speaker_dir, transcripts, gender="female", min_s=3.0, max_s=10.0):
    """Pick a clean prompt wav (decent SNR, no clipping, sane pitch)."""
    import glob
    import pyworld
    best = None
    for f in sorted(glob.glob(os.path.join(speaker_dir, "*.wav"))):
        utt = os.path.basename(f).replace(".wav", "")
        if utt not in transcripts:
            continue
        w, sr = sf.read(f)
        dur = len(w) / sr
        if not (min_s <= dur <= max_s):
            continue
        w = np.asarray(w, dtype=np.float32)
        rms = np.sqrt(np.mean(w ** 2))
        peak = np.abs(w).max()
        if rms < 0.02 or peak > 0.98:
            continue  # too quiet or clipped
        w16 = np.ascontiguousarray(w[::2].astype(np.float64))
        f0, _ = pyworld.dio(w16, 12000, frame_period=5)
        f0v = f0[f0 > 0]
        if len(f0v) < 20:
            continue
        f0_mean = f0v.mean()
        lo, hi = (150.0, 350.0) if gender == "female" else (80.0, 200.0)
        if not (lo <= f0_mean <= hi):
            continue
        score = rms * min(dur, 8.0)  # prefer clean mid-length
        if best is None or score > best[0]:
            best = (score, f, w, sr, transcripts[utt], f0_mean)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data/cosyvoice")
    parser.add_argument("--num", type=int, default=150,
                        help="utterances per speaker")
    parser.add_argument("--prompt_male", default="data/aishell3_hf/train/wav/SSB0609")
    parser.add_argument("--prompt_female", default="data/aishell3_hf/train/wav/SSB0145")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gender", default="all", choices=["male", "female", "all"])
    args = parser.parse_args()

    transcripts = load_transcripts()
    from cosyvoice.cli.cosyvoice import CosyVoice2
    model_dir = os.path.join(ROOT, "downloads", "CosyVoice",
                             "pretrained_models", "CosyVoice2-0.5B")
    cosy = CosyVoice2(model_dir, load_jit=False, load_trt=False, fp16=True)
    pass  # CosyVoice2 manages device internally

    texts = load_texts(args.num * 4)
    if args.num == 1 and "FIXTEXT" in os.environ:
        texts = [os.environ["FIXTEXT"]]
    random.seed(7)
    random.shuffle(texts)
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = [("male", args.prompt_male), ("female", args.prompt_female)]
    if args.gender != "all":
        pairs = [p for p in pairs if p[0] == args.gender]
    for gender, spk_dir in pairs:
        out = os.path.join(args.out_dir, gender)
        os.makedirs(out, exist_ok=True)
        meta = open(os.path.join(args.out_dir, f"{gender}_meta.tsv"), "w",
                    encoding="utf-8")
        if gender == "female":
            # CosyVoice 官方示例音色（"希望你以后能够做的比我还好呦"）
            import librosa
            prompt_path = os.path.join(ROOT, "downloads", "CosyVoice",
                                       "asset", "zero_shot_prompt.wav")
            pw, psr = sf.read(prompt_path)
            prompt_wav = librosa.resample(np.asarray(pw, dtype=np.float32),
                                          orig_sr=psr, target_sr=16000)
            ptext = "希望你以后能够做的比我还好呦。"
            prompt_sr = 24000  # CosyVoice 输出即为 24kHz
            print(f"[{gender}] prompt: {prompt_path} ({len(prompt_wav)/16000:.1f}s) "
                  f"text: {ptext}")
        else:
            picked = pick_prompt(spk_dir, transcripts, gender=gender)
            if picked is None:
                print(f"[{gender}] no suitable prompt, skipped")
                meta.close()
                continue
            _, prompt_path, prompt_wav, prompt_sr, ptext, pf0 = picked
            import librosa
            if prompt_sr != 16000:
                prompt_wav = librosa.resample(prompt_wav, orig_sr=prompt_sr,
                                              target_sr=16000)
            print(f"[{gender}] prompt: {prompt_path} ({len(prompt_wav)/prompt_sr:.1f}s) "
                  f"F0={pf0:.0f}Hz text: {ptext}")

        n = 0
        for i, text in enumerate(texts):
            if n >= args.num:
                break
            try:
                t0 = time.time()
                for out_chunk in cosy.inference_zero_shot(
                        text, ptext, prompt_wav, stream=False,
                        speed=1.0, text_frontend=True):
                    wav = out_chunk["tts_speech"].squeeze().numpy()
                # resample 24k
                import librosa
                if prompt_sr != 24000:
                    wav = librosa.resample(wav, orig_sr=prompt_sr, target_sr=24000)
                path = os.path.join(out, f"{gender}_{n:04d}.wav")
                sf.write(path, wav, 24000)
                meta.write(f"{path}\t{text}\n")
                meta.flush()
                n += 1
                print(f"[{gender}] {n}/{args.num} ({time.time()-t0:.1f}s) {text[:16]}")
            except Exception as e:
                print(f"[{gender}] skip {text[:12]}: {e}")
        meta.close()
        print(f"[{gender}] done: {n}")

if __name__ == "__main__":
    main()
