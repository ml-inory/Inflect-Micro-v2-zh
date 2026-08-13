"""Preprocess downloaded AiShell-3 speakers (44.1kHz) for the BigVGAN route:
resample to 24kHz, compute 100-band BigVGAN-style mel, build train/val filelists.
"""

import json
import multiprocessing as mp
import os
import re
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cn_frontend import text_to_sequence
from preprocess import mel_spectrogram_bigvgan

CFG = json.load(open("config_zh_bigvgan.json"))
DATA = CFG["data"]
SR = DATA["sampling_rate"]
WAV_ROOT = Path("data/aishell3_hf/train/wav")
TRANSCRIPT = Path("data/aishell3_hf/content.txt")
OUT_ROOT = Path("data/aishell3_24k")
FILELIST_DIR = Path("filelists_bigvgan_a3")


def load_texts():
    texts = {}
    with open(TRANSCRIPT, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 2:
                continue
            utt = parts[0].replace(".wav", "")
            hanzi = re.sub(r"[a-z0-9]+", "", parts[1]).replace(" ", "")
            texts[utt] = hanzi
    return texts


def process_one(args):
    # reuse processed wav npy if it exists
    if os.path.exists(args[2]) and os.path.exists(args[3]):
        return (str(args[2]), str(args[3]), args[1], True)
    wav_path, text, out_wav, out_mel = args
    try:
        audio, sr_in = sf.read(str(wav_path))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr_in != SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr_in, target_sr=SR)
        audio = audio.astype(np.float32)
        mel = mel_spectrogram_bigvgan(
            audio,
            n_fft=DATA["filter_length"],
            num_mels=DATA["n_mel_channels"],
            sampling_rate=SR,
            hop_size=DATA["hop_length"],
            win_size=DATA["win_length"],
            fmin=DATA["mel_fmin"],
            fmax=DATA["mel_fmax"],
        )
        np.save(out_mel, mel)
        np.save(out_wav, audio)
        return (str(out_wav), out_mel, text, True)
    except Exception as e:
        print(f"  FAIL {wav_path}: {e}", flush=True)
        return (str(wav_path), out_mel, text, False)


def main():
    random.seed(1234)
    speakers = sorted(p.name for p in WAV_ROOT.iterdir() if p.is_dir())
    texts = load_texts()
    print(f"transcripts: {len(texts)}, speakers: {len(speakers)}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    mel_dir = OUT_ROOT / "mels"
    wav_dir = OUT_ROOT / "wavs"
    mel_dir.mkdir(exist_ok=True)
    wav_dir.mkdir(exist_ok=True)

    jobs = []
    for spk in speakers:
        spk_texts = {k: v for k, v in texts.items() if k.startswith(spk)}
        for wav_path in sorted((WAV_ROOT / spk).glob("*.wav")):
            utt_id = wav_path.stem
            if utt_id not in spk_texts:
                continue
            jobs.append((
                wav_path,
                spk_texts[utt_id],
                wav_dir / f"{utt_id}.wav.npy",
                mel_dir / f"{utt_id}.mel.npy",
            ))
    print(f"jobs: {len(jobs)}")

    ok_items = []
    with mp.Pool(8) as pool:
        for i, (wav, mel, text, ok) in enumerate(pool.imap_unordered(process_one, jobs)):
            if ok:
                ok_items.append((wav, mel, text))
            if (i + 1) % 500 == 0:
                print(f"  {i+1}/{len(jobs)} (ok={len(ok_items)})", flush=True)

    random.shuffle(ok_items)
    n_val = max(1, int(len(ok_items) * 0.05))
    val_items, train_items = ok_items[:n_val], ok_items[n_val:]

    FILELIST_DIR.mkdir(exist_ok=True)
    with open(FILELIST_DIR / "train.txt", "w", encoding="utf-8") as f:
        for wav, mel, text in train_items:
            phonemes = " ".join(str(p) for p in text_to_sequence(text))
            f.write(f"{wav}|{mel}|{phonemes}|{text}\n")
    with open(FILELIST_DIR / "val.txt", "w", encoding="utf-8") as f:
        for wav, mel, text in val_items:
            phonemes = " ".join(str(p) for p in text_to_sequence(text))
            f.write(f"{wav}|{mel}|{phonemes}|{text}\n")
    print(f"train: {len(train_items)}, val: {len(val_items)}")


if __name__ == "__main__":
    main()
