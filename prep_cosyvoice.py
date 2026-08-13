"""Preprocess CosyVoice-generated audio (24k wav -> 100-band BigVGAN mel)."""

import json
import multiprocessing as mp
import os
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


def process_one(args):
    wav_path, text, out_wav, out_mel, gender = args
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
        return (str(out_wav), out_mel, text, True, gender)
    except Exception as e:
        print(f"  FAIL {wav_path}: {e}", flush=True)
        return (None, None, None, False, gender)


def main():
    random.seed(1234)
    OUT_ROOT = Path("data/cosyvoice_24k")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    mel_dir = OUT_ROOT / "mels"
    wav_dir = OUT_ROOT / "wavs"
    mel_dir.mkdir(exist_ok=True)
    wav_dir.mkdir(exist_ok=True)

    jobs = []
    for gender in ["male", "female"]:
        mf = f"data/cosyvoice/{gender}_meta.tsv"
        if not os.path.exists(mf):
            print(f"skip {mf}")
            continue
        with open(mf, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) != 2:
                    continue
                wav_path, text = parts
                utt = Path(wav_path).stem
                gender = utt.split("_")[0]
                out_wav = wav_dir / f"{utt}.wav.npy"
                out_mel = mel_dir / f"{utt}.mel.npy"
                jobs.append((wav_path, text, out_wav, out_mel, gender))
    print(f"jobs: {len(jobs)}")

    ok = []
    with mp.Pool(8) as pool:
        for i, (wav, mel, text, success, gender) in enumerate(
                pool.imap_unordered(process_one, jobs)):
            if success:
                ok.append((wav, mel, text, gender))
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(jobs)}", flush=True)
    print(f"ok: {len(ok)}")

    os.makedirs("filelists_cosyvoice", exist_ok=True)
    for gender in ["male", "female"]:
        gitems = [x for x in ok if x[3] == gender]
        random.shuffle(gitems)
        n_val = max(1, int(len(gitems) * 0.05))
        val_items, train_items = gitems[:n_val], gitems[n_val:]
        for tag, items in [("train", train_items), ("val", val_items)]:
            with open(f"filelists_cosyvoice/{gender}_{tag}.txt", "w",
                      encoding="utf-8") as f:
                for wav, mel, text, _ in items:
                    ph = " ".join(str(p) for p in text_to_sequence(text))
                    f.write(f"{wav}|{mel}|{ph}|{text}\n")
        print(f"[{gender}] train: {len(train_items)}, val: {len(val_items)}")


if __name__ == "__main__":
    main()
