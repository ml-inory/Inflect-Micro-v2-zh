"""Preprocess AiShell-1 dataset for Inflect-Micro Chinese TTS training."""

import os
import sys
import json
import random
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, os.path.dirname(__file__))
from cn_frontend import text_to_sequence


def mel_spectrogram(y, n_fft, num_mels, sampling_rate, hop_size, win_size,
                    fmin, fmax, center=False):
    spec = AF.spectrogram(
        torch.FloatTensor(y),
        pad=0,
        window=torch.hann_window(win_size),
        n_fft=n_fft,
        hop_length=hop_size,
        win_length=win_size,
        power=1,
        normalized=False,
        center=center,
    )
    mel_basis = AF.melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=fmin,
        f_max=fmax,
        n_mels=num_mels,
        sample_rate=sampling_rate,
    )
    mel = torch.matmul(mel_basis.T, spec)
    mel = torch.log(torch.clamp(mel, min=1e-5))
    return mel.squeeze(0).numpy()


_mel_cache = {}


def mel_spectrogram_bigvgan(y, n_fft, num_mels, sampling_rate, hop_size,
                            win_size, fmin, fmax, center=False):
    """BigVGAN-compatible mel: librosa slaney filterbank + reflect pad +
    center=False STFT + log(clamp(1e-5)). Matches NVIDIA BigVGAN's
    get_mel_spectrogram so predicted mel can be fed to the pretrained vocoder.
    """
    import librosa

    key = (n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax)
    if key not in _mel_cache:
        fb = librosa.filters.mel(sr=sampling_rate, n_fft=n_fft,
                                 n_mels=num_mels, fmin=fmin, fmax=fmax)
        _mel_cache[key] = (torch.from_numpy(fb).float(),
                           torch.hann_window(win_size))
    mel_basis, win_w = _mel_cache[key]

    yt = torch.FloatTensor(y)
    if yt.dim() == 1:
        yt = yt.unsqueeze(0)  # [1, T]
    pad = (n_fft - hop_size) // 2
    yp = torch.nn.functional.pad(yt.unsqueeze(1), (pad, pad),
                                 mode="reflect").squeeze(1)
    spec = torch.stft(yp, n_fft, hop_length=hop_size, win_length=win_size,
                      window=win_w, center=False, pad_mode="reflect",
                      normalized=False, onesided=True, return_complex=True)
    spec = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-9)
    mel = torch.matmul(mel_basis, spec)
    return torch.log(torch.clamp(mel, min=1e-5)).squeeze(0).numpy()


def process_speaker(speaker_dir, transcripts, config, output_dir):
    """Process one speaker directory."""
    import librosa

    items = []
    mel_dir = output_dir / "mels"
    mel_dir.mkdir(parents=True, exist_ok=True)
    wav_out_dir = output_dir / "wavs"
    wav_out_dir.mkdir(parents=True, exist_ok=True)

    sample_rate = config["data"]["sampling_rate"]
    filter_length = config["data"]["filter_length"]
    hop_length = config["data"]["hop_length"]
    win_length = config["data"]["win_length"]
    n_mel_channels = config["data"]["n_mel_channels"]
    mel_fmin = config["data"]["mel_fmin"]
    mel_fmax = config["data"]["mel_fmax"]
    mel_style = config["data"].get("mel_style", "vits")

    wav_files = sorted(speaker_dir.glob("*.wav"))
    total = len(wav_files)
    skipped = 0

    for i, wav_path in enumerate(wav_files):
        utt_id = wav_path.stem
        if utt_id not in transcripts:
            skipped += 1
            continue

        mel_path = mel_dir / f"{utt_id}.mel.npy"
        wav_path_out = wav_out_dir / f"{utt_id}.wav.npy"
        if mel_path.exists() and wav_path_out.exists():
            try:
                mel = np.load(mel_path)
                if mel.shape[0] != n_mel_channels:
                    raise ValueError("mel channel mismatch")
                text = transcripts[utt_id]
                phoneme_ids = text_to_sequence(text)
                items.append({
                    "utt_id": utt_id,
                    "mel_path": str(mel_path),
                    "wav_path": str(wav_path_out),
                    "text": text,
                    "phoneme_ids": phoneme_ids,
                    "mel_frames": mel.shape[1],
                })
                skipped += 1
                if (i + 1) % 200 == 0:
                    print(f"  {i+1}/{total} (already done: {skipped})")
                continue
            except Exception:
                pass  # corrupt file -> reprocess below

        text = transcripts[utt_id]
        phoneme_ids = text_to_sequence(text)

        try:
            audio, sr = sf.read(str(wav_path))
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
        except Exception as e:
            skipped += 1
            continue

        mel_fn = (mel_spectrogram_bigvgan if mel_style == "bigvgan"
                  else mel_spectrogram)
        mel = mel_fn(
            audio.astype(np.float32),
            n_fft=filter_length,
            num_mels=n_mel_channels,
            sampling_rate=sample_rate,
            hop_size=hop_length,
            win_size=win_length,
            fmin=mel_fmin,
            fmax=mel_fmax,
        )

        np.save(mel_path, mel)

        # Also save normalized audio
        np.save(wav_path_out, audio.astype(np.float32))

        items.append({
            "utt_id": utt_id,
            "mel_path": str(mel_path),
            "wav_path": str(wav_path_out),
            "text": text,
            "phoneme_ids": phoneme_ids,
            "mel_frames": mel.shape[1],
        })

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{total} (skipped: {skipped})")

    print(f"  Done: {len(items)} processed, {skipped} skipped")
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aishell_dir", required=True, help="AiShell wav directory")
    parser.add_argument("--transcript", default="", help="Transcript file path")
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--config", default="config_zh.json")
    parser.add_argument("--val_split", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    with open(args.config) as f:
        config = json.load(f)

    aishell_dir = Path(args.aishell_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find transcript
    if args.transcript:
        transcript_path = Path(args.transcript)
    else:
        candidates = [
            aishell_dir.parent / "transcript" / "aishell_transcript_v0.8.txt",
            Path("data/aishell/data_aishell/transcript/aishell_transcript_v0.8.txt"),
        ]
        transcript_path = None
        for c in candidates:
            if c.exists():
                transcript_path = c
                break

    if not transcript_path or not transcript_path.exists():
        print("ERROR: Transcript file not found. Use --transcript to specify.")
        sys.exit(1)

    print(f"Loading transcript: {transcript_path}")
    transcripts = {}
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1]
    print(f"  {len(transcripts)} entries loaded")

    # Handle train/ subdirectory
    train_dir = aishell_dir / "train"
    search_dir = train_dir if train_dir.is_dir() else aishell_dir

    speaker_dirs = sorted(
        d for d in search_dir.iterdir()
        if d.is_dir() and (d.name.startswith("BAC009S") or d.name.startswith("S"))
    )

    if not speaker_dirs:
        print(f"ERROR: No speaker dirs in {search_dir}")
        sys.exit(1)

    print(f"Found {len(speaker_dirs)} speaker directories")

    all_items = []
    for spk_dir in speaker_dirs:
        print(f"\nProcessing {spk_dir.name}...")
        items = process_speaker(spk_dir, transcripts, config, output_dir)
        all_items.extend(items)

    print(f"\nTotal items: {len(all_items)}")

    random.shuffle(all_items)
    val_size = max(1, int(len(all_items) * args.val_split))
    val_items = all_items[:val_size]
    train_items = all_items[val_size:]

    filelist_dir = Path("filelists")
    filelist_dir.mkdir(exist_ok=True)

    with open(filelist_dir / "train.txt", "w", encoding="utf-8") as f:
        for item in train_items:
            ph_str = " ".join(str(x) for x in item["phoneme_ids"])
            f.write(f"{item['wav_path']}|{item['mel_path']}|{ph_str}|{item['text']}\n")

    with open(filelist_dir / "val.txt", "w", encoding="utf-8") as f:
        for item in val_items:
            ph_str = " ".join(str(x) for x in item["phoneme_ids"])
            f.write(f"{item['wav_path']}|{item['mel_path']}|{ph_str}|{item['text']}\n")

    print(f"\nTrain: {len(train_items)}  Val: {len(val_items)}")
    print(f"Filelists: filelists/train.txt, filelists/val.txt")


if __name__ == "__main__":
    main()
