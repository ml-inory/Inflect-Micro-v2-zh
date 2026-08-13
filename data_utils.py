"""Data loading utilities for Inflect-Micro Chinese TTS."""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset


class TextAudioDataset(Dataset):
    def __init__(self, filelist_path, config, add_blank=True):
        self.add_blank = add_blank
        self.segment_size = config["train"]["segment_size"]
        self.hop_length = config["data"]["hop_length"]
        self.sampling_rate = config["data"]["sampling_rate"]

        self.items = []
        with open(filelist_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) >= 4:
                    self.items.append({
                        "wav_path": parts[0],
                        "mel_path": parts[1],
                        "phonemes": parts[2],
                        "text": parts[3],
                    })

        print(f"Loaded {len(self.items)} items from {filelist_path}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        audio = np.load(item["wav_path"])
        mel = np.load(item["mel_path"])

        phoneme_str = item["phonemes"]
        if phoneme_str:
            phoneme_ids = [int(x) for x in phoneme_str.split()]
        else:
            phoneme_ids = []

        if self.add_blank and len(phoneme_ids) > 0:
            text_norm = self._intersperse_blank(phoneme_ids)
        else:
            text_norm = phoneme_ids

        text_norm = torch.LongTensor(text_norm)
        mel = torch.FloatTensor(mel)
        audio = torch.FloatTensor(audio)

        return text_norm, mel, audio, item["text"]

    def _intersperse_blank(self, tokens, blank_id=0):
        result = [blank_id]
        for t in tokens:
            result.append(t)
            result.append(blank_id)
        return result


class TextAudioCollate:
    def __call__(self, batch):
        batch = sorted(batch, key=lambda x: x[0].size(0), reverse=True)

        text_lengths = torch.LongTensor([x[0].size(0) for x in batch])
        max_text_len = text_lengths.max().item()

        mel_lengths = torch.LongTensor([x[1].size(1) for x in batch])
        max_mel_len = mel_lengths.max().item()

        audio_lengths = torch.LongTensor([x[2].size(0) for x in batch])
        max_audio_len = audio_lengths.max().item()

        text_padded = torch.zeros(len(batch), max_text_len, dtype=torch.long)
        n_mel = batch[0][1].size(0) if batch else 80
        mel_padded = torch.zeros(len(batch), n_mel, max_mel_len)
        audio_padded = torch.zeros(len(batch), max_audio_len)
        texts = []

        for i, (text, mel, audio, raw_text) in enumerate(batch):
            text_padded[i, :text.size(0)] = text
            mel_padded[i, :, :mel.size(1)] = mel
            audio_padded[i, :audio.size(0)] = audio
            texts.append(raw_text)

        return {
            "text": text_padded,
            "text_lengths": text_lengths,
            "mel": mel_padded,
            "mel_lengths": mel_lengths,
            "audio": audio_padded,
            "audio_lengths": audio_lengths,
            "raw_text": texts,
        }
