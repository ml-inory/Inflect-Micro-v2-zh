"""Synthesize Chinese speech with trained Inflect-Micro checkpoint."""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'runtime'))

import torch
import numpy as np
import soundfile as sf

from cn_frontend import text_to_sequence


def load_model_for_inference(config, checkpoint_path, device):
    from runtime import models as runtime_models

    model_kwargs = config["model"].copy()
    model_kwargs["inference_only"] = True
    spec_segment_size = config["train"]["segment_size"] // config["data"]["hop_length"]

    model = runtime_models.SynthesizerTrn(
        n_vocab=config.get("symbols_count", 256),
        spec_channels=config["data"]["n_mel_channels"],
        segment_size=spec_segment_size,
        **model_kwargs,
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        ckpt = ckpt["model"]

    # Filter out training-only keys (enc_q, etc.)
    model_dict = model.state_dict()
    filtered = {}
    for k, v in ckpt.items():
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered[k] = v
    model_dict.update(filtered)
    model.load_state_dict(model_dict, strict=False)

    model.eval()
    return model


def synthesize(model, text, config, device, noise_scale=0.667, length_scale=1.0):
    data_cfg = config["data"]

    # Convert text to phoneme sequence with interspersed blanks
    phoneme_ids = text_to_sequence(text)
    blank_id = 0
    # Intersperse blanks
    tokens = [blank_id]
    for pid in phoneme_ids:
        tokens.append(pid)
        tokens.append(blank_id)

    x = torch.LongTensor(tokens).unsqueeze(0).to(device)
    x_lengths = torch.LongTensor([x.size(1)]).to(device)

    with torch.no_grad():
        audio, attn, y_mask, _ = model.infer(
            x, x_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=0.8,
        )

    if getattr(model, "mel_head", False):
        from vocoder_utils import load_bigvgan
        vocoder = load_bigvgan("bigvgan_base", device)
        audio = vocoder(audio).squeeze().cpu().numpy()
    else:
        audio = audio.squeeze().cpu().numpy()
    audio = audio / (abs(audio).max() + 1e-8) * 0.95
    return audio, data_cfg["sampling_rate"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_zh.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", default="output.wav")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--noise_scale", type=float, default=0.667)
    parser.add_argument("--length_scale", type=float, default=1.0)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)

    with open(args.config) as f:
        config = json.load(f)

    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model_for_inference(config, args.checkpoint, device)
    print(f"Model loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    print(f"Text: {args.text}")
    audio, sr = synthesize(model, args.text, config, device,
                           noise_scale=args.noise_scale,
                           length_scale=args.length_scale)

    sf.write(args.output, audio, sr)
    duration = len(audio) / sr
    print(f"Saved: {args.output} ({duration:.1f}s, {sr}Hz)")
    print(f"Done!")


if __name__ == "__main__":
    main()
