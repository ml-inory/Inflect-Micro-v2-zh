"""Export the mel-head acoustic model (text -> 100-band log-mel) to ONNX.

Static shapes for AX deployment: max_text tokens -> max_mel frames.
Randomness (duration noise, z noise) is passed in as explicit inputs.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime"))

import commons


class AcousticExportWrapper(torch.nn.Module):
    def __init__(self, model, max_text=128, max_mel=2048,
                 noise_scale=0.3, length_scale=1.0, noise_scale_w=0.8):
        super().__init__()
        self.model = model
        self.max_text = max_text
        self.max_mel = max_mel
        self.noise_scale = noise_scale
        self.length_scale = length_scale
        self.noise_scale_w = noise_scale_w

    def forward(self, x, x_lengths, noise_z, noise_w=None):
        m = self.model
        x_emb, m_p, logs_p, x_mask = m.enc_p(x, x_lengths)
        if m.use_sdp:
            logw = m.dp(x_emb, x_mask, reverse=True,
                        noise_scale=self.noise_scale_w, noise=noise_w)
        else:
            logw = m.dp(x_emb, x_mask)
        w = torch.exp(logw) * x_mask * self.length_scale
        w_ceil = torch.ceil(w)
        max_mel = noise_z.shape[2]
        y_lengths = torch.clamp(torch.sum(w_ceil, [1, 2]), min=1.0,
                                max=float(max_mel)).long()
        y_mask = commons.sequence_mask(y_lengths, max_mel).unsqueeze(1).to(x_mask.dtype)
        attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
        attn = commons.generate_path(w_ceil, attn_mask)
        m_p_e = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_e = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)
        z_p = m_p_e + (noise_z * y_mask) * torch.exp(logs_p_e) * self.noise_scale
        z = m.flow(z_p, y_mask, reverse=True)
        mel = m.dec(z * y_mask)
        return mel, y_lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_zh_bigvgan.json")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="export/acoustic.onnx")
    parser.add_argument("--max_text", type=int, default=256)
    parser.add_argument("--max_mel", type=int, default=2048)
    parser.add_argument("--noise_scale", type=float, default=0.3)
    parser.add_argument("--length_scale", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    from runtime import models as runtime_models
    model_kwargs = config["model"].copy()
    model_kwargs["inference_only"] = True
    spec_seg = config["train"]["segment_size"] // config["data"]["hop_length"]
    model = runtime_models.SynthesizerTrn(
        n_vocab=config.get("symbols_count", 256),
        spec_channels=config["data"]["n_mel_channels"],
        segment_size=spec_seg,
        **model_kwargs,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model_dict = model.state_dict()
    filtered = {k: v for k, v in ckpt.items()
                if k in model_dict and v.shape == model_dict[k].shape}
    model.load_state_dict(filtered, strict=False)
    model.eval()

    wrapper = AcousticExportWrapper(
        model, max_text=args.max_text, max_mel=args.max_mel,
        noise_scale=args.noise_scale, length_scale=args.length_scale)
    wrapper.eval()

    x = torch.zeros(1, args.max_text, dtype=torch.long)
    x[0, :5] = torch.tensor([1, 2, 3, 4, 5])
    x_lengths = torch.tensor([5], dtype=torch.long)
    noise_w = torch.zeros(1, 2, args.max_text)
    noise_z = torch.zeros(1, model.inter_channels, args.max_mel)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    if model.use_sdp:
        inputs = (x, x_lengths, noise_w, noise_z)
        input_names = ["x", "x_lengths", "noise_w", "noise_z"]
    else:
        inputs = (x, x_lengths, noise_z)
        input_names = ["x", "x_lengths", "noise_z"]
    torch.onnx.export(
        wrapper, inputs, args.output,
        input_names=input_names,
        output_names=["mel", "y_lengths"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"exported: {args.output}")
    print(f"inputs: {input_names}")
    print(f"  x[1,{args.max_text}] x_lengths[1] "
          f"noise_z[1,{model.inter_channels},{args.max_mel}]")
    print(f"output: mel[1,{config['data']['n_mel_channels']},{args.max_mel}], y_lengths[1]")

    # sanity check against PyTorch forward
    with torch.no_grad():
        mel_pt, yl_pt = wrapper(x, x_lengths, noise_z)
    print(f"PT output: {tuple(mel_pt.shape)} min={mel_pt.min():.2f} max={mel_pt.max():.2f}")

    # onnxruntime check
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.output, so, providers=["CPUExecutionProvider"])
    feed = {
        "x": x.numpy(), "x_lengths": x_lengths.numpy(),
        "noise_z": noise_z.numpy(),
    }
    if model.use_sdp:
        feed["noise_w"] = noise_w.numpy()
    ort_out, ort_yl = sess.run(None, feed)
    diff = np.abs(ort_out - mel_pt.numpy()).max()
    print(f"ORT vs PT max diff: {diff:.6f}")
    print(f"y_lengths: PT={yl_pt.item()} ORT={ort_yl[0]}")


if __name__ == "__main__":
    main()
