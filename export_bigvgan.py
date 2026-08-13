"""Export pretrained BigVGAN base (100-band mel -> 24kHz waveform) to ONNX."""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vocoder_utils import load_bigvgan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocoder", default="bigvgan_base",
                        choices=["bigvgan_base", "bigvgan_v2"])
    parser.add_argument("--output", default="export/bigvgan_base.onnx")
    parser.add_argument("--max_frames", type=int, default=2048)
    parser.add_argument("--static", action="store_true",
                        help="Export with fixed input shape (for AX compile)")
    args = parser.parse_args()

    model = load_bigvgan(args.vocoder, "cpu")
    model.eval()

    mel = torch.zeros(1, model.h.num_mels, args.max_frames)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    export_kwargs = dict(
        input_names=["mel"],
        output_names=["wav"],
        opset_version=17,
        do_constant_folding=True,
    )
    if not args.static:
        export_kwargs["dynamic_axes"] = {
            "mel": {2: "frames"}, "wav": {2: "samples"}}
    torch.onnx.export(model, mel, args.output, **export_kwargs)
    print(f"exported: {args.output}")
    print(f"input: mel[1,{model.h.num_mels},{args.max_frames}] "
          f"-> output: wav[1,1,{args.max_frames * model.h.hop_size}]")

    with torch.no_grad():
        wav_pt = model(mel)
    import onnxruntime as ort
    sess = ort.InferenceSession(args.output, providers=["CPUExecutionProvider"])
    wav_ort = sess.run(None, {"mel": mel.numpy()})[0]
    diff = np.abs(wav_ort - wav_pt.numpy()).max()
    print(f"ORT vs PT max diff: {diff:.6f}")


if __name__ == "__main__":
    main()
