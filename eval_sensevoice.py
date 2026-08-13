"""Auto-evaluate TTS checkpoints using FunASR SenseVoice."""

import os, sys, json, time, re, argparse, subprocess, tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'runtime'))

import torch

TEST_SENTENCES = [
    "你好世界，今天天气真不错，适合出去散步。",
    "机器服务员的生产厂家介绍说这款产品很好用。",
    "从八月九日十九时到八月十二日上午十时。",
    "中国人民银行决定下调存款准备金率。",
    "人工智能技术正在改变我们的生活方式。",
    "今天中午我想吃一碗牛肉面。",
    "北京是中国的首都，有着悠久的历史文化。",
    "请问最近的医院在哪里。",
]

_asr_model = None

def get_asr_model():
    global _asr_model
    if _asr_model is None:
        from funasr import AutoModel
        _asr_model = AutoModel(
            model="iic/SenseVoiceSmall",
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
            device="cuda:0",
            disable_update=True,
        )
    return _asr_model


def clean_text(text):
    """Remove SenseVoice tags and special tokens."""
    text = re.sub(r'<\|\w+\|>', '', text)
    text = re.sub(r'<\|withitn\|>', '', text)
    return text.strip()


def transcribe(audio_path):
    model = get_asr_model()
    try:
        result = model.generate(input=audio_path, language="zh", use_itn=True, batch_size_s=60)
        if result and len(result) > 0:
            return clean_text(result[0].get("text", ""))
    except Exception as e:
        print(f"    ASR error: {e}")
    return ""


def char_error_rate(ref, hyp):
    import Levenshtein
    if not ref or not hyp:
        return 1.0
    ref_chars = [c for c in ref if '\u4e00' <= c <= '\u9fff' or '\u3400' <= c <= '\u4dbf']
    hyp_chars = [c for c in hyp if '\u4e00' <= c <= '\u9fff' or '\u3400' <= c <= '\u4dbf']
    if not ref_chars:
        return 1.0
    dist = Levenshtein.distance("".join(ref_chars), "".join(hyp_chars))
    return dist / len(ref_chars)


def evaluate(checkpoint_path, config_path, device):
    results = []
    for text in TEST_SENTENCES:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        cmd = [sys.executable, "synthesize.py", "--config", config_path,
               "--checkpoint", checkpoint_path, "--text", text,
               "--output", tmp, "--device", "cuda", "--noise_scale", "0.667"]
        try:
            subprocess.run(cmd, capture_output=True, timeout=60, check=True)
        except:
            try: os.unlink(tmp)
            except: pass
            continue

        recognized = transcribe(tmp)
        cer = char_error_rate(text, recognized)
        ref_short = text[:20]
        hyp_short = recognized[:25] if recognized else "(empty)"
        print(f"  CER={cer:.3f} | {ref_short}... -> {hyp_short}")
        results.append({"reference": text, "hypothesis": recognized, "cer": cer})
        try: os.unlink(tmp)
        except: pass

    avg = sum(r["cer"] for r in results) / len(results) if results else 1.0
    return avg, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_zh.json")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--target_cer", type=float, default=0.3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--interval", type=int, default=300)
    parser.add_argument("--results_file", default="eval_results.jsonl")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    print("Loading ASR model (GPU1)...")
    get_asr_model()
    print("Ready! Waiting for checkpoints...")

    last_mtime = 0
    count = 0

    while True:
        best_ckpt = Path(args.checkpoint_dir) / "checkpoint_best.pt"
        if not best_ckpt.exists():
            time.sleep(args.interval)
            continue

        mtime = best_ckpt.stat().st_mtime
        if mtime <= last_mtime and count > 0:
            time.sleep(args.interval)
            continue

        count += 1
        print(f"\n{'='*60}")
        print(f"Eval #{count}  {time.strftime('%H:%M:%S')}")
        avg_cer, results = evaluate(str(best_ckpt), args.config, args.device)
        last_mtime = time.time()

        print(f">>> Average CER: {avg_cer:.4f}  (target: {args.target_cer})")

        with open(args.results_file, "a") as f:
            f.write(json.dumps({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "eval_num": count, "avg_cer": avg_cer, "details": results
            }, ensure_ascii=False) + "\n")

        if avg_cer <= args.target_cer:
            print(f"\n🎉 Target CER {args.target_cer} reached!")
            break

        print(f"Next check in {args.interval}s...")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
