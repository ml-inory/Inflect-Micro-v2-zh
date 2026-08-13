"""Train Inflect-Micro Chinese TTS on AiShell-1.
Follows official Inflect-Micro v2 FINETUNING.md conservative warm-start sequence.
Phase 1/2: Supports decoder freeze/unfreeze, periodic demo synthesis.
"""

import os
import sys
import json
import time
import math
import argparse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'runtime'))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import soundfile as sf

from losses import (
    feature_loss, discriminator_loss, generator_loss, kl_loss,
    multi_resolution_stft_loss,
)
from discriminators import MultiPeriodDiscriminator, MultiScaleDiscriminator
import commons
from cn_frontend import text_to_sequence


DEMO_TEXT = "希望在海外的中国市场寻求并购目标"


def freeze_decoder_params(model):
    frozen = []
    for name, param in model.named_parameters():
        if name.startswith("dec."):
            param.requires_grad = False
            frozen.append(name)
    print(f"Frozen {len(frozen)} decoder parameters")
    return frozen


def freeze_flow_params(model):
    """Freeze the flow (coupling block) so the prior target is fixed."""
    frozen = []
    for name, param in model.named_parameters():
        if name.startswith("flow."):
            param.requires_grad = False
            frozen.append(name)
    print(f"Frozen {len(frozen)} flow parameters")
    return frozen


def freeze_acoustic_params(model):
    """Freeze the acoustic side (enc_q + flow + decoder); keep text side trainable."""
    frozen = []
    for name, param in model.named_parameters():
        if name.startswith(("enc_q.", "flow.", "dec.")):
            param.requires_grad = False
            frozen.append(name)
    print(f"Frozen {len(frozen)} acoustic params (enc_q+flow+dec)")
    return frozen


def unfreeze_decoder_params(model):
    count = 0
    for name, param in model.named_parameters():
        if name.startswith("dec.") and not param.requires_grad:
            param.requires_grad = True
            count += 1
    print(f"Unfrozen {count} decoder parameters")


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def load_model_with_new_enc_q(config, checkpoint_path, device):
    from runtime import models as runtime_models

    model_kwargs = config["model"].copy()
    model_kwargs["inference_only"] = False
    spec_segment_size = config["train"]["segment_size"] // config["data"]["hop_length"]

    model = runtime_models.SynthesizerTrn(
        n_vocab=config.get("symbols_count", 256),
        spec_channels=config["data"]["n_mel_channels"],
        segment_size=spec_segment_size,
        **model_kwargs,
    ).to(device)

    if not checkpoint_path or checkpoint_path in ("none", "random", "scratch"):
        print("Random initialization (from scratch)")
        return model

    ckpt = torch.load(checkpoint_path, map_location=device)
    if "model" in ckpt:
        ckpt = ckpt["model"]

    model_dict = model.state_dict()
    filtered_ckpt = {}
    skipped = []
    for k, v in ckpt.items():
        if k in model_dict and v.shape == model_dict[k].shape:
            filtered_ckpt[k] = v
        else:
            skipped.append(k)

    model_dict.update(filtered_ckpt)
    model.load_state_dict(model_dict, strict=False)

    if skipped:
        print(f"Freshly initialized (not in checkpoint): {len(skipped)} params")
        for s in skipped[:5]:
            print(f"  {s}")

    return model


def save_checkpoint(model, mpd, msd, optimizer_g, optimizer_d, scaler,
                    epoch, step, best_loss, output_dir, tag=""):
    ckpt = {
        "model": model.state_dict(),
        "mpd": mpd.state_dict(),
        "msd": msd.state_dict(),
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),
        "scaler": scaler.state_dict() if scaler else None,
        "epoch": epoch,
        "step": step,
        "best_loss": best_loss,
    }
    path = os.path.join(output_dir, f"checkpoint_{tag}.pt")
    torch.save(ckpt, path)
    print(f"Checkpoint saved: {path}")


def save_inference_checkpoint(model, output_dir, step):
    ckpt = {"model": model.state_dict()}
    path = os.path.join(output_dir, f"inference_step_{step}.pt")
    torch.save(ckpt, path)
    print(f"Inference checkpoint saved: {path}")


def synthesize_demo(model, text, config, device, output_dir, epoch):
    """Generate demo audio from fixed text using current model weights."""
    data_cfg = config["data"]
    is_mel_head = getattr(model, "mel_head", False)

    phoneme_ids = text_to_sequence(text)
    blank_id = 0
    tokens = [blank_id]
    for pid in phoneme_ids:
        tokens.append(pid)
        tokens.append(blank_id)

    x = torch.LongTensor(tokens).unsqueeze(0).to(device)
    x_lengths = torch.LongTensor([x.size(1)]).to(device)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        try:
            audio, attn, y_mask, _ = model.infer(
                x, x_lengths, noise_scale=0.667, length_scale=1.0, noise_scale_w=0.8,
            )
            if is_mel_head:
                from vocoder_utils import load_bigvgan
                vocoder = load_bigvgan("bigvgan_base", device)
                audio = vocoder(audio).squeeze().cpu().numpy()
            else:
                audio = audio.squeeze().cpu().numpy()
            audio = audio / (abs(audio).max() + 1e-8) * 0.95

            path = os.path.join(output_dir, f"demo_epoch_{epoch}.wav")
            sf.write(path, audio, data_cfg["sampling_rate"])
            dur = len(audio) / data_cfg["sampling_rate"]
            print(f"  >>> Demo saved: {path} ({dur:.1f}s)")
        except Exception as e:
            print(f"  >>> Demo synthesis failed: {e}")
    if was_training:
        model.train()
    return


def train_epoch(model, mpd, msd, train_loader, val_loader,
                optimizer_g, optimizer_d, scheduler_g, scheduler_d,
                scaler, config, device, writer, global_step, best_loss,
                output_dir, epoch):
    loss_cfg = config["loss"]
    train_cfg = config["train"]
    data_cfg = config["data"]
    spec_seg = train_cfg["segment_size"] // data_cfg["hop_length"]

    model.train()
    mpd.train()
    msd.train()

    train_losses = {
        "loss_gen": 0, "loss_mel": 0, "loss_kl": 0,
        "loss_dur": 0, "loss_fm": 0, "loss_adv_gen": 0,
        "loss_disc": 0,
    }

    is_mel_head = getattr(model, "mel_head", False)
    use_gan = (loss_cfg.get("adv_lambda", 0) > 0
               or loss_cfg.get("fm_lambda", 0) > 0)
    vocoder = None
    if is_mel_head and use_gan:
        from vocoder_utils import load_bigvgan
        vocoder = load_bigvgan("bigvgan_base", device)
        vocoder.eval()
        for p in vocoder.parameters():
            p.requires_grad = False
        print("Vocoder-aware GAN enabled (frozen BigVGAN)")
    start_time = time.time()

    for batch_idx, batch in enumerate(train_loader):
        x = batch["text"].to(device)
        x_lengths = batch["text_lengths"].to(device)
        mel = batch["mel"].to(device)
        mel_lengths = batch["mel_lengths"].to(device)
        audio = batch["audio"].to(device)
        audio_lengths = batch["audio_lengths"].to(device)

        y_hat_wav, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
            model(x, x_lengths, mel, mel_lengths)

        if is_mel_head:
            y_hat_mel = y_hat_wav  # [B, n_mels, seg_frames]
            y_mel = commons.slice_segments(mel, ids_slice, y_hat_mel.size(2))
            silence_w = loss_cfg.get("silence_weight", 0.0)
            if silence_w > 0:
                # 目标静音帧（max bin < -9）加权，让模型学会输出真静音
                sil = (y_mel.max(dim=1, keepdim=True).values < -9.0).float()
                w = 1.0 + sil * silence_w
                loss_mel = (torch.abs(y_hat_mel - y_mel) * w).mean() * loss_cfg["mel_lambda"]
            else:
                loss_mel = F.l1_loss(y_hat_mel, y_mel) * loss_cfg["mel_lambda"]
            if vocoder is not None:
                # render waveform via frozen BigVGAN for adversarial training
                with torch.no_grad():
                    pass
                y_hat_wav = vocoder(y_hat_mel)
                ids_slice_wav = ids_slice * data_cfg["hop_length"]
                y_wav = commons.slice_segments(
                    audio.unsqueeze(1), ids_slice_wav, train_cfg["segment_size"])
            else:
                y_wav = None
        else:
            y_hat_mel = commons.mel_spectrogram_torch(
                y_hat_wav.squeeze(1),
                data_cfg["filter_length"],
                data_cfg["n_mel_channels"],
                data_cfg["sampling_rate"],
                data_cfg["hop_length"],
                data_cfg["win_length"],
                data_cfg["mel_fmin"],
                data_cfg["mel_fmax"],
            )
            y_mel = commons.slice_segments(mel, ids_slice, y_hat_mel.size(2))
            loss_mel = F.l1_loss(y_hat_mel, y_mel) * loss_cfg["mel_lambda"]
            ids_slice_wav = ids_slice * data_cfg["hop_length"]
            y_wav = commons.slice_segments(
                audio.unsqueeze(1), ids_slice_wav, train_cfg["segment_size"]
            )

        loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, y_mask) * loss_cfg["kl_lambda"]
        loss_dur = l_length.mean() * loss_cfg["dur_lambda"]

        if use_gan and y_wav is not None:
            y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y_wav, y_hat_wav.detach())
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y_wav, y_hat_wav.detach())
            loss_disc_f, _, _ = discriminator_loss(y_df_hat_r, y_df_hat_g)
            loss_disc_s, _, _ = discriminator_loss(y_ds_hat_r, y_ds_hat_g)
            loss_disc = loss_disc_f + loss_disc_s

            optimizer_d.zero_grad()
            if scaler:
                scaler.scale(loss_disc).backward()
                scaler.unscale_(optimizer_d)
                torch.nn.utils.clip_grad_norm_(mpd.parameters(), 10.0)
                torch.nn.utils.clip_grad_norm_(msd.parameters(), 10.0)
                scaler.step(optimizer_d)
                scaler.update()
            else:
                loss_disc.backward()
                torch.nn.utils.clip_grad_norm_(mpd.parameters(), 10.0)
                torch.nn.utils.clip_grad_norm_(msd.parameters(), 10.0)
                optimizer_d.step()
        else:
            loss_disc = torch.tensor(0.0, device=device)

        if use_gan and y_wav is not None:
            y_df_hat_r, y_df_hat_g, fmap_f_r, fmap_f_g = mpd(y_wav, y_hat_wav)
            y_ds_hat_r, y_ds_hat_g, fmap_s_r, fmap_s_g = msd(y_wav, y_hat_wav)

            loss_fm_f = feature_loss(fmap_f_r, fmap_f_g)
            loss_fm_s = feature_loss(fmap_s_r, fmap_s_g)
            loss_fm = (loss_fm_f + loss_fm_s) * loss_cfg.get("fm_lambda", 2.0)

            loss_adv_gen_f, _ = generator_loss(y_df_hat_g)
            loss_adv_gen_s, _ = generator_loss(y_ds_hat_g)
            loss_adv_gen = (loss_adv_gen_f + loss_adv_gen_s) * loss_cfg.get("adv_lambda", 1.0)
        else:
            loss_fm = torch.tensor(0.0, device=device)
            loss_adv_gen = torch.tensor(0.0, device=device)

        stft_lambda = loss_cfg.get("stft_lambda", 0.0)
        if stft_lambda > 0 and y_wav is not None:
            loss_stft = multi_resolution_stft_loss(y_hat_wav, y_wav) * stft_lambda
        else:
            loss_stft = torch.tensor(0.0, device=device)

        loss_gen = loss_mel + loss_kl + loss_dur + loss_fm + loss_adv_gen + loss_stft

        optimizer_g.zero_grad()
        if scaler:
            scaler.scale(loss_gen).backward()
            scaler.unscale_(optimizer_g)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer_g)
            scaler.update()
        else:
            loss_gen.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer_g.step()

        train_losses["loss_gen"] += loss_gen.item()
        train_losses["loss_mel"] += loss_mel.item()
        train_losses["loss_kl"] += loss_kl.item()
        train_losses["loss_dur"] += loss_dur.item()
        train_losses["loss_fm"] += loss_fm.item()
        train_losses["loss_adv_gen"] += loss_adv_gen.item()
        train_losses["loss_disc"] += loss_disc.item()

        if global_step % train_cfg["log_interval"] == 0:
            elapsed = time.time() - start_time
            n = train_cfg["log_interval"]
            print(
                f"Step {global_step:6d} | "
                f"G:{loss_gen.item():7.2f} "
                f"Mel:{loss_mel.item():7.2f} "
                f"KL:{loss_kl.item():5.2f} "
                f"Dur:{loss_dur.item():5.2f} "
                f"FM:{loss_fm.item():5.2f} "
                f"Adv:{loss_adv_gen.item():5.2f} "
                f"D:{loss_disc.item():7.2f} | "
                f"{elapsed:.1f}s"
            )
            start_time = time.time()

            writer.add_scalar("train/loss_gen", loss_gen.item(), global_step)
            writer.add_scalar("train/loss_mel", loss_mel.item(), global_step)
            writer.add_scalar("train/loss_kl", loss_kl.item(), global_step)
            writer.add_scalar("train/loss_dur", loss_dur.item(), global_step)
            writer.add_scalar("train/loss_fm", loss_fm.item(), global_step)
            writer.add_scalar("train/loss_adv_gen", loss_adv_gen.item(), global_step)
            writer.add_scalar("train/loss_disc", loss_disc.item(), global_step)
            writer.add_scalar("lr/generator", optimizer_g.param_groups[0]["lr"], global_step)

        global_step += 1

        if global_step % train_cfg["eval_interval"] == 0:
            val_loss = validate(model, val_loader, config, device)
            writer.add_scalar("val/loss", val_loss, global_step)
            print(f"  >>> Validation loss: {val_loss:.4f}")

            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(
                    model, mpd, msd, optimizer_g, optimizer_d, scaler,
                    epoch, global_step, best_loss, output_dir, "best"
                )

        if global_step % train_cfg["save_interval"] == 0:
            save_checkpoint(
                model, mpd, msd, optimizer_g, optimizer_d, scaler,
                epoch, global_step, best_loss, output_dir, "latest"
            )
            save_inference_checkpoint(model, output_dir, "latest")

    return global_step, best_loss


def validate(model, val_loader, config, device):
    data_cfg = config["data"]
    is_mel_head = getattr(model, "mel_head", False)
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            x = batch["text"].to(device)
            x_lengths = batch["text_lengths"].to(device)
            mel = batch["mel"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)

            y_hat_wav, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
                model(x, x_lengths, mel, mel_lengths)

            if is_mel_head:
                y_hat_mel = y_hat_wav
                y_mel = commons.slice_segments(mel, ids_slice, y_hat_mel.size(2))
                silence_w = config["loss"].get("silence_weight", 0.0)
                if silence_w > 0:
                    sil = (y_mel.max(dim=1, keepdim=True).values < -9.0).float()
                    w = 1.0 + sil * silence_w
                    loss_mel = (torch.abs(y_hat_mel - y_mel) * w).mean()
                else:
                    loss_mel = F.l1_loss(y_hat_mel, y_mel)
            else:
                y_hat_mel = commons.mel_spectrogram_torch(
                    y_hat_wav.squeeze(1),
                    data_cfg["filter_length"],
                    data_cfg["n_mel_channels"],
                    data_cfg["sampling_rate"],
                    data_cfg["hop_length"],
                    data_cfg["win_length"],
                    data_cfg["mel_fmin"],
                    data_cfg["mel_fmax"],
                )
                y_mel = commons.slice_segments(mel, ids_slice, y_hat_mel.size(2))
                loss_mel = F.l1_loss(y_hat_mel, y_mel)
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
            loss_dur_val = l_length.mean()
            total_loss += (loss_mel + loss_kl + loss_dur_val).item()
            num_batches += 1

    model.train()
    return total_loss / max(1, num_batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_zh_phase1.json")
    parser.add_argument("--checkpoint", default="model.pth")
    parser.add_argument("--output_dir", default="checkpoints_phase1")
    parser.add_argument("--resume", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--demo_interval", type=int, default=100,
                        help="Generate demo audio every N epochs (0=disable)")
    parser.add_argument("--epochs", type=int, default=0,
                        help="Override config train.epochs (e.g. resume-and-run-N more)")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader worker processes")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    if args.epochs > 0:
        config["train"]["epochs"] = args.epochs
        print(f"Overriding epochs -> {args.epochs}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"

    device = torch.device(args.device)
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "logs"))

    from data_utils import TextAudioDataset, TextAudioCollate

    train_dataset = TextAudioDataset(
        config["data"]["training_files"], config, add_blank=config["data"]["add_blank"]
    )
    val_dataset = TextAudioDataset(
        config["data"]["validation_files"], config, add_blank=config["data"]["add_blank"]
    )

    collate_fn = TextAudioCollate()
    train_loader = DataLoader(
        train_dataset, batch_size=config["train"]["batch_size"],
        shuffle=True, collate_fn=collate_fn,
        num_workers=args.num_workers, pin_memory=(args.device == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["train"]["batch_size"],
        shuffle=False, collate_fn=collate_fn,
        num_workers=args.num_workers, pin_memory=(args.device == "cuda"),
    )

    model = load_model_with_new_enc_q(config, args.checkpoint, device)

    if config.get("freeze_decoder", False):
        freeze_decoder_params(model)

    if config.get("freeze_flow", False):
        freeze_flow_params(model)

    if config.get("freeze_acoustic", False):
        freeze_acoustic_params(model)

    trainable, total = count_trainable_params(model)
    print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    train_cfg = config["train"]

    gen_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_g = torch.optim.AdamW(
        gen_params,
        lr=train_cfg["learning_rate"],
        betas=train_cfg["betas"],
        eps=train_cfg["eps"],
    )
    optimizer_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=train_cfg["learning_rate"],
        betas=train_cfg["betas"],
        eps=train_cfg["eps"],
    )

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optimizer_g, gamma=train_cfg["lr_decay"]
    )
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
        optimizer_d, gamma=train_cfg["lr_decay"]
    )

    scaler = torch.amp.GradScaler("cuda") if train_cfg.get("fp16_run", False) and args.device == "cuda" else None

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model_dict = model.state_dict()
        filtered = {k: v for k, v in ckpt["model"].items()
                    if k in model_dict and v.shape == model_dict[k].shape}
        skipped = len(ckpt["model"]) - len(filtered)
        model.load_state_dict(filtered, strict=False)
        if skipped:
            print(f"  Skipped {skipped} checkpoint keys (architecture change)")
        try:
            mpd.load_state_dict(ckpt["mpd"])
            msd.load_state_dict(ckpt["msd"])
            optimizer_g.load_state_dict(ckpt["optimizer_g"])
            optimizer_d.load_state_dict(ckpt["optimizer_d"])
        except Exception as e:
            print(f"  (optimizer/discriminator state not resumed: {e})")
        if "scaler" in ckpt and ckpt["scaler"] and scaler:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt.get("epoch", -1) + 1
        global_step = ckpt.get("step", 0)
        best_loss = ckpt.get("best_loss", float("inf"))

    frozen_str = "(decoder FROZEN)" if config.get("freeze_decoder", False) else "(all params trainable)"
    print(f"\nStarting training {frozen_str} from epoch {start_epoch}")
    print(f"Config: lr={train_cfg['learning_rate']}, batch={train_cfg['batch_size']}")
    print(f"Loss weights: mel={config['loss']['mel_lambda']}, kl={config['loss']['kl_lambda']}, "
          f"fm={config['loss']['fm_lambda']}, adv={config['loss']['adv_lambda']}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    if args.demo_interval > 0:
        print(f"Demo synthesis: every {args.demo_interval} epochs. Text: 「{DEMO_TEXT}」")
    print()

    demo_interval = args.demo_interval

    for epoch in range(start_epoch, train_cfg["epochs"]):
        print(f"\n=== Epoch {epoch} ===")
        global_step, best_loss = train_epoch(
            model, mpd, msd, train_loader, val_loader,
            optimizer_g, optimizer_d, scheduler_g, scheduler_d,
            scaler, config, device, writer, global_step, best_loss,
            args.output_dir, epoch,
        )

        scheduler_g.step()
        scheduler_d.step()

        # Sparse epoch checkpoints (default every epoch, configurable to save disk)
        epoch_save_interval = train_cfg.get("epoch_save_interval", 1)
        if epoch % epoch_save_interval == 0:
            save_checkpoint(
                model, mpd, msd, optimizer_g, optimizer_d, scaler,
                epoch, global_step, best_loss, args.output_dir, f"epoch_{epoch}"
            )
            save_inference_checkpoint(model, args.output_dir, f"epoch_{epoch}")

        # Periodic demo synthesis
        if demo_interval > 0 and (epoch + 1) % demo_interval == 0:
            synthesize_demo(model, DEMO_TEXT, config, device, args.output_dir, epoch + 1)

    print(f"\nTraining complete. Best val loss: {best_loss:.4f}")
    writer.close()


if __name__ == "__main__":
    main()
