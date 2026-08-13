"""Training losses for VITS."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def feature_loss(fmap_r, fmap_g):
    loss = 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss += torch.mean(torch.abs(rl - gl))
    return loss * 2


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    loss = 0
    r_losses = []
    g_losses = []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg ** 2)
        loss += (r_loss + g_loss)
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def generator_loss(disc_outputs):
    loss = 0
    losses = []
    for dg in disc_outputs:
        l = torch.mean((1 - dg) ** 2)
        losses.append(l)
        loss += l
    return loss, losses


def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()

    kl = logs_p - logs_q - 0.5
    kl += 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    kl = torch.sum(kl * z_mask)
    l = kl / torch.sum(z_mask)
    return l


def multi_resolution_stft_loss(x, y,
                               fft_sizes=(512, 1024, 2048),
                               hop_sizes=(50, 120, 240),
                               win_lengths=(240, 600, 1200)):
    """EnCodec-style multi-resolution STFT loss (spectral convergence + log-mag L1).
    x: generated waveform [B, T], y: target waveform [B, T].
    """
    if x.dim() == 3:
        x = x.squeeze(1)
    if y.dim() == 3:
        y = y.squeeze(1)

    loss = 0.0
    for fft_size, hop_size, win_length in zip(fft_sizes, hop_sizes, win_lengths):
        window = torch.hann_window(win_length).to(x.device)
        X = torch.stft(x, fft_size, hop_size, win_length, window=window,
                       return_complex=True).abs()
        Y = torch.stft(y, fft_size, hop_size, win_length, window=window,
                       return_complex=True).abs()
        # spectral convergence
        sc = torch.norm(Y - X, p="fro") / (torch.norm(Y, p="fro") + 1e-8)
        # log-magnitude L1
        lm = torch.mean(torch.abs(torch.log(X + 1e-8) - torch.log(Y + 1e-8)))
        loss += sc + lm
    return loss / len(fft_sizes)
