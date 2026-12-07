"""Vòng lặp huấn luyện cho VITS (có/không cảm xúc), HiFi-GAN, Glow-TTS và Tacotron 2 (Mục 4.4)."""
from __future__ import annotations

import os
import time

import torch
import yaml
from torch.nn import functional as F

from .audio import mel_spectrogram, save_wav, spectrogram
from .data.dataset import collate, make_loader, TTSDataset
from .models import commons
from .models.hifigan import (HiFiGAN, MultiPeriodDiscriminator, MultiScaleDiscriminator, discriminator_loss,
                             feature_loss, generator_loss)
from .text.g2p import SYMBOLS
from .utils import count_params, get_device, get_logger, latest_checkpoint, load_checkpoint, save_checkpoint, set_seed


class Trainer:
    def __init__(self, cfg, resume: bool = True):
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = get_device(cfg.device)
        self.exp_dir = cfg.exp_dir
        os.makedirs(os.path.join(self.exp_dir, "samples"), exist_ok=True)
        self.log = get_logger(log_file=os.path.join(self.exp_dir, "train.log"))
        with open(os.path.join(self.exp_dir, "config.yaml"), "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
        self.step, self.epoch = 0, 0
        self.resume = resume
        self.log.info("Thiết bị: %s | exp_dir: %s", self.device, self.exp_dir)

    # ---- tiện ích ----
    def _done(self) -> bool:
        ms = self.cfg.train.get("max_steps")
        return ms is not None and self.step >= ms

    def _maybe_resume(self, modules: dict, optims: dict, scheds: dict):
        ck = latest_checkpoint(self.exp_dir) if self.resume else None
        if not ck:
            return
        st = load_checkpoint(ck)
        for k, m in modules.items():
            m.load_state_dict(st[k])
        for k, o in optims.items():
            o.load_state_dict(st[k])
        for k, s in scheds.items():
            s.load_state_dict(st[k])
        self.step, self.epoch = st["step"], st["epoch"]
        self.log.info("Tiếp tục từ %s (step %d, epoch %d)", ck, self.step, self.epoch)

    def _save(self, modules: dict, optims: dict, scheds: dict):
        path = os.path.join(self.exp_dir, f"ckpt_{self.step:08d}.pt")
        state = {k: m.state_dict() for k, m in {**modules, **optims, **scheds}.items()}
        save_checkpoint(path, step=self.step, epoch=self.epoch, config=self.cfg.to_dict(), **state)
        self.log.info("Đã lưu checkpoint %s", path)

    def _log(self, losses: dict, lr: float, t0: float):
        msg = " ".join(f"{k}={v:.4f}" for k, v in losses.items())
        self.log.info("epoch %d step %d | %s | lr=%.2e | %.2fs/it", self.epoch, self.step, msg, lr,
                      (time.time() - t0))

    def _test_item(self, use_emotion=False) -> dict:
        ds = TTSDataset(self.cfg, "test", use_emotion=use_emotion)
        return collate([ds[0]])

    def fit(self):
        raise NotImplementedError


# ================================ VITS ================================

class VITSTrainer(Trainer):
    def fit(self):
        from .models.vits import build_vits, kl_loss

        cfg, a, t = self.cfg, self.cfg.audio, self.cfg.train
        self.use_emo = bool(cfg.model.emotion.enabled)
        loader = make_loader(cfg, "train", self.use_emo)
        net_g, net_d, seg = build_vits(cfg, len(SYMBOLS))
        net_g, net_d = net_g.to(self.device), net_d.to(self.device)
        self.log.info("VITS%s: G %.2fM params, D %.2fM params", " + cảm xúc" if self.use_emo else "",
                      count_params(net_g), count_params(net_d))
        opt_g = torch.optim.AdamW(net_g.parameters(), t.learning_rate, betas=t.betas, eps=t.eps,
                                  weight_decay=t.weight_decay)
        opt_d = torch.optim.AdamW(net_d.parameters(), t.learning_rate, betas=t.betas, eps=t.eps,
                                  weight_decay=t.weight_decay)
        sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=t.lr_decay)
        sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=t.lr_decay)
        mods, opts, schs = {"net_g": net_g, "net_d": net_d}, {"opt_g": opt_g, "opt_d": opt_d}, \
            {"sch_g": sch_g, "sch_d": sch_d}
        self._maybe_resume(mods, opts, schs)
        dev, hop, F_seg = self.device, a.hop_length, t.segment_frames

        while self.epoch < t.epochs and not self._done():
            net_g.train(), net_d.train()
            for batch in loader:
                t0 = time.time()
                x, x_len = batch["text"].to(dev), batch["text_lengths"].to(dev)
                mel, mel_len = batch["mel"].to(dev), batch["mel_lengths"].to(dev)
                wav = batch["wav"].to(dev)
                emo = batch["emotion"].to(dev) if self.use_emo else None
                spec = mel if cfg.model.posterior_input == "mel" else spectrogram(wav.squeeze(1), a)[:, :, : mel.size(2)]

                y_hat, l_length, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = \
                    net_g(x, x_len, spec, mel_len, emo)
                mel_slice = commons.slice_segments(mel, ids_slice, F_seg)
                y_hat_mel = mel_spectrogram(y_hat.squeeze(1), a)
                y = commons.slice_segments(wav, ids_slice * hop, seg)

                # --- Discriminator ---
                y_d_r, y_d_g, _, _ = net_d(y, y_hat.detach())
                loss_d = discriminator_loss(y_d_r, y_d_g)
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

                # --- Generator: L = λ_recon L_recon + L_KL + L_dur + L_adv + L_fm — (2.40), λ_recon = c_mel = 45 ---
                y_d_r, y_d_g, fmap_r, fmap_g = net_d(y, y_hat)
                loss_dur = torch.sum(l_length.float())
                loss_mel = F.l1_loss(mel_slice, y_hat_mel) * t.c_mel
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * t.c_kl
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_adv = generator_loss(y_d_g)
                loss_g = loss_mel + loss_kl + t.c_adv * loss_adv + t.c_fm * loss_fm + t.c_dur * loss_dur
                opt_g.zero_grad()
                loss_g.backward()
                if t.get("grad_clip"):
                    commons.clip_grad_value_(net_g.parameters(), t.grad_clip)
                opt_g.step()

                self.step += 1
                if self.step % t.log_interval == 0 or self.step == 1:
                    self._log({"d": loss_d.item(), "g_all": loss_g.item(), "mel": loss_mel.item(),
                               "kl": loss_kl.item(), "dur": loss_dur.item(), "adv": loss_adv.item(),
                               "fm": loss_fm.item()}, opt_g.param_groups[0]["lr"], t0)
                if self.step % t.sample_interval == 0:
                    self._sample(net_g)
                if self.step % t.save_interval == 0:
                    self._save(mods, opts, schs)
                if self._done():
                    break
            self.epoch += 1
            sch_g.step()
            sch_d.step()
        self._sample(net_g)
        self._save(mods, opts, schs)

    def _sample(self, net_g):
        net_g.eval()
        b = self._test_item(self.use_emo)
        emo = b["emotion"].to(self.device) if self.use_emo else None
        y, _, _ = net_g.infer(b["text"].to(self.device), b["text_lengths"].to(self.device), emotion=emo,
                              max_len=2000)
        save_wav(os.path.join(self.exp_dir, "samples", f"step{self.step:08d}_{b['ids'][0]}.wav"),
                 y[0, 0].float().cpu().numpy(), self.cfg.audio.sample_rate)
        net_g.train()


# ================================ HiFi-GAN ================================

class HiFiGANTrainer(Trainer):
    def fit(self):
        cfg, a, t, m = self.cfg, self.cfg.audio, self.cfg.train, self.cfg.model
        loader = make_loader(cfg, "train", False)
        gen = HiFiGAN(a.n_mels, m).to(self.device)
        mpd = MultiPeriodDiscriminator(m.mpd_periods, include_scale=False).to(self.device)
        msd = MultiScaleDiscriminator(m.msd_scales).to(self.device)
        self.log.info("HiFi-GAN: G %.2fM, MPD %.2fM, MSD %.2fM", count_params(gen), count_params(mpd),
                      count_params(msd))
        opt_g = torch.optim.AdamW(gen.parameters(), t.learning_rate, betas=t.betas, weight_decay=t.weight_decay)
        opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(msd.parameters()), t.learning_rate,
                                  betas=t.betas, weight_decay=t.weight_decay)
        sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=t.lr_decay)
        sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=t.lr_decay)
        mods = {"generator": gen, "mpd": mpd, "msd": msd}
        opts, schs = {"opt_g": opt_g, "opt_d": opt_d}, {"sch_g": sch_g, "sch_d": sch_d}
        self._maybe_resume(mods, opts, schs)
        hop = a.hop_length
        n_frames = t.segment_size // hop

        while self.epoch < t.epochs and not self._done():
            gen.train(), mpd.train(), msd.train()
            for batch in loader:
                t0 = time.time()
                # cắt ngẫu nhiên đoạn segment_size mẫu (và mel tương ứng) từ mỗi câu
                mels, wavs = [], []
                for i in range(batch["mel"].size(0)):
                    L = int(batch["mel_lengths"][i])
                    s = int(torch.randint(0, max(L - n_frames, 0) + 1, (1,)))
                    mel_i = batch["mel"][i, :, s: s + n_frames]
                    wav_i = batch["wav"][i, :, s * hop: (s + n_frames) * hop]
                    mels.append(F.pad(mel_i, (0, n_frames - mel_i.size(1)), value=float(torch.log(torch.tensor(a.log_clip)))))
                    wavs.append(F.pad(wav_i, (0, n_frames * hop - wav_i.size(1))))
                mel, y = torch.stack(mels).to(self.device), torch.stack(wavs).to(self.device)
                y_hat = gen(mel)
                y_hat_mel = mel_spectrogram(y_hat.squeeze(1), a)

                y_df_r, y_df_g, _, _ = mpd(y, y_hat.detach())
                y_ds_r, y_ds_g, _, _ = msd(y, y_hat.detach())
                loss_d = discriminator_loss(y_df_r, y_df_g) + discriminator_loss(y_ds_r, y_ds_g)
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()

                # L_G = L_adv + λ L_fm (2.27) + Mel loss
                loss_mel = F.l1_loss(mel, y_hat_mel) * t.c_mel
                y_df_r, y_df_g, fmap_f_r, fmap_f_g = mpd(y, y_hat)
                y_ds_r, y_ds_g, fmap_s_r, fmap_s_g = msd(y, y_hat)
                loss_fm = feature_loss(fmap_f_r, fmap_f_g) + feature_loss(fmap_s_r, fmap_s_g)
                loss_adv = generator_loss(y_df_g) + generator_loss(y_ds_g)
                loss_g = loss_adv + t.c_fm * loss_fm + loss_mel
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()

                self.step += 1
                if self.step % t.log_interval == 0 or self.step == 1:
                    self._log({"d": loss_d.item(), "g_all": loss_g.item(), "mel": loss_mel.item(),
                               "adv": loss_adv.item(), "fm": loss_fm.item()}, opt_g.param_groups[0]["lr"], t0)
                if self.step % t.sample_interval == 0:
                    self._sample(gen)
                if self.step % t.save_interval == 0:
                    self._save(mods, opts, schs)
                if self._done():
                    break
            self.epoch += 1
            sch_g.step()
            sch_d.step()
        self._sample(gen)
        self._save(mods, opts, schs)

    @torch.no_grad()
    def _sample(self, gen):
        gen.eval()
        b = self._test_item()
        y = gen(b["mel"].to(self.device))
        save_wav(os.path.join(self.exp_dir, "samples", f"step{self.step:08d}_{b['ids'][0]}.wav"),
                 y[0, 0].float().cpu().numpy(), self.cfg.audio.sample_rate)
        gen.train()


# ================================ Glow-TTS ================================

class GlowTTSTrainer(Trainer):
    def fit(self):
        from .models.glow_tts import GlowTTS

        cfg, a, t = self.cfg, self.cfg.audio, self.cfg.train
        loader = make_loader(cfg, "train", False)
        model = GlowTTS(len(SYMBOLS), a.n_mels, cfg.model).to(self.device)
        self.log.info("Glow-TTS: %.2fM params", count_params(model))
        opt = torch.optim.Adam(model.parameters(), lr=t.learning_rate, betas=t.betas, eps=t.eps)
        mods, opts = {"model": model}, {"opt": opt}
        self._maybe_resume(mods, opts, {})
        while self.epoch < t.epochs and not self._done():
            model.train()
            for batch in loader:
                t0 = time.time()
                # Noam learning-rate schedule (Mục 4.4)
                lr = commons.noam_lr(self.step + 1, cfg.model.hidden_channels, t.warmup_steps, t.learning_rate)
                for g in opt.param_groups:
                    g["lr"] = lr
                x, x_len = batch["text"].to(self.device), batch["text_lengths"].to(self.device)
                y, y_len = batch["mel"].to(self.device), batch["mel_lengths"].to(self.device)
                l_mle, l_dur, _ = model(x, x_len, y, y_len)
                loss = l_mle + l_dur
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
                opt.step()
                self.step += 1
                if self.step % t.log_interval == 0 or self.step == 1:
                    self._log({"loss": loss.item(), "mle": l_mle.item(), "dur": l_dur.item()}, lr, t0)
                if self.step % t.save_interval == 0:
                    self._save(mods, opts, {})
                if self._done():
                    break
            self.epoch += 1
        self._save(mods, opts, {})


# ================================ Tacotron 2 ================================

class Tacotron2Trainer(Trainer):
    def fit(self):
        from .models.tacotron2 import Tacotron2, tacotron2_loss

        cfg, a, t = self.cfg, self.cfg.audio, self.cfg.train
        loader = make_loader(cfg, "train", False)
        model = Tacotron2(len(SYMBOLS), a.n_mels, cfg.model).to(self.device)
        self.log.info("Tacotron 2: %.2fM params", count_params(model))
        opt = torch.optim.Adam(model.parameters(), lr=t.learning_rate, betas=t.betas, eps=t.eps,
                               weight_decay=t.weight_decay)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: max(t.lr_decay ** e, t.min_lr / t.learning_rate))
        mods, opts, schs = {"model": model}, {"opt": opt}, {"sch": sch}
        self._maybe_resume(mods, opts, schs)
        while self.epoch < t.epochs and not self._done():
            model.train()
            for batch in loader:
                t0 = time.time()
                x, x_len = batch["text"].to(self.device), batch["text_lengths"].to(self.device)
                y, y_len = batch["mel"].to(self.device), batch["mel_lengths"].to(self.device)
                mel_out, mel_post, gate_out, _ = model(x, x_len, y, y_len)
                mse, gate = tacotron2_loss(mel_out, mel_post, gate_out, y, y_len)
                loss = mse + gate
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
                opt.step()
                self.step += 1
                if self.step % t.log_interval == 0 or self.step == 1:
                    self._log({"loss": loss.item(), "mse": mse.item(), "gate": gate.item()},
                              opt.param_groups[0]["lr"], t0)
                if self.step % t.save_interval == 0:
                    self._save(mods, opts, schs)
                if self._done():
                    break
            self.epoch += 1
            sch.step()
        self._save(mods, opts, schs)


TRAINERS = {"vits": VITSTrainer, "hifigan": HiFiGANTrainer, "glowtts": GlowTTSTrainer,
            "tacotron2": Tacotron2Trainer}
