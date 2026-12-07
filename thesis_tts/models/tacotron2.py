"""Tacotron 2 (Mục 2.7, 3.3, Hình 2.15/3.2): Character/Phoneme Embedding -> 3 Conv -> BiGRU (Mục 4.4) ->
Location Sensitive Attention -> 2-layer Pre-Net + 2 LSTM -> Linear Projection (mel) + Stop Token
-> 5-conv Post-Net. Viết lại gọn theo bản cài đặt NVIDIA/tacotron2."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .commons import sequence_mask


class LinearNorm(nn.Linear):
    def __init__(self, in_dim, out_dim, bias=True, w_init_gain="linear"):
        super().__init__(in_dim, out_dim, bias=bias)
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain(w_init_gain))


class ConvNorm(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1, padding=None, dilation=1, bias=True,
                 w_init_gain="linear"):
        if padding is None:
            padding = int(dilation * (kernel_size - 1) / 2)
        super().__init__(in_ch, out_ch, kernel_size, stride, padding, dilation, bias=bias)
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain(w_init_gain))


class LocationLayer(nn.Module):
    def __init__(self, n_filters, kernel_size, attention_dim):
        super().__init__()
        self.location_conv = ConvNorm(2, n_filters, kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.location_dense = LinearNorm(n_filters, attention_dim, bias=False, w_init_gain="tanh")

    def forward(self, attention_weights_cat):
        return self.location_dense(self.location_conv(attention_weights_cat).transpose(1, 2))


class Attention(nn.Module):
    """Location-sensitive attention: α_t phụ thuộc trạng thái decoder, encoder và vị trí tích lũy."""

    def __init__(self, attention_rnn_dim, embedding_dim, attention_dim, n_filters, kernel_size):
        super().__init__()
        self.query_layer = LinearNorm(attention_rnn_dim, attention_dim, bias=False, w_init_gain="tanh")
        self.memory_layer = LinearNorm(embedding_dim, attention_dim, bias=False, w_init_gain="tanh")
        self.v = LinearNorm(attention_dim, 1, bias=False)
        self.location_layer = LocationLayer(n_filters, kernel_size, attention_dim)
        self.score_mask_value = -1e9

    def forward(self, query, memory, processed_memory, attention_weights_cat, mask):
        pq = self.query_layer(query.unsqueeze(1))
        pa = self.location_layer(attention_weights_cat)
        energies = self.v(torch.tanh(pq + pa + processed_memory)).squeeze(-1)
        if mask is not None:
            energies = energies.masked_fill(mask, self.score_mask_value)
        weights = F.softmax(energies, dim=1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class Prenet(nn.Module):
    def __init__(self, in_dim, sizes):
        super().__init__()
        in_sizes = [in_dim] + sizes[:-1]
        self.layers = nn.ModuleList([LinearNorm(i, o, bias=False) for i, o in zip(in_sizes, sizes)])

    def forward(self, x):
        for l in self.layers:
            x = F.dropout(F.relu(l(x)), p=0.5, training=True)  # dropout luôn bật (như bài báo)
        return x


class Postnet(nn.Module):
    def __init__(self, n_mels, emb_dim, kernel_size, n_convs):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [n_mels] + [emb_dim] * (n_convs - 1) + [n_mels]
        for i in range(n_convs):
            gain = "tanh" if i < n_convs - 1 else "linear"
            self.convs.append(nn.Sequential(ConvNorm(dims[i], dims[i + 1], kernel_size, w_init_gain=gain),
                                            nn.BatchNorm1d(dims[i + 1])))

    def forward(self, x):
        for i, c in enumerate(self.convs):
            x = c(x)
            if i < len(self.convs) - 1:
                x = torch.tanh(x)
            x = F.dropout(x, 0.5, self.training)
        return x


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.convs = nn.ModuleList([nn.Sequential(
            ConvNorm(m.encoder_embedding_dim, m.encoder_embedding_dim, m.encoder_kernel_size, w_init_gain="relu"),
            nn.BatchNorm1d(m.encoder_embedding_dim)) for _ in range(m.encoder_n_convolutions)])
        rnn = nn.GRU if m.encoder_rnn == "gru" else nn.LSTM
        self.rnn = rnn(m.encoder_embedding_dim, m.encoder_embedding_dim // 2, 1, batch_first=True,
                       bidirectional=True)

    def forward(self, x, lengths):
        for c in self.convs:
            x = F.dropout(F.relu(c(x)), 0.5, self.training)
        x = x.transpose(1, 2)
        x = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(x)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        return out


class Decoder(nn.Module):
    def __init__(self, n_mels, m):
        super().__init__()
        self.n_mels = n_mels
        self.m = m
        enc = m.encoder_embedding_dim
        self.prenet = Prenet(n_mels, [m.prenet_dim, m.prenet_dim])
        self.attention_rnn = nn.LSTMCell(m.prenet_dim + enc, m.attention_rnn_dim)
        self.attention_layer = Attention(m.attention_rnn_dim, enc, m.attention_dim,
                                         m.attention_location_n_filters, m.attention_location_kernel_size)
        self.decoder_rnn = nn.LSTMCell(m.attention_rnn_dim + enc, m.decoder_rnn_dim)
        self.linear_projection = LinearNorm(m.decoder_rnn_dim + enc, n_mels)
        self.gate_layer = LinearNorm(m.decoder_rnn_dim + enc, 1, w_init_gain="sigmoid")

    def _init_states(self, memory, mask):
        B, T, _ = memory.shape
        z = memory.new_zeros
        self.att_h, self.att_c = z(B, self.m.attention_rnn_dim), z(B, self.m.attention_rnn_dim)
        self.dec_h, self.dec_c = z(B, self.m.decoder_rnn_dim), z(B, self.m.decoder_rnn_dim)
        self.att_w, self.att_w_cum = z(B, T), z(B, T)
        self.att_ctx = z(B, memory.size(2))
        self.memory, self.mask = memory, mask
        self.processed_memory = self.attention_layer.memory_layer(memory)

    def _step(self, prenet_out):
        cell_in = torch.cat((prenet_out, self.att_ctx), -1)
        self.att_h, self.att_c = self.attention_rnn(cell_in, (self.att_h, self.att_c))
        self.att_h = F.dropout(self.att_h, self.m.p_attention_dropout, self.training)
        cat = torch.cat((self.att_w.unsqueeze(1), self.att_w_cum.unsqueeze(1)), dim=1)
        self.att_ctx, self.att_w = self.attention_layer(self.att_h, self.memory, self.processed_memory, cat,
                                                        self.mask)
        self.att_w_cum = self.att_w_cum + self.att_w
        dec_in = torch.cat((self.att_h, self.att_ctx), -1)
        self.dec_h, self.dec_c = self.decoder_rnn(dec_in, (self.dec_h, self.dec_c))
        self.dec_h = F.dropout(self.dec_h, self.m.p_decoder_dropout, self.training)
        hc = torch.cat((self.dec_h, self.att_ctx), dim=1)
        return self.linear_projection(hc), self.gate_layer(hc), self.att_w

    def forward(self, memory, mels, memory_lengths):
        B = memory.size(0)
        go = memory.new_zeros(1, B, self.n_mels)
        dec_inputs = torch.cat((go, mels.permute(2, 0, 1)), dim=0)  # teacher forcing
        prenet_out = self.prenet(dec_inputs)
        self._init_states(memory, ~sequence_mask(memory_lengths, memory.size(1)))
        outs, gates, aligns = [], [], []
        for t in range(mels.size(2)):
            o, g, a = self._step(prenet_out[t])
            outs.append(o)
            gates.append(g.squeeze(1))
            aligns.append(a)
        return torch.stack(outs, 2), torch.stack(gates, 1), torch.stack(aligns, 1)

    @torch.no_grad()
    def inference(self, memory):
        B = memory.size(0)
        frame = memory.new_zeros(B, self.n_mels)
        self._init_states(memory, None)
        outs, gates, aligns = [], [], []
        while True:
            o, g, a = self._step(self.prenet(frame))
            outs.append(o)
            gates.append(g.squeeze(1))
            aligns.append(a)
            if torch.sigmoid(g).min() > self.m.gate_threshold or len(outs) >= self.m.max_decoder_steps:
                break
            frame = o
        return torch.stack(outs, 2), torch.stack(gates, 1), torch.stack(aligns, 1)


class Tacotron2(nn.Module):
    def __init__(self, n_vocab, n_mels, m):
        super().__init__()
        self.embedding = nn.Embedding(n_vocab, m.symbols_embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.encoder = Encoder(m)
        self.decoder = Decoder(n_mels, m)
        self.postnet = Postnet(n_mels, m.postnet_embedding_dim, m.postnet_kernel_size, m.postnet_n_convolutions)

    def forward(self, text, text_lengths, mels, mel_lengths):
        emb = self.embedding(text).transpose(1, 2)
        memory = self.encoder(emb, text_lengths)
        mel_out, gate_out, align = self.decoder(memory, mels, text_lengths)
        mel_post = mel_out + self.postnet(mel_out)
        mask = sequence_mask(mel_lengths, mels.size(2))
        mel_out = mel_out.masked_fill(~mask.unsqueeze(1), 0.0)
        mel_post = mel_post.masked_fill(~mask.unsqueeze(1), 0.0)
        gate_out = gate_out.masked_fill(~mask, 1e3)
        return mel_out, mel_post, gate_out, align

    @torch.no_grad()
    def infer(self, text, text_lengths):
        emb = self.embedding(text).transpose(1, 2)
        memory = self.encoder(emb, text_lengths)
        mel_out, gate_out, align = self.decoder.inference(memory)
        return mel_out + self.postnet(mel_out), align


def tacotron2_loss(mel_out, mel_post, gate_out, mel_target, mel_lengths):
    """MSE (mel trước và sau post-net, Mục 4.4) + BCE cho stop token."""
    mask = sequence_mask(mel_lengths, mel_target.size(2)).unsqueeze(1).to(mel_target.dtype)
    denom = mask.sum() * mel_target.size(1)
    mse = (((mel_out - mel_target) ** 2) * mask).sum() / denom + (((mel_post - mel_target) ** 2) * mask).sum() / denom
    gate_target = torch.zeros_like(gate_out)
    for i, l in enumerate(mel_lengths):
        gate_target[i, int(l) - 1:] = 1.0
    gmask = mask.squeeze(1)
    gate = (F.binary_cross_entropy_with_logits(gate_out, gate_target, reduction="none") * gmask).sum() / gmask.sum()
    return mse, gate
