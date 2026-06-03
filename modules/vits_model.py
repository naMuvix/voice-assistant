# modules/vits_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass

@dataclass
class VITSConfig:
    n_vocab: int = 64
    pad_id: int = 0
    hidden_channels: int = 192
    filter_channels: int = 768
    n_heads: int = 2
    n_layers_enc: int = 6
    kernel_size_enc: int = 3
    p_dropout: float = 0.1
    n_mels: int = 80
    kernel_size_posterior: int = 5
    n_layers_posterior: int = 8
    kernel_size_flow: int = 5
    n_layers_flow: int = 4
    n_flows: int = 4
    filter_channels_dp: int = 256
    kernel_size_dp: int = 3
    n_layers_dp: int = 3
    upsample_rates: tuple = (8, 8, 2, 2)
    upsample_kernel_sizes: tuple = (16, 16, 4, 4)
    upsample_initial_channel: int = 512
    resblock_kernel_sizes: tuple = (3, 7, 11)
    resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
    n_emotions: int = 4
    emotion_dim: int = 128
    segment_size: int = 8192
    hop_length: int = 256
    periods: tuple = (2, 3, 5, 7, 11)

class LayerNorm(nn.Module):
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.transpose(1, -1)
        x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
        return x.transpose(1, -1)

def sequence_mask(length, max_length=None):
    if max_length is None:
        max_length = length.max()
    max_length = int(max(max_length, 1))
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    return x < length.unsqueeze(-1)

class EmotionEmbedding(nn.Module):
    def __init__(self, n_emotions: int, emotion_dim: int, hidden_channels: int):
        super().__init__()
        self.embedding = nn.Embedding(n_emotions, emotion_dim)
        self.proj = nn.Linear(hidden_channels + emotion_dim, hidden_channels)

    def forward(self, x, emotion_ids):
        emo = self.embedding(emotion_ids)
        emo = emo.unsqueeze(2).expand(-1, -1, x.shape[2])
        combined = torch.cat([x, emo], dim=1)
        combined = combined.transpose(1, 2)
        out = self.proj(combined)
        out = out.transpose(1, 2)
        return out

class WaveNetBlock(nn.Module):
    def __init__(self, hidden_channels, kernel_size, dilation, gin_channels=0):
        super().__init__()
        padding = (kernel_size * dilation - dilation) // 2
        self.conv = nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding)
        self.out_proj = nn.Conv1d(hidden_channels, hidden_channels, 1)
        if gin_channels > 0:
            self.cond_layer = nn.Conv1d(gin_channels, 2 * hidden_channels, 1)
        else:
            self.cond_layer = None

    def forward(self, x, x_mask=None, g=None):
        residual = x
        h = self.conv(x)
        if self.cond_layer is not None and g is not None:
            h = h + self.cond_layer(g)
        h_tanh, h_sigmoid = h.chunk(2, dim=1)
        h = torch.tanh(h_tanh) * torch.sigmoid(h_sigmoid)
        h = self.out_proj(h)
        if x_mask is not None:
            h = h * x_mask
        return residual + h

class RelativeMultiHeadAttention(nn.Module):
    def __init__(self, channels, n_heads, p_dropout=0.0, window_size=4):
        super().__init__()
        assert channels % n_heads == 0
        self.channels = channels
        self.n_heads = n_heads
        self.d_k = channels // n_heads
        self.window_size = window_size
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.out_proj = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(p_dropout)
        self.rel_emb = nn.Parameter(torch.randn(n_heads, 2 * window_size + 1, self.d_k) * 0.01)

    def forward(self, x, mask=None):
        B, C, T = x.shape
        qkv = self.qkv(x).view(B, 3, self.n_heads, self.d_k, T)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = torch.matmul(q.transpose(2, 3), k) / math.sqrt(self.d_k)
        positions = torch.arange(T, device=x.device).unsqueeze(0) - torch.arange(T, device=x.device).unsqueeze(1)
        positions = positions.clamp(-self.window_size, self.window_size) + self.window_size
        rel_selected = self.rel_emb[:, positions]
        rel_bias = torch.einsum("bhid,hijd->bhij", q.transpose(2, 3), rel_selected)
        attn = attn + rel_bias / math.sqrt(self.d_k)
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1) == 0, torch.finfo(attn.dtype).min)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v.transpose(2, 3))
        out = out.transpose(2, 3).contiguous().view(B, C, T)
        return self.out_proj(out)

class FFN(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(filter_channels, in_channels, kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        x = self.conv1(x * x_mask)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.conv2(x * x_mask)
        return x * x_mask

class TransformerEncoderLayer(nn.Module):
    def __init__(self, channels, filter_channels, n_heads, kernel_size, p_dropout):
        super().__init__()
        self.attn = RelativeMultiHeadAttention(channels, n_heads, p_dropout)
        self.norm1 = LayerNorm(channels)
        self.ffn = FFN(channels, filter_channels, kernel_size, p_dropout)
        self.norm2 = LayerNorm(channels)
        self.dropout = nn.Dropout(p_dropout)

    def forward(self, x, x_mask):
        residual = x
        x = self.norm1(x)
        x = self.attn(x, x_mask)
        x = self.dropout(x) + residual
        residual = x
        x = self.norm2(x)
        x = self.ffn(x, x_mask)
        x = self.dropout(x) + residual
        return x * x_mask

class TextEncoder(nn.Module):
    def __init__(self, cfg: VITSConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.n_vocab, cfg.hidden_channels, padding_idx=cfg.pad_id)
        nn.init.normal_(self.emb.weight, 0.0, cfg.hidden_channels ** -0.5)
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(cfg.hidden_channels, cfg.filter_channels, cfg.n_heads, cfg.kernel_size_enc, cfg.p_dropout)
            for _ in range(cfg.n_layers_enc)
        ])
        self.proj = nn.Conv1d(cfg.hidden_channels, 2 * cfg.hidden_channels, 1)

    def forward(self, x, x_lengths):
        x = self.emb(x).transpose(1, 2)
        x_mask = sequence_mask(x_lengths, x.shape[2]).unsqueeze(1).float()
        x = x * x_mask
        for layer in self.encoder_layers:
            x = layer(x, x_mask)
        stats = self.proj(x) * x_mask
        m_p, logs_p = stats.split(self.cfg.hidden_channels, dim=1)
        return x, m_p, logs_p, x_mask

class PosteriorEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size, n_layers, dilation_rate=1, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.blocks = nn.ModuleList([
            WaveNetBlock(hidden_channels, kernel_size, dilation_rate ** (i % 4), gin_channels)
            for i in range(n_layers)
        ])
        self.proj = nn.Conv1d(hidden_channels, 2 * out_channels, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = sequence_mask(x_lengths, x.shape[2]).unsqueeze(1).float()
        x = self.pre(x) * x_mask
        for block in self.blocks:
            x = block(x, x_mask, g)
        stats = self.proj(x) * x_mask
        m_q, logs_q = stats.split(self.out_channels, dim=1)
        logs_q = logs_q.clamp(min=-10.0, max=10.0)
        z = m_q + torch.randn_like(m_q) * torch.exp(logs_q)
        z = z * x_mask
        return z, m_q, logs_q, x_mask

class ResidualCouplingLayer(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, n_layers, gin_channels=0):
        super().__init__()
        self.half_channels = channels // 2
        self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
        self.blocks = nn.ModuleList([
            WaveNetBlock(hidden_channels, kernel_size, 1, gin_channels)
            for _ in range(n_layers)
        ])
        self.proj = nn.Conv1d(hidden_channels, self.half_channels, 1)
        self.proj.weight.data.zero_()
        self.proj.bias.data.zero_()

    def forward(self, x, x_mask, g=None, reverse=False):
        x0, x1 = x.split(self.half_channels, dim=1)
        h = self.pre(x0) * x_mask
        for block in self.blocks:
            h = block(h, x_mask, g)
        m = self.proj(h)
        if not reverse:
            x1 = (x1 + m) * x_mask
        else:
            x1 = (x1 - m) * x_mask
        return torch.cat([x0, x1], dim=1)

class FlipLayer(nn.Module):
    def forward(self, x, *args, reverse=False, **kwargs):
        return torch.flip(x, dims=[1])

class ResidualCouplingBlock(nn.Module):
    def __init__(self, channels, hidden_channels, kernel_size, n_layers, n_flows, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(ResidualCouplingLayer(channels, hidden_channels, kernel_size, n_layers, gin_channels))
            self.flows.append(FlipLayer())

    def forward(self, x, x_mask, g=None, reverse=False):
        if not reverse:
            for flow in self.flows:
                x = flow(x, x_mask, g, reverse=False)
        else:
            for flow in reversed(self.flows):
                x = flow(x, x_mask, g, reverse=True)
        return x

class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            self.convs1.append(nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=(kernel_size * d - d) // 2)))
            self.convs2.append(nn.utils.weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=1, padding=(kernel_size - 1) // 2)))

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            residual = x
            x = F.leaky_relu(x, 0.1)
            x = c1(x)
            x = F.leaky_relu(x, 0.1)
            x = c2(x)
            x = x + residual
        return x

    def remove_weight_norm(self):
        for c in self.convs1:
            nn.utils.remove_weight_norm(c)
        for c in self.convs2:
            nn.utils.remove_weight_norm(c)

class Generator(nn.Module):
    def __init__(self, cfg: VITSConfig):
        super().__init__()
        self.num_upsamples = len(cfg.upsample_rates)
        self.conv_pre = nn.utils.weight_norm(nn.Conv1d(cfg.hidden_channels, cfg.upsample_initial_channel, 7, padding=3))
        self.ups = nn.ModuleList()
        ch = cfg.upsample_initial_channel
        for i, (u, k) in enumerate(zip(cfg.upsample_rates, cfg.upsample_kernel_sizes)):
            self.ups.append(nn.utils.weight_norm(nn.ConvTranspose1d(ch, ch // 2, k, stride=u, padding=(k - u) // 2)))
            ch = ch // 2
        self.resblocks = nn.ModuleList()
        ch = cfg.upsample_initial_channel
        for i in range(self.num_upsamples):
            ch = ch // 2
            for k, d in zip(cfg.resblock_kernel_sizes, cfg.resblock_dilation_sizes):
                self.resblocks.append(ResBlock(ch, k, d))
        self.conv_post = nn.utils.weight_norm(nn.Conv1d(ch, 1, 7, padding=3))

    def forward(self, x):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            xs = 0
            for j in range(len(self.resblocks) // self.num_upsamples):
                idx = i * (len(self.resblocks) // self.num_upsamples) + j
                xs = xs + self.resblocks[idx](x)
            x = xs / (len(self.resblocks) // self.num_upsamples)
        x = F.leaky_relu(x, 0.1)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self):
        nn.utils.remove_weight_norm(self.conv_pre)
        for up in self.ups:
            nn.utils.remove_weight_norm(up)
        for rb in self.resblocks:
            rb.remove_weight_norm()
        nn.utils.remove_weight_norm(self.conv_post)

class DurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, n_layers, p_dropout, gin_channels=0):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_layers):
            ch_in = in_channels if i == 0 else filter_channels
            self.convs.append(nn.Conv1d(ch_in, filter_channels, kernel_size, padding=kernel_size // 2))
            self.norms.append(LayerNorm(filter_channels))
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        self.dropout = nn.Dropout(p_dropout)
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)
        else:
            self.cond = None

    def forward(self, x, x_mask, g=None):
        if self.cond is not None and g is not None:
            x = x + self.cond(g)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x * x_mask)
            x = norm(x)
            x = F.relu(x)
            x = self.dropout(x)
        return self.proj(x * x_mask) * x_mask

class StochasticDurationPredictor(nn.Module):
    def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, n_flows=4, gin_channels=0):
        super().__init__()
        self.in_channels = in_channels
        self.pre = nn.Conv1d(in_channels, filter_channels, 1)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(3):
            self.convs.append(nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2))
            self.norms.append(LayerNorm(filter_channels))
        self.proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.log_flow = nn.Conv1d(filter_channels, 2, 1)
        self.post_pre = nn.Conv1d(1, filter_channels, 1)
        self.post_proj = nn.Conv1d(filter_channels, filter_channels, 1)
        self.post_convs = nn.ModuleList()
        self.post_norms = nn.ModuleList()
        for _ in range(3):
            self.post_convs.append(nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size // 2))
            self.post_norms.append(LayerNorm(filter_channels))
        self.post_flow = nn.Conv1d(filter_channels, 2, 1)
        self.dropout = nn.Dropout(p_dropout)
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)
        else:
            self.cond = None

    def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
        if self.cond is not None and g is not None:
            x = x + self.cond(g)
        x = x.detach()
        h = self.pre(x)
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h * x_mask)
            h = norm(h)
            h = F.relu(h)
            h = self.dropout(h)
        h = self.proj(h * x_mask) * x_mask
        stats = self.log_flow(h)
        m, logs = stats.split(1, dim=1)
        if not reverse:
            assert w is not None
            log_w = torch.log(w.float().clamp(min=1e-5)) * x_mask
            h_w = self.post_pre(log_w)
            for conv, norm in zip(self.post_convs, self.post_norms):
                h_w = conv(h_w * x_mask)
                h_w = norm(h_w)
                h_w = F.relu(h_w)
                h_w = self.dropout(h_w)
            h_w = self.post_proj(h_w * x_mask) * x_mask
            stats_w = self.post_flow(h_w)
            m_q, logs_q = stats_w.split(1, dim=1)
            kl_dur = torch.sum(logs - logs_q - 0.5 + 0.5 * ((log_w - m_q).pow(2) * torch.exp(-2 * logs_q)) + 0.5 * (torch.exp(2 * (logs_q - logs)))) / torch.sum(x_mask)
            return kl_dur
        else:
            z = torch.randn_like(m) * noise_scale
            logs_clamped = torch.clamp(logs, max=5.0)
            log_w = m + z * torch.exp(logs_clamped)
            log_w = torch.clamp(log_w, max=10.0)
            w = torch.exp(log_w) * x_mask
            w = torch.nan_to_num(w, nan=1.0, posinf=50.0, neginf=0.0)
            w = torch.ceil(w)
            return w

def generate_path(duration, mask):
    b, _, t_text = duration.shape
    t_mel = mask.shape[2]
    cum_duration = torch.cumsum(duration.squeeze(1), dim=-1)
    path = sequence_mask(cum_duration, t_mel).to(duration.dtype)
    path = path - F.pad(path, (0, 0, 1, 0))[:, :-1, :]
    path = path.unsqueeze(1) * mask.unsqueeze(2)
    return path

class VITS(nn.Module):
    def __init__(self, cfg: VITSConfig):
        super().__init__()
        self.cfg = cfg
        self.text_encoder = TextEncoder(cfg)
        self.emotion_emb = EmotionEmbedding(cfg.n_emotions, cfg.emotion_dim, cfg.hidden_channels)
        self.posterior_encoder = PosteriorEncoder(cfg.n_mels, cfg.hidden_channels, cfg.hidden_channels, cfg.kernel_size_posterior, cfg.n_layers_posterior)
        self.flow = ResidualCouplingBlock(cfg.hidden_channels, cfg.hidden_channels, cfg.kernel_size_flow, cfg.n_layers_flow, cfg.n_flows)
        self.generator = Generator(cfg)
        self.duration_predictor = DurationPredictor(cfg.hidden_channels, cfg.filter_channels_dp, cfg.kernel_size_dp, cfg.n_layers_dp, cfg.p_dropout)
        self.stochastic_duration_predictor = StochasticDurationPredictor(cfg.hidden_channels, cfg.filter_channels_dp, cfg.kernel_size_dp, cfg.p_dropout)

    def forward(self, phoneme_ids, phoneme_lengths, mels, mel_lengths, emotions):
        x, m_p, logs_p, x_mask = self.text_encoder(phoneme_ids, phoneme_lengths)
        x = self.emotion_emb(x, emotions)
        stats = self.text_encoder.proj(x) * x_mask
        m_p, logs_p = stats.split(self.cfg.hidden_channels, dim=1)
        logs_p = logs_p.clamp(min=-10.0, max=10.0)
        z, m_q, logs_q, y_mask = self.posterior_encoder(mels, mel_lengths)
        z_p = self.flow(z, y_mask)
        with torch.no_grad():
            s_p = torch.exp(-2 * logs_p)
            neg_cent = -0.5 * math.log(2 * math.pi) - torch.sum(logs_p.unsqueeze(3), dim=1) - 0.5 * torch.sum(s_p.unsqueeze(3) * (z_p.unsqueeze(2) - m_p.unsqueeze(3)) ** 2, dim=1)
            attn_mask = x_mask.unsqueeze(-1) * y_mask.unsqueeze(2)
            B, T_text, T_mel = neg_cent.shape
            device = neg_cent.device
            log_p = torch.full((B, T_text, T_mel), -1e9, device=device, dtype=neg_cent.dtype)
            log_p[:, 0, 0] = neg_cent[:, 0, 0]
            for j in range(1, T_mel):
                prev_same = log_p[:, :, j - 1]
                prev_up = torch.full_like(prev_same, -1e9)
                prev_up[:, 1:] = log_p[:, :-1, j - 1]
                log_p[:, :, j] = torch.maximum(prev_same, prev_up) + neg_cent[:, :, j]
            attn = torch.zeros(B, T_text, T_mel, device=device, dtype=neg_cent.dtype)
            idx = torch.full((B,), T_text - 1, dtype=torch.long, device=device)
            b_idx = torch.arange(B, device=device)
            for j in range(T_mel - 1, -1, -1):
                attn[b_idx, idx, j] = 1.0
                if j > 0:
                    can_up = idx > 0
                    prev_same = log_p[b_idx, idx, j - 1]
                    up_idx = (idx - 1).clamp(min=0)
                    prev_up = log_p[b_idx, up_idx, j - 1]
                    go_up = can_up & (prev_up > prev_same)
                    idx = idx - go_up.long()
            attn = attn.unsqueeze(1) * attn_mask
        w = attn.sum(3)
        l_dur = self.stochastic_duration_predictor(x, x_mask, w=w, reverse=False)
        m_p_expanded = torch.matmul(attn.squeeze(1).transpose(1, 2), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_expanded = torch.matmul(attn.squeeze(1).transpose(1, 2), logs_p.transpose(1, 2)).transpose(1, 2)
        segment_size = self.cfg.segment_size // self.cfg.hop_length
        max_starts = (mel_lengths.clamp(max=z.shape[2]).long() - segment_size).clamp(min=0)
        ids = (torch.rand(z.shape[0], device=z.device) * (max_starts.float() + 1)).long().clamp(min=0)
        z_slice = torch.zeros(z.shape[0], z.shape[1], segment_size, device=z.device, dtype=z.dtype)
        for i in range(z.shape[0]):
            end = min(ids[i].item() + segment_size, z.shape[2])
            seg_len = end - ids[i].item()
            if seg_len > 0:
                z_slice[i, :, :seg_len] = z[i, :, ids[i]:end]
        o = self.generator(z_slice)
        return {'audio_hat': o, 'l_dur': l_dur}

    @torch.no_grad()
    def infer(self, phoneme_ids, phoneme_lengths, emotions, noise_scale=0.667, noise_scale_w=0.8):
        x, m_p, logs_p, x_mask = self.text_encoder(phoneme_ids, phoneme_lengths)
        x = self.emotion_emb(x, emotions)
        stats = self.text_encoder.proj(x) * x_mask
        m_p, logs_p = stats.split(self.cfg.hidden_channels, dim=1)
        logs_p = logs_p.clamp(min=-10.0, max=10.0)
        w = self.stochastic_duration_predictor(x, x_mask, reverse=True, noise_scale=noise_scale_w)
        w = torch.nan_to_num(w, nan=1.0, posinf=50.0, neginf=0.0)
        w = torch.clamp(w, min=0.0, max=100.0)
        w = torch.ceil(w).long()
        y_lengths = w.sum(dim=[1, 2]).long().clamp(min=1)
        y_max_length = max(y_lengths.max().item(), 1)
        y_mask = sequence_mask(y_lengths, y_max_length).unsqueeze(1).float()
        path = generate_path(w.float(), y_mask)
        m_p_expanded = torch.matmul(path.squeeze(1).transpose(1, 2), m_p.transpose(1, 2)).transpose(1, 2)
        logs_p_expanded = torch.matmul(path.squeeze(1).transpose(1, 2), logs_p.transpose(1, 2)).transpose(1, 2)
        z_p = m_p_expanded + torch.randn_like(m_p_expanded) * torch.exp(logs_p_expanded) * noise_scale
        z = self.flow(z_p, y_mask, reverse=True)
        audio = self.generator(z * y_mask)
        return audio, y_lengths