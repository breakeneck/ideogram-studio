"""Fit Ideogram 4.6 (fp8) into one 24 GB card, up to 4K, without editing the upstream package.

The stock pipeline wastes memory in three places: text features are built for every position of the
packed sequence (about 14 GB at 4K), an all-True attention mask is materialised, and the VAE runs on
the whole image at once. The patches below remove that. The text encoder and the transformer take
turns on the card; during the magic prompt the fp8 weights are dequantized once instead of per token.
"""
import contextlib

import torch
import torch.nn.functional as F
from ideogram4 import modeling_ideogram4_6 as model
from ideogram4.constants import INPUT_IMAGE_LATENT_INDICATOR, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR
from ideogram4.quantized_loading import Fp8Linear

TILE, OVERLAP = 1024, 128  # VAE tile size and overlap, pixels
TILE_ABOVE = 1536 * 1536   # smaller images go through the VAE whole


def _attention(self, x, segment_ids, cos, sin):
    batch, length, _ = x.shape
    q, k, v = self.qkv(x).view(batch, length, 3, self.num_heads, self.head_dim).unbind(dim=2)
    q, k = self.norm_q(q).transpose(1, 2), self.norm_k(k).transpose(1, 2)
    q, k = model._apply_rotary_pos_emb(q, k, cos, sin)
    mask = None
    if not bool((segment_ids == segment_ids[:, :1]).all()):
        mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)
    out = F.scaled_dot_product_attention(q, k, v.transpose(1, 2), attn_mask=mask)
    return self.o(out.transpose(1, 2).reshape(batch, length, self.hidden_size))


def _compact_forward(tr):
    """Same maths as the stock forward, but llm_features holds the text positions only."""
    def forward(*, llm_features, x, ref_latents, t, position_ids, segment_ids, indicator):
        dtype = getattr(tr.input_proj, "compute_dtype", None) or tr.input_proj.weight.dtype
        text, out, ref = (indicator[0] == v for v in
                          (LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, INPUT_IMAGE_LATENT_INDICATOR))
        h = torch.zeros(1, indicator.shape[1], tr.config.emb_dim, dtype=dtype, device=x.device)
        h[:, text] = tr.llm_cond_proj(tr.llm_cond_norm(llm_features.to(dtype)))
        h[:, out] = tr.input_proj(x[:, out].to(dtype))
        if bool(ref.any()):
            h[:, ref] = tr.ref_latent_proj(ref_latents[:, ref].to(dtype))
        h += tr.embed_image_indicator(out[None].long())
        h += tr.reference_latent_indicator(ref[None].long())
        t_cond = tr.t_embedding(t.to(dtype))
        adaln = F.silu(tr.adaln_proj(t_cond.unsqueeze(1) if t.dim() == 1 else t_cond))
        cos, sin = (v.to(dtype) for v in tr.rotary_emb(position_ids))
        for layer in tr.layers:
            h = layer(h, segment_ids=segment_ids, cos=cos, sin=sin, adaln_input=adaln)
        return tr.final_layer(h, c=adaln).float()

    return forward


def _spans(size: int, tile: int, overlap: int):
    return sorted({min(start, max(size - tile, 0)) for start in range(0, size, tile - overlap)})


def _tiled(fn, x, tile: int, overlap: int, scale: float):
    """Run fn over overlapping tiles of x (B, C, H, W) and blend; output is `scale` times the size."""
    _, _, h, w = x.shape
    total = weight = None
    for top in _spans(h, tile, overlap):
        for left in _spans(w, tile, overlap):
            part = fn(x[:, :, top:top + tile, left:left + tile]).float().cpu()
            ph, pw = part.shape[-2:]
            edge = max(1, int(overlap * scale))
            ramp_h, ramp_w = (torch.minimum(torch.arange(1, n + 1), torch.arange(n, 0, -1)).clamp(max=edge).float()
                              for n in (ph, pw))
            mask = (ramp_h[:, None] * ramp_w[None, :])[None, None]
            if total is None:
                total = torch.zeros(part.shape[0], part.shape[1], round(h * scale), round(w * scale))
                weight = torch.zeros(1, 1, round(h * scale), round(w * scale))
            y, z = round(top * scale), round(left * scale)
            total[:, :, y:y + ph, z:z + pw] += part * mask
            weight[:, :, y:y + ph, z:z + pw] += mask
    return (total / weight).to(x.device, x.dtype)


def _tile_vae(vae):
    decode, encode = vae.decoder.forward, vae.encoder.forward

    def decoder(z):
        if z.shape[-2] * z.shape[-1] * 64 <= TILE_ABOVE:
            return decode(z)
        return _tiled(decode, z, TILE // 8, OVERLAP // 8, 8)

    def encoder(x):
        if x.shape[-2] * x.shape[-1] <= TILE_ABOVE:
            return encode(x)
        return _tiled(encode, x, TILE, OVERLAP, 1 / 8)

    vae.decoder.forward, vae.encoder.forward = decoder, encoder


def on_gpu(pipe, name: str):
    """Only one of the two big models is on the card at a time: both together leave no room to work."""
    other = {"text_encoder": "conditional_transformer", "conditional_transformer": "text_encoder"}[name]
    getattr(pipe, other).to("cpu")
    torch.cuda.empty_cache()
    getattr(pipe, name).to("cuda")


def install(pipe):
    model.Ideogram4_6Attention.forward = _attention
    tr = pipe.conditional_transformer
    tr.forward = _compact_forward(tr)
    _tile_vae(pipe.autoencoder)
    encode = pipe._encode_text

    def encode_text(token_ids, position_ids, indicator):
        text = indicator[0] == LLM_TOKEN_INDICATOR
        on_gpu(pipe, "text_encoder")
        # bf16 makes the features depend on the sequence length; float32 is exact and only takes seconds
        small = [p for p in pipe.text_encoder.parameters() if p.dtype == torch.bfloat16]
        try:
            for p in small:
                p.data = p.data.float()
            return encode(token_ids[:, text], position_ids[:, text], indicator[:, text])
        finally:
            for p in small:
                p.data = p.data.to(torch.bfloat16)
            on_gpu(pipe, "conditional_transformer")

    pipe._encode_text = encode_text
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()


@contextlib.contextmanager
def fast_text_encoder(pipe):
    """The text encoder on the card with plain bf16 weights, for token-by-token generation."""
    enc = pipe.text_encoder
    pipe.conditional_transformer.to("cpu")
    torch.cuda.empty_cache()
    fp8 = [m for m in enc.modules() if isinstance(m, Fp8Linear)]
    rest = [m for m in enc.modules() if not isinstance(m, Fp8Linear)]

    def move(device):
        for m in rest:
            for p in m.parameters(recurse=False):
                p.data = p.data.to(device)
            for key, buf in m._buffers.items():
                if buf is not None:
                    m._buffers[key] = buf.to(device)

    try:
        for m in fp8:  # the fp8 originals stay in RAM
            weight = m.weight.to("cuda").to(torch.bfloat16) * m.weight_scale.to("cuda", torch.bfloat16)[:, None]
            bias = None if m.bias is None else m.bias.to("cuda")
            m.forward = lambda x, w=weight, b=bias: F.linear(x, w.to(x.dtype), None if b is None else b.to(x.dtype))
            del weight, bias
        move("cuda")
        yield
    finally:
        for m in fp8:
            m.__dict__.pop("forward", None)
        move("cpu")
        torch.cuda.empty_cache()
        pipe.conditional_transformer.to("cuda")
