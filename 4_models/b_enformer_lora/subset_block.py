"""Exact speed-up for the LAST transformer block of Enformer (enformer_pytorch layout): only the tokens the readout
needs (the copy's own bins) are computed as queries, feed-forward and pointwise outputs; keys and values still use
every token. Equal to running the full block and indexing (test()).

block = Sequential(Residual(Sequential(LayerNorm, Attention, Dropout)), Residual(Sequential(LayerNorm, Linear, Dropout,
ReLU, Linear, Dropout))); dropout layers are in eval mode here (backbone always eval).
"""
import torch
from einops import rearrange


def attention_rows(att, xn, idx):
    """att: Attention module; xn (n, d) layer-normed input; idx (m,) query tokens -> (m, d) attention output."""
    n, h = xn.shape[0], att.heads
    q = att.to_q(xn[idx])
    k, v = att.to_k(xn), att.to_v(xn)
    q = rearrange(q, "m (h d) -> h m d", h=h) * att.scale
    k = rearrange(k, "n (h d) -> h n d", h=h)
    v = rearrange(v, "n (h d) -> h n d", h=h)
    content = torch.einsum("h i d, h j d -> h i j", q + att.rel_content_bias[0], k)
    pos = _positions(att, n, xn)
    rel_k = rearrange(att.to_rel_k(pos), "p (h d) -> h p d", h=h)                 # (h, 2n - 1, d)
    rel = torch.einsum("h i d, h p d -> h i p", q + att.rel_pos_bias[0], rel_k)  # (h, m, 2n - 1)
    col = torch.arange(n, device=xn.device)[None] + (n - 1) - idx[:, None]       # shifted[i, j] = raw[i, j + n - 1 - i]
    rel = rel.gather(2, col[None].expand(h, -1, -1))
    attn = (content + rel).softmax(-1)
    out = torch.einsum("h i j, h j d -> h i d", attn, v)
    return att.to_out(rearrange(out, "h m d -> m (h d)"))


def _positions(att, n, x):
    import enformer_pytorch.modeling_enformer as M
    return M.get_positional_embed(n, att.num_rel_pos_features, x.device, use_tf_gamma=att.use_tf_gamma,
                                  dtype=att.to_rel_k.weight.dtype)


def block_rows(block, x, idx):
    """block output at tokens idx: x (n, d) -> (m, d)."""
    a = block[0].fn                          # LayerNorm, Attention, Dropout
    y = x[idx] + a[2](attention_rows(a[1], a[0](x), idx))
    return block[1].fn(y) + y


def test():
    """One cached window through blocks 9 and 10: the full last block, indexed, against block_rows (one GPU; needs the
    block-9 cache of ../a_features/enformer_embed.py)."""
    import sys
    from pathlib import Path

    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a_features"))
    import enformer_embed as EE
    import feat_config as C
    m = EE.load_model()
    x = torch.from_numpy(np.asarray(np.load(C.ENF_CACHE9 / "cache_s0.f16.npy", mmap_mode="r")[3, 0])).cuda().float()
    idx = torch.tensor([320, 321, 700, 701, 702, 1215], device="cuda")
    with torch.no_grad():
        x9 = m.transformer[9](x[None])[0]
        full = m.transformer[10](x9[None])[0][idx]
        sub = block_rows(m.transformer[10], x9, idx)
    print("max |full - subset| / max |full|:", float((full - sub).abs().max() / full.abs().max()))


if __name__ == "__main__":
    test()
