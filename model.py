from flax import nnx
import jax.numpy as jnp
from jax import lax
import jax.nn as nn
import math
from jax.sharding import Mesh


def get_1d_sincos_pos_embed(d_embed: int, positions, max_period: int = 10000):
    """
    Embeds the passed in positions. 0 <= t < max_period.

    Returns an array of shape [B, D], where D is the d_embed.

    :param positions: positions with shape [B, 1] where B is a batch like dimension.
    """
    assert d_embed % 2 == 0
    half = d_embed // 2
    freq = jnp.exp(-jnp.log(max_period) * jnp.arange(0, half) / half)
    args = positions * freq[None, :]
    return jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)


def get_2d_sincos_pos_embed(
    d_model: int, grid_h: int, grid_w: int, max_period: float = 10000.0
):
    """
    returns pos_ld with shape (L, d_model) where L = grid_h * grid_w
    Token order is row-major: (0,0), (0,1), ..., (0,grid_w-1), (1,0), ...
    which matches a typical patchify that enumerates h then w.
    """
    assert d_model % 4 == 0
    # We split D into y-part and x-part
    d_y = d_model // 2
    d_x = d_y

    ys = jnp.arange(grid_h)
    xs = jnp.arange(grid_w)
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")  # both (grid_h, grid_w)

    pos_y = yy.reshape(-1).astype(jnp.float32)  # (L,)
    pos_x = xx.reshape(-1).astype(jnp.float32)  # (L,)

    emb_y = get_1d_sincos_pos_embed(
        d_y, pos_y[:, None], max_period=max_period
    )  # (L, d_y)
    emb_x = get_1d_sincos_pos_embed(
        d_x, pos_x[:, None], max_period=max_period
    )  # (L, d_x)
    return jnp.concatenate([emb_y, emb_x], axis=-1)  # (L, d_model)


class TimestampEmbedding(nnx.Module):

    def __init__(self, d_freq_embedding: int, mesh: Mesh, rngs: nnx.Rngs):
        assert d_freq_embedding % 2 == 0
        self.d_freq_embedding = d_freq_embedding
        self.linear_1 = nnx.Linear(
            self.d_freq_embedding, 
            self.d_freq_embedding, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )
        self.linear_2 = nnx.Linear(
            self.d_freq_embedding, 
            self.d_freq_embedding, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )

    def __call__(self, t_b1):
        timestamp_embeddings = get_1d_sincos_pos_embed(self.d_freq_embedding, t_b1)
        out = self.linear_1(timestamp_embeddings)
        out = nnx.silu(out)
        out = self.linear_2(out)
        return out


class Patchify(nnx.Module):

    def __init__(
        self, patch_size: int, in_channels: int, d_image_embedding: int, mesh: Mesh, rngs: nnx.Rngs
    ):
        self.patch_size = patch_size
        self.in_features = in_channels
        self.d_image_embedding = d_image_embedding

        self.linear = nnx.Linear(
            patch_size**2 * in_channels, 
            self.d_image_embedding, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )

    def __call__(self, x_bhwc):
        b, h, w, c = x_bhwc.shape
        assert h % self.patch_size == 0
        assert w % self.patch_size == 0
        assert c == self.in_features

        x_bhpwpc = jnp.reshape(
            x_bhwc,
            (
                b,
                h // self.patch_size,
                self.patch_size,
                w // self.patch_size,
                self.patch_size,
                c,
            ),
        )
        x_bhwppc = jnp.permute_dims(x_bhpwpc, (0, 1, 3, 2, 4, 5))
        num_tokens = (h // self.patch_size) * (w // self.patch_size)
        x_blppc = lax.collapse(x_bhwppc, 1, 3)
        assert x_blppc.shape[1] == num_tokens

        x_bld = lax.collapse(x_blppc, 2)
        x_bld = self.linear(x_bld)

        return x_bld


class MultiHeadSelfAttn(nnx.Module):

    def __init__(self, d_model: int, num_heads: int, mesh: Mesh, rngs: nnx.Rngs):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.qkv_proj = nnx.Linear(
            d_model, 
            3 * d_model, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )
        self.out_proj = nnx.Linear(
            num_heads * (d_model // num_heads), 
            d_model, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )

    def __call__(self, x_bld):
        b, l, d = x_bld.shape
        d_head = d // self.num_heads
        q_bld, k_bld, v_bld = jnp.split(self.qkv_proj(x_bld), 3, axis=-1)

        q_blhd = q_bld.reshape(b, l, self.num_heads, d_head)
        k_blhd = k_bld.reshape(b, l, self.num_heads, d_head)
        v_blhd = v_bld.reshape(b, l, self.num_heads, d_head)

        scores_bhlm = jnp.einsum("blhd,bmhd->bhlm", q_blhd, k_blhd)  # l = m
        scores_bhlm = scores_bhlm / jnp.sqrt(self.d_model // self.num_heads)
        attn_bhlm = nn.softmax(scores_bhlm, axis=-1)
        out_blhd = jnp.einsum("bhlm,bmhd->blhd", attn_bhlm, v_blhd)  # l = m
        out_bld = jnp.reshape(out_blhd, (b, l, d))

        out_bld = self.out_proj(out_bld)

        return out_bld


class DiTBlock(nnx.Module):

    def __init__(
        self,
        d_freq_embedding: int,
        d_model: int,
        d_ff: int,
        num_heads: int,
        mesh: Mesh,
        rngs: nnx.Rngs,
    ):
        assert d_model % num_heads == 0
        self.d_freq_embedding = d_freq_embedding
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff

        self.ada_mlp = nnx.Linear(
            d_freq_embedding,
            6 * d_model,
            kernel_init=nnx.with_partitioning(nnx.initializers.constant(0), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs,
        )
        self.ln_attn = nnx.LayerNorm(
            d_model, use_scale=False, use_bias=False, rngs=rngs
        )
        self.mha = MultiHeadSelfAttn(d_model, num_heads, mesh, rngs=rngs)
        self.ln_ff = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        self.ff = nnx.Linear(
            d_model, 
            d_ff, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )
        self.ff_proj = nnx.Linear(
            d_ff, 
            d_model, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs
        )

    def _scale_and_shift(self, x_bld, scale_bd, shift_bd):
        """
        Computes x_bld * (1 + scale[:,None,:]) + shift[:,None,:].
        At init when scale and shift are 0, it's equivalent to the identity.
        """
        return x_bld * (1 + scale_bd[:, None, :]) + shift_bd[:, None, :]

    def _gate(self, x_bld, gate_bd):
        """
        Computes x_bld * gate[:,None,:].
        """
        return x_bld * gate_bd[:, None, :]

    def __call__(self, x_bld, c_bd):
        """
        :param x_bld: Tokens from patched images, which should already be
          projected onto d_model. Shape [B, L, d_model]
        :param c_bd: Embeddings of timestamps. Shape [B, d_freq_embedding]
        """
        ada_modulation_params = self.ada_mlp(c_bd)
        (
            gamma_attn_bd,
            beta_attn_bd,
            gate_attn_bd,
            gamma_ff_bd,
            beta_ff_bd,
            gate_ff_bd,
        ) = jnp.split(ada_modulation_params, 6, axis=-1)

        out_bld = self.ln_attn(x_bld)
        out_bld = self._scale_and_shift(out_bld, gamma_attn_bd, beta_attn_bd)
        out_bld = self.mha(out_bld)
        out_bld = self._gate(out_bld, gate_attn_bd)

        attn_out_bld = x_bld + out_bld

        out_bld = self.ln_ff(attn_out_bld)
        out_bld = self._scale_and_shift(out_bld, gamma_ff_bd, beta_ff_bd)
        out_bld = self.ff(out_bld)
        out_bld = nnx.silu(out_bld)
        out_bld = self.ff_proj(out_bld)
        out_bld = self._gate(out_bld, gate_ff_bd)

        return attn_out_bld + out_bld


class DiTRegressor(nnx.Module):
    """
    DiT regressor head.
    """

    def __init__(
        self, d_model: int, patch_size: int, out_shape_hwc: tuple, mesh: Mesh, rngs: nnx.Rngs
    ):
        h, w, c = out_shape_hwc
        assert h % patch_size == 0
        assert w % patch_size == 0

        self.d_model = d_model
        self.patch_size = patch_size
        self.out_shape_hwc = nnx.static(out_shape_hwc)
        self.hwc_prod = math.prod(out_shape_hwc)
        self.ln = nnx.LayerNorm(d_model, use_scale=False, use_bias=False, rngs=rngs)
        self.linear = nnx.Linear(
            d_model,
            2 * self.patch_size**2 * c,
            kernel_init=nnx.with_partitioning(nnx.initializers.constant(0), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs,
        )

    def _depatchify(self, x_blq):
        """
        Reverses the patching operation, see Patchify module for more information.

        Takes an image of shape [B, L, P*P*C] and turns it into [B, H, W, C].

        :param x_blq: The patched image outputs.
        """
        b, l, q = x_blq.shape
        h, w, c = self.out_shape_hwc
        p = self.patch_size
        assert l == (h // p) * (w // p)
        x_bhwq = jnp.reshape(x_blq, (b, h // p, w // p, q))
        x_bhwppc = jnp.reshape(x_bhwq, (b, h // p, w // p, p, p, c))
        x_bhpwpc = jnp.permute_dims(x_bhwppc, (0, 1, 3, 2, 4, 5))
        x_bhwc = jnp.reshape(x_bhpwpc, (b, h, w, c))

        return x_bhwc

    def __call__(self, x_bld):
        out_bld = self.ln(x_bld)
        out_blq = self.linear(out_bld)

        eps_blq, v_blq = jnp.split(out_blq, 2, axis=-1)

        eps_bhwc = self._depatchify(eps_blq)
        v_bhwc = self._depatchify(v_blq)

        return eps_bhwc, v_bhwc


class DiT(nnx.Module):

    def __init__(
        self,
        num_blocks: int,
        patch_size: int,
        in_channels: int,
        d_image_embedding: int,
        d_freq_embedding: int,
        d_model: int,
        d_ff: int,
        num_heads: int,
        out_shape_hwc: tuple,
        mesh: Mesh,
        rngs: nnx.Rngs,
    ):

        # This is so that we can compute 2d positional embeddings nicely without 
        # padding logic
        assert d_model % 4 == 0

        self.d_model = d_model
        self.patch_size = patch_size
        self.out_shape_hwc = nnx.static(out_shape_hwc)
        h, w, _ = out_shape_hwc
        self.img_pos_ld = get_2d_sincos_pos_embed(
            self.d_model, h // self.patch_size, w // self.patch_size
        )

        self.patchify = Patchify(patch_size, in_channels, d_image_embedding, mesh, rngs)
        self.t_embedder = TimestampEmbedding(d_freq_embedding, mesh, rngs=rngs)
        self.image_proj = nnx.Linear(
            d_image_embedding, 
            d_model, 
            kernel_init=nnx.with_partitioning(nnx.initializers.xavier_uniform(), (None, 'model')),
            bias_init=nnx.with_partitioning(nnx.initializers.zeros_init(), ('model',)),
            rngs=rngs)

        self.dit_blocks = nnx.List(
            [
                DiTBlock(d_freq_embedding, d_model, d_ff, num_heads, mesh, rngs=rngs)
                for _ in range(num_blocks)
            ]
        )

        self.dit_regressor = DiTRegressor(d_model, patch_size, out_shape_hwc, mesh, rngs=rngs)

    def __call__(self, x_bhwc, t_b1):
        """
        :param x_bhwc: Batch of images
        :param t_b1: Batch of timestamps
        """
        img_embedding_bld = self.patchify(x_bhwc)
        t_bd = self.t_embedder(t_b1)

        image_proj_bld = self.image_proj(img_embedding_bld)
        out_bld = image_proj_bld + self.img_pos_ld[None, ...]

        for dit_block in self.dit_blocks:
            out_bld = dit_block(out_bld, t_bd)

        eps_bhwc, v_bhwc = self.dit_regressor(out_bld)

        assert eps_bhwc.shape[1:] == self.out_shape_hwc
        assert v_bhwc.shape[1:] == self.out_shape_hwc

        return eps_bhwc, v_bhwc
