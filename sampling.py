import jax.numpy as jnp
import jax.random as jr
from jax.sharding import NamedSharding, PartitionSpec as P
import jax
from tqdm import tqdm
from scheduling import reverse_step
from flax import nnx


def sample(model, num_samples, out_shape_hwc, schedule, mesh, rngs):
    out_shape = (num_samples,) + out_shape_hwc
    x_sharding = NamedSharding(mesh, P("data", None, None, None))  # shard batch only
    t_sharding = NamedSharding(mesh, P("data", None))              # shard batch only

    cur_x_bhwc = jr.normal(rngs.sampling(), out_shape)
    cur_x_bhwc = jax.device_put(cur_x_bhwc, x_sharding)

    for t in tqdm(range(schedule.T, 0, -1), desc="Sampling"):
        z_bhwc = jr.normal(rngs.sampling(), out_shape)
        z_bhwc = jax.device_put(z_bhwc, x_sharding)

        t_b1 = t * jnp.ones((num_samples, 1))
        t_b1 = jax.device_put(t_b1, t_sharding)

        cur_x_bhwc = reverse_step(model, cur_x_bhwc, t_b1, z_bhwc, schedule)

    return cur_x_bhwc


@nnx.jit(static_argnames=("mesh", "num_samples", "out_shape_hwc"))
def sample_v2(model, num_samples, out_shape_hwc, schedule, mesh, rngs):

    out_shape = (num_samples,) + out_shape_hwc
    x_sharding = NamedSharding(mesh, P("data", None, None, None))  # shard batch only

    root = rngs.sampling()
    init_key, noise_root = jr.split(root)

    cur_x_bhwc = jr.normal(init_key, out_shape)
    cur_x_bhwc = jax.device_put(cur_x_bhwc, x_sharding)

    def reverse_step_wrapper(i, carry):
        model, x_bhwc = carry
        t = schedule.T - i
        step_key = jr.fold_in(noise_root, t)

        z_bhwc = jr.normal(step_key, out_shape)
        t_b1 = t * jnp.ones((num_samples, 1))

        return model, reverse_step(model, x_bhwc, t_b1, z_bhwc, schedule)


    _, cur_x_bhwc = nnx.fori_loop(
        0, schedule.T, reverse_step_wrapper, (model, cur_x_bhwc)
    )

    return cur_x_bhwc



