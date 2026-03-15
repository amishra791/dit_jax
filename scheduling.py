import jax.numpy as jnp
from flax.struct import dataclass
from jax.typing import ArrayLike
from flax import nnx

@dataclass
class LinearSchedule: 
    T: int
    betas: ArrayLike
    alphas: ArrayLike
    alpha_overlines: ArrayLike


def build_linear_schedule(schedule_config) -> LinearSchedule:
    beta_start = schedule_config['beta_start']
    beta_end = schedule_config['beta_end']
    T = schedule_config['T']

    betas = jnp.linspace(beta_start, beta_end, T)
    alphas = 1 - betas
    alpha_overlines = jnp.cumprod(alphas)

    return LinearSchedule(
        T=T,
        betas=betas,
        alphas=alphas,
        alpha_overlines=alpha_overlines
    )


def q_sample(x0_bhwc, t_b1, z_bhwc, schedule):
    """
    Computes q(x_t | x_0).
    """
    t_b = jnp.squeeze(t_b1, axis=-1).astype(jnp.int32)
    abar_b111 = schedule.alpha_overlines[t_b - 1][:, None, None, None]
    return jnp.sqrt(abar_b111) * x0_bhwc + jnp.sqrt(1 - abar_b111) * z_bhwc

def compute_forward_posterior_mean(eps_pred_bhwc, xt_bhwc, t_b1, schedule):
    t_b = jnp.squeeze(t_b1, axis=-1).astype(jnp.int32)

    beta_b111 = schedule.betas[t_b - 1][:, None, None, None]
    alpha_b111 = schedule.alphas[t_b - 1][:, None, None, None]
    alphabar_b111 = schedule.alpha_overlines[t_b - 1][:, None, None, None]

    return (1.0 / jnp.sqrt(alpha_b111)) * (
        xt_bhwc - (beta_b111 / jnp.sqrt(1 - alphabar_b111)) * eps_pred_bhwc
    )

@nnx.jit
def reverse_step(model, xt_bhwc, t_b1, z_bhwc, schedule):
    t_b = jnp.squeeze(t_b1, axis=-1).astype(jnp.int32)
    eps_pred_bhwc, _ = model(xt_bhwc, t_b1)

    mean_bhwc = compute_forward_posterior_mean(
        eps_pred_bhwc, xt_bhwc, t_b1, schedule
    )
    var_b111 = schedule.betas[t_b - 1][:, None, None, None]

    # zero out noise on final step
    sigma_b111 = jnp.sqrt(var_b111)
    sigma_b111 = jnp.where(
        (t_b > 1)[:, None, None, None],
        sigma_b111,
        0.0,
    )

    return mean_bhwc + sigma_b111 * z_bhwc


