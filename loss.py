from flax import nnx
import jax.numpy as jnp
from scheduling import q_sample
import optax

def L_simple(model, xt_bhwc, t_b1, eps_bhwc):
    eps_hat_bhwc, _ = model(xt_bhwc, t_b1)
    loss_b = jnp.mean((eps_hat_bhwc - eps_bhwc) ** 2, axis=(1, 2, 3))
    return jnp.mean(loss_b)

@nnx.jit
def train_step(model, ema_model, ema_decay, optimizer, x0_bhwc, t_b1, z_bhwc, schedule):

    xt_bhwc = q_sample(x0_bhwc, t_b1, z_bhwc, schedule)
    
    grad_fn = nnx.value_and_grad(L_simple, has_aux=False)
    loss, grads = grad_fn(model, xt_bhwc, t_b1, z_bhwc)
    optimizer.update(model, grads)

    step = 1.0 - ema_decay
    cur_params = nnx.state(model, nnx.Param)
    ema_params = nnx.state(ema_model, nnx.Param)
    new_ema_params = optax.incremental_update(
        new_tensors=cur_params,
        old_tensors=ema_params,
        step_size=step,
    )

    nnx.update(ema_model, new_ema_params)

    return loss