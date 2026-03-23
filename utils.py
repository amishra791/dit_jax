import jax
from model import DiT
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from flax import nnx
import numpy as np
import jax.tree as jt
import optax

DATA_AXIS_NAME = "data"
MODEL_AXIS_NAME = "model"
AXIS_NAMES = (DATA_AXIS_NAME, MODEL_AXIS_NAME)


def build_mesh(sharding_config):
    assert sharding_config['num_devices'] == len(jax.devices())
    assert sharding_config['num_data'] * sharding_config['num_model'] == sharding_config['num_devices']

    mesh_shape = (sharding_config['num_data'], sharding_config['num_model'])
    return jax.make_mesh(mesh_shape, AXIS_NAMES)


def build_model(model_config, mesh, rngs):
    assert model_config['in_channels'] == model_config['out_shape_hwc'][-1]
    
    return DiT(
        num_blocks=model_config['num_blocks'], 
        patch_size=model_config['patch_size'],
        in_channels=model_config['in_channels'],
        d_image_embedding=model_config['d_image_embedding'],
        d_freq_embedding=model_config['d_freq_embedding'],
        d_model=model_config['d_model'],
        d_ff=model_config['d_ff'],
        num_heads=model_config['num_heads'],
        out_shape_hwc=tuple(model_config['out_shape_hwc']),
        mesh=mesh,
        rngs=rngs
    )

def get_parameter_count(model):
    params = nnx.state(model, nnx.Param)
    total_params = sum(np.prod(x.shape) for x in jt.leaves(params))
    return total_params

def build_optimizer(model, train_config):
    tx = optax.MultiSteps(optax.adam(learning_rate=1e-4), every_k_schedule=2)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    return optimizer
