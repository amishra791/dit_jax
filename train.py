import jax
from flax import nnx
import argparse
from utils import build_model, build_mesh, get_parameter_count, build_optimizer
from data import get_dataloader, denormalize_img, normalize_img
from scheduling import build_linear_schedule
from vae.modeling import VAE, encode_latents, decode
from sampling import sample, sample_v2
from viz import save_batch_png, save_grid_png
import yaml
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.random as jr
from loss import train_step


parser = argparse.ArgumentParser(description="Program to train model")
parser.add_argument("dataset_name", type=str, help="dataset name")
parser.add_argument("config_file_path", type=str, help="file path of configs")
args = parser.parse_args()

data = None
# Open the YAML file and load its content
with open(args.config_file_path, 'r') as file:
    try:
        data = yaml.safe_load(file)
        print(data)
    except yaml.YAMLError as e:
        print(e)

model_config = data['model']
sharding_config = model_config['sharding']
mesh = build_mesh(sharding_config)
x_sharding = NamedSharding(mesh, P("data", None, None, None))  # shard batch only
t_sharding = NamedSharding(mesh, P("data", None))              # shard batch only

rngs = nnx.Rngs(0, params=1, sampling=2)
with jax.set_mesh(mesh):
    model = build_model(model_config, mesh, rngs)
    ema_model = build_model(model_config, mesh, rngs)
    optimizer = build_optimizer(model, data['train'])

batch_size = data['train']['batch_size']
num_iters = data['train']['num_iterations']
dataloader = get_dataloader(args.dataset_name, batch_size)

schedule = build_linear_schedule(data['schedule'])
ema_decay = data['train']['ema_decay']

vae_model = None
device_0 = None
if data['model']['use_vae']:
    device_0 = jax.devices()[0]
    vae_model = VAE.from_pretrained("stabilityai/sd-vae-ft-mse")

processed_iters = 0
while processed_iters < num_iters:
    for batch_idx, batch in enumerate(dataloader):
        img_bhwc, _ = batch
        img_bhwc = normalize_img(img_bhwc.numpy())
        if vae_model is not None:
            img_bhwc = encode_latents(vae_model, img_bhwc)

        actual_batch_size = img_bhwc.shape[0]
        t_b1 = jr.randint(rngs(), (actual_batch_size, 1), minval=0, maxval=schedule.T)
        z_bhwc = jr.normal(rngs(), img_bhwc.shape)

        img_bhwc = jax.device_put(img_bhwc, x_sharding)
        t_b1 = jax.device_put(t_b1, t_sharding)
        
        loss = train_step(model, ema_model, ema_decay, optimizer, img_bhwc, t_b1, z_bhwc, schedule)
        print(f"Iter:{processed_iters}, Loss: {loss}")
        

        if processed_iters % 10000 == 0 and processed_iters > 0:
            model.eval()
            ema_model.eval()
            if vae_model is not None:
                print(
                    f"Iter Num:{processed_iters}, real latent mean/std/min/max:",
                    float(img_bhwc.mean()),
                    float(img_bhwc.std()),
                    float(img_bhwc.min()),
                    float(img_bhwc.max()),
                )
            samples_bhwc = sample_v2(
                ema_model, 
                data['viz']['num_samples'], 
                tuple(data['model']['out_shape_hwc']), 
                schedule, 
                mesh, 
                rngs
            )
            ema_model.train()
            model.train()
            # print(
            #     f"Iter Num:{processed_iters}, generated latent mean/std/min/max:",
            #     float(samples_bhwc.mean()),
            #     float(samples_bhwc.std()),
            #     float(samples_bhwc.min()),
            #     float(samples_bhwc.max()),
            # )
            if vae_model is not None:
                # Since the VAE model lives on device 0, put the sharded samples all on that device
                samples_bhwc = jax.device_put(samples_bhwc, device_0)
                samples_bhwc = decode(vae_model, samples_bhwc)

                # print(
                #     f"Iter Num:{processed_iters}, decoded sample mean/std/min/max:",
                #     float(samples_bhwc.mean()),
                #     float(samples_bhwc.std()),
                #     float(samples_bhwc.min()),
                #     float(samples_bhwc.max()),
                # )

            samples_bhwc = jnp.clip(samples_bhwc, min=-1.0, max=1.0)
            samples_bhwc = denormalize_img(samples_bhwc)
            
            # print(
            #     f"Iter Num:{processed_iters}, final save tensor [0,1] mean/std/min/max:",
            #     float(samples_bhwc.mean()),
            #     float(samples_bhwc.std()),
            #     float(samples_bhwc.min()),
            #     float(samples_bhwc.max()),
            # )

            save_batch_png(samples_bhwc, data['viz']['samples_dir'])
            save_grid_png(samples_bhwc, processed_iters, data['viz']['samples_dir'])
        
        processed_iters += 1


