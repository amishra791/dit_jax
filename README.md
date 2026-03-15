## About

This is an implementation of *Scalable Diffusion Models with Transformers*. Paper link is 
[here](https://arxiv.org/abs/2212.09748).

Currently supported datasets are MNIST and CelebA-HQ. You can see the generated samples in
`mnist_samples/` and `celeba_samples` respectively.


### Train
`python -m dit_jax.train {dataset_name} {path_to_config}`

### Results

Look at the nice CelebA samples!

<img src="https://github.com/amishra791/dit_jax/blob/main/celeba_samples/sample_grid_200000.png" alt="Alt text" width="800" height="800">

### TODO

1. Add FID statistics
2. Migrate from Pytorch -> TFDS for dataloading
