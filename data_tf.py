import os 
from glob import glob

os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from functools import partial

tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.threading.set_intra_op_parallelism_threads(1)

def preprocess(batch):
    """
    normalizes from [0, 255] -> [-1, 1]
    
    :param img_batch: Batch of images
    """
    x = 2 * (tf.cast(batch["image"], tf.float32) / 255.0) - 1
    return {"image": x}

def resize(batch, size):
    """
    resizes an image
    
    :param img_batch: Batch of images
    :param size: Shape to size it too
    """
    x = tf.image.resize(batch["image"], size)
    return {"image": x}

def denormalize_img(img_batch):
    """
    (de)-normalizes from [-1, 1] -> [0, 1]
    
    :param img_batch: Batch of images
    """
    return (img_batch + 1) / 2

def _decode_jpeg_from_path(path):
    """
    Reads a JPEG from a gs:// path and returns {"image": uint8_image}.
    """
    bytes_ = tf.io.read_file(path)
    image = tf.io.decode_jpeg(bytes_, channels=3)  # ImageNet images are JPEGs
    image.set_shape([None, None, 3])
    return {"image": image}


def _build_imagenet_local_dataset(
    split: str,
    batch_size: int,
    image_size=(256, 256),
    num_samples: int | None = None,
    repeat: bool = True,
):
    if split == "train":
        filenames = sorted(glob("/mnt/disks/imagenet/train/*/*.JPEG"))
    elif split == "val":
        filenames = sorted(glob("/mnt/disks/imagenet/val_flat/*.JPEG"))
    else:
        raise ValueError(f"Unknown ImageNet split: {split}")

    if num_samples is not None:
        filenames = filenames[:num_samples]

    ds = tf.data.Dataset.from_tensor_slices(filenames)

    if split == "train":
        ds = ds.shuffle(min(len(filenames), 4096))

    ds = ds.map(_decode_jpeg_from_path, num_parallel_calls=2, deterministic=False)
    ds = ds.map(partial(resize, size=list(image_size)), num_parallel_calls=1, deterministic=False)
    ds = ds.map(preprocess, num_parallel_calls=1, deterministic=False)

    if repeat:
        ds = ds.repeat()

    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.prefetch(tf.data.AUTOTUNE)   # or tf.data.AUTOTUNE once stable

    options = tf.data.Options()
    options.experimental_deterministic = False
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    ds = ds.with_options(options)

    return tfds.as_numpy(ds)


def get_dataset(dataset: str, batch_size : int, num_samples: int | None = None):
    if dataset == 'mnist':
        mnist_data = tfds.load(
            name="mnist",
            split="train",
            batch_size=batch_size,
            as_supervised=False,
            shuffle_files=True,
        )
        mnist_data = mnist_data.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

        if num_samples is not None:
            mnist_data = mnist_data.take(num_samples)

        mnist_data = mnist_data.shuffle(1000).repeat()
        mnist_data = mnist_data.prefetch(tf.data.AUTOTUNE)
        mnist_data = tfds.as_numpy(mnist_data)
        return mnist_data
    elif dataset == 'celeba':
        celeba_data = tfds.load(
            'celeb_a', 
            split='train', 
            batch_size=batch_size,
            as_supervised=False,
            shuffle_files=True,
            download=True
        )
        celeba_data = celeba_data.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        celeba_data = celeba_data.map(partial(resize, size=[256, 256]), num_parallel_calls=tf.data.AUTOTUNE)

        if num_samples is not None:
            celeba_data = celeba_data.take(num_samples)

        celeba_data = celeba_data.shuffle(1000).repeat()
        celeba_data = celeba_data.prefetch(tf.data.AUTOTUNE)
        celeba_data = tfds.as_numpy(celeba_data)
        return celeba_data
    elif dataset == "imagenet":
        return _build_imagenet_local_dataset(
            split="train",
            batch_size=batch_size,
            num_samples=num_samples,
        )
    else:
        raise NotImplementedError(f"Dataset {dataset} not implemented.") 


if __name__ == '__main__':
    print('fo')
    # ds = tfds.load(
    #     'imagenet2012', 
    #     split='train', 
    #     batch_size=128,
    #     as_supervised=False,
    #     shuffle_files=True,
    #     download=True
    # )
    # ds = ds.prefetch(tf.data.AUTOTUNE)
    # # ds = ds.map(partial(resize, size=[256, 256]), num_parallel_calls=tf.data.AUTOTUNE)
    # ds = tfds.as_numpy(ds)
    
    # for batch in ds:
    #     print(type(batch))
    #     print(batch.keys())
    #     img_bhwc = batch['image']
    #     print(img_bhwc.shape)
    #     # print(np.min(img_bhwc), np.max(img_bhwc), np.mean(img_bhwc), np.std(img_bhwc))
    #     # break

    d = get_dataset('imagenet', 128)
    for idx, batch in enumerate(d):
        print(idx)
        img_bhwc = batch['image']
        print(type(img_bhwc))
        print(img_bhwc.shape)
        # break
    