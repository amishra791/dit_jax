import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from functools import partial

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


def _build_imagenet_gcs_dataset(
    split: str,
    batch_size: int,
    image_size=(256, 256),
    num_samples: int | None = None,
    shuffle_buffer_files: int = 10000,
    shuffle_buffer_examples: int = 1024,
    repeat: bool = True,
):
    """
    Streams ImageNet images directly from GCS.

    Assumptions:
      - train is currently flattened:
            gs://am-imagenet/train/*.JPEG
      - val is flat under either:
            gs://am-imagenet/val_flat/*.JPEG
    """
    if split == "train":
        file_pattern = "gs://am-imagenet/train/*/*.JPEG"
    elif split == "val":
        file_pattern = "gs://am-imagenet/val_flat/*.JPEG"
    else:
        raise ValueError(f"Unknown ImageNet split: {split}")

    # List file paths, not image tensors. Shuffling filenames is much cheaper
    # than shuffling decoded images.
    ds = tf.data.Dataset.list_files(
        file_pattern,
        shuffle=(split == "train"),
        seed=None,
    )

    if num_samples is not None:
        ds = ds.take(num_samples)

    if split == "train":
        # Shuffle filenames before reads. This keeps memory use reasonable
        # versus trying to shuffle huge decoded image tensors.
        ds = ds.shuffle(shuffle_buffer_files)

    # Parallel reads from remote storage.
    # TensorFlow recommends interleave / parallel reads for better throughput.
    ds = ds.interleave(
        lambda p: tf.data.Dataset.from_tensors(p).map(
            _decode_jpeg_from_path,
            num_parallel_calls=tf.data.AUTOTUNE,
            deterministic=False,
        ),
        cycle_length=tf.data.AUTOTUNE,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=False,
    )

    # Resize after decode.
    ds = ds.map(
        partial(resize, size=list(image_size)),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=False,
    )

    # Normalize to [-1, 1].
    ds = ds.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=False,
    )

    if split == "train":
        # Small example-level shuffle after decode/resize for better mixing.
        ds = ds.shuffle(shuffle_buffer_examples)

    if repeat:
        ds = ds.repeat()

    ds = ds.batch(batch_size, drop_remainder=True)

    # Let tf.data overlap producer/consumer work.
    ds = ds.prefetch(tf.data.AUTOTUNE)

    # Optional: allow some runtime optimization.
    options = tf.data.Options()
    options.experimental_deterministic = False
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
        return _build_imagenet_gcs_dataset(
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
    