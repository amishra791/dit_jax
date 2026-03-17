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

    d = get_dataset('celeba', 128)
    for idx, batch in enumerate(d):
        print(idx)
        img_bhwc = batch['image']
        print(type(img_bhwc))
        break
    