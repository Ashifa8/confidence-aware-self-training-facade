"""
datasets.py

Dataset and augmentation code for the CMP Facade experiments.

Three things are defined here:

* `FacadeDataset` reads an image and its mask from the prepared folder and
  applies either the weak or the strong augmentation pipeline.
* The augmentation functions themselves, kept deliberately simple (PIL and
  NumPy only) so that no extra library version can change the behaviour
  between runs.
* `cutmix_batch`, which pastes a rectangle of one image onto another. It is
  used only for the unlabeled stream in semi-supervised training.

Two conventions are used everywhere in this project:

* Class IDs are 0..11 and the ignore value is 255. Every pixel created by
  padding or cropping outside the image is set to 255 so that it is left out
  of the loss and of every metric.
* "Weak" augmentation is the geometric one (scale, crop, flip) and is applied
  to the view that produces the pseudo-label. "Strong" augmentation adds
  photometric changes (colour jitter, grayscale, blur) and is applied to the
  view the student learns from. This split follows FixMatch and UniMatch;
  the pseudo-label must come from the easier view, otherwise it is unreliable.
"""

import os
import random

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset

IGNORE_INDEX = 255

# Statistics of the ImageNet training set. The encoder was pretrained with
# these, so the inputs have to be scaled the same way or the pretrained
# features do not transfer.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def random_scale(image, mask, min_scale, max_scale):
    """
    Resize the image and mask together by a random factor.

    Scale jitter is the main geometric augmentation for segmentation: it
    teaches the network that a window can appear at many sizes. The mask uses
    nearest-neighbour resizing because averaging class IDs would invent
    classes that do not exist.

    Args:
        image (PIL.Image): RGB image.
        mask (PIL.Image): single-channel mask with class IDs.
        min_scale (float): smallest factor, e.g. 0.5.
        max_scale (float): largest factor, e.g. 2.0.

    Returns:
        tuple[PIL.Image, PIL.Image]: the resized image and mask.
    """
    scale = random.uniform(min_scale, max_scale)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.BILINEAR), mask.resize(size, Image.NEAREST)


def pad_to_size(image, mask, crop_size):
    """
    Pad the image and mask so that both are at least `crop_size` in each side.

    After downscaling, many CMP images are smaller than the crop, and 166 of
    them are already shorter than 512 pixels before any augmentation. The
    image is padded with black and the mask with 255, so the padded area is
    ignored by the loss rather than being learned as a class.

    Args:
        image (PIL.Image): RGB image.
        mask (PIL.Image): mask with class IDs.
        crop_size (int): the side length the crop will need.

    Returns:
        tuple[PIL.Image, PIL.Image]: the padded image and mask.
    """
    pad_w = max(0, crop_size - image.width)
    pad_h = max(0, crop_size - image.height)
    if pad_w == 0 and pad_h == 0:
        return image, mask
    border = (0, 0, pad_w, pad_h)  # left, top, right, bottom
    image = ImageOps.expand(image, border, fill=0)
    mask = ImageOps.expand(mask, border, fill=IGNORE_INDEX)
    return image, mask


def random_crop(image, mask, crop_size):
    """
    Cut a random square of side `crop_size` from the same place in both inputs.

    Args:
        image (PIL.Image): RGB image, at least `crop_size` in each side.
        mask (PIL.Image): matching mask.
        crop_size (int): side length of the crop.

    Returns:
        tuple[PIL.Image, PIL.Image]: the cropped image and mask.
    """
    left = random.randint(0, image.width - crop_size)
    top = random.randint(0, image.height - crop_size)
    box = (left, top, left + crop_size, top + crop_size)
    return image.crop(box), mask.crop(box)


def random_hflip(image, mask, probability=0.5):
    """
    Mirror the image and mask left to right with the given probability.

    Only horizontal flipping is used. CMP images are rectified and upright,
    so a vertical flip would produce facades that cannot occur, which would
    make the task harder without adding anything useful.

    Args:
        image (PIL.Image): RGB image.
        mask (PIL.Image): matching mask.
        probability (float): chance of flipping.

    Returns:
        tuple[PIL.Image, PIL.Image]: possibly flipped image and mask.
    """
    if random.random() < probability:
        return image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
    return image, mask


def photometric_augment(image):
    """
    Apply colour-based changes to the image only; the mask is unaffected.

    Following AugSeg (Zhao et al., CVPR 2023), a random subset of operations
    is applied with random strength rather than a fixed chain. The operations
    are colour jitter, conversion to grayscale and Gaussian blur.

    Args:
        image (PIL.Image): RGB image.

    Returns:
        PIL.Image: the augmented image.
    """
    from PIL import ImageEnhance

    if random.random() < 0.8:
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast,
                         ImageEnhance.Color, ImageEnhance.Sharpness):
            if random.random() < 0.5:
                image = enhancer(image).enhance(random.uniform(0.5, 1.5))
    if random.random() < 0.2:
        image = image.convert("L").convert("RGB")
    if random.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))
    return image


def to_tensors(image, mask, normalize=True):
    """
    Convert a PIL image and mask into tensors.

    With `normalize` on, the image is scaled to 0..1 and then standardised
    with the ImageNet mean and standard deviation. With it off, the image is
    only scaled to 0..1. The switch exists so the project can measure how much
    of the convergence speed comes from matching the statistics the encoder
    was pretrained on, which is one of the questions this work set out to
    answer with its own numbers rather than by repeating folklore.

    Args:
        image (PIL.Image): RGB image.
        mask (PIL.Image): mask with class IDs and 255 for ignore.
        normalize (bool): apply the ImageNet statistics.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: image of shape (3, H, W) as float,
        and mask of shape (H, W) as int64 for the loss.
    """
    array = np.asarray(image, dtype=np.float32) / 255.0
    if normalize:
        array = (array - np.asarray(IMAGENET_MEAN, dtype=np.float32)) \
            / np.asarray(IMAGENET_STD, dtype=np.float32)
    image_tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64))
    return image_tensor, mask_tensor


class FacadeDataset(Dataset):
    """
    Read prepared CMP Facade images and masks listed in a split file.

    The dataset works in three modes:

    * `train`: random scale, pad, random crop and horizontal flip. This is the
      weak pipeline, used for all supervised training.
    * `train_strong`: the weak pipeline plus photometric augmentation. It
      returns the weak view, the strong view and the mask, so that the same
      crop can be seen twice by a student and a teacher.
    * `eval`: no augmentation at all. The full image is returned, so batch
      size must be 1 unless all images happen to share a size.
    """

    def __init__(self, root, ids, mode="train", crop_size=512,
                 min_scale=0.5, max_scale=2.0, normalize=True, photometric=False):
        """
        Args:
            root (str): folder holding the prepared images and masks.
            ids (list[str]): image IDs, as written by make_splits.py.
            mode (str): "train", "train_strong" or "eval".
            crop_size (int): side of the training crop.
            min_scale (float): lower bound of the scale jitter.
            max_scale (float): upper bound of the scale jitter.
            normalize (bool): standardise with the ImageNet statistics.
            photometric (bool): in "train" mode, also apply the random-
                intensity photometric augmentation. This is the AugSeg idea
                (Zhao et al., CVPR 2023) used here on the labelled images to
                reduce overfitting when only a few dozen are available.
        """
        if mode not in ("train", "train_strong", "eval"):
            raise ValueError(f"Unknown mode: {mode}")
        self.root = root
        self.ids = list(ids)
        self.mode = mode
        self.crop_size = crop_size
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.normalize = normalize
        self.photometric = photometric

    def __len__(self):
        """Return how many images this split contains."""
        return len(self.ids)

    def _load(self, index):
        """
        Open the image and mask for one entry of the split.

        Args:
            index (int): position in the ID list.

        Returns:
            tuple[PIL.Image, PIL.Image]: the RGB image and its mask.
        """
        stem = os.path.join(self.root, self.ids[index])
        return Image.open(stem + ".jpg").convert("RGB"), Image.open(stem + ".png")

    def __getitem__(self, index):
        """
        Return one augmented sample.

        Returns:
            dict: always contains "id" and "mask". In "eval" and "train" mode
            it contains "image"; in "train_strong" mode it contains
            "image_weak" and "image_strong" instead.
        """
        image, mask = self._load(index)

        if self.mode == "eval":
            image_tensor, mask_tensor = to_tensors(image, mask, self.normalize)
            return {"image": image_tensor, "mask": mask_tensor, "id": self.ids[index]}

        image, mask = random_scale(image, mask, self.min_scale, self.max_scale)
        image, mask = pad_to_size(image, mask, self.crop_size)
        image, mask = random_crop(image, mask, self.crop_size)
        image, mask = random_hflip(image, mask)

        if self.mode == "train":
            if self.photometric:
                image = photometric_augment(image)
            image_tensor, mask_tensor = to_tensors(image, mask, self.normalize)
            return {"image": image_tensor, "mask": mask_tensor, "id": self.ids[index]}

        # train_strong: the two views share the same crop, so a pseudo-label
        # made on the weak view lines up pixel for pixel with the strong view.
        strong = photometric_augment(image)
        weak_tensor, mask_tensor = to_tensors(image, mask, self.normalize)
        strong_tensor, _ = to_tensors(strong, mask, self.normalize)
        return {
            "image_weak": weak_tensor,
            "image_strong": strong_tensor,
            "mask": mask_tensor,
            "id": self.ids[index],
        }


def cutmix_batch(images, masks, probability=0.5):
    """
    Paste a random rectangle from one sample of the batch onto another.

    CutMix forces the network to use local evidence rather than the overall
    layout of the facade, and it is the standard strong perturbation in
    semi-supervised segmentation (French et al., BMVC 2020; CutMix, Yun et
    al., ICCV 2019). Image and mask are cut in the same place, so the mask
    stays correct and no extra ignore region is created.

    Args:
        images (torch.Tensor): batch of shape (N, 3, H, W).
        masks (torch.Tensor): batch of shape (N, H, W); may be pseudo-labels.
        probability (float): chance of mixing each sample.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: the mixed images and masks.
    """
    images = images.clone()
    masks = masks.clone()
    batch_size, _, height, width = images.shape
    for i in range(batch_size):
        if random.random() >= probability:
            continue
        source = random.randrange(batch_size)
        # A rectangle covering a quarter of the area on average.
        cut_h, cut_w = height // 2, width // 2
        top = random.randint(0, height - cut_h)
        left = random.randint(0, width - cut_w)
        images[i, :, top:top + cut_h, left:left + cut_w] = \
            images[source, :, top:top + cut_h, left:left + cut_w]
        masks[i, top:top + cut_h, left:left + cut_w] = \
            masks[source, top:top + cut_h, left:left + cut_w]
    return images, masks
