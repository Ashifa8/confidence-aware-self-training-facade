"""
make_splits.py

Create the data splits for the whole project and write them as text files.

1. One fixed train / validation / test split (default 70 / 10 / 20 percent).
   CMP Facade has no official split, so we fix ours with a seed and release
   the files, which lets other people reproduce the numbers.
2. For each experiment seed, labelled subsets of the training set with
   10 %, 20 % and 30 % of the images. The subsets are nested
   (10 % is inside 20 %, which is inside 30 %), so adding labels never removes
   an image that was labelled before. Everything in the training set that is
   not in the labelled subset becomes the unlabelled set for that ratio.

The validation and test sets stay the same for all seeds; only the choice of
labelled images changes between seeds.

Usage:
    python make_splits.py /path/to/dataset --out splits

Output layout:
    splits/train.txt  splits/val.txt  splits/test.txt
    splits/seed0/labeled_10.txt   splits/seed0/unlabeled_10.txt
    splits/seed0/labeled_20.txt   ...
"""

import argparse
import glob
import os
import random


def find_image_ids(root):
    """
    Collect every image that has both a .jpg file and a .png label mask.

    The ID of an image is its path relative to `root` without the extension,
    for example "base/cmp_b0001". Using the relative path keeps base and
    extended images apart even if two files share a name.

    Args:
        root (str): folder that contains the extracted dataset.

    Returns:
        list[str]: sorted image IDs (sorted so the result does not depend on
        the order in which the operating system lists files).
    """
    ids = []
    for img_path in glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True):
        stem = os.path.splitext(img_path)[0]
        if os.path.exists(stem + ".png"):
            ids.append(os.path.relpath(stem, root).replace(os.sep, "/"))
    return sorted(ids)


def split_train_val_test(ids, val_frac, test_frac, seed):
    """
    Shuffle the image IDs once and cut them into train, validation and test.

    Args:
        ids (list[str]): all image IDs.
        val_frac (float): fraction for validation, e.g. 0.10.
        test_frac (float): fraction for testing, e.g. 0.20.
        seed (int): seed for the shuffle; fixed so the split never changes.

    Returns:
        tuple[list, list, list]: (train IDs, validation IDs, test IDs).
    """
    shuffled = list(ids)
    random.Random(seed).shuffle(shuffled)
    n_test = round(len(shuffled) * test_frac)
    n_val = round(len(shuffled) * val_frac)
    test = shuffled[:n_test]
    val = shuffled[n_test:n_test + n_val]
    train = shuffled[n_test + n_val:]
    return sorted(train), sorted(val), sorted(test)


def make_labeled_subsets(train_ids, ratios, seed):
    """
    Choose which training images count as labelled for each ratio.

    The training IDs are shuffled once with `seed`, and each ratio takes the
    first k images of that order. Because every ratio reads from the start of
    the same order, the subsets are nested automatically.

    Args:
        train_ids (list[str]): IDs of the training set.
        ratios (list[int]): labelled percentages, e.g. [10, 20, 30].
        seed (int): experiment seed (0, 1, 2); gives a different labelled set.

    Returns:
        dict[int, tuple[list, list]]: ratio -> (labelled IDs, unlabelled IDs).
    """
    order = list(train_ids)
    random.Random(seed).shuffle(order)
    subsets = {}
    for ratio in ratios:
        k = max(1, round(len(order) * ratio / 100))
        subsets[ratio] = (sorted(order[:k]), sorted(order[k:]))
    return subsets


def write_list(path, ids):
    """
    Write image IDs to a text file, one per line.

    Args:
        path (str): output file; parent folders are created if needed.
        ids (list[str]): IDs to write.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(ids) + "\n")


def main():
    """Parse the command line, build all splits and write them to disk."""
    parser = argparse.ArgumentParser(description="Create CMP Facade splits.")
    parser.add_argument("root", help="folder with the extracted dataset")
    parser.add_argument("--out", default="splits", help="output folder")
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed of the fixed train/val/test split")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="experiment seeds for the labelled subsets")
    parser.add_argument("--ratios", type=int, nargs="+", default=[10, 20, 30])
    args = parser.parse_args()

    ids = find_image_ids(args.root)
    if not ids:
        raise SystemExit(f"No image/mask pairs found under {args.root}")

    train, val, test = split_train_val_test(ids, args.val_frac, args.test_frac, args.split_seed)
    write_list(os.path.join(args.out, "train.txt"), train)
    write_list(os.path.join(args.out, "val.txt"), val)
    write_list(os.path.join(args.out, "test.txt"), test)
    print(f"Total {len(ids)} | train {len(train)} | val {len(val)} | test {len(test)}")

    for seed in args.seeds:
        subsets = make_labeled_subsets(train, args.ratios, seed)
        for ratio, (labeled, unlabeled) in subsets.items():
            seed_dir = os.path.join(args.out, f"seed{seed}")
            write_list(os.path.join(seed_dir, f"labeled_{ratio}.txt"), labeled)
            write_list(os.path.join(seed_dir, f"unlabeled_{ratio}.txt"), unlabeled)
            print(f"seed {seed} | {ratio}% -> labeled {len(labeled)}, unlabeled {len(unlabeled)}")


if __name__ == "__main__":
    main()
