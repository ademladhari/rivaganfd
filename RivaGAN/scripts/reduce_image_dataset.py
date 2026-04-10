import argparse
import os
import random
import shutil


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def iter_images(root_dir):
    for current_root, _, files in os.walk(root_dir):
        for file_name in files:
            if file_name.lower().endswith(IMAGE_EXTENSIONS):
                yield os.path.join(current_root, file_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Reduce an existing train/val image dataset")
    parser.add_argument("dataset_dir", help="Existing dataset root containing train/ and val/")
    parser.add_argument("output_dir", help="Output dataset root to write the reduced split into")
    parser.add_argument("--keep-ratio", type=float, default=0.5, help="Fraction of each split to keep")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them")
    return parser.parse_args()


def reduce_split(split_dir, output_split_dir, keep_ratio, rng, copier):
    images = sorted(iter_images(split_dir))
    if not images:
        raise ValueError("No images found in %s" % split_dir)

    rng.shuffle(images)
    keep_count = max(1, int(round(len(images) * keep_ratio)))
    keep_count = min(keep_count, len(images))
    selected_images = images[:keep_count]

    os.makedirs(output_split_dir, exist_ok=True)
    for index, source_path in enumerate(selected_images):
        base_name = os.path.basename(source_path)
        name, ext = os.path.splitext(base_name)
        destination = os.path.join(output_split_dir, "%s_%04d%s" % (name, index, ext))
        copier(source_path, destination)

    return len(images), len(selected_images)


def main():
    args = parse_args()

    if not 0.0 < args.keep_ratio <= 1.0:
        raise ValueError("keep-ratio must be between 0 and 1")

    dataset_dir = os.path.abspath(args.dataset_dir)
    output_dir = os.path.abspath(args.output_dir)

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")
    if not os.path.isdir(train_dir):
        raise ValueError("Missing train folder: %s" % train_dir)
    if not os.path.isdir(val_dir):
        raise ValueError("Missing val folder: %s" % val_dir)

    if os.path.exists(output_dir) and os.listdir(output_dir):
        raise ValueError("Output directory already exists and is not empty: %s" % output_dir)

    rng = random.Random(args.seed)
    copier = shutil.move if args.move else shutil.copy2

    train_total, train_kept = reduce_split(
        train_dir,
        os.path.join(output_dir, "train"),
        args.keep_ratio,
        rng,
        copier,
    )
    val_total, val_kept = reduce_split(
        val_dir,
        os.path.join(output_dir, "val"),
        args.keep_ratio,
        rng,
        copier,
    )

    print("Train images: %d -> %d" % (train_total, train_kept))
    print("Val images: %d -> %d" % (val_total, val_kept))
    print("Reduced dataset: %s" % output_dir)


if __name__ == "__main__":
    main()