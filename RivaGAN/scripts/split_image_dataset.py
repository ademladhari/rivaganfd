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
    parser = argparse.ArgumentParser(description="Split an image folder into train/ and val/")
    parser.add_argument("source_dir", help="Folder containing your images")
    parser.add_argument("output_dir", help="Folder to create train/ and val/ in")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of images to put in val")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying them")
    return parser.parse_args()


def main():
    args = parse_args()

    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val-ratio must be between 0 and 1")

    images = sorted(iter_images(args.source_dir))
    if not images:
        raise ValueError("No images found in %s" % args.source_dir)

    random.Random(args.seed).shuffle(images)

    val_count = max(1, int(round(len(images) * args.val_ratio)))
    val_count = min(val_count, len(images) - 1)
    val_images = images[:val_count]
    train_images = images[val_count:]

    train_dir = os.path.join(args.output_dir, "train")
    val_dir = os.path.join(args.output_dir, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    copier = shutil.move if args.move else shutil.copy2

    def write_split(split_images, split_dir):
        for index, source_path in enumerate(split_images):
            base_name = os.path.basename(source_path)
            name, ext = os.path.splitext(base_name)
            destination = os.path.join(split_dir, "%s_%04d%s" % (name, index, ext))
            copier(source_path, destination)

    write_split(train_images, train_dir)
    write_split(val_images, val_dir)

    print("Source images: %d" % len(images))
    print("Train images: %d" % len(train_images))
    print("Val images: %d" % len(val_images))
    print("Output dataset: %s" % args.output_dir)


if __name__ == "__main__":
    main()