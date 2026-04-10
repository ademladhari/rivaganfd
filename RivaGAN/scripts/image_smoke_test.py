import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rivagan import RivaGAN


IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")


def build_random_dataset(dataset_dir, num_images, image_size, seed):
    random.seed(seed)
    np.random.seed(seed)

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    val_count = max(1, int(round(num_images * 0.2)))
    val_count = min(val_count, max(1, num_images - 1))

    indices = list(range(num_images))
    random.shuffle(indices)

    for image_idx, shuffled_idx in enumerate(indices):
        split_dir = val_dir if image_idx < val_count else train_dir

        # Mix smooth signal and noise so samples are not purely white noise.
        base = np.linspace(0, 255, image_size, dtype=np.float32)
        grad = np.tile(base[None, :], (image_size, 1))
        grad = np.stack([grad, np.flipud(grad), np.fliplr(grad)], axis=2)
        noise = np.random.randint(0, 256, size=(image_size, image_size, 3)).astype(np.float32)
        image = (0.5 * grad + 0.5 * noise).clip(0, 255).astype(np.uint8)

        image_path = os.path.join(split_dir, "rand_%03d.png" % shuffled_idx)
        ok = cv2.imwrite(image_path, image)
        if not ok:
            raise ValueError("Failed to write random image: %s" % image_path)



def first_image_in(folder):
    for pattern in IMAGE_EXTENSIONS:
        paths = sorted(glob.glob(os.path.join(folder, "**", pattern), recursive=True))
        if paths:
            return paths[0]

    return None



def parse_args():
    parser = argparse.ArgumentParser(description="Smoke test for image watermarking pipeline")
    parser.add_argument("--output-dir", default="smoke_runs", help="Directory for outputs")
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Existing image dataset root with train/ and val/. If omitted, a random dataset is generated.",
    )
    parser.add_argument("--num-images", type=int, default=10, help="Random image count to generate")
    parser.add_argument("--image-size", type=int, default=128, help="Square image size for generated data")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Training batch size")
    parser.add_argument("--data-dim", type=int, default=32, help="Watermark bit-length")
    parser.add_argument("--model", choices=("attention", "dense"), default="attention")
    parser.add_argument("--device", default=None, help="Device, e.g. cpu or cuda")
    parser.add_argument("--num-workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-noise", action="store_true", help="Enable noise layers during training")
    return parser.parse_args()



def main():
    args = parse_args()

    if args.num_images < 2:
        raise ValueError("num-images must be at least 2")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset_dir:
        dataset_dir = args.dataset_dir
    else:
        dataset_dir = os.path.join(args.output_dir, "random_dataset_%d" % args.num_images)
        build_random_dataset(
            dataset_dir=dataset_dir,
            num_images=args.num_images,
            image_size=args.image_size,
            seed=args.seed,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)

    run_id = int(time.time())
    log_dir = os.path.join(args.output_dir, "image_smoke_%d" % run_id)

    model = RivaGAN(model=args.model, data_dim=args.data_dim, device=args.device)
    history = model.fit_images(
        dataset=dataset_dir,
        log_dir=log_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        use_noise=args.use_noise,
        num_workers=args.num_workers,
    )

    val_sample = first_image_in(os.path.join(dataset_dir, "val"))
    if val_sample is None:
        raise ValueError("No validation image found in %s" % os.path.join(dataset_dir, "val"))

    payload = np.random.randint(0, 2, size=(args.data_dim,)).astype(int).tolist()
    watermarked_path = os.path.join(args.output_dir, "watermarked_sample.png")
    model.encode_image(val_sample, payload, watermarked_path)
    decoded = model.decode_image(watermarked_path)
    decoded_bits = (decoded >= 0.0).astype(int).tolist()

    bit_accuracy = float(np.mean(np.array(payload) == np.array(decoded_bits)))

    report = {
        "dataset_dir": dataset_dir,
        "log_dir": log_dir,
        "val_sample": val_sample,
        "watermarked_sample": watermarked_path,
        "payload": payload,
        "decoded_bits": decoded_bits,
        "bit_accuracy": bit_accuracy,
        "final_metrics": history[-1] if history else {},
    }

    report_path = os.path.join(args.output_dir, "smoke_report.json")
    with open(report_path, "wt") as fout:
        fout.write(json.dumps(report, indent=2))

    print("Smoke test completed")
    print("Dataset: %s" % dataset_dir)
    print("Log dir: %s" % log_dir)
    print("Report: %s" % report_path)
    print("Bit accuracy (thresholded): %.4f" % bit_accuracy)


if __name__ == "__main__":
    main()
