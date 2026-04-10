import os
from glob import glob
from random import randint

import cv2
import torch
from torch.utils.data import DataLoader, Dataset


def _default_num_workers():
    return 0 if os.name == "nt" else 16


class VideoDataset(Dataset):
    """
    Given a folder of *.avi video files organized as shown below, this dataset
    selects randomly crops the video to `crop_size` and returns a random
    continuous sequence of `seq_len` frames of shape.

        /root_dir
            1.avi
            2.avi

    The output has shape (3, seq_len, crop_size[0], crop_size[1]).
    """

    def __init__(self, root_dir, crop_size, seq_len, max_crop_size=(360, 480)):
        self.seq_len = seq_len
        self.crop_size = crop_size
        self.max_crop_size = max_crop_size

        self.videos = []
        for ext in ["avi", "mp4"]:
            for path in glob(os.path.join(root_dir, "**/*.%s" % ext), recursive=True):
                cap = cv2.VideoCapture(path)
                nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.videos.append((path, nb_frames))

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        # Select time index
        path, nb_frames = self.videos[idx]
        start_idx = randint(0, nb_frames - self.seq_len - 1)

        # Select space index
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx - 1)
        ok, frame = cap.read()
        H, W, D = frame.shape
        x, dx, y, dy = 0, W, 0, H
        if self.crop_size:
            dy, dx = self.crop_size
            x = randint(0, W - dx - 1)
            y = randint(0, H - dy - 1)
        if self.max_crop_size[0] < dy:
            dy, dx = self.max_crop_size
            y = randint(0, H - dy - 1)
        if self.max_crop_size[1] < dx:
            dy, dx = self.max_crop_size
            x = randint(0, W - dx - 1)

        # Read frames and normalize to [-1.0, 1.0]
        frames = []
        for _ in range(self.seq_len):
            ok, frame = cap.read()
            frame = frame[y:y + dy, x:x + dx]
            frames.append(frame / 127.5 - 1.0)
        x = torch.FloatTensor(frames)
        x = x.permute(3, 0, 1, 2)
        return x


class ImageDataset(Dataset):
    """
    Given a folder of image files organized as shown below, this dataset
    selects a random spatial crop and returns a single-frame tensor.

        /root_dir
            1.jpg
            2.png

    The output has shape (3, 1, crop_size[0], crop_size[1]).
    """

    def __init__(self, root_dir, crop_size, max_crop_size=(360, 480)):
        self.crop_size = crop_size
        self.max_crop_size = max_crop_size

        self.images = []
        for ext in ["jpg", "jpeg", "png", "bmp", "webp"]:
            self.images.extend(glob(os.path.join(root_dir, "**/*.%s" % ext), recursive=True))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        frame = cv2.imread(path)
        if frame is None:
            raise ValueError("Could not read image: %s" % path)

        H, W, _ = frame.shape
        x, dx, y, dy = 0, W, 0, H

        if self.crop_size:
            dy, dx = self.crop_size
            dy = min(dy, H)
            dx = min(dx, W)
            if dx < W:
                x = randint(0, W - dx - 1)
            if dy < H:
                y = randint(0, H - dy - 1)

        if self.max_crop_size[0] < dy:
            dy = self.max_crop_size[0]
            if dy < H:
                y = randint(0, H - dy - 1)
        if self.max_crop_size[1] < dx:
            dx = self.max_crop_size[1]
            if dx < W:
                x = randint(0, W - dx - 1)

        frame = frame[y:y + dy, x:x + dx]
        x = torch.FloatTensor(frame / 127.5 - 1.0)
        x = x.permute(2, 0, 1).unsqueeze(1)
        return x


def load_train_val(seq_len, batch_size, dataset="hollywood2", num_workers=None):
    """
    This returns two dataloaders correponding to the train and validation sets. Each
    iterator yields tensors of shape (N, 3, L, H, W) where N is the batch size, L is
    the sequence length, and H and W are the height and width of the frame.

    The batch size is always 1 in the validation set. The frames are always cropped
    to (128, 128) windows in the training set. The frames in the validation set are
    not cropped if they are smaller than 360x480; otherwise, they are cropped so the
    maximum returned size is 360x480.
    """
    if num_workers is None:
        num_workers = _default_num_workers()

    pin_memory = torch.cuda.is_available()

    train = DataLoader(VideoDataset(
        "%s/train" % dataset,
        crop_size=(160, 160),
        seq_len=seq_len,
    ), shuffle=True, num_workers=num_workers, batch_size=batch_size, pin_memory=pin_memory)
    val = DataLoader(VideoDataset(
        "%s/val" % dataset,
        crop_size=False,
        seq_len=seq_len,
    ), shuffle=False, num_workers=num_workers, batch_size=1, pin_memory=pin_memory)
    return train, val


def load_train_val_images(batch_size, dataset="images", num_workers=None):
    """
    This returns two dataloaders for image watermarking. Each iterator yields
    tensors of shape (N, 3, 1, H, W).

    The batch size is always 1 in the validation set. The training set is
    randomly cropped to (160, 160) windows.
    """
    if num_workers is None:
        num_workers = _default_num_workers()

    pin_memory = torch.cuda.is_available()

    train = DataLoader(ImageDataset(
        "%s/train" % dataset,
        crop_size=(160, 160),
    ), shuffle=True, num_workers=num_workers, batch_size=batch_size, pin_memory=pin_memory)
    val = DataLoader(ImageDataset(
        "%s/val" % dataset,
        crop_size=False,
    ), shuffle=False, num_workers=num_workers, batch_size=1, pin_memory=pin_memory)
    return train, val
