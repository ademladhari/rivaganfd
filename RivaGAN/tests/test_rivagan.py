#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `rivagan` package."""

import os
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch import nn

from rivagan.dataloader import ImageDataset
from rivagan.rivagan import RivaGAN


class IdentityEncoder(nn.Module):

    def forward(self, frames, data):
        return frames


class ZeroDecoder(nn.Module):

    def __init__(self, data_dim):
        super().__init__()
        self.data_dim = data_dim

    def forward(self, frames):
        return torch.zeros((frames.size(0), self.data_dim), device=frames.device)


class TestRivagan(unittest.TestCase):
    """Tests for `rivagan` package."""

    def _write_image(self, path, size=(64, 64)):
        image = np.random.randint(0, 256, size=(size[0], size[1], 3), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(path, image))

    def test_image_dataset_shape(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            image_path = os.path.join(tmp_dir, "sample.png")
            self._write_image(image_path, size=(96, 96))

            dataset = ImageDataset(tmp_dir, crop_size=(32, 32))
            sample = dataset[0]

            self.assertEqual(tuple(sample.shape), (3, 1, 32, 32))
            self.assertLessEqual(sample.max().item(), 1.0)
            self.assertGreaterEqual(sample.min().item(), -1.0)

    def test_image_encode_decode_api(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            input_path = os.path.join(tmp_dir, "input.png")
            output_path = os.path.join(tmp_dir, "output.png")
            self._write_image(input_path, size=(64, 64))

            model = RivaGAN.__new__(RivaGAN)
            model.data_dim = 8
            model.encoder = IdentityEncoder()
            model.decoder = ZeroDecoder(data_dim=8)

            model.encode_image(input_path, [0] * 8, output_path)
            decoded = model.decode_image(output_path)

            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(decoded.shape[0], 8)
