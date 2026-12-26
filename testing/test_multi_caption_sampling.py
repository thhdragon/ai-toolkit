import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image
import torch

# Ensure repo root is on sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import (
    AiToolkitDataset,
    get_dataloader_from_datasets,
    trigger_dataloader_setup_epoch,
)


class DummyNrMmditSD:
    """Minimal mock of a Mage-Flow-like NR-MMDiT model for dataloader & TE caching tests."""

    is_nr_mmdit = True
    is_xl = False
    is_vega = False
    is_ssd = False
    is_flow_matching = True
    is_transformer = True
    encode_control_in_text_embeddings = False
    encode_first_frame_in_text_embeddings = False
    dopsd_self_ref = False
    text_embedding_uses_target_size = False
    te_padding_side = "right"
    use_caption_boxes = False
    load_rgba = False
    use_raw_control_images = False
    supports_video_control_images = False
    has_multiple_control_images = False
    vae = None
    unet = None
    adapter = None
    device = "cpu"
    device_torch = torch.device("cpu")
    torch_dtype = torch.float32

    def __init__(self):
        self.encoded_prompts = []

    def get_latent_space_version(self):
        return "mageflow_test"

    def get_text_embedding_space_version(self):
        return "mageflow_test"

    def get_bucket_divisibility(self):
        return 16

    def set_device_state_preset(self, preset):
        pass

    def encode_prompt(self, prompt, *args, **kwargs):
        if isinstance(prompt, str):
            prompt = [prompt]
        self.encoded_prompts.extend(prompt)
        # Encode each prompt string deterministically into a unique tensor so tests can
        # verify the loaded cached embedding matches the sampled caption.
        embeds = []
        for p in prompt:
            val = float(sum(ord(c) for c in p) % 1000) + len(p) * 0.001
            embeds.append(torch.full((4, 8), val, dtype=torch.float32))
        return AdvancedPromptEmbeds(text_embeds=embeds)


class TestMultiCaptionSampling(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.img_dir_multi = os.path.join(self.temp_dir, "multi")
        self.img_dir_single = os.path.join(self.temp_dir, "single")
        os.makedirs(self.img_dir_multi)
        os.makedirs(self.img_dir_single)

        self.variants_by_name = {
            "img0": ["alpha cat", "bravo feline", "charlie kitty", "delta tabby", "echo purr"],
            "img1": {"short": "red car", "long": "crimson sedan", "alt": "scarlet coupe", "v4": "ruby auto"},
            "img2": ["blue sky", "azure clouds", "cobalt horizon", "cerulean day"],
        }

        for name, variants in self.variants_by_name.items():
            img_multi = os.path.join(self.img_dir_multi, f"{name}.png")
            Image.new("RGB", (256, 256), color="blue").save(img_multi)
            with open(os.path.join(self.img_dir_multi, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump(variants, f)

            img_single = os.path.join(self.img_dir_single, f"{name}.png")
            Image.new("RGB", (256, 256), color="blue").save(img_single)
            first_cap = variants[0] if isinstance(variants, list) else next(iter(variants.values()))
            with open(os.path.join(self.img_dir_single, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.write(first_cap)

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _make_config(self, folder_path, caption_ext=".json", **overrides):
        params = dict(
            folder_path=folder_path,
            caption_ext=caption_ext,
            resolution=256,
            buckets=True,
            batch_size=1,
            num_workers=0,
            cache_latents=False,
            cache_latents_to_disk=False,
            cache_text_embeddings=False,
        )
        params.update(overrides)
        return DatasetConfig(**params)

    def test_dataset_length_and_steps_unchanged(self):
        """Adding multiple caption variants must not multiply dataset length or batch count."""
        sd = DummyNrMmditSD()
        ds_single = AiToolkitDataset(self._make_config(self.img_dir_single, caption_ext=".txt"), batch_size=1, sd=sd)
        ds_multi = AiToolkitDataset(self._make_config(self.img_dir_multi, caption_ext=".json"), batch_size=1, sd=sd)

        self.assertEqual(len(ds_single.file_list), 3)
        self.assertEqual(len(ds_multi.file_list), 3)
        self.assertEqual(len(ds_single), len(ds_multi))

        # With repeats=2, length scales by repeats (6), NOT by number of caption variants
        ds_multi_rep = AiToolkitDataset(
            self._make_config(self.img_dir_multi, caption_ext=".json", num_repeats=2),
            batch_size=1,
            sd=sd,
        )
        self.assertEqual(len(ds_multi_rep.file_list), 6)
        self.assertEqual(len(ds_multi_rep), 6)

    def test_samples_one_caption_per_pass_across_epochs(self):
        """Each pass over an image samples 1 caption randomly from its variants (live encoding)."""
        sd = DummyNrMmditSD()
        cfg = self._make_config(self.img_dir_multi, caption_ext=".json", num_workers=0)
        dl = get_dataloader_from_datasets([cfg], batch_size=1, sd=sd)

        seen_by_image = {name: [] for name in self.variants_by_name}
        num_epochs = 12
        for epoch in range(num_epochs):
            if epoch > 0:
                trigger_dataloader_setup_epoch(dl)
            batches_in_epoch = 0
            for batch in dl:
                batches_in_epoch += 1
                self.assertEqual(len(batch.file_items), 1)
                fi = batch.file_items[0]
                name = os.path.splitext(os.path.basename(fi.path))[0]
                expected_set = (
                    set(self.variants_by_name[name])
                    if isinstance(self.variants_by_name[name], list)
                    else set(self.variants_by_name[name].values())
                )
                self.assertIn(fi.caption, expected_set)
                seen_by_image[name].append(fi.caption)
            self.assertEqual(batches_in_epoch, 3)

        # Across 12 epochs, each image should have sampled >1 distinct variant
        for name, caps in seen_by_image.items():
            self.assertEqual(len(caps), num_epochs)
            self.assertGreater(len(set(caps)), 1, f"{name} never varied its sampled caption: {caps}")

    def test_samples_fresh_captions_with_persistent_workers(self):
        """With num_workers > 0 (persistent_workers=True), workers still sample fresh variants across epochs."""
        sd = DummyNrMmditSD()
        cfg = self._make_config(self.img_dir_multi, caption_ext=".json", num_workers=2)
        dl = get_dataloader_from_datasets([cfg], batch_size=1, sd=sd)

        seen_by_image = {name: [] for name in self.variants_by_name}
        num_epochs = 10
        for epoch in range(num_epochs):
            if epoch > 0:
                trigger_dataloader_setup_epoch(dl)
            for batch in dl:
                fi = batch.file_items[0]
                name = os.path.splitext(os.path.basename(fi.path))[0]
                seen_by_image[name].append(fi.caption)

        for name, caps in seen_by_image.items():
            self.assertEqual(len(caps), num_epochs)
            self.assertGreater(len(set(caps)), 1, f"{name} stuck on one caption with workers: {caps}")

    def test_cached_text_embeddings_with_multi_caption_json_sidecar(self):
        """With cache_text_embeddings=True, all variants are cached once and sampled 1 per pass."""
        sd = DummyNrMmditSD()
        cfg = self._make_config(
            self.img_dir_multi,
            caption_ext=".json",
            cache_text_embeddings=True,
            num_workers=0,
        )
        dl = get_dataloader_from_datasets([cfg], batch_size=1, sd=sd)

        total_variants = sum(len(v) for v in self.variants_by_name.values())
        self.assertEqual(len(sd.encoded_prompts), total_variants)

        seen_by_image = {name: [] for name in self.variants_by_name}
        num_epochs = 10
        for epoch in range(num_epochs):
            if epoch > 0:
                trigger_dataloader_setup_epoch(dl)
            for batch in dl:
                fi = batch.file_items[0]
                name = os.path.splitext(os.path.basename(fi.path))[0]
                self.assertIsNotNone(fi.prompt_embeds)
                expected_val = float(sum(ord(c) for c in fi.caption) % 1000) + len(fi.caption) * 0.001
                loaded_val = float(fi.prompt_embeds.text_embeds[0][0, 0].item())
                self.assertAlmostEqual(loaded_val, expected_val, places=3)
                seen_by_image[name].append(fi.caption)

        for name, caps in seen_by_image.items():
            self.assertEqual(len(caps), num_epochs)
            self.assertGreater(len(set(caps)), 1, f"{name} stuck on one cached variant: {caps}")

    def test_cached_text_embeddings_with_caption_dict_json_dataset(self):
        """When dataset_path is a .json caption_dict with multi-captions and cache_text_embeddings=True,
        LazyFileList resolves the sampled variant's cached embedding properly."""
        caption_dict_path = os.path.join(self.temp_dir, "dataset_captions.json")
        caption_dict = {}
        for name, variants in self.variants_by_name.items():
            img_path = os.path.join(self.img_dir_single, f"{name}.png")
            caption_dict[img_path] = variants
        with open(caption_dict_path, "w", encoding="utf-8") as f:
            json.dump(caption_dict, f)

        sd = DummyNrMmditSD()
        cfg = DatasetConfig(
            dataset_path=caption_dict_path,
            resolution=256,
            buckets=True,
            batch_size=1,
            num_workers=0,
            cache_latents=False,
            cache_latents_to_disk=False,
            cache_text_embeddings=True,
        )
        dl = get_dataloader_from_datasets([cfg], batch_size=1, sd=sd)

        seen_by_image = {name: [] for name in self.variants_by_name}
        num_epochs = 10
        for epoch in range(num_epochs):
            if epoch > 0:
                trigger_dataloader_setup_epoch(dl)
            for batch in dl:
                fi = batch.file_items[0]
                name = os.path.splitext(os.path.basename(fi.path))[0]
                self.assertIsNotNone(fi.prompt_embeds)
                expected_val = float(sum(ord(c) for c in fi.caption) % 1000) + len(fi.caption) * 0.001
                loaded_val = float(fi.prompt_embeds.text_embeds[0][0, 0].item())
                self.assertAlmostEqual(loaded_val, expected_val, places=3)
                seen_by_image[name].append(fi.caption)

        for name, caps in seen_by_image.items():
            self.assertEqual(len(caps), num_epochs)
            self.assertGreater(len(set(caps)), 1, f"{name} stuck on one cached variant in caption_dict: {caps}")


if __name__ == "__main__":
    unittest.main()
