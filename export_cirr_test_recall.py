# export_cirr_test_recall.py

import argparse
import json
import os
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from data import DEFAULT_VOCAB_PATHS
from language import vocabulary_factory
from models import create_models
from transforms import image_transform_factory, text_transform_factory


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def read_image(img_path: str, transform=None):
    with open(img_path, "rb") as f:
        img = Image.open(f).convert("RGB")
    if transform is not None:
        img = transform(img)
    return img


def resolve_cirr_image_path(cirr_root: str, rel_path: str) -> str:
    """
    CIRR split file gives paths such as:
        "./test1/test1-147-1-img1.png"
        "./dev/xxx.png"
        "./train/34/xxx.png"

    Official raw images are usually under:
        data/cirr/img_raw/test1/...
        data/cirr/img_raw/dev/...
        data/cirr/img_raw/train/...

    This function supports both:
        data/cirr/img_raw/...
        data/cirr/...
    """

    rel_path = rel_path[2:] if rel_path.startswith("./") else rel_path

    path_with_img_raw = os.path.join(cirr_root, "img_raw", rel_path)
    path_without_img_raw = os.path.join(cirr_root, rel_path)

    if os.path.exists(path_with_img_raw):
        return path_with_img_raw

    if os.path.exists(path_without_img_raw):
        return path_without_img_raw

    raise FileNotFoundError(
        f"Cannot find image. Tried:\n"
        f"  {path_with_img_raw}\n"
        f"  {path_without_img_raw}"
    )


class CIRRGalleryDataset(Dataset):
    """
    Gallery image dataset for CIRR test1 export.

    Returns:
        image_tensor, image_id
    """

    def __init__(
        self,
        cirr_root: str,
        split: str = "test1",
        version: str = "rc2",
        image_transform=None,
    ):
        self.cirr_root = cirr_root
        self.split = split
        self.version = version
        self.image_transform = image_transform

        split_path = os.path.join(
            cirr_root, "image_splits", f"split.{version}.{split}.json"
        )
        self.image_split = load_json(split_path)
        self.image_ids = list(self.image_split.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        rel_path = self.image_split[image_id]
        img_path = resolve_cirr_image_path(self.cirr_root, rel_path)
        image = read_image(img_path, self.image_transform)
        return image, image_id


class CIRRQueryDataset(Dataset):
    """
    Query dataset for CIRR test1 export.

    Returns:
        ref_image_tensor, pair_id, ref_image_id, caption, caption_len
    """

    def __init__(
        self,
        cirr_root: str,
        split: str = "test1",
        version: str = "rc2",
        image_transform=None,
        text_transform=None,
    ):
        self.cirr_root = cirr_root
        self.split = split
        self.version = version
        self.image_transform = image_transform
        self.text_transform = text_transform

        cap_path = os.path.join(
            cirr_root, "captions", f"cap.{version}.{split}.json"
        )
        split_path = os.path.join(
            cirr_root, "image_splits", f"split.{version}.{split}.json"
        )

        self.annotations = load_json(cap_path)
        self.image_split = load_json(split_path)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]

        pair_id = str(ann["pairid"])
        ref_image_id = ann["reference"]
        caption = ann["caption"]

        ref_rel_path = self.image_split[ref_image_id]
        ref_img_path = resolve_cirr_image_path(self.cirr_root, ref_rel_path)
        ref_image = read_image(ref_img_path, self.image_transform)

        if self.text_transform is not None:
            caption = self.text_transform(caption)
            caption_len = len(caption)
        else:
            caption_len = len(caption)

        return ref_image, pair_id, ref_image_id, caption, caption_len


class CIRRGalleryCollate:
    def __call__(self, batch):
        images, image_ids = zip(*batch)
        images = torch.stack(images, dim=0)
        return images, list(image_ids)


class CIRRQueryRobertaCollate:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    def __call__(self, batch):
        ref_images, pair_ids, ref_image_ids, captions, caption_lens = zip(*batch)

        ref_images = torch.stack(ref_images, dim=0)
        caption_lens = torch.tensor(caption_lens).long()

        token = self.tokenizer.batch_encode_plus(
            list(captions),
            padding="longest",
            return_tensors="pt",
        )

        modifiers = token["input_ids"]
        attn_mask = token["attention_mask"]

        return (
            ref_images,
            list(pair_ids),
            list(ref_image_ids),
            modifiers,
            caption_lens,
            attn_mask,
        )


class CIRRQueryLSTMCollate:
    def __init__(self, padding_idx: int):
        self.padding_idx = padding_idx

    def __call__(self, batch):
        ref_images, pair_ids, ref_image_ids, captions, caption_lens = zip(*batch)

        ref_images = torch.stack(ref_images, dim=0)
        caption_lens = torch.tensor(caption_lens).long()

        modifiers = pad_sequence(
            captions,
            batch_first=True,
            padding_value=self.padding_idx,
        )

        return (
            ref_images,
            list(pair_ids),
            list(ref_image_ids),
            modifiers,
            caption_lens,
            None,
        )


def build_vocabulary(configs):
    """
    RoBERTa does not need the repo's vocabulary file.
    LSTM-based text encoders still need vocabulary.
    """

    if configs["text_encoder"] == "roberta":
        return None

    vocab_path = configs.get("vocab_path", "")
    if vocab_path == "":
        vocab_path = DEFAULT_VOCAB_PATHS[configs["dataset"]]

    vocabulary = vocabulary_factory(
        config={
            "vocab_path": vocab_path,
            "vocab_threshold": configs.get("vocab_threshold", 0),
        }
    )
    return vocabulary


def load_models(configs, checkpoint_path: str, device: torch.device):
    vocabulary = build_vocabulary(configs)

    models = create_models(configs, vocabulary)

    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state_dict" in checkpoint:
        model_state_dict = checkpoint["model_state_dict"]
    else:
        model_state_dict = checkpoint

    missing_keys = []
    for name, model in models.items():
        if name not in model_state_dict:
            missing_keys.append(name)
            continue

        model.load_state_dict(model_state_dict[name], strict=True)
        model.to(device)
        model.eval()

    if len(missing_keys) > 0:
        raise KeyError(
            "These model components are missing in checkpoint: "
            + ", ".join(missing_keys)
        )

    return models, vocabulary


@torch.no_grad()
def extract_gallery_features(
    models: Dict[str, torch.nn.Module],
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, List[str]]:
    lower_image_encoder = models["lower_image_encoder"]
    upper_image_encoder = models["upper_image_encoder"]

    all_features = []
    all_image_ids = []

    for images, image_ids in dataloader:
        images = images.to(device)

        mid_features, _ = lower_image_encoder(images)
        features = upper_image_encoder(mid_features)
        features = features.view(features.size(0), -1)

        all_features.append(features.cpu())
        all_image_ids.extend(image_ids)

    all_features = torch.cat(all_features, dim=0)
    return all_features, all_image_ids


@torch.no_grad()
def extract_query_features(
    models: Dict[str, torch.nn.Module],
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, List[str], List[str]]:
    lower_image_encoder = models["lower_image_encoder"]
    upper_image_encoder = models["upper_image_encoder"]
    text_encoder = models["text_encoder"]
    text_fc = models["text_fc"] if "text_fc" in models else None
    compositor = models["layer4"]

    all_query_features = []
    all_pair_ids = []
    all_ref_image_ids = []

    for (
        ref_images,
        pair_ids,
        ref_image_ids,
        modifiers,
        len_modifiers,
        attn_mask,
    ) in dataloader:
        ref_images = ref_images.to(device)
        modifiers = modifiers.to(device)
        len_modifiers = len_modifiers.to(device)

        if attn_mask is not None:
            attn_mask = attn_mask.to(device)

        ref_mid_features, _ = lower_image_encoder(ref_images)

        if text_fc is not None:
            text_features = text_encoder(modifiers, attn_mask)
            text_features = text_fc(text_features)
        else:
            text_features = text_encoder(modifiers, len_modifiers)

        composed_features, _ = compositor(ref_mid_features, text_features)
        composed_features = upper_image_encoder(composed_features)
        composed_features = composed_features.view(composed_features.size(0), -1)

        all_query_features.append(composed_features.cpu())
        all_pair_ids.extend(pair_ids)
        all_ref_image_ids.extend(ref_image_ids)

    all_query_features = torch.cat(all_query_features, dim=0)
    return all_query_features, all_pair_ids, all_ref_image_ids


def export_recall_json(
    query_features: torch.Tensor,
    gallery_features: torch.Tensor,
    pair_ids: List[str],
    ref_image_ids: List[str],
    gallery_image_ids: List[str],
    output_path: str,
    version: str = "rc2",
    top_k: int = 50,
):
    """
    Export CIRR test1 Recall JSON.

    Output format:
        {
          "version": "rc2",
          "metric": "recall",
          "12063": ["img_id_1", ..., "img_id_50"],
          ...
        }
    """

    device = query_features.device
    gallery_features = gallery_features.to(device)

    gallery_image_ids = [str(x) for x in gallery_image_ids]
    ref_image_ids = [str(x) for x in ref_image_ids]
    pair_ids = [str(x) for x in pair_ids]

    image_id_to_idx = {
        image_id: idx for idx, image_id in enumerate(gallery_image_ids)
    }

    similarity = query_features @ gallery_features.t()

    # Remove reference image from each query's candidate ranking.
    for query_idx, ref_id in enumerate(ref_image_ids):
        ref_idx = image_id_to_idx.get(ref_id, None)
        if ref_idx is not None:
            similarity[query_idx, ref_idx] = -1e9

    _, top_indices = similarity.topk(k=top_k, dim=1)

    predictions = {
        "version": version,
        "metric": "recall",
    }

    for query_idx, pair_id in enumerate(pair_ids):
        retrieved_indices = top_indices[query_idx].tolist()
        retrieved_image_ids = [gallery_image_ids[i] for i in retrieved_indices]
        predictions[pair_id] = retrieved_image_ids

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(predictions, f)

    print(f"Saved CIRR Recall submission JSON to: {output_path}")
    print(f"Number of queries: {len(pair_ids)}")
    print(f"Each query has top-{top_k} predictions.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--cirr_root", type=str, default="data/cirr")
    parser.add_argument("--split", type=str, default="test1")
    parser.add_argument("--version", type=str, default="rc2")
    parser.add_argument("--output_path", type=str, default="cirr_test1_recall.json")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()

    with open(args.config_path, "r") as f:
        configs = json.load(f)

    # Required by create_models().
    configs["num_gpu"] = 1
    configs["dataset"] = configs.get("dataset", "cirr")

    # Keep these default values safe.
    configs.setdefault("vocab_path", "")
    configs.setdefault("vocab_threshold", 0)
    configs.setdefault("use_transform", True)
    configs.setdefault("img_size", 224)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    models, vocabulary = load_models(
        configs=configs,
        checkpoint_path=args.checkpoint_path,
        device=device,
    )

    image_transforms = image_transform_factory(configs)
    val_image_transform = image_transforms["val"]

    if configs["text_encoder"] == "roberta":
        text_transform = None
        query_collate = CIRRQueryRobertaCollate()
    else:
        text_transforms = text_transform_factory({"vocabulary": vocabulary})
        text_transform = text_transforms["val"]
        query_collate = CIRRQueryLSTMCollate(padding_idx=vocabulary.pad_id())

    gallery_dataset = CIRRGalleryDataset(
        cirr_root=args.cirr_root,
        split=args.split,
        version=args.version,
        image_transform=val_image_transform,
    )

    query_dataset = CIRRQueryDataset(
        cirr_root=args.cirr_root,
        split=args.split,
        version=args.version,
        image_transform=val_image_transform,
        text_transform=text_transform,
    )

    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=CIRRGalleryCollate(),
    )

    query_loader = DataLoader(
        query_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=query_collate,
    )

    gallery_features, gallery_image_ids = extract_gallery_features(
        models=models,
        dataloader=gallery_loader,
        device=device,
    )

    query_features, pair_ids, ref_image_ids = extract_query_features(
        models=models,
        dataloader=query_loader,
        device=device,
    )

    query_features = query_features.to(device)
    gallery_features = gallery_features.to(device)

    export_recall_json(
        query_features=query_features,
        gallery_features=gallery_features,
        pair_ids=pair_ids,
        ref_image_ids=ref_image_ids,
        gallery_image_ids=gallery_image_ids,
        output_path=args.output_path,
        version=args.version,
        top_k=50,
    )


if __name__ == "__main__":
    main()