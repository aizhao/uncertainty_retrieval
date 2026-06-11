# data/cirr.py
import json
import os
from data.utils import _get_img_from_path
from data.abc import AbstractBaseDataset

_DEFAULT_CIRR_DATASET_ROOT = "data/cirr"
_DEFAULT_CIRR_VOCAB_PATH = "data/cirr/cirr_vocab.pkl"
_DEFAULT_VERSION = "rc2"


def _norm_split(split):
    if split == "test":
        return "test1"
    return split


def _load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _load_captions(root, split, version=_DEFAULT_VERSION):
    split = _norm_split(split)
    return _load_json(os.path.join(root, "captions", f"cap.{version}.{split}.json"))


def _load_image_splits(root, split, version=_DEFAULT_VERSION):
    split = _norm_split(split)
    return _load_json(os.path.join(root, "image_splits", f"split.{version}.{split}.json"))


def _get_img_path(root, split_map, img_id):
    rel_path = split_map[img_id]
    rel_path = rel_path[2:] if rel_path.startswith("./") else rel_path

    # official CIRR: data/cirr/img_raw/dev/xxx.png
    p1 = os.path.join(root, "img_raw", rel_path)

    # some local versions: data/cirr/dev/xxx.png
    p2 = os.path.join(root, rel_path)

    if os.path.exists(p1):
        return p1
    return p2


def _caption_post_process(s):
    return s.strip().replace(".", "dotmark").replace("?", "questionmark") \
        .replace("&", "andmark").replace("*", "starmark")


class AbstractBaseCIRRDataset(AbstractBaseDataset):
    @classmethod
    def code(cls):
        return "cirr"

    @classmethod
    def all_codes(cls):
        return ["cirr"]

    @classmethod
    def vocab_path(cls):
        return _DEFAULT_CIRR_VOCAB_PATH


class CIRRDataset(AbstractBaseCIRRDataset):
    """
    Training dataset.
    Returns:
        reference_img, target_img, modifier, len_modifier, ref_id, target_id
    """

    def __init__(
        self,
        root_path=_DEFAULT_CIRR_DATASET_ROOT,
        clothing_type=None,
        split="train",
        img_transform=None,
        text_transform=None,
        id_transform=None,
    ):
        super().__init__(root_path, split, img_transform, text_transform)
        self.root_path = root_path
        self.split = _norm_split(split)
        self.img_transform = img_transform
        self.text_transform = text_transform
        self.id_transform = id_transform

        self.annotations = _load_captions(root_path, self.split)
        self.split_map = _load_image_splits(root_path, self.split)

        # train / val normally have target_hard; test1 does not have public GT
        self.annotations = [x for x in self.annotations if "target_hard" in x]

    def __getitem__(self, idx):
        ann = self.annotations[idx]

        ref_id = ann["reference"]
        target_id = ann["target_hard"]
        modifier = ann["caption"]

        ref_path = _get_img_path(self.root_path, self.split_map, ref_id)
        target_path = _get_img_path(self.root_path, self.split_map, target_id)

        reference_img = _get_img_from_path(ref_path, self.img_transform)
        target_img = _get_img_from_path(target_path, self.img_transform)

        # roberta 时 text_transform=None，保留自然语言更合理
        if self.text_transform:
            modifier = _caption_post_process(modifier)
            modifier = self.text_transform(modifier)

        if self.id_transform:
            ref_id = self.id_transform(ref_id)
            target_id = self.id_transform(target_id)

        return reference_img, target_img, modifier, len(modifier), ref_id, target_id

    def __len__(self):
        return len(self.annotations)


class CIRRTestDataset(AbstractBaseCIRRDataset):
    """
    Gallery dataset.
    Returns:
        image, image_id
    """

    def __init__(
        self,
        root_path=_DEFAULT_CIRR_DATASET_ROOT,
        clothing_type=None,
        split="val",
        img_transform=None,
        text_transform=None,
    ):
        super().__init__(root_path, split, img_transform, text_transform)
        self.root_path = root_path
        self.split = _norm_split(split)
        self.img_transform = img_transform
        self.text_transform = text_transform

        self.split_map = _load_image_splits(root_path, self.split)
        self.img_ids = list(self.split_map.keys())

    def __getitem__(self, idx, use_transform=True):
        img_transform = self.img_transform if use_transform else None
        img_id = self.img_ids[idx]
        img_path = _get_img_path(self.root_path, self.split_map, img_id)
        img = _get_img_from_path(img_path, img_transform)
        return img, img_id

    def __len__(self):
        return len(self.img_ids)


class CIRRTestQueryDataset(AbstractBaseCIRRDataset):
    """
    Query dataset.
    Returns:
        ref_img, ref_id, modifier, target_id, len_modifier

    这个版本可以直接复用原仓库 SimpleEvaluator，先跑 global Recall。
    subset recall / test json 导出需要额外返回 pairid 和 img_set。
    """

    def __init__(
        self,
        root_path=_DEFAULT_CIRR_DATASET_ROOT,
        clothing_type=None,
        split="val",
        img_transform=None,
        text_transform=None,
    ):
        super().__init__(root_path, split, img_transform, text_transform)
        self.root_path = root_path
        self.split = _norm_split(split)
        self.img_transform = img_transform
        self.text_transform = text_transform

        self.annotations = _load_captions(root_path, self.split)
        self.split_map = _load_image_splits(root_path, self.split)

    def __getitem__(self, idx, use_transform=True):
        ann = self.annotations[idx]

        ref_id = ann["reference"]
        target_id = ann.get("target_hard", "")
        modifier = ann["caption"]

        ref_path = _get_img_path(self.root_path, self.split_map, ref_id)
        ref_img = _get_img_from_path(ref_path, self.img_transform)

        if self.text_transform:
            modifier = _caption_post_process(modifier)
            modifier = self.text_transform(modifier)

        return ref_img, ref_id, modifier, target_id, len(modifier)

    def __len__(self):
        return len(self.annotations)