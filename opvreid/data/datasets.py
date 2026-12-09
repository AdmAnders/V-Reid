"""Readers for VeRi-776, VehicleID, VRU and VehicleX.

Every reader returns records {"path", "pid", "camid", "name"}; the folder layout inside an
extracted archive may be nested, the readers search for the expected sub-folders.

| dataset   | images                         | lists                                              |
|-----------|--------------------------------|----------------------------------------------------|
| veri776   | image_train/ image_query/ image_test/ | id and camera from the file name (0002_c002_...) |
| vehicleid | image/                         | train_test_split/train_list.txt, test_list_{800,1600,2400}.txt ("<image> <vehicle>") |
| vru       | Pic/                           | train_test_split/train_list.txt, test_list_{1200,2400,8000}.txt ("<image> <vehicle>") |
| vehiclex  | any folder of 0001_c001_33.jpg | id and camera from the file name (training only)   |
"""
import os
import re
from collections import deque

IMG_EXT = (".jpg", ".jpeg", ".png")
VEHICLEX_RE = re.compile(r"^(\d+)_c(\d+)_", re.I)


def find_dir(root, predicate, max_depth=6):
    q = deque([(os.path.abspath(root), 0)])
    while q:
        d, depth = q.popleft()
        try:
            if predicate(d):
                return d
            if depth < max_depth:
                for e in sorted(os.scandir(d), key=lambda e: e.name):
                    if e.is_dir() and not e.name.startswith((".", "__MACOSX")):
                        q.append((e.path, depth + 1))
        except (PermissionError, FileNotFoundError):
            continue
    return None


def _has(d, *names):
    return all(os.path.exists(os.path.join(d, n)) for n in names)


def _split_and_images(root, marker, image_dirs):
    split = find_dir(root, lambda d: _has(d, "train_list.txt", marker))
    if split is None:
        raise FileNotFoundError(f"no folder with train_list.txt and {marker} under {root}")
    for base in (os.path.dirname(split), root):
        img = find_dir(base, lambda d: os.path.basename(d) in image_dirs and any(
            n.lower().endswith(IMG_EXT) for n in os.listdir(d)[:50]))
        if img:
            return split, img
    raise FileNotFoundError(f"no image folder named {image_dirs} under {root}")


def _veri_records(folder):
    out = []
    for n in sorted(os.listdir(folder)):
        if n.lower().endswith(IMG_EXT):
            p = n.split("_")
            out.append({"path": os.path.join(folder, n), "pid": int(p[0]),
                        "camid": int(p[1].lstrip("cC")), "name": n})
    return out


def _list_records(list_file, img_dir):
    out = []
    with open(list_file) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            name = p[0] if p[0].lower().endswith(IMG_EXT) else p[0] + ".jpg"
            out.append({"path": os.path.join(img_dir, name), "pid": int(p[1]), "camid": -1, "name": name})
    return out


class VeRi776:
    name, test_sets = "veri776", ["default"]

    def __init__(self, root):
        d = find_dir(root, lambda d: _has(d, "image_train", "image_query", "image_test"))
        if d is None:
            raise FileNotFoundError(f"no folder with image_train/ image_query/ image_test/ under {root}")
        self.root = d

    def train(self):
        return _veri_records(os.path.join(self.root, "image_train"))

    def test(self, size="default"):
        return (_veri_records(os.path.join(self.root, "image_query")),
                _veri_records(os.path.join(self.root, "image_test")))


class _ListDataset:
    marker, image_dirs, test_sets = "", (), []

    def __init__(self, root):
        self.split_dir, self.img_dir = _split_and_images(root, self.marker, self.image_dirs)

    def train(self):
        return _list_records(os.path.join(self.split_dir, "train_list.txt"), self.img_dir)

    def test(self, size):
        """Full test list; query / gallery are drawn by the protocol (opvreid.evaluation.protocols)."""
        return _list_records(os.path.join(self.split_dir, f"test_list_{size}.txt"), self.img_dir)


class VehicleID(_ListDataset):
    name, marker, image_dirs, test_sets = "vehicleid", "test_list_800.txt", ("image",), [800, 1600, 2400]


class VRU(_ListDataset):
    name, marker, image_dirs, test_sets = "vru", "test_list_1200.txt", ("Pic", "pic", "images", "image"), \
        [1200, 2400, 8000]


class VehicleX:
    name, test_sets = "vehiclex", []

    def __init__(self, root):
        self.root = os.path.abspath(root)

    def train(self):
        out = []
        for d, _, files in os.walk(self.root):
            for n in sorted(files):
                m = VEHICLEX_RE.match(n)
                if m and n.lower().endswith(IMG_EXT):
                    out.append({"path": os.path.join(d, n), "pid": int(m.group(1)),
                                "camid": int(m.group(2)), "name": n})
        if not out:
            raise FileNotFoundError(f"no VehicleX images (0001_c001_33.jpg) under {self.root}")
        return out

    def test(self, size=None):
        raise ValueError("VehicleX has no test split - test the model on veri776 (cross-domain)")


DATASETS = {"veri776": VeRi776, "vehicleid": VehicleID, "vru": VRU, "vehiclex": VehicleX}


def get_dataset(name, root):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name}, choose from {list(DATASETS)}")
    return DATASETS[name](root)
