from PIL import Image
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    """records -> (image, label, index). label = pid2label[pid] for training, raw pid otherwise."""

    def __init__(self, records, transform, pid2label=None):
        self.records, self.transform, self.pid2label = records, transform, pid2label

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = self.transform(Image.open(r["path"]).convert("RGB"))
        label = self.pid2label[r["pid"]] if self.pid2label is not None else r["pid"]
        return img, label, i
