import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data import ImageDataset


@torch.no_grad()
def extract_features(model, records, transform, device, batch_size=128, num_workers=8, amp="bf16",
                     flip=False, desc="features"):
    """L2-normalised GLPE descriptors (Eq. 21) for a list of records, in record order."""
    model.eval()
    loader = DataLoader(ImageDataset(records, transform), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)
    use_amp = amp == "bf16" and device.type == "cuda"
    out = []
    for img, _, _ in tqdm(loader, desc=desc, mininterval=30):
        img = img.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            f = model(img).float()
            if flip:
                f = f + model(torch.flip(img, dims=[3])).float()
        out.append(F.normalize(f, dim=1).cpu())
    return torch.cat(out)
