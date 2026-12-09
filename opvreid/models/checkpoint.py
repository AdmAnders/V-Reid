"""Building the model and loading weights (training checkpoints or plain state_dicts)."""
import torch

from .opv_reid import OpVReID


def read_state_dict(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for k in ("model", "model_state_dict", "state_dict"):
            if k in ck and isinstance(ck[k], dict):
                ck = ck[k]
                break
    return {k[7:] if k.startswith("module.") else k: v for k, v in ck.items()}


def build_model(cfg, num_classes, pretrained=None):
    c = dict(cfg)
    if pretrained is not None:
        c["pretrained"] = pretrained
    return OpVReID(num_classes, c)


def load_weights(path, cfg):
    """Model for inference. Classifier sizes are taken from the file; the classifiers are not
    used at test time, so weights trained on another dataset (cross-domain) load as well."""
    sd = read_state_dict(path)
    cls = [k for k in sd if k.startswith("glpe.classifiers.") and k.endswith(".weight")]
    if not cls:
        raise ValueError(f"{path}: no glpe.classifiers.* found - not an OpV-ReID checkpoint")
    num_classes = sd[cls[0]].shape[0]
    model = build_model(cfg, num_classes, pretrained=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{path} does not match the configured model "
                           f"(backbone={cfg['backbone']}, use_gfam={cfg.get('use_gfam', True)}, "
                           f"use_glpe={cfg.get('use_glpe', True)}).\n missing: {missing[:8]}\n "
                           f"unexpected: {unexpected[:8]}")
    return model
