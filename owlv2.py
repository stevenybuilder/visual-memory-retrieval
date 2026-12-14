"""Optional CUDA adapter for a local OWLv2 base patch16 ensemble checkpoint."""

import numpy as np
import torch
import torch.nn.functional as F

from memory import proposals


class Detector:
    def __init__(self, path):
        from transformers import CLIPTokenizer, Owlv2ForObjectDetection

        self.tokenizer = CLIPTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = (
            Owlv2ForObjectDetection.from_pretrained(
                str(path), local_files_only=True, use_safetensors=True, attn_implementation="eager"
            )
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda")[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda")[:, None, None]

    @torch.inference_mode()
    def text(self, nouns):
        # Independent text encoder. A bank is baked only for offline read replays.
        toks = self.tokenizer(
            ["a photo of a " + q for q in nouns],
            padding="max_length",
            truncation=True,
            max_length=16,
            return_tensors="pt",
        )
        emb = self.model.owlv2.get_text_features(
            input_ids=toks.input_ids.cuda(), attention_mask=toks.attention_mask.cuda()
        )
        return F.normalize(emb.float(), dim=-1).cpu().numpy()


def encode(detector, rgb):
    model = detector.model
    device = detector.mean.device
    with torch.inference_mode():
        im = torch.as_tensor(rgb, device=device).permute(2, 0, 1)[None].float() / 255.0
        im = F.interpolate(im, size=(960, 960), mode="bilinear", align_corners=False)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            grid, _ = model.image_embedder(pixel_values=(im - detector.mean) / detector.std)
        patches = grid.flatten(1, 2).float()
        boxes = model.box_predictor(patches, grid)[0].cpu().numpy()
        quality = model.objectness_predictor(patches)[0].cpu().numpy()
        if (
            boxes.shape != (3600, 4)
            or not np.isfinite(boxes).all()
            or quality.shape != (3600,)
            or not np.isfinite(quality).all()
        ):
            raise ValueError("invalid proposals")
        idx = proposals(boxes, quality, n=22)
        head = model.class_head
        h = patches[0].index_select(0, torch.as_tensor(idx, device=device))
        feat = F.normalize(head.dense0(h), dim=-1).cpu().numpy()
        shift = head.logit_shift(h)[:, 0].cpu().numpy()
        gain = (F.elu(head.logit_scale(h)[:, 0]) + 1).cpu().numpy()
        data = (boxes[idx], quality[idx], feat, shift, gain)
    return data
