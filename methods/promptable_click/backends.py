"""Model backends: SAM 3 (Hugging Face transformers) and MedSAM2 (bowang-lab/MedSAM2 code).

Each backend exposes the same small interface that core.py uses:
  embed(rgb) -> embedding, decode(emb, points, H, W) -> (logits[n,H,W], object scores[n]),
  trainable_parameters(), trainable_state(), load_trainable_state(state),
  and for MedSAM2 also memory_init(ct_s, suv_s) / memory_track(state, z0, point, max_prop).

The image encoder is frozen; only the prompt encoder and mask decoder are trained (as in the notebooks).
Heavy imports happen here only, so the rest of the package runs on CPU without these libraries.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np

from .core import dice2d, to_rgb

# Pinned as in prof_input/medsam2_click_finetune.ipynb.
MEDSAM2_COMMIT = '332f30d420f1d1b08e2a79b3ae6a602458808383'
MEDSAM2_REPO_ID = 'wanglab/MedSAM2'
MEDSAM2_DEFAULT_CHECKPOINT = 'MedSAM2_latest.pt'     # 'MedSAM2_CTLesion.pt' is the CT-lesion variant
MEDSAM2_CONFIG = 'configs/sam2.1_hiera_t512.yaml'
SAM3_DEFAULT_CHECKPOINT = 'facebook/sam3'           # gated on Hugging Face: needs HF_TOKEN


def _amp_dtype(torch):
    # bfloat16 only on GPUs that have it in hardware (A100/L4 and newer); older cards use float16.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


class Sam3Backend:
    name = 'SAM 3'
    supports_memory = False

    def __init__(self, checkpoint: str = '', device: str = 'cuda'):
        import torch
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
        self.torch, self.device = torch, device
        self.checkpoint = checkpoint or SAM3_DEFAULT_CHECKPOINT
        self.amp = _amp_dtype(torch)
        self.processor = Sam3TrackerProcessor.from_pretrained(self.checkpoint)
        self.model = Sam3TrackerModel.from_pretrained(self.checkpoint).to(device).eval()
        if not hasattr(self.model, 'get_image_embeddings'):
            raise RuntimeError('This transformers version has no get_image_embeddings; upgrade transformers')
        for n, p in self.model.named_parameters():
            p.requires_grad = ('mask_decoder' in n) or ('prompt_encoder' in n)
        if not self.trainable_parameters():
            raise RuntimeError('No mask_decoder/prompt_encoder parameters; modules are: '
                               + ', '.join(n for n, _ in self.model.named_children()))

    def describe(self) -> dict:
        ps = list(self.model.parameters())
        return {'checkpoint': self.checkpoint, 'parameters': sum(p.numel() for p in ps),
                'trainable_parameters': sum(p.numel() for p in self.trainable_parameters()),
                'amp': str(self.amp)}

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def trainable_state(self):
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        result = self.model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f'unexpected keys: {result.unexpected_keys[:5]}')

    def embed(self, rgb):
        torch = self.torch
        with torch.no_grad():
            pixel_values = self.processor(images=np.asarray(rgb), return_tensors='pt')['pixel_values'].to(self.device)
            with torch.autocast('cuda', dtype=self.amp):
                emb = self.model.get_image_embeddings(pixel_values)
        return [e.float() for e in emb]

    def decode(self, emb, points, H, W):
        import torch.nn.functional as F
        prompts = self.processor(input_points=[[[p] for p in points]], input_labels=[[[1] for _ in points]],
                                 original_sizes=[[H, W]], return_tensors='pt')
        out = self.model(input_points=prompts['input_points'].to(self.device),
                         input_labels=prompts['input_labels'].to(self.device),
                         image_embeddings=emb, multimask_output=False)
        self._last_out = out
        logits = F.interpolate(out.pred_masks[0, :, :1].float(), size=(H, W), mode='bilinear',
                               align_corners=False)[:, 0]
        return logits, out.object_score_logits[0, :, 0].float()

    def sanity_check(self, rgb, point, target) -> dict:
        """Our upsampling must match the processor's own post-processing (notebook cell 9)."""
        H, W = target.shape
        with self.torch.no_grad():
            logits, score = self.decode(self.embed(rgb), [point], H, W)
        ours = (logits[0] > 0).cpu().numpy()
        theirs = self.processor.post_process_masks(self._last_out.pred_masks.cpu(), [[H, W]])[0][0, 0].numpy().astype(bool)
        return {'dice_vs_reference': dice2d(ours, target), 'object_score': float(score[0]),
                'agreement_with_official': float(np.mean(ours == theirs))}


class MedSam2Backend:
    name = 'MedSAM2'
    supports_memory = True

    def __init__(self, checkpoint: str = '', device: str = 'cuda', repo: str | None = None):
        import torch
        repo = repo or os.environ.get('MEDSAM2_REPO', '')
        if repo:
            if not Path(repo, 'sam2').is_dir():
                raise FileNotFoundError(f'MEDSAM2_REPO={repo} has no sam2/ package (clone bowang-lab/MedSAM2 '
                                        f'at {MEDSAM2_COMMIT})')
            sys.path.insert(0, str(repo))
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import build_sam2, build_sam2_video_predictor_npz
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.torch, self.device = torch, device
        self.amp = _amp_dtype(torch)
        self.checkpoint = checkpoint or MEDSAM2_DEFAULT_CHECKPOINT
        path = self.checkpoint if Path(self.checkpoint).is_file() else hf_hub_download(
            repo_id=MEDSAM2_REPO_ID, filename=self.checkpoint)
        self.checkpoint_path = str(path)
        self.model = build_sam2(MEDSAM2_CONFIG, path, device=device)   # strict: fails on missing/unexpected weights
        self.predictor = SAM2ImagePredictor(self.model)                # official transforms and feature sizes
        for n, p in self.model.named_parameters():
            p.requires_grad = ('sam_mask_decoder' in n) or ('sam_prompt_encoder' in n)
        if not self.trainable_parameters():
            raise RuntimeError('No sam_mask_decoder/sam_prompt_encoder parameters found')
        # MedSAM2's own 3D tracking: a second model object, given the current weights per examination.
        self.video = build_sam2_video_predictor_npz(MEDSAM2_CONFIG, path, device=device)

    def describe(self) -> dict:
        return {'checkpoint': self.checkpoint, 'checkpoint_path': self.checkpoint_path, 'commit': MEDSAM2_COMMIT,
                'image_size': int(self.model.image_size),
                'parameters': sum(p.numel() for p in self.model.parameters()),
                'trainable_parameters': sum(p.numel() for p in self.trainable_parameters()),
                'amp': str(self.amp)}

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def trainable_state(self):
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        result = self.model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f'unexpected keys: {result.unexpected_keys[:5]}')

    def embed(self, rgb):
        # Same steps as SAM2ImagePredictor.set_image, without storing state on the predictor.
        torch, model, predictor = self.torch, self.model, self.predictor
        with torch.no_grad():
            x = predictor._transforms(np.asarray(rgb))[None].to(self.device)
            with torch.autocast('cuda', dtype=self.amp):
                _, feats, _, _ = model._prepare_backbone_features(model.forward_image(x))
            if model.directly_add_no_mem_embed:
                feats[-1] = feats[-1] + model.no_mem_embed
            maps = [f.float().permute(1, 2, 0).view(1, -1, *s)
                    for f, s in zip(feats[::-1], predictor._bb_feat_sizes[::-1])][::-1]
        return {'image_embed': maps[-1], 'high_res_feats': maps[:-1]}

    def decode(self, emb, points, H, W):
        import torch.nn.functional as F
        torch, model = self.torch, self.model
        n = len(points)
        xy = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        xy = self.predictor._transforms.transform_coords(xy, normalize=True, orig_hw=(H, W))[:, None]
        labels = torch.ones((n, 1), dtype=torch.int, device=self.device)
        sparse, dense = model.sam_prompt_encoder(points=(xy, labels), boxes=None, masks=None)
        low_res, _, _, score = model.sam_mask_decoder(
            image_embeddings=emb['image_embed'], image_pe=model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=False,
            repeat_image=n > 1, high_res_features=emb['high_res_feats'])
        logits = F.interpolate(low_res.float(), size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        return logits, score[:, 0].float()

    def memory_init(self, ct_s, suv_s):
        torch = self.torch
        self.video.load_state_dict(self.model.state_dict())      # zero-shot or fine-tuned prompt encoder/decoder
        frames = torch.stack([self.predictor._transforms(to_rgb(ct_s[z], suv_s[z])) for z in range(len(ct_s))])
        H, W = ct_s.shape[1:]
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.amp):
            return self.video.init_state(frames, H, W)

    def memory_track(self, state, z0, point, max_prop):
        """One click on slice z0, tracked in both directions -> {slice: 2D mask}."""
        torch, video = self.torch, self.video
        masks = {}
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.amp):
            for reverse in (False, True):
                video.reset_state(state)
                video.add_new_points_or_box(state, frame_idx=z0, obj_id=1, points=[point], labels=[1])
                for z, _, logits in video.propagate_in_video(state, start_frame_idx=z0,
                                                             max_frame_num_to_track=max_prop, reverse=reverse):
                    mask = (logits[0, 0] > 0).cpu().numpy()
                    if not mask.any():
                        break
                    masks[z] = mask
            video.reset_state(state)
        return masks

    def sanity_check(self, rgb, point, target) -> dict:
        """Our embed/decode must match the official SAM2ImagePredictor (notebook cell 9)."""
        H, W = target.shape
        with self.torch.no_grad():
            logits, score = self.decode(self.embed(rgb), [point], H, W)
        ours = (logits[0] > 0).cpu().numpy()
        self.predictor.set_image(rgb)
        masks, _, _ = self.predictor.predict(point_coords=np.array([point]), point_labels=np.array([1]),
                                             multimask_output=False)
        return {'dice_vs_reference': dice2d(ours, target), 'object_score': float(score[0]),
                'agreement_with_official': dice2d(ours, masks[0].astype(bool))}


def make_backend(model: str, checkpoint: str = '', device: str = 'cuda'):
    if model == 'sam3':
        return Sam3Backend(checkpoint, device)
    if model == 'medsam2':
        return MedSam2Backend(checkpoint, device)
    raise ValueError(model)
