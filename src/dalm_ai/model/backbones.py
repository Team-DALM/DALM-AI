"""고정 백본(미세조정 없음). 워커 프로세스당 한 번만 올린다."""

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    CLIPModel,
    CLIPProcessor,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class Backbones:
    def __init__(self, cfg: dict):
        rt = cfg["runtime"]
        if rt.get("threads"):
            torch.set_num_threads(rt["threads"])
        self.device = torch.device(rt["device"])
        names = cfg["backbones"]

        self.clip = CLIPModel.from_pretrained(names["clip"]).eval().to(self.device)
        self.clip_proc = CLIPProcessor.from_pretrained(names["clip"])
        # 주목 지도를 꺼내려면 eager 어텐션이 필요하다.
        self.dino = AutoModel.from_pretrained(names["dino"], attn_implementation="eager").eval().to(self.device)
        self.nsfw = AutoModelForImageClassification.from_pretrained(names["nsfw"]).eval().to(self.device)
        self.nsfw_proc = AutoImageProcessor.from_pretrained(names["nsfw"])
        self.nsfw_index = {v.lower(): k for k, v in self.nsfw.config.id2label.items()}["nsfw"]
        self._text_cache: dict[tuple[str, ...], np.ndarray] = {}

        # scene 벡터 전용 백본. 없으면 CLIP 임베딩을 그대로 쓴다.
        self.scene = None
        scfg = names.get("scene")
        if scfg and scfg["kind"] == "dreamsim":
            from pathlib import Path

            from dreamsim import dreamsim
            cache = Path(scfg.get("cache_dir", "~/.cache/dreamsim")).expanduser()
            self.scene, self.scene_pre = dreamsim(pretrained=True, device=str(self.device),
                                                  cache_dir=str(cache), dreamsim_type=scfg["variant"])
            self.scene.eval()
        elif scfg:
            raise ValueError(f"지원하지 않는 scene 백본: {scfg}")

    @torch.inference_mode()
    def scene_image(self, img: Image.Image, clip_emb: np.ndarray) -> np.ndarray:
        """scene 벡터. DreamSim은 사람의 '닮았다' 판단(NIGHTS)에 맞춰 조정된 임베딩이다."""
        if self.scene is None:
            return clip_emb
        return _l2(self.scene.embed(self.scene_pre(img).to(self.device))[0])

    @torch.inference_mode()
    def clip_image(self, img: Image.Image) -> np.ndarray:
        inputs = self.clip_proc(images=img, return_tensors="pt").to(self.device)
        emb = self.clip.get_image_features(**inputs).pooler_output[0]
        return _l2(emb)

    @torch.inference_mode()
    def clip_text(self, prompts: tuple[str, ...]) -> np.ndarray:
        """(n, 512) L2 정규화 텍스트 임베딩. 프롬프트 묶음별로 캐시."""
        if prompts not in self._text_cache:
            inputs = self.clip_proc(text=list(prompts), return_tensors="pt", padding=True).to(self.device)
            emb = self.clip.get_text_features(**inputs).pooler_output
            self._text_cache[prompts] = (emb / emb.norm(dim=-1, keepdim=True)).cpu().numpy()
        return self._text_cache[prompts]

    def zero_shot(self, image_emb: np.ndarray, prompts: tuple[str, ...], temperature: float) -> np.ndarray:
        logits = temperature * (self.clip_text(prompts) @ image_emb)
        e = np.exp(logits - logits.max())
        return e / e.sum()

    @torch.inference_mode()
    def dino_attention(self, img: Image.Image, width: int) -> np.ndarray:
        """마지막 층 CLS→패치 주목(헤드 평균). 4:5 사진을 자르지 않고 패치 배수로 리사이즈."""
        patch = self.dino.config.patch_size
        w = width
        h = max(patch, round(width * img.height / img.width / patch) * patch)
        x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0)
        x = ((x.permute(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD).unsqueeze(0).to(self.device)
        attn = self.dino(pixel_values=x, output_attentions=True).attentions[-1][0]  # (heads, T, T)
        start = 1 + getattr(self.dino.config, "num_register_tokens", 0)
        cls = attn[:, 0, start:].mean(dim=0)
        return cls.reshape(h // patch, w // patch).float().cpu().numpy()

    @torch.inference_mode()
    def nsfw_prob(self, img: Image.Image) -> float:
        inputs = self.nsfw_proc(images=img, return_tensors="pt").to(self.device)
        probs = self.nsfw(**inputs).logits.softmax(dim=-1)[0]
        return float(probs[self.nsfw_index])


def _l2(t: torch.Tensor) -> np.ndarray:
    t = t.float()
    return (t / t.norm()).cpu().numpy()
