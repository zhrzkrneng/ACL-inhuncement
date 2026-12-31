"""The two pretrained encoders DORA builds on.

Imports transformers at module scope, like `src/encoders.py`, so nothing that CI
imports may import this module at module scope; `scripts/train_dora.py` reaches
it through a wrapper that imports on call.

* Image: the OpenAI CLIP ViT-B/32 image tower and its projection, 512-d output,
  frozen. The released script loads the same checkpoint through OpenAI's own
  `clip` package; this is the Hugging Face export of it. The weights are the
  same, the implementation is not, so features agree to float rounding and not
  bit for bit.
* Text: XGLM-564M, fine-tuned, 1024-d token states. XGLM's tokenizer prepends a
  `</s>` token to every caption, so with `max_len` 50 a caption keeps 49 tokens.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, CLIPVisionModelWithProjection

CLIP_NAME = "openai/clip-vit-base-patch32"
XGLM_NAME = "facebook/xglm-564M"


class ClipImage(nn.Module):
    def __init__(self, name: str = CLIP_NAME):
        super().__init__()
        self.model = CLIPVisionModelWithProjection.from_pretrained(name)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).image_embeds


class XglmText(nn.Module):
    def __init__(self, name: str = XGLM_NAME):
        super().__init__()
        self.model = AutoModel.from_pretrained(name)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state


def build_encoders():
    """-> (image_encoder, text_encoder, tokenizer)"""
    return ClipImage(), XglmText(), AutoTokenizer.from_pretrained(XGLM_NAME)


def versions() -> dict:
    import transformers

    return {"transformers": transformers.__version__}
