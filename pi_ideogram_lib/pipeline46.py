"""Local-file Forge integration of official Ideogram 4.6 pipeline (Apache-2.0).

Packing, normalization, reference editing and Euler sampling follow
ideogram-oss/ideogram4.6. Host loading/offloading stays in the existing bridge.
"""
from __future__ import annotations
import logging
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence
import torch
from PIL import Image
from .constants import (IMAGE_POSITION_OFFSET, LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR, SEQUENCE_PADDING_INDICATOR)
from .pipeline import Ideogram4Pipeline, _load_vae_from_file
from .scheduler46 import V4_6_TURBO_12, LogitNormalSchedule, get_schedule_for_resolution, make_step_intervals
from .snapback46 import diff_snapback
from .latent_norm46 import get_latent_norm
from .residency46 import can_retain, can_share_encoder
from .caption_verifier46 import CaptionVerifier, normalize_pasted_caption
INPUT_IMAGE_LATENT_INDICATOR = 5
ReferenceImages = Optional[Sequence[Sequence[Image.Image]]]


@dataclass
class Ideogram4_6PipelineConfig:
  weights_repo: str = "ideogram-ai/Ideogram-4.6-dev"
  conditional_index_filename: str = (
    "transformer/diffusion_pytorch_model.safetensors.index.json"
  )
  autoencoder_filename: str = "vae/diffusion_pytorch_model.safetensors"
  text_encoder_subfolder: str = "text_encoder"
  tokenizer_subfolder: str = "tokenizer"
  patch_size: int = 2
  reference_patch_size: int = 4
  ae_scale_factor: int = 8
  max_text_tokens: int = 2048
  max_reference_tokens: int = 20480
  # A larger reference image is downscaled to this many pixels.
  max_reference_pixels: int = 4096 * 4096
  # Sizes the model supports, for the output image and for each reference image.
  min_image_side: int = 256
  max_image_side: int = 8192
  max_image_pixels: int = 4096 * 4096
  max_aspect_ratio: float = 6.0

def _check_image_size(
  config: Ideogram4_6PipelineConfig, name: str, width: int, height: int
) -> None:
  """Raise if a (width, height) is outside the sizes the model supports."""
  if (
    min(width, height) < config.min_image_side
    or max(width, height) > config.max_image_side
    or width * height > config.max_image_pixels
    or max(width, height) > config.max_aspect_ratio * min(width, height)
  ):
    raise ValueError(
      f"{name} is {width}x{height} (width x height), outside the sizes the model "
      f"supports: each side from {config.min_image_side} to {config.max_image_side} "
      f"pixels, at most {config.max_image_pixels} pixels in total and an aspect ratio "
      f"of at most {config.max_aspect_ratio:g}:1"
    )

def _snap_reference_size(
  config: Ideogram4_6PipelineConfig, size: tuple[int, int]
) -> tuple[int, int]:
  """Snap a reference image's (width, height) to the reference token grid.

  Both sides become multiples of ``ae_scale_factor * reference_patch_size``.
  """
  pixels_per_side = config.ae_scale_factor * config.reference_patch_size
  width, height = size
  scale = min(1.0, (config.max_reference_pixels / float(width * height)) ** 0.5)
  new_width = max(
    pixels_per_side, int(width * scale) // pixels_per_side * pixels_per_side
  )
  new_height = max(
    pixels_per_side, int(height * scale) // pixels_per_side * pixels_per_side
  )
  return new_width, new_height

def _size_from_references(reference_images: list[list[Image.Image]]) -> tuple[int, int]:
  """The (width, height) every prompt's first reference image has.

  Used as the output size when the caller gives none, so an edit comes back at
  the size of the image it edits.
  """
  if not reference_images or not all(reference_images):
    raise ValueError(
      "height and width are required for prompts without reference images"
    )
  sizes = {images[0].size for images in reference_images}
  if len(sizes) > 1:
    raise ValueError(
      "height and width are required when the prompts' first reference images "
      f"differ in size: {sorted(sizes)}"
    )
  return sizes.pop()

def _check_reference_sizes(
  config: Ideogram4_6PipelineConfig, images: Sequence[Image.Image]
) -> list[tuple[int, int]]:
  """Check one prompt's reference images; return their sizes snapped to the token grid."""
  pixels_per_side = config.ae_scale_factor * config.reference_patch_size
  sizes = [_snap_reference_size(config, image.size) for image in images]
  for i, (image, (w, h)) in enumerate(zip(images, sizes)):
    original = f"{image.size[0]}x{image.size[1]}"
    _check_image_size(config, f"reference image {i} ({original} before resizing)", w, h)
  num_tokens = sum((w // pixels_per_side) * (h // pixels_per_side) for w, h in sizes)
  if num_tokens > config.max_reference_tokens:
    raise ValueError(
      f"{len(images)} reference image(s) need {num_tokens} tokens at sizes {sizes}, "
      f"exceeding max_reference_tokens={config.max_reference_tokens}"
    )
  return sizes

def check_sizes(
  reference_images: ReferenceImages = None,
  *,
  height: int | None = None,
  width: int | None = None,
  config: Optional[Ideogram4_6PipelineConfig] = None,
) -> tuple[int, int]:
  """Check the output size and the reference images' sizes without loading the model.

  Raises ``ValueError`` for any size ``Ideogram4_6Pipeline.__call__`` would
  reject, so a caller can fail fast, before loading weights or running a magic
  prompt. ``reference_images`` takes one list per prompt, as the pipeline does.
  Returns the (width, height) the image will be generated at.
  """
  config = config or Ideogram4_6PipelineConfig()
  per_prompt = [list(images) for images in reference_images or []]
  if (height is None) != (width is None):
    raise ValueError("pass both height and width, or neither")
  if height is None or width is None:
    width, height = _snap_reference_size(config, _size_from_references(per_prompt))
  pixels_per_side = config.patch_size * config.ae_scale_factor
  if height % pixels_per_side != 0 or width % pixels_per_side != 0:
    raise ValueError(
      f"height and width must be multiples of {pixels_per_side}; got {width}x{height}"
    )
  _check_image_size(config, "the output image", width, height)
  for images in per_prompt:
    _check_reference_sizes(config, images)
  return width, height

class Ideogram46Pipeline(Ideogram4Pipeline):

  def __init__(self, *, cond_path, te_path, vae_path, device="cuda", dtype=torch.bfloat16, uncond_path=None):
    if uncond_path:
      raise ValueError("Ideogram 4.6 uses one CFG-free model; do not select an unconditional checkpoint")
    super().__init__(cond_path=cond_path, uncond_path=None, te_path=te_path,
                     vae_path=vae_path, device=device, dtype=dtype)
    self.caption_verifier = CaptionVerifier()
    self.config = Ideogram4_6PipelineConfig()
    shift, scale = get_latent_norm()
    self.latent_shift = shift.to(self.device)
    self.latent_scale = scale.to(self.device)
    self._prompt_feature_cache = None

  def unload(self):
    self._prompt_feature_cache = None
    super().unload()

  def _prompt_features(self, inputs, prompts, height, width, phase_callback=None, *, retain=False):
    """One CPU entry, keyed by the exact Qwen inputs including full forward shape."""
    identity = (tuple(prompts), height, width, id(self.text_encoder), self.dtype)
    packed = tuple(inputs[name].detach().cpu() for name in
                   ('token_ids', 'text_position_ids', 'indicator'))
    cached = getattr(self, '_prompt_feature_cache', None)
    hit = (cached is not None and cached[0] == identity and
           all(torch.equal(old, new) for old, new in zip(cached[1], packed)))
    self._prompt_feature_cache_hit = hit
    if hit:
      if phase_callback: phase_callback('Reusing encoded prompt')
      return cached[2].to(self.device)
    # A new source shape can require a fresh Qwen pass. Avoid transferring
    # the much larger image model twice when there is space for both.
    shared_room = retain and can_share_encoder(self, inputs['token_ids'].numel())
    if phase_callback:
      phase_callback('Encoding prompt')
    while True:
      if not shared_room:
        self.memory.offload_cond()
        self.memory.offload_vae()
      try:
        self.memory.ensure_text_encoder_on_device()
        features = self._encode_text(inputs['token_ids'], inputs['text_position_ids'], inputs['indicator'])
        break
      except torch.cuda.OutOfMemoryError:
        if not shared_room:
          raise
        shared_room = False
        logging.getLogger(__name__).warning("Retrying prompt encoding with image weights on CPU.")
      finally:
        self.memory.offload_text_encoder()
    # Clone even on CPU: a caller/model cannot alter the saved entry by aliasing.
    self._prompt_feature_cache = (identity, tuple(t.clone() for t in packed),
                                  features.detach().to('cpu', copy=True))
    return features

  def load(self, progress_cb=None):
    if self._loaded:
      return
    from .modeling_ideogram46 import load_transformer46
    self.memory.release_forge_models()
    load_device = torch.device('cpu') if self.memory.stream_weights else self.device
    try:
      if progress_cb: progress_cb('Loading Ideogram 4.6 transformer')
      self.conditional_transformer = load_transformer46(self.cond_path, load_device, self.dtype)
      if progress_cb: progress_cb('Loading text encoder and VAE')
      self.text_encoder = self._load_te()
      self.autoencoder = _load_vae_from_file(self.vae_path, load_device, self.dtype)
      self.memory.install_streaming()
      self.memory.offload_text_encoder()
      self.memory.offload_vae()
      self._loaded = True
    except Exception:
      self.unload()
      raise

  def _encode_text(self, token_ids, text_position_ids, indicator):
    # Keep upstream full-sequence Qwen forward shapes; retain only the prefix.
    text_positions = (indicator == LLM_TOKEN_INDICATOR).nonzero()
    prefix = int(text_positions[:, 1].max()) + 1
    # Causal masked image/reference suffixes cannot influence preceding text.
    # Bound large-resolution encoder work to <=2048 real text positions.
    self._text_encoding_mode = 'full sequence'
    if token_ids.shape[1] > 8192:
      token_ids = token_ids[:, :prefix]
      text_position_ids = text_position_ids[:, :prefix]
      indicator = indicator[:, :prefix]
      self._text_encoding_mode = 'bounded causal text prefix'
    inputs = dict(token_ids=token_ids, text_position_ids=text_position_ids,
                  indicator=indicator, max_text_tokens=prefix)
    return self._encode_text_batch(inputs, token_ids.shape[0], text_only=True)

  def _decode(self, z, *, grid_h, grid_w, selected=None):
    from .decode46 import decode
    return decode(self, z, grid_h=grid_h, grid_w=grid_w, selected=selected)


  def _tokenize(
    self, prompt: str, *, add_generation_prompt: bool
  ) -> tuple[torch.Tensor, int]:
    """Build chat-formatted token ids for a single prompt."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if add_generation_prompt:
      text += "<|im_start|>assistant\n"
    encoded = self.text_encoder.tokenizer(text, return_tensors="pt", add_special_tokens=False)
    token_ids = encoded["input_ids"][0]
    num_text_tokens = int(token_ids.shape[0])
    if num_text_tokens > self.config.max_text_tokens:
      raise ValueError(
        f"prompt has {num_text_tokens} tokens, exceeds max_text_tokens={self.config.max_text_tokens}"
      )
    return token_ids, num_text_tokens

  @property
  def _ae_channels(self) -> int:
    return self.conditional_transformer.config.in_channels // self.config.patch_size**2

  @property
  def _reference_latent_dim(self) -> int:
    return self._ae_channels * self.config.reference_patch_size**2

  @property
  def _reference_pixels_per_side(self) -> int:
    """Pixels along one side covered by a single reference token."""
    return self.config.ae_scale_factor * self.config.reference_patch_size

  def _check_image_size(self, name: str, width: int, height: int) -> None:
    """Raise if a (width, height) is outside the sizes the model supports."""
    _check_image_size(self.config, name, width, height)

  def _snap_reference_size(self, size: tuple[int, int]) -> tuple[int, int]:
    return _snap_reference_size(self.config, size)

  def _encode_reference_image(self, image: Image.Image):
    """Encode one reference image into latents."""
    self.memory.ensure_vae_on_gpu()
    if image.mode != "RGB":
      image = image.convert("RGB")
    target_size = self._snap_reference_size(image.size)
    if target_size != image.size:
      warnings.warn(
        f"reference image {image.size} resized to {target_size}: sides must be "
        f"multiples of {self._reference_pixels_per_side} and cover at most "
        f"max_reference_pixels={self.config.max_reference_pixels}",
        stacklevel=3,
      )
      image = image.resize(target_size, Image.Resampling.BICUBIC)

    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.view(image.size[1], image.size[0], 3)
    x = pixels.permute(2, 0, 1)[None].to(device=self.device, dtype=torch.float32)
    x.div_(127.5).sub_(1.0)

    ae_channels = self._ae_channels
    # The encoder emits mean and logvar concatenated on the channel axis. Only use the mean.
    z = self._reference_mean(x, ae_channels)

    # The latent statistics are per (patch_size, patch_size, ae_channels) slot, so undo
    # the packing to tile them over the latent grid.
    patch_size = self.config.patch_size
    shift = self.latent_shift.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    scale = self.latent_scale.view(patch_size, patch_size, ae_channels).permute(2, 0, 1)
    _, _, latent_h, latent_w = z.shape
    # Broadcast the small per-patch statistics instead of tiling two full tensors.
    tiled = z.reshape(1, ae_channels, latent_h // patch_size, patch_size, latent_w // patch_size, patch_size)
    z = ((tiled - shift[:, None, :, None, :]) / scale[:, None, :, None, :]).reshape_as(z)

    reference_patch_size = self.config.reference_patch_size
    grid_h = latent_h // reference_patch_size
    grid_w = latent_w // reference_patch_size
    z = z.view(
      1, ae_channels, grid_h, reference_patch_size, grid_w, reference_patch_size
    )
    # (patch row, patch col, channel) fastest-last, matching the packing of the stored
    # latents (and the inverse of ``_decode``).
    z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, self._reference_latent_dim)
    return z, (grid_h, grid_w)

  def _reference_mean(self, x, channels):
    def encode(pixels):
      return self.autoencoder.encoder(pixels.to(self.dtype))[:, :channels].float()

    try:
      return encode(x)
    except torch.cuda.OutOfMemoryError:
      if torch.device(self.device).type != "cuda" or max(x.shape[-2:]) <= 512:
        raise
    # The exception's traceback has released the full-size activations.
    from backend.patcher.vae import tiled_scale
    self.memory.offload_cond()
    with torch.cuda.device(self.device):
      torch.cuda.empty_cache()
    logging.getLogger(__name__).warning("Reference encoding ran out of VRAM. Retrying with Forge tiles.")
    self._tiled_reference = True
    return tiled_scale(x, encode, tile_x=512, tile_y=512, overlap=64,
                       upscale_amount=1 / self.config.ae_scale_factor, out_channels=channels,
                       output_device='cpu').to(self.device)

  def _encode_reference_images(self, images: Sequence[Image.Image]):
    """Encode one sample's reference images into concatenated latent tokens + grids."""
    if not images:
      return None, []

    # Checked from the snapped sizes, before paying for the autoencoder.
    _check_reference_sizes(self.config, images)

    latents = []
    grids = []
    for image in images:
      z, grid = self._encode_reference_image(image)
      latents.append(z)
      grids.append(grid)
    return torch.cat(latents, dim=0), grids

  def _reference_position_ids(
    self, grids: list[tuple[int, int]], start_position: int
  ) -> torch.Tensor:
    """(t, h, w) positions for reference tokens, anchored just past the text tokens.

    Reproduces Qwen-VL mRoPE over a ``[vision_start, image tokens] * num_images``
    sequence: each reference's grid starts one position past the previous reference's
    block (the vision_start token consumes that one position), and the whole run is
    translated so the first reference lands on ``start_position``.
    """
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
      offset = next_start + 1
      h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
      w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
      t_idx = torch.zeros_like(h_idx)
      blocks.append(torch.stack([t_idx, h_idx, w_idx], dim=1) + offset)
      next_start = offset + max(grid_h, grid_w)
    position_ids = torch.cat(blocks, dim=0)
    return position_ids - int(position_ids.min()) + start_position

  def _build_inputs(
    self,
    prompts: list[str],
    reference_images: list[list[Image.Image]],
    height: int,
    width: int,
    *,
    compact_references: bool = False,
  ) -> dict[str, torch.Tensor]:
    """Build the packed sequence (text + reference latent + image tokens) for one batch."""

    tokenized = [
      self._tokenize(p, add_generation_prompt=not images)
      for p, images in zip(prompts, reference_images)
    ]
    batch_size = len(prompts)

    # Pixels along one side covered by a single output image token.
    pixels_per_side = self.config.patch_size * self.config.ae_scale_factor
    if height % pixels_per_side != 0 or width % pixels_per_side != 0:
      raise ValueError(
        f"height/width must be divisible by patch_size*ae_scale_factor={pixels_per_side}"
      )
    self._check_image_size("the output image", width, height)
    grid_h = height // pixels_per_side
    grid_w = width // pixels_per_side
    num_image_tokens = grid_h * grid_w

    encoded_refs = [
      self._encode_reference_images(images) for images in reference_images
    ]
    num_ref_tokens = [
      0 if latents is None else latents.shape[0] for latents, _ in encoded_refs
    ]

    # Conditioning region (text + reference tokens) is left-padded to a common length so
    # samples with differently sized references pack together.
    cond_len = max(
      num_text + num_ref for (_, num_text), num_ref in zip(tokenized, num_ref_tokens)
    )
    total_seq_len = cond_len + num_image_tokens

    # Image position ids (t=0, h, w) offset to keep them disjoint from text and reference
    # positions.
    h_idx = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    w_idx = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    t_idx = torch.zeros_like(h_idx)
    image_pos = torch.stack([t_idx, h_idx, w_idx], dim=1) + IMAGE_POSITION_OFFSET

    token_ids = torch.zeros(batch_size, total_seq_len, dtype=torch.long)
    text_position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)
    position_ids = torch.zeros(batch_size, total_seq_len, 3, dtype=torch.long)

    segment_ids = torch.full(
      (batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long
    )
    indicator = torch.full(
      (batch_size, total_seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long
    )
    # Reference tokens end at cond_len for every prompt. No output token ever
    # needs a 512-channel reference. Preserve full packing for standalone callers.
    ref_length = max(num_ref_tokens) if compact_references else total_seq_len
    ref_offset = cond_len - ref_length if compact_references else 0
    ref_latents = torch.zeros(
      batch_size, ref_length, self._reference_latent_dim, dtype=torch.float32, device=self.device
    )

    for b, ((toks, num_text), (ref_z, ref_grids)) in enumerate(
      zip(tokenized, encoded_refs)
    ):
      num_ref = num_ref_tokens[b]
      pad_len = cond_len - num_text - num_ref

      # Layout: [pad_len] [text tokens] [reference latent tokens] [image tokens]
      text_start = pad_len
      ref_start = text_start + num_text
      token_ids[b, text_start:ref_start] = toks
      # Reference and image token slots stay at 0.

      text_pos = torch.arange(num_text)
      text_pos_3d = torch.stack([text_pos, text_pos, text_pos], dim=1)
      text_position_ids[b, text_start:ref_start] = text_pos_3d
      position_ids[b, text_start:ref_start] = text_pos_3d
      position_ids[b, cond_len:] = image_pos

      indicator[b, text_start:ref_start] = LLM_TOKEN_INDICATOR
      indicator[b, cond_len:] = OUTPUT_IMAGE_INDICATOR

      if num_ref:
        assert ref_z is not None
        # Reference positions continue right after this sample's text positions.
        position_ids[b, ref_start:cond_len] = self._reference_position_ids(
          ref_grids, start_position=num_text
        )
        indicator[b, ref_start:cond_len] = INPUT_IMAGE_LATENT_INDICATOR
        ref_latents[b, ref_start - ref_offset:cond_len - ref_offset] = ref_z

      # Segment id 1 for the whole (text + references + image) sample; padding stays -1.
      segment_ids[b, text_start:] = 1

    inputs = {
      "token_ids": token_ids.to(self.device),
      "text_position_ids": text_position_ids.to(self.device),
      "position_ids": position_ids.to(self.device),
      "segment_ids": segment_ids.to(self.device),
      "indicator": indicator.to(self.device),
      "ref_latents": ref_latents,
      "num_image_tokens": num_image_tokens,  # type: ignore[dict-item]
      "grid_h": grid_h,  # type: ignore[dict-item]
      "grid_w": grid_w,  # type: ignore[dict-item]
      "cond_len": cond_len,  # type: ignore[dict-item]
    }
    return inputs  # type: ignore[return-value]

  def _verify_prompts(
    self, prompts: list[str], *, raise_on_issues: bool = True
  ) -> None:
    """Run each JSON prompt through the caption verifier.

    A prompt that is not a JSON object (it does not start with ``{``) is a
    natural-language prompt: the model accepts those, so it is not checked.

    Raises ``ValueError`` if any prompt has issues. When ``raise_on_issues``
    is False, issues are emitted as warnings instead.
    """
    messages: list[str] = []
    for i, prompt in enumerate(prompts):
      if not prompt.lstrip().startswith("{"):
        continue
      issues = self.caption_verifier.verify_raw(prompt)
      if not issues:
        continue
      messages.append(f"caption verifier flagged prompt[{i}]:\n" + "\n".join(issues))
    if not messages:
      return
    combined = "\n".join(messages)
    if raise_on_issues:
      raise ValueError(combined)
    warnings.warn(combined, stacklevel=2)

  def _check_reference_images(
    self,
    reference_images: ReferenceImages,
    batch_size: int,
  ) -> list[list[Image.Image]]:
    """Validate ``reference_images``: one list of reference images per prompt."""
    if reference_images is None:
      return [[] for _ in range(batch_size)]
    if len(reference_images) != batch_size:
      raise ValueError(
        f"reference_images has {len(reference_images)} entries, expected one list "
        f"per prompt ({batch_size})"
      )
    for i, images in enumerate(reference_images):
      if not isinstance(images, list) or not all(
        isinstance(image, Image.Image) for image in images
      ):
        raise TypeError(
          f"reference_images[{i}] must be a list of PIL images (possibly empty)"
        )
    return [list(images) for images in reference_images]

  @torch.no_grad()
  def __call__(
    self,
    prompts: str | list[str],
    *,
    reference_images: ReferenceImages = None,
    height: int | None = None,
    width: int | None = None,
    num_steps: int = V4_6_TURBO_12.num_steps,
    mu: float = V4_6_TURBO_12.mu,
    std: float = V4_6_TURBO_12.std,
    alpha: float = V4_6_TURBO_12.alpha,
    seed: Optional[int] = None,
    schedule: Optional[LogitNormalSchedule] = None,
    raise_on_caption_issues: bool = True,
    snapback: bool = True,
    init_image: Image.Image | None = None,
    step_callback=None,
    preview_callback=None,
    phase_callback=None,
    on_actual_steps=None,
    cancel_callback=None,
    vae_decode_mode=None,
    auto_memory=False,
    _variation_inputs=None,
    preview_interval=None,
    native_spectrum=None,
    accelerator=None,

  ) -> list[Image.Image]:
    """Generate images for the given prompts.

    Sampling is CFG-free: each step is a single transformer pass. ``mu``, ``std``
    and ``alpha`` set the resolution-aware logit-normal schedule (see
    ``get_schedule_for_resolution``); the defaults are the recommended sampler.

    ``height`` and ``width`` are required for text-to-image. With reference
    images they may both be omitted: the image is then generated at the first
    reference image's size snapped to the reference token grid, and resized to
    that reference's exact size, so an edit lines up with the image it edits.

    With ``snapback`` (the default), when an output is the size of its prompt's
    first reference image, the pixels the edit did not change are restored from
    that reference. Other outputs, including text-to-image, are returned as
    generated.
    """
    self._native_spectrum_stats = None
    if isinstance(prompts, str):
      prompts = [prompts]

    if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
      raise ValueError("Enter a non-empty prompt")
    if not isinstance(num_steps, int) or not 1 <= num_steps <= 1000:
      raise ValueError("Steps must be between 1 and 1000")
    if init_image is not None:
      if reference_images is not None:
        raise ValueError("Pass init_image or reference_images, not both")
      reference_images = [[init_image] for _ in prompts]
    per_prompt_references = self._check_reference_images(reference_images, len(prompts))
    # Sizes first: cheap, and the most common mistake.
    output_size = None
    if height is None and width is None and all(per_prompt_references):
      output_size = _size_from_references(per_prompt_references)
    width, height = check_sizes(
      per_prompt_references, height=height, width=width, config=self.config
    )
    prompts = [normalize_pasted_caption(prompt) for prompt in prompts]
    self._verify_prompts(prompts, raise_on_issues=raise_on_caption_issues)

    schedule = schedule or get_schedule_for_resolution(
      (height, width), known_mean=mu, std=std, alpha=alpha
    )
    # Evaluate shared endpoints once, avoiding two GPU synchronizations per step.
    times = schedule(make_step_intervals(num_steps).to(self.device)).tolist()
    if accelerator is not None:
      accelerator.bind(times[::-1], [1.] * num_steps)

    pixels = width * height * len(prompts)
    peak_pixels = max([pixels] + [im.width * im.height for refs in per_prompt_references for im in refs])
    retain = auto_memory and can_retain(self, peak_pixels)
    self._variation_hit = _variation_inputs is not None and 'inputs' in _variation_inputs
    if not retain:
      self.memory.offload_vae()
      if any(per_prompt_references) and not self._variation_hit:
        self.memory.offload_cond()
    self.memory.reclaim_if_contended(width=width, height=height)
    # The caller owns the dict for just one fixed set of variation inputs.
    # No source images or reference latents are retained across requests.
    if self._variation_hit:
      inputs = _variation_inputs['inputs']
    else:
      if phase_callback: phase_callback('Encoding references')
      self._tiled_reference = False
      inputs = self._build_inputs(
        prompts, per_prompt_references, height=height, width=width, compact_references=True
      )
      if _variation_inputs is not None:
        _variation_inputs['inputs'] = inputs
    batch_size = len(prompts)
    num_image_tokens = inputs["num_image_tokens"]
    grid_h, grid_w = inputs["grid_h"], inputs["grid_w"]
    cond_len = inputs["cond_len"]
    latent_dim = self.conditional_transformer.config.in_channels

    if not retain or self._tiled_reference:
      self.memory.offload_vae()
    if self._variation_hit and not retain:
      _variation_inputs.pop('features', None)
    if self._variation_hit and 'features' in _variation_inputs:
      llm_features = _variation_inputs['features']
      self._prompt_feature_cache_hit = True
    else:
      llm_features = self._prompt_features(inputs, prompts, height, width, phase_callback,
                                           retain=retain and not self._tiled_reference)
      if _variation_inputs is not None and retain:
        _variation_inputs['features'] = llm_features

    self.memory.ensure_cond_on_gpu()
    self._preview_grid = (grid_h, grid_w)
    if on_actual_steps: on_actual_steps(num_steps)
    if phase_callback: phase_callback('Sampling')
    generator = torch.Generator(device=self.device)
    if seed is not None:
      generator.manual_seed(seed)
    z = torch.randn(  # type: ignore[call-overload]
      batch_size,
      num_image_tokens,
      latent_dim,
      dtype=torch.float32,
      device=self.device,
      generator=generator,
    )

    packed_z = torch.zeros(  # type: ignore[call-overload]
      batch_size,
      cond_len + num_image_tokens,
      latent_dim,
      dtype=torch.float32,
      device=self.device,
    )

    # Events time the sampling loop on its CUDA stream without synchronizing each step.
    from time import perf_counter
    sample_start = perf_counter()
    events = None
    if torch.device(self.device).type == "cuda":
      stream = torch.cuda.current_stream(self.device)
      events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
      events[0].record(stream)
    text_cache = {}
    conditioning = dict(llm_features=llm_features, position_ids=inputs["position_ids"],
                        indicator=inputs["indicator"],
                        segment_ids=inputs["segment_ids"] if batch_size > 1 else None)
    references = inputs["ref_latents"]
    ref_start = cond_len - references.shape[1]
    if references.shape[1]:
      conditioning['ref_latents'] = references

    def forward(image_z, model_t, indices=None):
      full = indices is None or len(indices) == batch_size
      current = conditioning if full else {
        key: value.index_select(0, indices) if value is not None else None
        for key, value in conditioning.items()
      }
      packed = packed_z[:image_z.shape[0]]
      packed[:, cond_len:].copy_(image_z)
      out = self.conditional_transformer(
        x=packed, t=model_t, text_cache=text_cache if full else None,
        reference_start=ref_start, **current)
      return out[:, cond_len:]

    native = None
    if native_spectrum is not None:
      from .native_spectrum import ForgeSpectrum
      from .spectrum46 import spectrum_velocity
      native = ForgeSpectrum(num_steps, self.device, native_spectrum, model=self.conditional_transformer)
    try:
      for i in range(num_steps - 1, -1, -1):
        if cancel_callback and cancel_callback():
          raise InterruptedError('Ideogram 4.6 generation cancelled')
        t_val, s_val = times[i + 1], times[i]
        completed = num_steps - i
        if accelerator is not None:
          accelerator.begin(completed - 1, z, t_val, 1.)
        if native is None:
          t = torch.full((batch_size,), t_val, dtype=torch.float32, device=self.device)
          v = forward(z, t)
        else:
          v = spectrum_velocity(native, z, t_val, completed - 1, forward)
        if accelerator is not None:
          accelerator.end(v)
        z = z + v * (s_val - t_val)
        if step_callback: step_callback(completed, num_steps)
        if preview_callback and (preview_interval is None or (
            preview_interval > 0 and completed < num_steps and completed % preview_interval == 0)):
          preview_callback(z + (1.0 - s_val) * v)
    finally:
      if native is not None:
        self._native_spectrum_stats = dict(real_calls=native.real_calls, forecast_calls=native.forecast_calls)
        native.close()

    if events:
      events[1].record(stream)
    else:
      self._denoise_seconds = perf_counter() - sample_start
    # Drop per-step allocations before budgeting the full resolution VAE.
    del forward, v, references, llm_features, inputs
    packed_z = None
    text_cache.clear()
    conditioning.clear()
    if cancel_callback and cancel_callback():
      raise InterruptedError('Ideogram 4.6 generation cancelled')
    if accelerator is not None and accelerator.probe:
      if not retain:
        self.memory.offload_cond()
      return []
    # Re-check after sampling. Never retain weights at the expense of
    # switching the user's full-frame decode to a tiled one.
    self._resident46 = auto_memory and can_retain(self, pixels)
    if not self._resident46:
      self.memory.offload_cond()
    self.memory.ensure_vae_on_gpu()
    if phase_callback: phase_callback('Decoding')
    decode_options = {'selected': vae_decode_mode} if vae_decode_mode is not None else {}
    images = self._decode(z, grid_h=grid_h, grid_w=grid_w, **decode_options)
    if output_size is not None and output_size != (width, height):
      images = [image.resize(output_size, Image.Resampling.BICUBIC) for image in images]
    if snapback:
      images = [
        diff_snapback(image, references[0])
        if references and image.size == references[0].size
        else image
        for image, references in zip(images, per_prompt_references)
      ]
    if not self._resident46 or not can_retain(self, pixels):
      self.memory.offload_vae()
      if self._resident46:
        self.memory.offload_cond()
        self._resident46 = False
    if events:
      events[1].synchronize()
      self._denoise_seconds = events[0].elapsed_time(events[1]) / 1000
    return images

Ideogram4_6Pipeline = Ideogram46Pipeline
