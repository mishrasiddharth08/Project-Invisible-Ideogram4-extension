"""Optional local Magic Prompt using the loaded full Qwen3-VL encoder.

The user supplies the Comfy LoRA and official sidecar prompts/settings. No
network requests or downloads. Adapter hooks exist only during expansion.
"""
from pathlib import Path
import json
import threading
import math
import re
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from .magic46_protocol import expand_as_trained, aspect, _one_json_object

_LOCK = threading.Lock()
PROMPT_KEYS = ('text_to_image_brief', 'text_to_image_caption', 'image_to_image')


def _complete_stage_json(text, stage):
    """Only JSON-first replies can finish early; no repair/extraction from prose."""
    stripped = text.lstrip()
    if stripped.startswith('```'):
        fence = re.match(r'^```(?:json)?[ \t]*\r?\n', stripped, flags=re.IGNORECASE)
        if fence is None:
            return False
        stripped = stripped[fence.end():].lstrip()
    if not stripped.startswith('{'):
        return False
    try:
        data = _one_json_object(stripped, stage)
    except RuntimeError:
        return False
    if stage == 'brief':
        return isinstance(data.get('prompt'), str) and bool(data['prompt'].strip())
    if stage == 'edit':
        instruction = data.get('instruction_caption')
        return (isinstance(instruction, dict)
                and isinstance(instruction.get('high_level_instruction'), str)
                and bool(instruction['high_level_instruction'].strip()))
    composition = data.get('compositional_deconstruction')
    return (isinstance(data.get('high_level_description'), str)
            and bool(data['high_level_description'].strip())
            and isinstance(composition, dict)
            and isinstance(composition.get('elements'), list))


class _JsonCompletion:
    """Bound decoding work; inspect full replies only near closing braces."""
    def __init__(self, decode, prompt_length, stage, interval=16):
        self.decode, self.prompt_length, self.stage = decode, prompt_length, stage
        self.interval = interval
        self.token_text = {}
        self.last_checked = 0
        self.complete = False

    def check(self, input_ids):
        if self.complete:
            return True
        tokens = input_ids[0, self.prompt_length:]
        count = len(tokens)
        if count == 0:
            return False
        last = int(tokens[-1])
        if last not in self.token_text:
            self.token_text[last] = self.decode(tokens[-1:])
        if '}' not in self.token_text[last] and count - self.last_checked < self.interval:
            return False
        self.last_checked = count
        self.complete = _complete_stage_json(self.decode(tokens), self.stage)
        return self.complete


def _supported_quant_linear(module):
    """Known forward backends; adapters add outputs without merging base weights."""
    cls = type(module)
    if cls.__module__ == 'backend.operations_mixed_precision' and cls.__name__ == 'Linear':
        return getattr(module, 'quant_format', None) in {
            None, 'float8_e4m3fn', 'float8_e5m2', 'int8_tensorwise',
            'convrot_w4a4', 'nvfp4', 'mxfp8', 'w3a8_int8',
            'asym_w4a8_int8', 'w5a8_int8', 'w6a8_int8'}
    from .quantized_loading import Fp8Linear
    return type(module) is Fp8Linear


def validate_encoder_backend(model):
    """Allow known resident quantized linears; refuse unknown integer weights."""
    supported = set()
    for name, module in model.named_modules():
        if _supported_quant_linear(module):
            if not (isinstance(getattr(module, 'in_features', None), int)
                    and isinstance(getattr(module, 'out_features', None), int)):
                raise RuntimeError(f'Magic Prompt quantized linear lacks logical dimensions: {name}')
            supported.update(id(p) for p in module.parameters(recurse=False))
        elif type(module).__module__ == 'backend.operations_mixed_precision' and type(module).__name__ == 'Linear':
            raise RuntimeError(f'Magic Prompt does not recognize the Forge quantization format at {name}')
        elif isinstance(module, nn.Linear) and type(module).__module__.startswith('bitsandbytes'):
            raise RuntimeError('Magic Prompt NF4/bitsandbytes encoder support is not verified; select BF16 or a supported Forge quantized encoder')
    for name, parameter in model.named_parameters():
        if parameter.dtype not in (torch.float16, torch.bfloat16, torch.float32) and id(parameter) not in supported:
            raise RuntimeError(f'Magic Prompt has an unsupported quantized encoder tensor: {name}')


def _linear_shape(module):
    if _supported_quant_linear(module):
        return (module.out_features, module.in_features)
    if isinstance(module, nn.Linear):
        return tuple(module.weight.shape)
    raise RuntimeError(f'Unsupported Magic Prompt adapter target module: {type(module).__name__}')


def find_assets(adapter_path, assets_dir=None):
    adapter_path = Path(adapter_path)
    candidates = [Path(assets_dir)] if assets_dir else [adapter_path.parent,
        adapter_path.parent / 'magic_prompt_lora', adapter_path.parent.parent / 'magic_prompt_lora']
    for directory in candidates:
        if all((directory / name).is_file() for name in ('system_prompts.json', 'generation_config.json')):
            return directory
    raise RuntimeError('Local Magic Prompt needs the official system_prompts.json and '
                       'generation_config.json beside the adapter, in magic_prompt_lora/, '
                       'or in the selected assets directory.')


def _adapter_pairs(path, model):
    """Validate every Comfy adapter target before installing any hook."""
    state = load_file(str(path), device='cpu')
    pairs = {}
    prefix = 'text_encoders.transformer.'
    for key, value in state.items():
        if not key.startswith(prefix):
            raise RuntimeError(f'Unsupported Magic Prompt adapter key: {key}')
        key = key[len(prefix):]
        for suffix in ('.lora_A.weight', '.lora_B.weight', '.alpha'):
            if key.endswith(suffix):
                target = key[:-len(suffix)]
                if target.startswith('model.'):
                    target = 'language_model.' + target[6:]
                pairs.setdefault(target, {})[suffix] = value
                break
        else:
            raise RuntimeError(f'Unsupported Magic Prompt adapter tensor: {key}')
    validated = []
    for target, pair in pairs.items():
        module = model.get_submodule(target)
        if set(pair) != {'.lora_A.weight', '.lora_B.weight', '.alpha'}:
            raise RuntimeError(f'Incomplete adapter pair: {target}')
        a, b = pair['.lora_A.weight'], pair['.lora_B.weight']
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1 or not a.is_floating_point() or not b.is_floating_point():
            raise RuntimeError(f'Invalid Magic Prompt adapter rank or dtype: {target}')
        shape = (b.shape[0], a.shape[1])
        if a.shape[0] != b.shape[1] or shape != _linear_shape(module):
            raise RuntimeError(f'Magic Prompt adapter shape mismatch: {target}')
        alpha = pair['.alpha']
        if alpha.numel() != 1 or not math.isfinite(float(alpha)):
            raise RuntimeError(f'Invalid Magic Prompt adapter alpha: {target}')
        validated.append((module, a, b, float(alpha) / a.shape[0]))
    if not validated:
        raise RuntimeError('Empty Magic Prompt adapter')
    return validated


def validate_encoder_header(path):
    """Read only shapes; refuse missing vision/head before allocating models."""
    with safe_open(str(path), framework='pt', device='cpu') as checkpoint:
        keys = set(checkpoint.keys())
        if 'lm_head.weight' not in keys:
            raise RuntimeError('The selected text encoder has no language-generation lm_head weights')
        if not any(k.startswith(('visual.', 'model.visual.')) for k in keys):
            raise RuntimeError('Local Magic Prompt requires a full Qwen3-VL encoder including vision')
        shape = checkpoint.get_slice('lm_head.weight').get_shape()
        if shape != [151936, 4096]:
            raise RuntimeError('Local Magic Prompt requires the Qwen3-VL-8B language-generation head')
        if checkpoint.get_slice('lm_head.weight').get_dtype() not in ('BF16', 'F16', 'F32'):
            raise RuntimeError('Local Magic Prompt needs an unquantized BF16/FP16/FP32 lm_head; a quantized language head is unsupported')
        return tuple(shape)


def expand(prompt, ref, pipe, adapter_path, *, assets_dir=None, width=1024,
           height=1024, seed=0, max_new_tokens=4096, phase_cb=None, cancel_cb=None):
    """Expand text or an edit instruction with a full resident vision/text encoder.

    Full vision and a physical lm_head in the encoder file are mandatory.
    Recognized Forge/portable-FP8 linears use unmerged output hooks. A physical
    unquantized generation head remains mandatory; streaming is unsupported.
    """
    from accelerate import init_empty_weights
    from transformers import (AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration,
                              StoppingCriteria, StoppingCriteriaList)
    directory = find_assets(adapter_path, assets_dir)
    stored = json.loads((directory / 'system_prompts.json').read_text(encoding='utf-8'))
    prompts = {key: stored[key]['text'] for key in PROMPT_KEYS}
    generation_config = GenerationConfig.from_pretrained(str(directory), local_files_only=True)
    from .qwen3vl_text_encoder import TE_CONFIG_DIR
    processor = AutoProcessor.from_pretrained(str(directory) if (directory / 'preprocessor_config.json').exists()
                                              else str(TE_CONFIG_DIR), local_files_only=True)
    encoder_path = getattr(getattr(pipe, 'text_encoder', None), '_weights_path', None)
    if encoder_path is None:
        encoder_path = getattr(pipe, 'te_path', None)
    if encoder_path is None:
        raise RuntimeError('No local text encoder selected for Magic Prompt')
    validate_encoder_header(encoder_path)
    if not getattr(pipe, '_loaded', False):
        pipe.load()
    te = pipe.text_encoder
    model = te.model
    if model is None or getattr(model, 'visual', None) is None:
        raise RuntimeError('Local Magic Prompt requires a full Qwen3-VL encoder including vision')
    validate_encoder_backend(model)
    if id(model) in pipe.memory._streamed_models:
        raise RuntimeError('Local Magic Prompt currently requires a resident full text encoder; '
                           'use a supported complete encoder with sufficient GPU memory')
    weights_path = Path(te._weights_path)
    with safe_open(str(weights_path), framework='pt', device='cpu') as checkpoint:
        if 'lm_head.weight' not in checkpoint.keys():
            raise RuntimeError('The selected text encoder has no language-generation lm_head weights')
        head_weight = checkpoint.get_tensor('lm_head.weight')
    if tuple(head_weight.shape) != (model.config.text_config.vocab_size, model.config.text_config.hidden_size):
        raise RuntimeError('Text encoder language-generation head has incompatible dimensions')
    pairs = _adapter_pairs(adapter_path, model)
    references = [] if ref is None else list(ref) if isinstance(ref, (tuple, list)) else [ref]
    device, dtype = torch.device(pipe.device), te.dtype
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    handles = []
    generator = None
    head = None
    def cancelled():
        if cancel_cb and cancel_cb():
            raise InterruptedError('Local Magic Prompt interrupted')
    class Stop(StoppingCriteria):
        def __init__(self, completion):
            self.completion = completion
        def __call__(self, input_ids, scores, **kwargs):
            cancelled()
            return self.completion.check(input_ids)
    with _LOCK:
        try:
            cancelled()
            pipe._prompt_feature_cache = None
            pipe.memory.offload_cond()
            pipe.memory.offload_vae()
            pipe.memory.ensure_text_encoder_on_device()
            if any(p.is_meta or p.device != device for p in model.parameters()):
                raise RuntimeError('The complete text encoder could not be placed on the selected device')
            with init_empty_weights():
                generator = Qwen3VLForConditionalGeneration(model.config)
                head = nn.Linear(head_weight.shape[1], head_weight.shape[0], bias=False)
            head.weight = nn.Parameter(head_weight.to(device=device, dtype=dtype), requires_grad=False)
            generator.model = model
            generator.lm_head = head
            generator.eval()
            for module, a, b, scale in pairs:
                a, b = a.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)
                def hook(module, args, output, a=a, b=b, scale=scale):
                    return output + F.linear(F.linear(args[0].to(a.dtype), a), b).to(output.dtype) * scale
                handles.append(module.register_forward_hook(hook))
            calls = 0
            def generate(system, content):
                nonlocal calls
                cancelled()
                calls += 1
                if phase_cb:
                    phase_cb(f'Local Magic Prompt: {"edit instruction" if references else "brief" if calls == 1 else "caption"}')
                inputs = processor.apply_chat_template([{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
                    {'role': 'user', 'content': content}], add_generation_prompt=True,
                    tokenize=True, return_dict=True, return_tensors='pt').to(device)
                stage = 'edit' if references else 'brief' if calls == 1 else 'caption'
                completion = _JsonCompletion(
                    lambda tokens: processor.decode(tokens, skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False),
                    inputs['input_ids'].shape[1], stage)
                # The processor emits float32 image pixels; Qwen handles its
                # own vision compute dtype. Token ids remain integer tensors.
                with torch.no_grad(), torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
                    torch.manual_seed(seed)
                    result = generator.generate(**inputs, generation_config=generation_config,
                        max_new_tokens=max_new_tokens, stopping_criteria=StoppingCriteriaList([Stop(completion)]))
                tokens = result[0, inputs['input_ids'].shape[1]:]
                eos = generation_config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                if len(tokens) >= max_new_tokens and int(tokens[-1]) not in eos and not completion.complete:
                    raise RuntimeError('Local Magic Prompt reached its token limit; no partial caption used')
                cancelled()
                return processor.decode(tokens, skip_special_tokens=True)
            return expand_as_trained(generate, prompts, prompt, aspect(width, height), references)
        finally:
            for handle in handles:
                handle.remove()
            pipe._prompt_feature_cache = None
            generator = head = None
            pairs.clear()
            pipe.memory.offload_text_encoder()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
