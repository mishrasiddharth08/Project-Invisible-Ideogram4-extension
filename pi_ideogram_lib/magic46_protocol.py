"""Official Ideogram 4.6 Magic Prompt protocol (Apache-2.0 adaptation)."""
import io
import json
import math
import re
from PIL import Image
from .caption_verifier46 import CaptionVerifier
from .magic_prompt import _strip_code_fences, strip_aspect_ratio_and_bboxes


def _one_json_object(reply, stage):
    """Accept one complete object with plain commentary, never repair JSON."""
    text = _strip_code_fences(str(reply)).strip()
    start = text.find('{')
    if start < 0 or any(char in text[:start] for char in '{}[]'):
        raise RuntimeError(f'Magic Prompt {stage}: expected one complete JSON object')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def invalid_constant(value):
        raise ValueError('non-finite JSON constant')
    decoder = json.JSONDecoder(object_pairs_hook=pairs, parse_constant=invalid_constant)
    prefix = text[:start].strip()
    if prefix:
        try:
            decoder.raw_decode(prefix)
        except ValueError:
            pass
        else:
            raise RuntimeError(f'Magic Prompt {stage}: multiple JSON values are ambiguous')
    try:
        data, end = decoder.raw_decode(text, start)
    except (ValueError, json.JSONDecodeError) as error:
        raise RuntimeError(f'Magic Prompt {stage}: malformed or ambiguous JSON object') from error
    suffix = text[end:].strip()
    # Closing fences/end markers are transport delimiters, not generated data.
    suffix = re.sub(r'```(?:json)?|<\|im_end\|>|<\|endoftext\|>|</s>', '', suffix).strip()
    if (any(char in suffix for char in '{}[]')
            or re.search(r'"[^"\n]+"\s*:', text[:start] + suffix)):
        raise RuntimeError(f'Magic Prompt {stage}: multiple objects or trailing JSON fragments are ambiguous')
    if suffix:
        try:
            decoder.raw_decode(suffix)
        except ValueError:
            pass  # Ordinary explanatory prose is harmless outside the object.
        else:
            raise RuntimeError(f'Magic Prompt {stage}: multiple JSON values are ambiguous')
    return data


def aspect(width, height):
    if width > 6 * height:
        return '6:1'
    if height > 6 * width:
        return '1:6'
    divisor = math.gcd(width, height)
    return f'{width // divisor}:{height // divisor}'


def expand_as_trained(generate, prompts, prompt, aspect_ratio, references):
    """Exactly the upstream two text calls or single multimodal edit call."""
    if references:
        content = []
        ratios = []
        for index, image in enumerate(references, 1):
            ratios.append(f'  image {index}: {aspect(*image.size)}')
            if max(image.size) > 1024:
                image = image.copy()
                image.thumbnail((1024, 1024))
                buffer = io.BytesIO()
                image.convert('RGB').save(buffer, format='JPEG', quality=90)
                buffer.seek(0)
                image = Image.open(buffer).convert('RGB')
            content.append({'type': 'image', 'image': image})
        content.append({'type': 'text', 'text': 'REFERENCE IMAGE ASPECT RATIOS:\n'
                        + '\n'.join(ratios) + '\n\nUSER PROMPT:\n' + prompt})
        data = _one_json_object(generate(prompts['image_to_image'], content), 'edit')
        caption = data.get('instruction_caption')
        if not isinstance(caption, dict):
            raise RuntimeError('Magic Prompt returned no instruction_caption object')
        verifier = CaptionVerifier()
        ordered = {}
        for key in verifier.instruction_caption_key_order:
            if key not in caption:
                continue
            value = caption[key]
            if isinstance(value, list):
                value = [{k: entry[k] for k in verifier.instruction_entry_key_order if k in entry}
                         if isinstance(entry, dict) else entry for entry in value]
            ordered[key] = value
        return json.dumps({'instruction_caption': ordered}, ensure_ascii=False, separators=(',', ':'))
    def content(text):
        return [{'type': 'text', 'text': f'Aspect ratio: {aspect_ratio}\nPrompt: {text}'}]
    brief = _one_json_object(generate(prompts['text_to_image_brief'], content(prompt)), 'brief')
    if not isinstance(brief, dict) or not isinstance(brief.get('prompt'), str) or not brief['prompt'].strip():
        raise RuntimeError('Magic Prompt returned no valid brief')
    caption = json.dumps(_one_json_object(generate(prompts['text_to_image_caption'], content(brief['prompt'])), 'caption'), ensure_ascii=False)
    data = json.loads(strip_aspect_ratio_and_bboxes(caption))
    composition = data.get('compositional_deconstruction')
    elements = composition.get('elements') if isinstance(composition, dict) else None
    if isinstance(elements, list):
        verifier = CaptionVerifier()
        known = [*verifier.element_key_order_text, *verifier.element_key_order_obj]
        composition['elements'] = [{k: item[k] for k in [*known, *item] if k in item}
                                   if isinstance(item, dict) else item for item in elements]
    return json.dumps(data, ensure_ascii=False, separators=(',', ':'))
