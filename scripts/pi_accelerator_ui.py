"""One native Forge selection. This extension never replaces a sampler."""
import sys
from pathlib import Path

import gradio as gr

from modules import scripts

root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
from pi_accelerator import api  # noqa: E402


class ProjectInvisibleAccelerator(scripts.Script):
    pi_accelerator_protocol = 1
    sorting_priority = 2027

    def title(self):
        return 'Project Invisible Accelerator'

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        return [gr.Dropdown(api.OPTIONS, value='Auto', label=self.title(),
                            elem_id=('img2img' if is_img2img else 'txt2img') + '_pi_accelerator',
                            info='Auto uses PRICE on 4 (first render calibrates) and Forge Spectrum on 4.6. Exact disables both.')]

    def process(self, p, mode, *args, **kwargs):
        if mode in ('PRICE', 'Calibrate PRICE'):
            api.report(p, 'Normal generation | No compatible model adapter was activated')

