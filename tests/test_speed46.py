from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pi_ideogram_forge import speed46


def request(width=4096, height=4096, mode=speed46.NATIVE):
    return SimpleNamespace(width=width, height=height,
                           override_settings={speed46.MODE_KEY: mode})


@pytest.mark.parametrize('size,expected', [
    ((4096, 4096), (1024, 1024)), ((3840, 2160), (1024, 576)),
    ((2160, 3840), (576, 1024)), ((8192, 2048), (1024, 256)),
    ((6144, 1024), (1536, 256)), ((1024, 6144), (256, 1536)),
    ((512, 768), (512, 768)), ((1536, 256), (1536, 256)),
])
def test_fast_dimensions_and_constraints(size, expected):
    p = request(*size, speed46.FAST)
    assert speed46.render_size(p) == expected
    assert (p.width, p.height) == size
    assert speed46._valid_output(*expected)
    assert all(work <= original for work, original in zip(expected, size))


@pytest.mark.parametrize('size', [(8192, 1376), (4096, 1072), (1296, 768), (768, 1296)])
def test_awkward_aspects_stay_close_without_changing_requested_canvas(size):
    work = speed46.render_size(request(*size, speed46.FAST))
    assert speed46._valid_output(*work)
    assert abs((work[0] / work[1]) / (size[0] / size[1]) - 1) < .015
    assert max(work) <= 1536


def test_native_default_saved_ui_setting_and_api_override(monkeypatch):
    modules = ModuleType('modules')
    shared = SimpleNamespace(opts=SimpleNamespace(data={}))
    modules.shared = shared
    monkeypatch.setitem(sys.modules, 'modules', modules)
    p = SimpleNamespace(width=4096, height=2304)
    assert speed46.mode(p) == speed46.NATIVE
    assert speed46.render_size(p) == (4096, 2304)
    shared.opts.data[speed46.MODE_KEY] = speed46.FAST
    assert speed46.render_size(p) == (1024, 576)
    p.override_settings = {speed46.MODE_KEY: speed46.NATIVE}
    assert speed46.render_size(p) == (4096, 2304)
    p.override_settings[speed46.MODE_KEY] = 'unrecognized'
    with pytest.raises(ValueError, match='render mode'):
        speed46.render_size(p)


@pytest.mark.parametrize('size', [(8192, 8192), (8192, 256), (1000, 1000), (128, 256)])
def test_invalid_requested_canvases_are_not_silently_repaired(size):
    with pytest.raises(ValueError, match='output needs'):
        speed46.render_size(request(*size, speed46.FAST))


def test_reference_canvases_are_independent_and_smaller_originals_not_upscaled():
    portrait = Image.new('RGB', (2048, 4096))
    small = Image.new('RGB', (512, 768))
    panorama = Image.new('RGB', (6144, 1024))
    result = speed46.resize_references([portrait, small, panorama], (4096, 2304), (1024, 576))
    assert [image.size for image in result] == [(512, 1024), (512, 768), (1536, 256)]
    assert result[1] is small
    assert portrait.size == (2048, 4096) and panorama.size == (6144, 1024)
    assert speed46.resize_references([portrait], (4096, 2304), (4096, 2304))[0] is portrait
    assert speed46.resize_references([], (4096, 4096), (1024, 1024)) == []


def test_finish_resizes_to_exact_requested_pixels_and_returns_same_image_when_native():
    image = Image.new('RGB', (1024, 576), '#12ab34')
    assert speed46.finish_image(image, (1024, 576)) is image
    result = speed46.finish_image(image, (3840, 2160))
    assert result.size == (3840, 2160) and image.size == (1024, 576)
    assert result.getpixel((1900, 1000)) == (18, 171, 52)


def test_setting_registration_is_native_by_default_and_idempotent():
    class Info:
        def __init__(self, default, label, component=None, args=None, section=None):
            self.default, self.label, self.args = default, label, args
        def info(self, value):
            self.help = value
            return self
    class Options:
        data_labels = {}
        def add_option(self, key, info):
            self.data_labels[key] = info
    shared = SimpleNamespace(opts=Options(), OptionInfo=Info)
    speed46.register_settings(shared, SimpleNamespace(Dropdown=object))
    speed46.register_settings(shared, SimpleNamespace(Dropdown=object))
    assert list(shared.opts.data_labels) == [speed46.AUTO_KEY, speed46.MODE_KEY]
    assert shared.opts.data_labels[speed46.AUTO_KEY].default is True
    info = shared.opts.data_labels[speed46.MODE_KEY]
    assert info.default == speed46.NATIVE and info.args['choices'] == list(speed46.MODES)
