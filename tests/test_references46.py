from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys
import base64

import pytest
from PIL import Image
from pi_ideogram_forge import references46 as refs


@pytest.fixture
def native(tmp_path, monkeypatch):
    path = tmp_path / 'extensions-builtin/sd_forge_image_stitch/scripts/image_stitch.py'
    monkeypatch.setattr(refs, '_native_script_path', lambda: path.resolve())
    return type('ImageStitch', (), {'filename': str(path), 'args_from': 2, 'args_to': 4})()


def request(native, enabled, gallery, initial=None):
    return SimpleNamespace(init_images=initial, scripts=SimpleNamespace(alwayson_scripts=[native]),
                           script_args=(None, 99, enabled, gallery))


def test_native_gallery_opt_in_preserves_original_order_sizes_and_identity(native):
    a, b, c = [Image.new('RGB', size) for size in ((1000,750),(512,256),(1024,2048))]
    gallery = [(b, 'style'), (c, None)]
    p = request(native, True, gallery, [a])
    assert refs.collect_references46(p) == [a,b,c]
    assert [x.size for x in refs.collect_references46(p)] == [(1000,750),(512,256),(1024,2048)]
    assert p.init_images == [a] and gallery == [(b,'style'),(c,None)]
    p.script_args = (None,99,False,gallery)
    assert refs.collect_references46(p) == [a]


def test_direct_api_init_images_are_references_not_output_batch_and_unknown_plugins_ignored():
    images = [Image.new('RGB',(256,256)), Image.new('RGB',(512,256))]
    p = SimpleNamespace(init_images=images, batch_size=1, reference_images=['third-party'],extra_images=['third-party'])
    assert refs.collect_references46(p) == images
    assert refs.collect_references46(SimpleNamespace()) == []


def test_enabled_api_gallery_decodes_native_base64_order(native, monkeypatch):
    images = [Image.new('RGB',(256,256)),Image.new('RGB',(512,512))]
    api = ModuleType('modules.api.api')
    seen = []
    def decode(value):
        seen.append(value)
        return images[int(base64.b64decode(value).decode()[-1])]
    api.decode_base64_to_image = decode
    monkeypatch.setitem(sys.modules, 'modules.api.api', api)
    values = [base64.b64encode(value).decode() for value in (b'image0',b'image1')]
    assert refs.collect_references46(request(native,True,values)) == images
    assert seen == values


@pytest.mark.parametrize('value', ['https://example.com/image.png', 'http://localhost/image.png', 'C:/image.png', 'data:image/png;bad,abc', 'not base64!'])
def test_urls_and_paths_rejected_before_host_decoder(native, monkeypatch, value):
    api = ModuleType('modules.api.api')
    api.decode_base64_to_image = lambda value: pytest.fail('unsafe host decoder was called')
    monkeypatch.setitem(sys.modules, 'modules.api.api', api)
    with pytest.raises(ValueError):
        refs.collect_references46(request(native,True,[value]))


def test_third_party_imagestitch_requires_supported_owner_and_disabled_does_nothing(native):
    native.filename = 'third-party/scripts/image_stitch.py'
    p = request(native, False, [(Image.new('RGB',(256,256)),None)])
    assert refs.collect_references46(p) == []
    p.script_args = (None,99,True,p.script_args[-1])
    with pytest.raises(ValueError, match='built-in'):
        refs.collect_references46(p)


@pytest.mark.parametrize('enabled,gallery', [('true',[]),(True,{'image':'bad'}),(True,[(None,None)]),(True,[(1,2,3)])])
def test_malformed_native_inputs_fail(native, enabled, gallery):
    with pytest.raises(ValueError):
        refs.collect_references46(request(native,enabled,gallery))


def test_enabled_unknown_slice_contract_fails(native):
    native.args_to = 5
    with pytest.raises(ValueError,match='argument pair'):
        refs.collect_references46(request(native,True,[]))


def test_real_host_native_ui_and_api_contract_when_available(monkeypatch):
    import ast
    root = Path('G:/FORGE UI NEO/sd-webui-forge-classic')
    source = root/'extensions-builtin/sd_forge_image_stitch/scripts/image_stitch.py'
    if not source.exists():
        pytest.skip('optional live Forge source unavailable')
    tree = ast.parse(source.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ImageStitch')
    ui = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='ui')
    assert any(isinstance(n,ast.Return) and isinstance(n.value,ast.List)
               and [getattr(v,'id',None) for v in n.value.elts]==['enable','references'] for n in ast.walk(ui))
    api = (root/'modules/api/api.py').read_text(encoding='utf-8')
    assert 'p.init_images = [decode_base64_to_image(x) for x in init_images]' in api
    loader = (root/'modules/scripts.py').read_text(encoding='utf-8')
    assert 'script.filename = script_data.path' in loader
    # Instantiate the actual host class without importing its CUDA/UI globals.
    namespace = {'scripts': SimpleNamespace(Script=object)}
    exec(compile('from __future__ import annotations\n'+ast.unparse(cls), str(source), 'exec'), namespace)
    script = namespace['ImageStitch']()
    script.filename, script.args_from, script.args_to = str(source), 2, 4
    paths = ModuleType('modules.paths_internal')
    paths.extensions_builtin_dir = str(root/'extensions-builtin')
    monkeypatch.setitem(sys.modules,'modules.paths_internal', paths)
    image = Image.new('RGB',(1000,750))
    assert script.title() == 'ImageStitch Integrated'
    assert refs.collect_references46(request(script,True,[(image,None)])) == [image]
