"""Installed native-sampler checks run exclusively in a disposable process.

Set IDEOGRAM4_TEST_FORGE_ROOT (or IDEOGRAM46_TEST_EXTENSIONS) when checking a
workspace checkout. An ordinary non-Forge checkout skips without importing
Forge or altering its CLI arguments, options, or sampler registrations.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_collection_preserves_parent_host_state():
    import importlib.util
    arguments = list(sys.argv)
    watched = {name: sys.modules.get(name) for name in
               ('modules.shared', 'modules.sd_samplers', 'modules.sd_schedulers', 'pi_samplerscheduler_lib')}
    spec = importlib.util.spec_from_file_location('_native_sampling_collection_check', __file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert sys.argv == arguments
    assert all(sys.modules.get(name) is previous for name, previous in watched.items())


def test_installed_native_sampling_in_isolated_process(tmp_path):
    extension = Path(__file__).resolve().parents[1]
    explicit = os.environ.get('IDEOGRAM4_TEST_FORGE_ROOT')
    extensions = os.environ.get('IDEOGRAM46_TEST_EXTENSIONS')
    forge = Path(explicit) if explicit else Path(extensions).parent if extensions else extension.parent.parent
    required = ('modules/processing.py', 'modules_forge/shared.py',
                'extensions-builtin/sd_forge_spectrum/lib_spectrum/__init__.py')
    if not all((forge / name).is_file() for name in required):
        pytest.skip('Installed Forge host absent; set IDEOGRAM4_TEST_FORGE_ROOT for isolated native sampler checks')
    environment = dict(os.environ, GRADIO_ANALYTICS_ENABLED='False',
        PI_IDEOGRAM_TEST_EXTENSION=str(extension), PI_IDEOGRAM_TEST_FORGE=str(forge),
        PI_NATIVE_SAMPLING_REPORT=str(tmp_path / 'native-sampling-report.json'))
    code = '''
import os, sys
from pathlib import Path
extension = Path(os.environ['PI_IDEOGRAM_TEST_EXTENSION'])
forge = Path(os.environ['PI_IDEOGRAM_TEST_FORGE'])
sys.path[:0] = [str(extension), str(extension / 'tests'), str(forge), str(forge / 'modules_forge/packages')]
import pi_ideogram_lib.native_spectrum as native_spectrum
# Only this isolated process uses a virtual installed-layout path for the
# existing host lookup. Source and model files are never copied or modified.
native_spectrum.__file__ = str(forge / 'extensions/isolated-ideogram/pi_ideogram_lib/native_spectrum.py')
import pytest
raise SystemExit(pytest.main([str(extension / 'tests/host_checks/native_sampling_checks.py'), '-q', '-rs']))
'''
    result = subprocess.run([sys.executable, '-c', code], env=environment,
                            cwd=extension, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=180)
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
    assert result.returncode == 0, 'Isolated native sampler checks failed; see subprocess output above'
