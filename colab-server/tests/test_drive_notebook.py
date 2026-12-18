"""CPU-only tests for the portable Drive notebook and incomplete model detection."""

import ast
import base64
import io
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from threading import Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.model_files import validate_model_folder  # noqa: E402


class ModelFilesTests(unittest.TestCase):
    def setUp(self):
        # Avoid Windows Python 3.13's special mode=0700 ACL in managed shells.
        self.folder = Path(tempfile.gettempdir()) / ('upsist-model-test-' + uuid.uuid4().hex)
        self.folder.mkdir(mode=0o755)
        self.addCleanup(shutil.rmtree, self.folder)
        for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json'):
            (self.folder / name).write_text('{}', encoding='utf-8')
        header = json.dumps({'weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
        self.weight = self.folder / 'model.safetensors'
        self.weight.write_bytes(struct.pack('<Q', len(header)) + header + b'\0' * 4)

    def test_complete_model(self):
        self.assertEqual(validate_model_folder(self.folder), [self.weight])

    def test_truncated_weight_rejected(self):
        self.weight.write_bytes(self.weight.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, '불완전'):
            validate_model_folder(self.folder)

    def test_corrupt_header_rejected(self):
        self.weight.write_bytes(struct.pack('<Q', 2**63))
        with self.assertRaisesRegex(ValueError, '헤더'):
            validate_model_folder(self.folder)

    def test_missing_tokenizer_rejected(self):
        (self.folder / 'tokenizer.json').unlink()
        with self.assertRaisesRegex(ValueError, 'tokenizer.json'):
            validate_model_folder(self.folder)

    def test_missing_shard_rejected(self):
        (self.folder / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': {'x': 'model-00001-of-00002.safetensors'}}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '가중치'):
            validate_model_folder(self.folder)

    def test_shard_path_escape_rejected(self):
        (self.folder / 'model.safetensors.index.json').write_text(
            json.dumps({'weight_map': {'x': '../outside.safetensors'}}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '인덱스'):
            validate_model_folder(self.folder)


class DriveNotebookTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((ROOT / 'UPsist_Colab_Drive_Server.ipynb').read_text(encoding='utf-8'))
        self.cells = [cell for cell in self.document['cells'] if cell['cell_type'] == 'code']

    def test_five_executable_clean_cells(self):
        self.assertEqual(len(self.cells), 5)
        for index, cell in enumerate(self.cells):
            self.assertEqual(cell['outputs'], [])
            self.assertIsNone(cell['execution_count'])
            compile(''.join(cell['source']), f'drive-cell-{index}', 'exec')

    def test_embedded_server_is_current_and_supports_local_model(self):
        tree = ast.parse(''.join(self.cells[1]['source']))
        encoded = next(ast.literal_eval(item.value) for item in tree.body
                       if isinstance(item, ast.Assign)
                       and any(isinstance(target, ast.Name) and target.id == 'SERVER_ZIP_B64'
                               for target in item.targets))
        archive_bytes = base64.b64decode(encoded)
        self.assertEqual(archive_bytes, (ROOT / 'UPsist-Colab-Server.zip').read_bytes())
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            for name in archive.namelist():
                self.assertEqual(archive.read(name), (ROOT / name).read_text(encoding="utf-8").encode())
            self.assertIn('app/model_files.py', archive.namelist())
            self.assertIn(b'local_files_only', archive.read('app/local_llm.py'))
            self.assertIn(b'LLM_MODEL_PATH', archive.read('app/config.py'))

    def test_drive_model_precedes_guarded_server(self):
        source = ''.join(self.cells[2]['source'])
        self.assertIn('tempfile.mkdtemp', source)
        self.assertNotIn('snapshot_download', source)
        self.assertNotIn('rmtree', source)
        self.assertIn("os.environ['HF_HUB_OFFLINE'] = '1'", source)
        startup = ''.join(self.cells[3]['source'])
        self.assertTrue(startup.startswith("if not globals().get('UPSIST_LOCAL_MODEL_PATH'):"))
        self.assertIn('new_log', startup)


class LoaderSourceTests(unittest.TestCase):
    def check_source(self, local):
        # Exercise the actual loader with fake GPU modules, without installing GPU dependencies.
        source = ast.parse((ROOT / 'app/local_llm.py').read_text(encoding='utf-8'))
        function = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'initialize_model')
        tokenizer_loader = Mock(return_value=object())
        model_loader = Mock(return_value=SimpleNamespace(eval=Mock()))
        validator = Mock()
        settings = SimpleNamespace(model_id='Qwen/Qwen3.5-4B', model_path='/content/upsist-model' if local else '')
        namespace = {'_model': None, '_tokenizer': None, '_load_lock': Lock(), 'time': time,
                     'logger': Mock(), 'ModelError': RuntimeError, 'get_settings': lambda: settings,
                     'validate_model_folder': validator}
        namespace['is_model_ready'] = lambda: namespace['_model'] is not None and namespace['_tokenizer'] is not None
        fake_torch = SimpleNamespace(float16='fp16', cuda=SimpleNamespace(
            is_available=lambda: True, get_device_name=lambda _: 'T4', memory_allocated=lambda: 1,
            empty_cache=lambda: None))
        fake_transformers = SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader),
            Qwen3_5ForConditionalGeneration=SimpleNamespace(from_pretrained=model_loader),
            BitsAndBytesConfig=lambda **options: options)
        with patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_transformers}):
            exec(compile(ast.Module(body=[function], type_ignores=[]), 'actual-model-loader', 'exec'), namespace)
            namespace['initialize_model']()
            namespace['initialize_model']()
        self.assertEqual(model_loader.call_count, 1)
        self.assertEqual(tokenizer_loader.call_count, 1)
        for loader in (model_loader, tokenizer_loader):
            self.assertEqual(loader.call_args.args[0], settings.model_path or settings.model_id)
            self.assertEqual(loader.call_args.kwargs.get('local_files_only', False), local)
        self.assertEqual(validator.call_count, int(local))

    def test_drive_model_cannot_download_weights(self):
        self.check_source(True)

    def test_original_hub_loading_remains_available(self):
        self.check_source(False)


if __name__ == '__main__':
    unittest.main()
