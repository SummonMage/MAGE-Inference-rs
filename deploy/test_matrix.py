import contextlib
import io
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import matrix as m


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'report'
        self.fixture = self.root / 'minilm.embed'
        (self.fixture / 'inputs').mkdir(parents=True)
        m.write(self.fixture / 'request.json', {'operation': 'minilm.embed', 'params': {}})
        self.args = ['--fixtures', str(self.root), '--out', str(self.out)]
        self.local = ['--packages', str(self.root)]
        self.one = ['--operation', 'minilm.embed']
        env = patch.dict(os.environ, {'PATH': os.environ['PATH']}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def bridge(self, cmd, *, env, **kwargs):
        self.assertEqual(env['MAGE_TRACE'], '1')
        case = Path(env['MAGE_CASE'])
        request = m.read(case / 'request.json')
        mode = request['mode']
        self.assertEqual(cmd, m.REMOTE if mode == 'remote' else m.BRIDGE)
        self.assertEqual('MAGE_PACKAGES' in env, mode != 'remote')
        modes = ['local', 'remote'] if mode == 'both' else [mode]
        m.write(case / 'capabilities.json', {x: ['minilm.embed'] for x in modes})
        for x in modes:
            for i in range(request['runs']):
                tag = f'{x}-{i}'
                (case / tag).mkdir()
                m.write(case / tag / 'embeddings.json', [[0.25] * 384])
                (case / f'{tag}.seconds').write_text(str(i + 1))
                if x == 'local':
                    m.write(case / f'{tag}.trace.json', dict(dict.fromkeys(m.FIELDS, 0),
                                                             backend="cpu", budget_gib=0))

    def execute(self, *args):
        with (patch.object(m.subprocess, 'run', self.bridge),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            return m.main(self.args + list(args))

    def test_all_required_even_if_fixtures_missing(self):
        self.assertEqual(len(m.OPS), 21)
        self.assertEqual(self.execute(*self.local), 1)
        report = m.read(self.out / 'report.json')
        self.assertEqual(set(report['errors']), m.OPS - {'minilm.embed'})
        result = report['operations']['minilm.embed']
        self.assertEqual(result['timing']['local']['repeat_median_ms'], 3000)
        self.assertEqual(len(result['samples']), 8)
        self.assertEqual(result['samples'][0]['cpu_fallbacks'], 0)
        self.assertIsNone(result['samples'][1]['cpu_fallbacks'])

    def test_no_partial_release(self):
        for args in [self.one, ['--runs', '1'], ['--mode', 'local']]:
            with self.assertRaises(SystemExit):
                self.execute(*self.local, '--release', *args)
        self.assertEqual(self.execute(*self.local, '--release', '--mode', 'local',
                                      '--backend', 'cpu'), 1)
        self.assertIn('golden.json', m.read(self.out / 'report.json')['errors']['minilm.embed'])

    def test_remote_only_requires_credentials_not_packages(self):
        with self.assertRaises(SystemExit):
            self.execute(*self.one, '--mode', 'remote')
        os.environ.update(MAGE_MATRIX_URL='https://host', MAGE_MATRIX_TOKEN='secret', MAGE_PACKAGES='unused')
        self.assertEqual(self.execute(*self.one, '--mode', 'remote'), 0)
        self.assertNotIn('secret', (self.out / 'report.json').read_text())

    def test_strict_trace_and_parity(self):
        self.assertEqual(self.execute(*self.one, *self.local, '--strict-trace'), 1)
        self.assertIn('peak_ram_bytes', m.read(self.out / 'report.json')['errors']['minilm.embed'])
        case = self.out / 'minilm.embed'
        m.write(case / 'remote-0/embeddings.json', [[0.5] * 384])
        with self.assertRaisesRegex(ValueError, 'differs'):
            m.collect(case, 'minilm.embed', ['local', 'remote'], 1, False, None)
        with self.assertRaisesRegex(ValueError, 'advertised'):
            m.collect(case, 'triposr.mesh', ['local'], 1, False, None)

    def test_wrong_golden(self):
        m.write(self.fixture / 'golden.json', {'embeddings.json': 'wrong'})
        self.assertEqual(self.execute(*self.local, *self.one), 1)
        self.assertIn('golden', m.read(self.out / 'report.json')['errors']['minilm.embed'])

    def test_remote_limits(self):
        self.assertEqual(self.execute(*self.one, *self.local), 0)
        case = self.out / 'minilm.embed'
        path = case / 'remote-0.trace.json'
        trace = dict(dict.fromkeys(m.FIELDS, 0), backend="vulkan", budget_gib=1)
        for change, error in [({"peak_vram_bytes": (1 << 30) + 1}, "peak VRAM"),
                              ({"cpu_fallbacks": 1}, "fallback"),
                              ({"backend": "cpu"}, "expected backend"),
                              ({"budget_gib": 2}, "requested budget")]:
            m.write(path, trace | change)
            with self.assertRaisesRegex(ValueError, error):
                m.collect(case, 'minilm.embed', ['remote'], 1, True, None, "vulkan", 1)
        m.write(path, trace | {"backend": "cpu", "budget_gib": 0, "peak_vram_bytes": None})
        m.collect(case, 'minilm.embed', ['remote'], 1, True, None, "cpu", 0)

    def test_approved_limits(self):
        self.assertEqual(self.execute(*self.one, *self.local), 0)
        result = m.read(self.out / 'report.json')['operations']['minilm.embed']
        limits = dict(result['timing']['local'], peak_ram_bytes=0, peak_vram_bytes=0,
                      uploaded_bytes=0, readback_bytes=0)
        m.check_limits(result, 'local', limits)
        for key in limits:
            with self.assertRaisesRegex(ValueError, key):
                m.check_limits(result, 'local', {k: v for k, v in limits.items() if k != key})
        with self.assertRaisesRegex(ValueError, 'repeat_median_ms'):
            m.check_limits(result, 'local', limits | {'repeat_median_ms': 1})

    def test_hunyuan_worker_output(self):
        data = {"positions": [[0, 0, 0], [0, 1, 0], [1, 0, 0]], "indices": [0, 1, 2]}
        m.write(self.root / "result.json", data)
        self.assertEqual(m.inspect("hunyuan3d.mesh", self.root)["faces"], 1)
        for indices in [[0, 1], [0, 1, 3]]:
            m.write(self.root / "result.json", data | {"indices": indices})
            with self.assertRaises(ValueError):
                m.inspect("hunyuan3d.mesh", self.root)

    def test_artifact_shapes(self):
        path = self.root / 'result.glb'
        doc = {'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
               'bufferViews': [{'byteLength': 36}],
               'accessors': [{'bufferView': 0, 'componentType': 5126, 'type': 'VEC3', 'count': 3}]}
        data = m.json.dumps(doc).encode()
        data += b' ' * (-len(data) % 4)
        path.write_bytes(struct.pack('<4sIII4s', b'glTF', 2, len(data) + 64, len(data), b'JSON')
                         + data + struct.pack('<I4s9f', 36, b'BIN\0', 0, 0, 0, 1, 0, 0, 0, 1, 0))
        for op in m.OPS:
            if op.endswith(('.mesh', '.texture', '.refine', '.bake')) and op != 'hunyuan3d.mesh':
                self.assertEqual(m.inspect(op, self.root)['parts'][0]['faces'], 1)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            m.glb(path)
        m.write(self.root / 'result.json', {'vertices': [[0, 0, 0]], 'faces': [[0, 1, 2]]})
        with self.assertRaisesRegex(ValueError, 'face'):
            m.inspect('hunyuan3d.mesh', self.root)
        m.write(self.root / 'stdout', {'accepted': True, 'score': 70, 'reason': 'fine'})
        self.assertEqual(m.inspect('qwen3-vl.review', self.root)['score'], 70)
        (self.root / 'embeddings.json').write_text('[[NaN]]')
        with self.assertRaises(ValueError):
            m.inspect('minilm.embed', self.root)

    def test_audio_decode(self):
        path = self.root / 'result.wav'
        with wave.open(str(path), 'wb') as w:
            w.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
            w.writeframes(b'\x01\x00' * 800)
        self.assertEqual(m.inspect('moss-soundeffect.generate', self.root)['channels'], 1)
