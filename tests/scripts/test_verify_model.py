"""The parts of scripts/verify_model.py that need no model: which provider a
session really runs on, and what the checks say when the card was asked for and
the processor answered."""
import contextlib
import io
import unittest

import graphs  # noqa: F401  (puts scripts/ on the path)
import verify_model as vm


class FakeSession:
    def __init__(self, providers):
        self._providers = providers
        self.ran = False

    def get_providers(self):
        return self._providers

    def get_inputs(self):
        return []

    def run(self, *_):
        self.ran = True
        raise AssertionError("the session must not be run")


def lines_of(fn, *args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fn(*args)
    return out.getvalue().splitlines()


class SessionProvider(unittest.TestCase):
    def test_the_provider_the_session_got(self):
        cuda = FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(vm._gpu_provider_of(cuda), "CUDAExecutionProvider")
        self.assertEqual(vm._gpu_provider_of(FakeSession(["DmlExecutionProvider"])), "DmlExecutionProvider")
        # Asked for the card, opened on the processor.
        self.assertIsNone(vm._gpu_provider_of(FakeSession(["CPUExecutionProvider"])))
        self.assertIsNone(vm._gpu_provider_of(FakeSession([])))


class Preload(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self._import_ort = vm._import_ort
        vm._import_ort = lambda preload=False: self.calls.append(preload)

    def tearDown(self):
        vm._import_ort = self._import_ort

    def test_only_with_the_cuda_provider(self):
        vm._preload_cuda_libraries([])
        vm._preload_cuda_libraries(["DmlExecutionProvider"])
        self.assertEqual(self.calls, [])
        vm._preload_cuda_libraries(["CUDAExecutionProvider"])
        self.assertEqual(self.calls, [True])


class FellBackToTheProcessor(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession(["CPUExecutionProvider"])
        self._session = vm._session
        self._make_session = vm.make_session
        self._fp16 = vm._graph_uses_fp16
        vm._session = lambda path, prefer_gpu=False: self.session
        vm.make_session = lambda path, **kw: self.session
        vm._hard_failures.clear()

    def tearDown(self):
        vm._session = self._session
        vm.make_session = self._make_session
        vm._graph_uses_fp16 = self._fp16

    def test_unet_is_skipped_and_not_run(self):
        lines = lines_of(vm._verify_unet, "unet.onnx", None, None, True)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("VERIFY:skip:unet:"), lines[0])
        self.assertIn("opened on the processor", lines[0])
        self.assertFalse(self.session.ran)
        self.assertEqual(vm._hard_failures, [])

    def test_fp16_vae_decoder_is_skipped_and_not_run(self):
        for fp16 in (True, None):
            vm._graph_uses_fp16 = lambda path, value=fp16: value
            lines = lines_of(vm._verify_vae_decoder, "vae_decoder.onnx", True)
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].startswith("VERIFY:skip:vae_decoder:"), lines[0])
            self.assertIn("opened on the processor", lines[0])
            self.assertFalse(self.session.ran)

    def test_fp32_vae_decoder_opens_a_session_for_the_processor(self):
        vm._graph_uses_fp16 = lambda path: False
        asked = []

        def make(path, **kw):
            asked.append(kw)
            return self.session

        vm.make_session = make
        lines = lines_of(vm._verify_vae_decoder, "vae_decoder.onnx", True)
        self.assertEqual(asked, [{"prefer_gpu": True, "basic_opt": False},
                                 {"prefer_gpu": False, "basic_opt": True}])
        # The stand-in has no input: the pass fails, on the processor, as a warning.
        self.assertTrue(lines[0].startswith("VERIFY:warn:vae_decoder:"), lines[0])
        self.assertIn("on CPU", lines[0])


if __name__ == "__main__":
    unittest.main()
