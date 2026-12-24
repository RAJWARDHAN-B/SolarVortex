import importlib.util
import gc
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import torch

from models.baselines.unet import UNet
from models.custom.solar_unet import ClassSpatialFusion, ELEdgeFeatures, SOLAR_VARIANTS, SolarUNet
from training.models import MODEL_NAMES, build_model


class StubEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_info = types.SimpleNamespace(channels=lambda: [4, 8, 16, 32, 64], reduction=lambda: [2, 4, 8, 16, 32])

    def forward(self, images):
        return [
            torch.nn.functional.avg_pool2d(images, stride).repeat(1, channels, 1, 1)
            for channels, stride in zip(self.feature_info.channels(), (2, 4, 8, 16, 32))
        ]


class ModelContractTests(unittest.TestCase):
    def test_el_edges_preserve_flat_fields_and_respond_to_thin_lines(self):
        extractor = ELEdgeFeatures()
        flat = torch.full((1, 1, 32, 32), 0.5)
        edges = extractor(flat)
        torch.testing.assert_close(edges[:, :1], flat)
        torch.testing.assert_close(edges[:, 1:], torch.zeros(1, 2, 32, 32), atol=1e-6, rtol=0)
        cracked = flat.clone()
        cracked[:, :, :, 16] = 0
        self.assertGreater(float(extractor(cracked)[:, 1:].abs().sum()), 0)

    def test_fusion_has_independent_class_and_pixel_weights(self):
        fusion = ClassSpatialFusion(8, 3)
        semantic = torch.randn(2, 8, 9, 11)
        detail = torch.randn_like(semantic)
        weights = fusion.weights(semantic, detail)
        self.assertEqual(tuple(weights.shape), (2, 3, 9, 11))
        self.assertTrue(bool(((weights > 0) & (weights < 1)).all()))
        self.assertGreater(float(weights.var(dim=1).mean()), 0)
        self.assertGreater(float(weights.flatten(2).var(dim=2).mean()), 0)

    @unittest.skipUnless(importlib.util.find_spec("timm"), "Install timm to test SolarUNet")
    def test_solar_factory_reload_has_no_pretrained_download(self):
        with patch("timm.create_model", return_value=StubEncoder()) as constructor:
            model = build_model("solar-unet", initialization="pretrained", load_pretrained=False)
        self.assertFalse(constructor.call_args.kwargs["pretrained"])
        self.assertTrue(model.normalize_encoder)
        self.assertEqual(model.variant, "dynamic")

    def test_solar_only_variants_are_not_silent_noops(self):
        with self.assertRaisesRegex(ValueError, "specific to solar-unet"):
            build_model("cafunet", variant="context")

    @unittest.skipUnless(importlib.util.find_spec("timm"), "Install timm to test SolarUNet")
    def test_solar_variants_forward_backward_and_odd_shapes(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for variant in SOLAR_VARIANTS:
                with self.subTest(variant=variant):
                    model = SolarUNet(variant=variant)
                    logits = model(torch.rand(2, 1, 65, 97))
                    self.assertEqual(tuple(logits.shape), (2, 29, 65, 97))
                    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(2, 65, 97, dtype=torch.long))
                    self.assertTrue(bool(torch.isfinite(loss)))
                    loss.backward()
                    if model.use_detail:
                        self.assertGreater(float(model.detail_stem.layers[0].weight.grad.abs().sum()), 0)
                    if variant == "dynamic":
                        self.assertGreater(float(model.fusion.gate[-1].weight.grad.abs().sum()), 0)
                    if variant in ("context", "fixed", "dynamic"):
                        self.assertGreater(float(model.context.row.weight.grad.abs().sum()), 0)
                        self.assertGreater(float(model.context.column.weight.grad.abs().sum()), 0)
                    del model, logits, loss
                    gc.collect()
        finally:
            torch.set_num_threads(previous_threads)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("segmentation_models_pytorch", "timm", "transformers")),
        "Install the model requirements to run real-library contracts",
    )
    def test_real_scratch_models_forward_backward(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for name in MODEL_NAMES:
                with self.subTest(model=name):
                    model = build_model(name, "scratch")
                    logits = model(torch.rand(2, 1, 64, 64))
                    self.assertEqual(tuple(logits.shape), (2, 29, 64, 64))
                    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(2, 64, 64, dtype=torch.long))
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))
                    del model, logits, loss
                    gc.collect()
        finally:
            torch.set_num_threads(previous_threads)

    def test_original_unet_forward_backward(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            model = UNet()
            logits = model(torch.rand(2, 1, 32, 32))
            self.assertEqual(tuple(logits.shape), (2, 29, 32, 32))
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(2, 32, 32, dtype=torch.long))
            loss.backward()
            self.assertIsNotNone(model.outc.weight.grad)
        finally:
            torch.set_num_threads(previous_threads)

    def test_solar_vortex_lite_shapes_gradients_and_options(self):
        model = build_model("solar-vortex-lite")
        logits = model(torch.rand(1, 1, 65, 97))
        self.assertEqual(tuple(logits.shape), (1, 29, 65, 97))
        torch.nn.functional.cross_entropy(logits, torch.zeros(1, 65, 97, dtype=torch.long)).backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        with self.assertRaisesRegex(ValueError, "grayscale"):
            model(torch.rand(1, 3, 32, 32))
        with self.assertRaisesRegex(ValueError, "scratch"):
            build_model("solar-vortex-lite", initialization="pretrained", load_pretrained=False)
        with self.assertRaisesRegex(ValueError, "plain, detail and detail-context"):
            build_model("solar-vortex-lite", variant="dynamic")

    def test_solar_vortex_lite_detail_forward_backward(self):
        model = build_model("solar-vortex-lite", variant="detail")
        logits = model(torch.rand(1, 1, 65, 97))
        self.assertEqual(tuple(logits.shape), (1, 29, 65, 97))
        torch.nn.functional.cross_entropy(logits, torch.zeros(1, 65, 97, dtype=torch.long)).backward()
        for layer in (model.detail_stem[0], model.detail_fusion.layers[1], model.detail_head):
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(bool(torch.isfinite(layer.weight.grad).all()))
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)

    def test_solar_vortex_lite_detail_context_forward_backward(self):
        model = build_model("solar-vortex-lite", variant="detail-context")
        logits = model(torch.rand(1, 1, 65, 97))
        self.assertEqual(tuple(logits.shape), (1, 29, 65, 97))
        torch.nn.functional.cross_entropy(logits, torch.zeros(1, 65, 97, dtype=torch.long)).backward()
        for layer in (model.detail_head, model.context.row, model.context.column):
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(bool(torch.isfinite(layer.weight.grad).all()))
            self.assertGreater(float(layer.weight.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            build_model("unet", variant="detail-context")

    @unittest.skipUnless(importlib.util.find_spec("timm"), "Install timm to test MobileNet Lite models")
    def test_solar_vortex_lite_v2_detail_context_odd_shapes_and_gradients(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for name in ("solar-vortex-lite-m", "solar-vortex-lite-mnv3s", "solar-vortex-lite-mnv3l"):
                with self.subTest(model=name):
                    model = build_model(name, variant="detail-context")
                    logits = model(torch.rand(2, 1, 65, 97))
                    self.assertEqual(tuple(logits.shape), (2, 29, 65, 97))
                    torch.nn.functional.cross_entropy(logits, torch.zeros(2, 65, 97, dtype=torch.long)).backward()
                    encoder_weight = next(model.encoder.parameters())
                    for parameter in (encoder_weight, model.context.row.weight, model.context.column.weight, model.detail_head.weight, model.head.weight):
                        self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
                        self.assertGreater(float(parameter.grad.abs().sum()), 0)
                    del model, logits
                    gc.collect()
        finally:
            torch.set_num_threads(previous_threads)
        with self.assertRaisesRegex(ValueError, "scratch"):
            build_model("solar-vortex-lite-m", initialization="pretrained", load_pretrained=False)
        with self.assertRaisesRegex(ValueError, "plain, detail and detail-context"):
            build_model("solar-vortex-lite-mnv3l", variant="dynamic")

    def test_mobilenet_lite_weights_and_normalization_follow_initialization(self):
        cases = (("pretrained", True, True), ("pretrained", False, False), ("scratch", True, False))
        for initialization, load_pretrained, downloads in cases:
            with self.subTest(initialization=initialization, load_pretrained=load_pretrained):
                with patch("timm.create_model", return_value=StubEncoder()) as constructor:
                    model = build_model("solar-vortex-lite-mnv3l", initialization, "detail-context", load_pretrained=load_pretrained)
                self.assertEqual(constructor.call_args.args, ("mobilenetv3_large_100.ra_in1k",))
                self.assertEqual(constructor.call_args.kwargs, {"pretrained": downloads, "in_chans": 1, "features_only": True})
                seen = {}
                model.encoder.register_forward_pre_hook(lambda module, inputs: seen.setdefault("encoder", inputs[0]))
                model.edge_features.register_forward_pre_hook(lambda module, inputs: seen.setdefault("detail", inputs[0]))
                images = torch.full((1, 1, 32, 32), 0.449)
                model(images)
                expected = torch.zeros_like(images) if initialization == "pretrained" else images
                torch.testing.assert_close(seen["encoder"], expected)
                torch.testing.assert_close(seen["detail"], images)

    def test_cafunet_contract_with_stub_encoder(self):
        stub = types.ModuleType("timm")
        stub.create_model = lambda *args, **kwargs: StubEncoder()
        source = Path(__file__).resolve().parents[2] / "CAFUNet/ca_funet.py"
        specification = importlib.util.spec_from_file_location("cafunet_contract", source)
        module = importlib.util.module_from_spec(specification)
        with patch.dict("sys.modules", {"timm": stub}):
            specification.loader.exec_module(module)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            for dual, dynamic in ((False, False), (True, False), (True, True)):
                model = module.CAFUNet(
                    classes=29, pretrained=False, decoder_channels=(32, 16, 8, 4, 2),
                    use_dual_path=dual, use_dynamic_weights=dynamic,
                )
                logits = model(torch.rand(2, 1, 64, 64))
                self.assertEqual(tuple(logits.shape), (2, 29, 64, 64))
                logits.square().mean().backward()
                if dynamic:
                    self.assertIsNotNone(model.blocks[0].fusion_skip.fusion_gate.fc2.weight.grad)
            with self.assertRaisesRegex(ValueError, "requires dual paths"):
                module.DualPathCAFusionSkip(4, 4, False, True)
        finally:
            torch.set_num_threads(previous_threads)

    def test_smp_outputs_are_tensors(self):
        stub = types.ModuleType("segmentation_models_pytorch")
        constructor = unittest.mock.Mock(side_effect=lambda **kwargs: torch.nn.Conv2d(1, kwargs["classes"], 1))
        stub.Unet = stub.UnetPlusPlus = stub.DeepLabV3Plus = constructor
        with patch.dict("sys.modules", {"segmentation_models_pytorch": stub}):
            for name in ("unet-resnet34", "unetpp", "deeplabv3plus", "deeplabv3plus-mnv3l"):
                model = build_model(name)
                self.assertEqual(tuple(model(torch.zeros(1, 1, 32, 32)).shape), (1, 29, 32, 32))
            self.assertIsNone(constructor.call_args.kwargs["encoder_weights"])
            self.assertEqual(constructor.call_args.kwargs["encoder_name"], "tu-mobilenetv3_large_100.ra_in1k")
            pretrained = build_model("deeplabv3plus-mnv3l", "pretrained")
            self.assertEqual(constructor.call_args.kwargs["encoder_weights"], "imagenet")
            self.assertEqual(type(pretrained).__name__, "GrayscaleNormalizedModel")


if __name__ == "__main__":
    unittest.main()