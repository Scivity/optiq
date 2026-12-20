# SPDX-FileCopyrightText: 2026 Ivan K
# SPDX-License-Identifier: LicenseRef-OptiQ-Restricted-1.0
# See the repository LICENSING.md for mathematical and third-party material.

"""Check parsing of actual optiq-quality output formats without plotting dependencies."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("plot_quality", Path(__file__).with_name("plot-quality.py"))
plot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plot
spec.loader.exec_module(plot)

SUMMARY = """
====== optiq-quality: 38400 positions per model, TV and CVaR in %, LDD in x, lower is better ======
model quantizer GiB bpw Mean TV CVaR 10% TV CVaR 1% TV Geomean LDD Same top %
model-OptiQ-Q4 OptiQ (486) 35.643 5.431 5.5881 ± 0.1931 32.6703 ± 0.9961 67.3798 ± 1.5563 6.1258 ± 0.1917 94.089 ± 0.225
model-Q4 stock 35.917 5.473 6.1635 ± 0.1957 35.6600 ± 0.9110 69.3426 ± 1.4225 6.4468 ± 0.1949 93.414 ± 0.240
====== optiq-quality: flipped tokens, and how far the tokens that were not flipped moved (percentage points of probability) ======
model Flipped of them margin>=1 Mean |Δp| CVaR 1% Δp
model-OptiQ-Q4 2270 / 38400 (5.91 %) 521 / 32438 3.0737 ± 0.0886 -31.1736
model-Q4 2529 / 38400 (6.59 %) 640 / 32438 3.3036 ± 0.0921 -34.6291
EXIT 0
"""

DETAIL = """
====== optiq-quality: model-Q4 against 2 sequences, up to 256 positions each (the answer ends at its end token) = 512 positions, prefix 256 tokens ======
Quantizer     : stock ggml (no OptiQ metadata in the file)
Mean    TV    : 5.2131 ± 0.4364 %
CVaR 10% TV   : 20.0000 ± 1.0000 %
CVaR 1% TV    : 37.6396 ± 2.0108 %
Geomean LDD   : 5.7286 ± 0.5121 x
Same top token: 95.0000 ± 0.1000 %
Flipped tokens: 26 of 512
  with a reference margin of 1 nat or more: 3 of 437
Mean   |Δp|   : 2.2319 ± 0.2997
CVaR 1% Δp    : -23.6389 ± 1.0000 (the worst 1% losses)
"""


class ParseLogs(unittest.TestCase):
    def test_preserved_continuations_are_the_counts_of_the_log(self):
        own, other = self.parse(SUMMARY + "preserved continuations: model-Q4 8 / 150\n"
                                "preserved continuations: model-OptiQ-Q4 26 / 150\n")
        self.assertEqual((own.preserved, own.sequences), (26, 150))
        self.assertEqual((other.preserved, other.sequences), (8, 150))
        self.assertAlmostEqual(own.values["preserved"], 17.3333333333)
        self.assertAlmostEqual(other.values["preserved"], 5.3333333333)
        self.assertAlmostEqual(own.values["preserved"] / other.values["preserved"], 3.25)

    def test_invalid_preserved_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid preserved continuation count"):
            self.parse(SUMMARY + "preserved continuations: model-Q4 151 / 150\n")

    def test_ranking_is_by_descending_bpw(self):
        own, other = self.parse(SUMMARY)
        ranked = plot.rank_models([own, other])
        self.assertEqual([m.name for m in ranked], [other.name, own.name])
        self.assertEqual(ranked[1].flips, 2270)
        self.assertEqual(plot.stock_counterparts(ranked), [None, 0])

    def test_ranking_falls_back_to_nominal_bits_for_detailed_logs(self):
        models = [plot.Model(f"model-OptiQ-Q{bits}_K", "OptiQ", 16) for bits in (2, 8, 4, 6, 3, 5)]
        self.assertEqual([plot.quant_label(m) for m in plot.rank_models(models)],
                         [f"OptiQ-Q{bits}_K" for bits in (8, 6, 5, 4, 3, 2)])

    def test_different_bit_widths_are_not_used_as_relative_baselines(self):
        models = [plot.Model(f"model-Q{bits}_K", "stock", 16) for bits in (2, 3, 4, 5, 6, 8)]
        self.assertEqual(plot.stock_counterparts(models), [None] * 6)
        models.extend([plot.Model("model-OptiQ-Q4_K", "OptiQ", 16),
                       plot.Model("model-OptiQ-AD-Q4_K", "OptiQ", 16)])
        self.assertEqual(plot.stock_counterparts(models), [None] * 6 + [2, None])

    def test_overlap_table_and_confident_flip_share(self):
        own, other = self.parse(SUMMARY + """
====== optiq-quality: TV as the geometric mean of the overlap 1 - TV, 1 is the reference, in x, lower is better ======
model TV x CVaR 10% TV x CVaR 1% TV x Answer nats
model-Q4 1.0775 ± 0.0010 1.6110 ± 0.0100 3.5610 ± 0.0400 18.9400 ± 0.5000
model-OptiQ-Q4 1.0691 ± 0.0010 1.5350 ± 0.0100 3.3440 ± 0.0400 16.9600 ± 0.5000
""")
        self.assertEqual((own.values["tvx"], own.values["c10x"], own.values["c1x"], own.values["answer"]), (1.0691, 1.535, 3.344, 16.96))
        self.assertEqual(other.values["tvx"], 1.0775)
        self.assertAlmostEqual(own.values["hard"], 100 * 521 / 32438)

    def test_overlap_lines_of_a_detailed_run(self):
        own, = self.parse(DETAIL + "TV x          :    1.0691 ±   0.0010 x\nCVaR 10% TV x :    2.1000 ±   0.0200 x\nCVaR 1% TV x  :    3.3440 ±   0.0400 x\n"
                          "Answer nats   :   16.9600 ±   0.5000   (e^-x is the chance that an answer stays on the reference's path)\n")
        self.assertEqual(own.values["tvx"], 1.0691)
        self.assertEqual(own.values["c10x"], 2.1)
        self.assertEqual(own.values["c1x"], 3.344)
        self.assertEqual(own.values["answer"], 16.96)
        self.assertEqual(own.values["tv"], 5.2131)

    def test_overlap_lines_with_the_multiplication_sign(self):
        own, = self.parse(DETAIL + "TV ×          :    1.0691 ±   0.0010 x\nCVaR 1% TV ×  :    3.3440 ±   0.0400 x\n")
        self.assertEqual(own.values["tvx"], 1.0691)
        self.assertEqual(own.values["c1x"], 3.344)

    def test_title_is_model_name_without_quantization_or_shards(self):
        names = ["Qwen4-35B-A3B-Uncensored-OptiQ-AD-Q4_K_M-lean",
                 "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf"]
        models = [plot.Model(name, "stock", 38400) for name in names]
        self.assertEqual(plot.model_title(models), "Qwen4-35B-A3B-Uncensored")
        self.assertEqual(plot.model_title([plot.Model("Qwen3-0.6B-Q8_0", "stock", 16)]), "Qwen3-0.6B")

    def test_quant_labels_preserve_format_provenance_and_variants(self):
        cases = [
            ("Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002", "stock", "AD-Q4_K_M"),
            ("Qwen4-35B-A3B-Uncensored-OptiQ-AD-Q4_K_M", "OptiQ (486)", "OptiQ-AD-Q4_K_M"),
            ("model-OptiQ-AD-Q4_K_M-lean", "OptiQ (486)", "OptiQ-AD-Q4_K_M-lean"),
            ("model-OptiQ-hi36-AD-Q4_K_M", "OptiQ (486)", "OptiQ-hi36-AD-Q4_K_M"),
            ("model-AD-OptiQ-Q4_K_M", "OptiQ (486)", "OptiQ-AD-Q4_K_M"),
            ("model-AD-Q4_K_M", "OptiQ (486)", "OptiQ-AD-Q4_K_M"),
            ("Qwen3-0.6B-Q8_0.gguf", "stock", "Q8_0"),
            ("model-OptiQ-test-Q2_K", "OptiQ (486)", "OptiQ-test-Q2_K"),
        ]
        for name, quantizer, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(plot.quant_label(plot.Model(name, quantizer, 38400)), expected)

    def parse(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality.log"
            path.write_text(text, encoding="utf-8")
            return plot.parse_log(path)

    def test_comparison_with_ansi_and_runtime_noise(self):
        models = self.parse("0.01 I loading\n\x1b[32m" + SUMMARY + "\x1b[0m")
        self.assertEqual(len(models), 2)
        lean, stock = models
        self.assertEqual(lean.positions, 38400)
        self.assertEqual(lean.quantizer, "OptiQ (486)")
        self.assertEqual(lean.values["tv"], 5.5881)
        self.assertEqual(lean.flips, 2270)
        self.assertEqual(lean.hard_n, 32438)
        self.assertEqual(stock.dp_worst, -34.6291)
        self.assertEqual(stock.values["dp"], 3.3036)

    def test_detailed_single_model(self):
        model, = self.parse(DETAIL)
        self.assertEqual(model.quantizer, "stock")
        self.assertEqual(model.values["tv"], 5.2131)
        self.assertEqual(model.dp_worst, -23.6389)
        self.assertEqual(model.hard, 3)
        self.assertIsNone(model.gib)

    def test_reference_size_is_preserved_for_every_quant(self):
        models = self.parse("reference size: 112799981056 bytes, 56376690560 parameters\n" + SUMMARY)
        for model in models:
            self.assertEqual(model.reference_bytes, 112799981056)
            self.assertEqual(model.reference_parameters, 56376690560)
            self.assertAlmostEqual(model.reference_bytes / 1024**3, 105.05316877365112)
            self.assertAlmostEqual(8 * model.reference_bytes / model.reference_parameters, 16.00661265292973)

    def test_invalid_or_conflicting_reference_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid reference size"):
            self.parse("reference size: 100 bytes, 0 parameters\n" + SUMMARY)
        with self.assertRaisesRegex(ValueError, "conflicting reference sizes"):
            self.parse("reference size: 100 bytes, 50 parameters\nreference size: 200 bytes, 100 parameters\n" + SUMMARY)

    def test_multiple_optiq_variants_keep_their_own_metrics(self):
        # All variants have identical quantizer metadata. Match the second table by
        # filename, even when its rows are in another order.
        names = [f"Qwen4-35B-A3B-Uncensored-OptiQ-AD-Q4_K_M-{v}" for v in ("lean", "hi36", "default")]
        lines = ["====== optiq-quality: 38400 positions per model, TV and CVaR in %, LDD in x, lower is better ======"]
        for i, name in enumerate(names):
            lines.append(f"{name} OptiQ (486) 35.643 5.431 {5 + i}.1234 ± 0.1931 32.6703 ± 0.9961 67.3798 ± 1.5563 6.1258 ± 0.1917 94.089 ± 0.225")
        lines.append("====== optiq-quality: flipped tokens, and how far the tokens that were not flipped moved (percentage points of probability) ======")
        for i in reversed(range(len(names))):
            lines.append(f"{names[i]} {2270 + i} / 38400 (5.91 %) {521 + i} / 32438 {3 + i}.0737 ± 0.0886 -{31 + i}.1736")
        models = self.parse("\n".join(lines))
        self.assertEqual([m.name for m in models], names)
        self.assertEqual(len(models), 3)
        for i, model in enumerate(models):
            self.assertEqual(model.quantizer, "OptiQ (486)")
            self.assertAlmostEqual(model.values["tv"], 5.1234 + i)
            self.assertEqual(model.flips, 2270 + i)
            self.assertEqual(model.hard, 521 + i)
            self.assertAlmostEqual(model.values["dp"], 3.0737 + i)
            self.assertAlmostEqual(model.dp_worst, -31.1736 - i)

    def test_incomplete_run_is_not_a_summary(self):
        with self.assertRaisesRegex(ValueError, "no optiq-quality summaries"):
            self.parse("reference sequence 12 / 150\n")
        with self.assertRaisesRegex(ValueError, "incomplete summary"):
            self.parse(DETAIL.split("Mean    TV")[0])

    def test_mismatched_token_count(self):
        with self.assertRaisesRegex(ValueError, "inconsistent position counts"):
            self.parse(SUMMARY.replace("2270 / 38400", "2270 / 512"))


if __name__ == "__main__":
    unittest.main()
