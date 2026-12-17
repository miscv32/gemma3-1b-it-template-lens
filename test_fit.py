"""Test template fitting with a small Gemma model and synthetic activations."""

import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Gemma3TextConfig

import fit


# -----------------------------------------------------------------------------
# Model

class ResidualCaptureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        config = Gemma3TextConfig(
            vocab_size=32, hidden_size=16, intermediate_size=24,
            num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2, head_dim=8,
        )
        self.model = AutoModelForCausalLM.from_config(config).eval()
        self.encoded = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        }

    def test_capture_is_independent_of_batch_composition(self):
        # Run the shorter passage alone without its padding token.
        passage = {key: value[1:, :2] for key, value in self.encoded.items()}
        with fit.residual_capture(self.model) as capture:
            batch = capture(self.encoded)
            single = capture(passage)

        torch.testing.assert_close(single, batch[1:])

    def test_capture_removes_its_hooks(self):
        layers = self.model.model.layers
        existing = layers[0].register_forward_hook(lambda module, inputs, output: None)
        self.addCleanup(existing.remove)
        before = [dict(layer._forward_hooks) for layer in layers]

        with fit.residual_capture(self.model) as capture:
            capture(self.encoded)

        self.assertEqual([dict(layer._forward_hooks) for layer in layers], before)

    @torch.inference_mode()
    def test_final_block_is_captured_before_rmsnorm(self):
        with fit.residual_capture(self.model) as capture:
            acts = capture(self.encoded)

        # Gemma returns the final hidden state after RMSNorm.
        out = self.model(**self.encoded, output_hidden_states=True)
        last = torch.tensor([2, 1])
        final = out.hidden_states[-1][torch.arange(2), last]
        raw = acts[:, -1]

        torch.testing.assert_close(self.model.model.norm(raw), final)
        self.assertFalse(torch.allclose(raw, final))


# -----------------------------------------------------------------------------
# Stage 1: collect activation means & covariance matrix

class MomentTests(unittest.TestCase):
    def setUp(self):
        # Word 0 has two passages in separate batches. Word 1 has one. Word 2 has none.
        sums = fit.init_sums(n_words=3, layers=1, d=2, device="cpu")
        weights = torch.tensor([0.5, 1.0, 1.0])
        ids = torch.tensor([0, 1])
        acts = torch.tensor([[[0., 0.]], [[3., 2.]]])
        fit.accumulate_batch(sums, ids, acts, weights[ids])

        ids = torch.tensor([0])
        acts = torch.tensor([[[2., 0.]]])
        fit.accumulate_batch(sums, ids, acts, weights[ids])
        self.stats = fit.finalize_moments(sums)

    def test_word_counts_and_means_include_both_batches(self):
        expected = torch.tensor([[1., 0.], [3., 2.], [0., 0.]])
        torch.testing.assert_close(self.stats.word_n, torch.tensor([2., 1., 0.]))
        torch.testing.assert_close(self.stats.word_mu[:, 0], expected)
        torch.testing.assert_close(self.stats.for_storage().word_mu[:, 0], expected)

    def test_each_observed_word_has_equal_weight(self):
        # The two word means are (1, 0) and (3, 2).
        torch.testing.assert_close(self.stats.mu[0], torch.tensor([2., 1.]))

        # The word means contribute 1 to each entry. Word 0 adds 0.5 to the x variance.
        expected = torch.tensor([[1.5, 1.0], [1.0, 1.0]])
        torch.testing.assert_close(self.stats.sigma[0], expected)


# -----------------------------------------------------------------------------
# Stage 2: solve the ridge system for each layer

class SolveTests(unittest.TestCase):
    def test_saved_templates_match_the_ridge_solution_for_each_layer(self):
        vocab = ["cat", "dog"]
        config = {"base_model": "test", "base_revision": "test"}
        stats = fit.Moments(
            word_mu=torch.tensor([[[1., 0.], [2., 3.]], [[3., 2.], [0., 1.]]]),
            mu=torch.tensor([[2., 1.], [1., 2.]]),
            sigma=torch.tensor([[[2., 1.], [1., 2.]], [[4., 1.], [1., 2.]]]),
            word_n=torch.ones(2),
        )
        metadata = fit.moment_metadata(config, vocab, stats)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit.solve_and_save_templates(root, stats, metadata, ridge_c=0.5)

            # Half the mean diagonal gives lambda = 1 for layer 0 and 1.5 for layer 1.
            for layer, lam in enumerate([1.0, 1.5]):
                with self.subTest(layer=layer):
                    path = root / "templates" / f"layer_{layer:02d}.pt"
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    sigma = stats.sigma[layer] + lam * torch.eye(2)
                    centered = stats.word_mu[:, layer] - stats.mu[layer]
                    expected = torch.linalg.solve(sigma, centered.T).T

                    self.assertEqual(saved["lambda"], lam)
                    torch.testing.assert_close(saved["templates"], expected)


if __name__ == "__main__":
    unittest.main()
