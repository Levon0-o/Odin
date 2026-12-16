import json
import tempfile
import threading
import unittest
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint, save_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel, RMSNorm
from odin.corpus import build_corpus
from odin.data import get_batch, load_and_split_data, load_token_data, split_token_data
from odin.evaluate import evaluate_tokens
from odin.memory import ConversationStore
from odin.metrics import append_metric
from odin.optim import build_adamw_optimizer
from odin.schedule import cosine_learning_rate
from odin.native_backend import matmul as native_matmul
from odin.native_backend import native_available, softmax_rows as native_softmax_rows
from odin.personality import build_chat_prompt, extract_generated_tokens, load_personality
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer, tokenizer_from_dict


class OptimizerTests(unittest.TestCase):
    def test_adamw_excludes_one_dimensional_norm_scales_from_weight_decay(self):
        model = OdinModel(ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=2,
            dropout=0.0,
        ))
        optimizer = build_adamw_optimizer(
            model,
            learning_rate=3e-4,
            weight_decay=0.1,
        )
        groups = {
            group["weight_decay"]: group["params"]
            for group in optimizer.param_groups
        }
        decay_ids = {id(parameter) for parameter in groups[0.1]}
        no_decay_ids = {id(parameter) for parameter in groups[0.0]}

        self.assertIn(id(model.token_embedding.weight), decay_ids)
        self.assertIn(id(model.blocks[0].norm1.weight), no_decay_ids)
        self.assertTrue(decay_ids.isdisjoint(no_decay_ids))

        model_parameter_ids = {id(parameter) for parameter in model.parameters()}
        self.assertEqual(decay_ids | no_decay_ids, model_parameter_ids)
        self.assertIs(model.token_embedding.weight, model.lm_head.weight)

    def test_adamw_rejects_invalid_hyperparameters(self):
        model = OdinModel(ModelConfig(vocab_size=16, context_length=4, d_model=8, n_heads=2, n_layers=1))
        with self.assertRaises(ValueError):
            build_adamw_optimizer(model, learning_rate=0.0, weight_decay=0.1)
        with self.assertRaises(ValueError):
            build_adamw_optimizer(model, learning_rate=0.001, weight_decay=-0.1)


class LearningRateScheduleTests(unittest.TestCase):
    def test_linear_warmup_then_cosine_decay(self):
        base = 1.0
        minimum = 0.1
        self.assertAlmostEqual(
            cosine_learning_rate(5, base, minimum, 10, 30),
            0.5,
        )
        self.assertAlmostEqual(
            cosine_learning_rate(10, base, minimum, 10, 30),
            base,
        )
        self.assertAlmostEqual(
            cosine_learning_rate(20, base, minimum, 10, 30),
            (base + minimum) / 2,
        )
        self.assertAlmostEqual(
            cosine_learning_rate(30, base, minimum, 10, 30),
            minimum,
        )
        self.assertAlmostEqual(
            cosine_learning_rate(300, base, minimum, 10, 30),
            minimum,
        )

    def test_schedule_without_warmup_starts_at_base_rate(self):
        self.assertAlmostEqual(
            cosine_learning_rate(0, 0.01, 0.001, 0, 100),
            0.01,
        )

    def test_schedule_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            cosine_learning_rate(1, 0.01, 0.001, 10, 10)
        with self.assertRaises(ValueError):
            cosine_learning_rate(1, 0.01, 0.02, 0, 10)
        with self.assertRaises(ValueError):
            cosine_learning_rate(-1, 0.01, 0.001, 0, 10)


class MemoryTests(unittest.TestCase):
    def test_local_conversations_persist_and_resume_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "memory.sqlite3"
            with ConversationStore(path) as store:
                conversation_id = store.create_conversation()
                store.append_message(conversation_id, "user", "first question")
                store.append_message(conversation_id, "assistant", "first answer")
                store.append_message(conversation_id, "user", "second question")
                listed = store.list_conversations()
                self.assertEqual(listed[0]["id"], conversation_id)
                self.assertEqual(listed[0]["title"], "first question")

            with ConversationStore(path) as reopened:
                history = reopened.load_messages(conversation_id)
                self.assertEqual(
                    [item["role"] for item in history],
                    ["user", "assistant", "user"],
                )
                self.assertEqual(history[-1]["content"], "second question")

    def test_store_supports_serialized_worker_thread_access(self):
        with tempfile.TemporaryDirectory() as folder:
            with ConversationStore(Path(folder) / "memory.sqlite3") as store:
                conversation_id = store.create_conversation()
                errors = []

                def append_from_worker():
                    try:
                        store.append_message(
                            conversation_id, "user", "worker-thread message"
                        )
                    except Exception as error:
                        errors.append(error)

                worker = threading.Thread(target=append_from_worker)
                worker.start()
                worker.join(timeout=5)

                self.assertFalse(worker.is_alive())
                self.assertEqual(errors, [])
                history = store.load_messages(conversation_id)
                self.assertEqual(history[0]["content"], "worker-thread message")

    def test_history_limit_returns_the_newest_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            with ConversationStore(Path(folder) / "memory.sqlite3") as store:
                conversation_id = store.create_conversation()
                for index in range(5):
                    role = "user" if index % 2 == 0 else "assistant"
                    store.append_message(conversation_id, role, f"message {index}")
                history = store.load_messages(conversation_id, limit=2)
                self.assertEqual(
                    [item["content"] for item in history],
                    ["message 3", "message 4"],
                )

    def test_delete_conversation_removes_its_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            with ConversationStore(Path(folder) / "memory.sqlite3") as store:
                conversation_id = store.create_conversation()
                store.append_message(conversation_id, "user", "delete me")
                self.assertTrue(store.delete_conversation(conversation_id))
                self.assertFalse(store.conversation_exists(conversation_id))
                with self.assertRaises(KeyError):
                    store.load_messages(conversation_id)


class TokenizerTests(unittest.TestCase):
    def test_utf8_round_trip(self):
        tokenizer = ByteTokenizer()
        sample = "ODIN — autonomous system: こんにちは"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_encoded_values_fit_byte_vocabulary(self):
        tokens = ByteTokenizer().encode("ODIN — autonomous system")
        self.assertTrue(all(0 <= token < 256 for token in tokens))

    def test_bpe_train_encode_decode_round_trip(self):
        sample = "abababab odin odin autonomous system こんにちは " * 8
        tokenizer = ByteBPETokenizer.train(sample, vocab_size=280, min_frequency=2)
        self.assertGreater(tokenizer.vocab_size, 256)
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_bpe_compact_encoding_matches_public_list_encoding(self):
        tokenizer = ByteBPETokenizer.train("abcabcabc odin odin " * 10, vocab_size=280)
        text = "ODIN abcabc こんにちは"
        self.assertEqual(list(tokenizer.encode_compact(text)), tokenizer.encode(text))

    def test_compact_data_storage_does_not_use_int64(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.txt"
            sample = "ODIN byte storage check. " * 20
            path.write_text(sample, encoding="utf-8")
            train, validation, info = load_and_split_data(
                path, ByteTokenizer(), context_length=8, validation_fraction=0.2
            )
            self.assertEqual(train.dtype, torch.uint8)
            self.assertEqual(validation.dtype, torch.uint8)
            self.assertEqual(info["storage_dtype"], "torch.uint8")
            self.assertEqual(info["storage_mode"], "memory_mapped")
            x, y = get_batch(train, 2, 8, "cpu")
            self.assertEqual(x.dtype, torch.long)
            self.assertEqual(y.dtype, torch.long)

    def test_bpe_serialization_preserves_encoding(self):
        tokenizer = ByteBPETokenizer.train("abcabcabc abcabc", vocab_size=270)
        restored = tokenizer_from_dict(tokenizer.to_dict())
        self.assertEqual(restored.encode("abcabc"), tokenizer.encode("abcabc"))
        self.assertEqual(restored.decode(restored.encode("abcabc")), "abcabc")


class DataTests(unittest.TestCase):
    def test_split_is_chronological_and_has_enough_context(self):
        tokens = torch.arange(100)
        train, validation = split_token_data(tokens, context_length=10, validation_fraction=0.2)
        self.assertEqual(len(train) + len(validation), 100)
        self.assertLess(train[-1].item(), validation[0].item())
        self.assertGreaterEqual(len(train), 11)
        self.assertGreaterEqual(len(validation), 11)

    def test_byte_token_data_is_read_from_file_backed_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.txt"
            raw = ("A memory-mapped ODIN dataset. " * 20).encode("utf-8")
            path.write_bytes(raw)
            tokens, raw_bytes = load_token_data(path, ByteTokenizer())
            self.assertEqual(raw_bytes, len(raw))
            self.assertEqual(tokens.dtype, torch.uint8)
            self.assertEqual(tokens.tolist(), list(raw))

    def test_batches_are_shifted_by_one(self):
        tokens = torch.arange(30)
        x, y = get_batch(tokens, batch_size=4, context_length=6, device="cpu")
        self.assertEqual(tuple(x.shape), (4, 6))
        self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))
        self.assertTrue(torch.equal(y[:, 0], x[:, 0] + 1))

    def test_dataset_metadata_distinguishes_bytes_from_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corpus.txt"
            sample = "abababab odin " * 30
            path.write_text(sample, encoding="utf-8")
            tokenizer = ByteBPETokenizer.train(sample[:100], vocab_size=270)
            train, validation, info = load_and_split_data(
                path, tokenizer, context_length=2, validation_fraction=0.2
            )
            self.assertEqual(info["raw_bytes"], len(sample.encode("utf-8")))
            self.assertEqual(info["total_tokens"], len(tokenizer.encode(sample)))
            self.assertEqual(info["train_tokens"], len(train))
            self.assertEqual(info["validation_tokens"], len(validation))
            self.assertNotIn("total_bytes", info)

    def test_rejects_too_small_dataset(self):
        with self.assertRaises(ValueError):
            split_token_data(torch.arange(10), context_length=5)


class CorpusTests(unittest.TestCase):
    def test_build_corpus_deduplicates_and_writes_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = root / "raw"
            sources.mkdir()
            (sources / "one.txt").write_bytes(b"Alpha\r\n\r\nBeta")
            (sources / "two.txt").write_bytes(b"Alpha\n\nBeta")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "sources": [
                    {"path": "one.txt", "title": "One", "source": "local source 1", "license": "CC0-1.0", "use_allowed": True},
                    {"path": "two.txt", "title": "Two", "source": "local source 2", "license": "CC0-1.0", "use_allowed": True}
                ]
            }), encoding="utf-8")
            output = root / "corpus.txt"
            metadata = build_corpus(sources, manifest, output)
            self.assertEqual(metadata["document_count"], 1)
            self.assertEqual(metadata["duplicate_count"], 1)
            self.assertEqual(metadata["duplicates"][0]["license"], "CC0-1.0")
            self.assertEqual(output.read_text(encoding="utf-8"), "Alpha\n\nBeta\n")
            self.assertTrue(output.with_suffix(".txt.manifest.json").is_file())

    def test_build_corpus_requires_explicit_permitted_use(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = root / "raw"
            sources.mkdir()
            (sources / "one.txt").write_text("example", encoding="utf-8")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "sources": [
                    {"path": "one.txt", "title": "One", "source": "local", "license": "unknown", "use_allowed": False}
                ]
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_corpus(sources, manifest, root / "corpus.txt")

    def test_build_corpus_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources = root / "raw"
            sources.mkdir()
            (root / "outside.txt").write_text("outside", encoding="utf-8")
            manifest = root / "sources.json"
            manifest.write_text(json.dumps({
                "sources": [
                    {"path": "../outside.txt", "title": "Outside", "source": "local", "license": "CC0-1.0", "use_allowed": True}
                ]
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_corpus(sources, manifest, root / "corpus.txt")


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=2,
            dropout=0.0,
        )
        self.model = OdinModel(self.cfg)

    def test_model_config_rejects_non_divisible_attention_width(self):
        with self.assertRaises(ValueError):
            ModelConfig(vocab_size=32, context_length=8, d_model=15, n_heads=4, n_layers=2)

    def test_model_config_rejects_invalid_dropout(self):
        with self.assertRaises(ValueError):
            ModelConfig(dropout=1.0)

    def test_model_config_rejects_odd_attention_head_dimension(self):
        with self.assertRaises(ValueError):
            ModelConfig(
                vocab_size=32,
                context_length=8,
                d_model=15,
                n_heads=3,
                n_layers=2,
            )

    def test_model_config_rejects_invalid_rope_theta(self):
        with self.assertRaises(ValueError):
            ModelConfig(rope_theta=0.0)

    def test_input_and_output_embeddings_are_tied(self):
        self.assertIs(
            self.model.token_embedding.weight,
            self.model.lm_head.weight,
        )

    def test_rms_norm_matches_reference_formula(self):
        norm = RMSNorm(width=4, eps=1e-6)
        values = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
        expected = values * torch.rsqrt(values.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(norm(values), expected)

    def test_rotary_embedding_preserves_each_channel_pair_norm(self):
        attention = self.model.blocks[0].attn
        values = torch.randn(2, attention.n_heads, 5, attention.head_dim)
        rotated = attention._apply_rotary_embedding(values, start_position=7)
        before = values.reshape(*values.shape[:-1], -1, 2).norm(dim=-1)
        after = rotated.reshape(*rotated.shape[:-1], -1, 2).norm(dim=-1)
        torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(rotated, values))

    def test_swiglu_feed_forward_returns_model_width(self):
        output = self.model.blocks[0].ff(torch.randn(2, 5, self.cfg.d_model))
        self.assertEqual(tuple(output.shape), (2, 5, self.cfg.d_model))

    def test_forward_shape_and_loss(self):
        tokens = torch.randint(0, self.cfg.vocab_size, (2, 8))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, self.cfg.vocab_size))
        self.assertTrue(torch.isfinite(loss).item())

    def test_activation_checkpointing_matches_outputs_and_gradients(self):
        torch.manual_seed(13)
        cfg = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=2,
            dropout=0.1,
        )
        standard = OdinModel(cfg)
        checkpointed = OdinModel(cfg)
        checkpointed.load_state_dict(standard.state_dict())
        tokens = torch.randint(0, cfg.vocab_size, (2, cfg.context_length))
        targets = torch.roll(tokens, shifts=-1, dims=1)

        torch.manual_seed(77)
        standard_logits, standard_loss = standard(tokens, targets)
        standard_loss.backward()

        torch.manual_seed(77)
        checkpointed_logits, checkpointed_loss = checkpointed(
            tokens,
            targets,
            activation_checkpointing=True,
        )
        checkpointed_loss.backward()

        torch.testing.assert_close(checkpointed_logits, standard_logits, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(checkpointed_loss, standard_loss, atol=1e-6, rtol=1e-6)
        for (standard_name, standard_parameter), (checkpointed_name, checkpointed_parameter) in zip(
            standard.named_parameters(), checkpointed.named_parameters()
        ):
            self.assertEqual(standard_name, checkpointed_name)
            self.assertIsNotNone(standard_parameter.grad)
            self.assertIsNotNone(checkpointed_parameter.grad)
            torch.testing.assert_close(
                checkpointed_parameter.grad,
                standard_parameter.grad,
                atol=1e-6,
                rtol=1e-6,
            )

    def test_activation_checkpointing_rejects_eval_and_kv_cache_modes(self):
        tokens = torch.randint(0, self.cfg.vocab_size, (1, self.cfg.context_length))
        self.model.eval()
        with self.assertRaisesRegex(ValueError, "only available during training"):
            self.model(tokens, activation_checkpointing=True)

        self.model.train()
        with self.assertRaisesRegex(ValueError, "cannot be combined with KV caching"):
            self.model._forward(tokens, use_cache=True, activation_checkpointing=True)

    def test_loss_backpropagates(self):
        tokens = torch.randint(0, self.cfg.vocab_size, (2, 8))
        _, loss = self.model(tokens, tokens)
        loss.backward()
        gradient = self.model.token_embedding.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all().item())

    def test_causal_attention_hides_future_tokens(self):
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed_future = first.clone()
        changed_future[0, 5:] = torch.tensor([20, 21, 22])
        logits_a, _ = self.model(first)
        logits_b, _ = self.model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-6))

    def test_incremental_kv_cache_matches_full_forward(self):
        self.model.eval()
        tokens = torch.randint(0, self.cfg.vocab_size, (2, self.cfg.context_length))
        full_logits, _ = self.model(tokens)

        cache = None
        incremental_logits = []
        for position in range(tokens.shape[1]):
            step_logits, cache = self.model.forward_with_cache(
                tokens[:, position:position + 1], cache
            )
            incremental_logits.append(step_logits)

        cached_logits = torch.cat(incremental_logits, dim=1)
        torch.testing.assert_close(cached_logits, full_logits, atol=1e-5, rtol=1e-5)

    def test_cached_forward_rejects_context_overflow(self):
        self.model.eval()
        tokens = torch.randint(0, self.cfg.vocab_size, (1, self.cfg.context_length))
        _, cache = self.model.forward_with_cache(tokens)
        with self.assertRaises(ValueError):
            self.model.forward_with_cache(tokens[:, :1], cache)

    def test_generation_uses_cache_across_context_windows(self):
        self.model.eval()
        prompt = torch.tensor([[1, 2, 3]])
        output = self.model.generate(
            prompt, max_new_tokens=10, temperature=1.0, top_k=8
        )
        self.assertEqual(tuple(output.shape), (1, 13))
        self.assertTrue(((output >= 0) & (output < self.cfg.vocab_size)).all().item())
        self.assertFalse(self.model.training)

    def test_model_can_learn_a_tiny_repeated_next_token_pattern(self):
        torch.manual_seed(7)
        cfg = ModelConfig(
            vocab_size=8,
            context_length=4,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        model = OdinModel(cfg)
        inputs = torch.tensor([[1, 2, 3, 4]])
        targets = torch.tensor([[2, 3, 4, 1]])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

        model.eval()
        with torch.no_grad():
            initial_loss = model(inputs, targets)[1].item()

        model.train()
        for _ in range(100):
            _, loss = model(inputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            final_loss = model(inputs, targets)[1].item()
        self.assertLess(final_loss, initial_loss * 0.25)

    def test_rejects_sequence_longer_than_context(self):
        tokens = torch.zeros((1, self.cfg.context_length + 1), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model(tokens)


class EvaluationTests(unittest.TestCase):
    def test_evaluation_counts_each_next_token_once(self):
        cfg = ModelConfig(
            vocab_size=16,
            context_length=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            dropout=0.0,
        )
        model = OdinModel(cfg)
        tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9])
        result = evaluate_tokens(model, tokens, cfg.context_length, device="cpu")
        self.assertEqual(result["tokens"], 9)
        self.assertEqual(result["predictions"], 8)
        self.assertTrue(torch.isfinite(torch.tensor(result["loss"])).item())
        self.assertGreater(result["perplexity"], 0.0)
        self.assertGreater(result["bits_per_token"], 0.0)

    def test_evaluation_rejects_single_token(self):
        cfg = ModelConfig(vocab_size=16, context_length=4, d_model=8, n_heads=2, n_layers=1)
        model = OdinModel(cfg)
        with self.assertRaises(ValueError):
            evaluate_tokens(model, torch.tensor([1]), cfg.context_length)


class PersistenceTests(unittest.TestCase):
    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "state.pt"
            payload = {"step": 17, "tensor": torch.arange(4), "label": "odin"}
            save_checkpoint(path, payload)
            loaded = load_checkpoint(path)
            self.assertEqual(loaded["step"], 17)
            self.assertEqual(loaded["label"], "odin")
            self.assertTrue(torch.equal(loaded["tensor"], payload["tensor"]))

    def test_metrics_append_as_json_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logs" / "metrics.jsonl"
            append_metric(path, {"step": 5, "validation_loss": 2.3})
            append_metric(path, {"step": 10, "validation_loss": 1.8})
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["step"] for row in rows], [5, 10])


class PersonalityTests(unittest.TestCase):
    def test_load_personality_uses_editable_files_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "identity.md").write_text("I am ODIN.", encoding="utf-8")
            (root / "behavior.md").write_text("Be precise.", encoding="utf-8")
            (root / "instructions.md").write_text("Use tools carefully.", encoding="utf-8")
            loaded = load_personality(root)
            self.assertLess(loaded.index("identity.md"), loaded.index("behavior.md"))
            self.assertLess(loaded.index("behavior.md"), loaded.index("instructions.md"))

    def test_chat_prompt_respects_context_and_includes_latest_message(self):
        tokenizer = ByteTokenizer()
        prompt = build_chat_prompt(
            tokenizer,
            "You are ODIN. Be concise.",
            [
                {"role": "user", "content": "old question " * 10},
                {"role": "assistant", "content": "old answer " * 10},
                {"role": "user", "content": "latest question"},
            ],
            context_length=64,
        )
        self.assertLessEqual(len(prompt), 64)
        self.assertIn("latest question", tokenizer.decode(prompt))

    def test_extract_generated_tokens(self):
        self.assertEqual(extract_generated_tokens([1, 2, 3, 4], 2), [3, 4])


@unittest.skipUnless(native_available(), "ODIN native C++ backend is not built.")
class NativeBackendTests(unittest.TestCase):
    def test_matmul_matches_pytorch(self):
        left = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]])
        right = torch.tensor([[2.0, 1.0], [0.0, -3.0], [4.0, 2.0]])
        expected = left @ right
        torch.testing.assert_close(native_matmul(left, right), expected)

    def test_softmax_matches_pytorch(self):
        values = torch.tensor([[1000.0, 1001.0, 999.0], [-3.0, 0.0, 4.0]])
        expected = torch.softmax(values, dim=-1)
        torch.testing.assert_close(native_softmax_rows(values), expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
