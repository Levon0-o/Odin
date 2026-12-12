import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: create_instruction_fixture.py OUTPUT_DIR")
    output_dir = Path(sys.argv[1])
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = output_dir / "ci-instructions.jsonl"
    with dataset.open("w", encoding="utf-8", newline="\\n") as stream:
        for index in range(40):
            record = {
                "id": f"ci-example-{index:03d}",
                "source": "ODIN synthetic CI fixture",
                "license": "test-only; generated for automated tests",
                "use_allowed": True,
                "messages": [
                    {"role": "system", "content": "Answer clearly and accurately."},
                    {"role": "user", "content": f"What does test identifier {index} mean?"},
                    {
                        "role": "assistant",
                        "content": (
                            f"Test identifier {index} is synthetic data created only "
                            "to verify ODIN's assistant-target fine-tuning pipeline."
                        ),
                    },
                ],
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\\n")

    model_config = {
        "vocab_size": 256,
        "context_length": 32,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 1,
        "dropout": 0.0,
        "rope_theta": 10000.0,
    }
    training_config = {
        "batch_size": 2,
        "grad_accum_steps": 1,
        "mixed_precision": False,
        "learning_rate": 0.0003,
        "min_learning_rate": 0.00003,
        "warmup_steps": 1,
        "lr_decay_steps": 2,
        "weight_decay": 0.1,
        "max_steps": 2,
        "eval_interval": 1,
        "eval_iters": 1,
        "validation_fraction": 0.2,
        "grad_clip": 1.0,
        "seed": 42,
    }
    (output_dir / "ci-instruction-model.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    (output_dir / "ci-instruction-training.json").write_text(
        json.dumps(training_config, indent=2), encoding="utf-8"
    )
    print(f"Generated synthetic instruction fixture: {dataset}")


if __name__ == "__main__":
    main()
