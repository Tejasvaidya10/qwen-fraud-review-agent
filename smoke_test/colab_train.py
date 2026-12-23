"""QLoRA training, adapter merge and reference outputs, run from the notebook."""

import gc
import json
import platform
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from traces import (
    TraceError,
    assistant_steps,
    encode_trace,
    load_contract,
    load_traces,
    render,
    sha256_file,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class Settings:
    model_id: str
    work_dir: str  # on Google Drive
    run_name: str
    model_revision: str = "main"
    data_file: str = "traces.jsonl"
    schema_file: str = "tool_schemas.json"
    prompt_file: str = "prompt_text.json"
    eval_count: int = 5
    epochs: float = 3
    max_steps: int = -1  # -1 trains for all epochs
    learning_rate: float = 2e-4
    grad_accumulation: int = 4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_length: int = 4096
    max_new_tokens: int = 512
    save_steps: int = 10
    seed: int = 7

    @property
    def run_dir(self):
        return Path(self.work_dir) / "runs" / self.run_name

    @property
    def adapter_dir(self):
        return self.run_dir / "adapter"

    @property
    def merged_dir(self):
        return self.run_dir / "merged"


def update_manifest(settings, **entries):
    """Record facts about the run in manifest.json, next to its outputs."""
    path = settings.run_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update(entries)
    settings.run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def record_units(settings, before, after):
    """Store the compute-unit balances read from Colab's Resources panel."""
    used = None if before is None or after is None else round(before - after, 2)
    update_manifest(settings, units_before=before, units_after=after, units_used=used)
    return used


def compute_dtype():
    """bfloat16 where the GPU supports it natively, else float16 (T4)."""
    if not torch.cuda.is_available():
        return torch.float32
    native = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if native else torch.float16


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def peak_memory_gb():
    return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None


def load_data(settings):
    """Load and check the traces. Needs no GPU, so run it before using one."""
    work = Path(settings.work_dir)
    tools, schema = load_contract(work / settings.schema_file, work / settings.prompt_file)
    train, held_out = load_traces(work / settings.data_file, tools, schema, settings.eval_count)
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id, revision=settings.model_revision)
    encoded, too_long = [], []
    for row in train:
        item = encode_trace(tokenizer, row["messages"], tools)
        encoded.append(item)
        if len(item["input_ids"]) > settings.max_length:
            too_long.append(f"{row['id']} ({len(item['input_ids'])} tokens)")
    if too_long:
        # Cutting a trace would drop its recommendation, so stop instead.
        raise TraceError(f"longer than max_length={settings.max_length}: {', '.join(too_long)}")
    lengths = [len(e["input_ids"]) for e in encoded]
    print(
        f"{len(train)} training and {len(held_out)} held-out traces. "
        f"Training tokens: {sum(lengths)}, longest trace {max(lengths)}."
    )
    return {
        "tools": tools,
        "schema": schema,
        "tokenizer": tokenizer,
        "encoded": encoded,
        "held_out": held_out,
    }


def _collate(batch):
    (item,) = batch  # batch size is 1; gradient accumulation does the rest
    ids = torch.tensor([item["input_ids"]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": torch.tensor([item["labels"]]),
    }


class AssistantOnlyTrainer(Trainer):
    """Compute logits only where there is a label, which saves T4 memory."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"][0]
        keep = (labels[1:] != -100).nonzero().squeeze(-1)
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            logits_to_keep=keep,
        )
        loss = torch.nn.functional.cross_entropy(
            outputs.logits[0].float(), labels[keep + 1], reduction="sum"
        )
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else len(keep))
        return (loss, outputs) if return_outputs else loss


def _latest_checkpoint(folder):
    """Newest complete checkpoint. trainer_state.json is the last file written."""
    done = [p.parent for p in Path(folder).glob("checkpoint-*/trainer_state.json")]
    return max(done, key=lambda p: int(p.name.split("-")[1]), default=None)


def _fingerprint(settings):
    """Everything that must be unchanged for a run to continue."""
    values = asdict(settings)
    for name in ("work_dir", "save_steps", "max_new_tokens"):
        values.pop(name)
    work = Path(settings.work_dir)
    values["data_sha256"] = sha256_file(work / settings.data_file)
    values["schema_sha256"] = sha256_file(work / settings.schema_file)
    values["prompt_sha256"] = sha256_file(work / settings.prompt_file)
    return values


def train(settings, data):
    """Train the adapter. Run it again after a disconnect to continue."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if settings.adapter_dir.exists():
        print("This run already has an adapter. Change RUN_NAME to train again.")
        return
    fingerprint = _fingerprint(settings)
    checkpoints = settings.run_dir / "checkpoints"
    resume_from = _latest_checkpoint(checkpoints)
    manifest = update_manifest(settings)
    if resume_from and manifest.get("fingerprint") != fingerprint:
        raise RuntimeError("Settings or data changed since this run began. Use a new RUN_NAME.")
    update_manifest(
        settings,
        fingerprint=fingerprint,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        python=platform.python_version(),
        libraries={
            p: version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
        },
    )

    set_seed(settings.seed)
    dtype = compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        settings.model_id,
        revision=settings.model_revision,
        dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    update_manifest(settings, model_commit=getattr(model.config, "_commit_hash", None))
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=settings.lora_r,
            lora_alpha=settings.lora_alpha,
            lora_dropout=settings.lora_dropout,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    trainer = AssistantOnlyTrainer(
        model=model,
        train_dataset=data["encoded"],
        data_collator=_collate,
        args=TrainingArguments(
            output_dir=str(checkpoints),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=settings.grad_accumulation,
            num_train_epochs=settings.epochs,
            max_steps=settings.max_steps,
            learning_rate=settings.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,
            fp16=dtype == torch.float16,
            bf16=dtype == torch.bfloat16,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1,
            save_steps=settings.save_steps,
            save_total_limit=2,
            remove_unused_columns=False,
            report_to="none",
            seed=settings.seed,
        ),
    )
    started = time.time()
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    minutes = manifest.get("training_minutes", 0) + (time.time() - started) / 60
    update_manifest(
        settings,
        training_minutes=round(minutes, 2),
        training_steps=trainer.state.global_step,
        training_peak_memory_gb=peak_memory_gb(),
        loss_curve=[
            {"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h
        ],
    )
    model.save_pretrained(settings.adapter_dir)
    print(f"Adapter saved to {settings.adapter_dir}")
    del trainer, model
    free_memory()


def merge(settings, data):
    """Add the adapter to the full-precision base model and save the result."""
    from peft import PeftModel

    done_marker = settings.merged_dir / "MERGE_COMPLETE"
    if done_marker.exists():
        print("Already merged.")
        return
    base = AutoModelForCausalLM.from_pretrained(
        settings.model_id,
        revision=settings.model_revision,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
    )
    model = PeftModel.from_pretrained(base, settings.adapter_dir)
    model = model.merge_and_unload(safe_merge=True)  # stops if any weight is NaN
    model.save_pretrained(settings.merged_dir)
    data["tokenizer"].save_pretrained(settings.merged_dir)
    done_marker.touch()
    print(f"Merged model saved to {settings.merged_dir}")
    del base, model
    free_memory()


@torch.inference_mode()
def save_reference(settings, data):
    """Record greedy outputs of the merged model, for comparison on the Mac."""
    tokenizer, tools = data["tokenizer"], data["tools"]
    dtype = compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        settings.merged_dir,
        dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
    )
    model.eval()
    probe = torch.tensor([data["encoded"][0]["input_ids"]], device=model.device)
    if not torch.isfinite(model(probe, logits_to_keep=1).logits).all():
        # float16 can overflow. bfloat16 is slower on a T4 but does not.
        dtype = torch.bfloat16
        model.to(dtype)
    path = settings.run_dir / "reference.jsonl"
    started = time.time()
    rows = []
    for row in data["held_out"]:
        for index, kind in assistant_steps(row["messages"]):
            messages = row["messages"][:index]
            prompt = render(tokenizer, messages, tools, add_generation_prompt=True)
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            inputs = torch.tensor([prompt_ids], device=model.device)
            output = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=settings.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )[0, len(prompt_ids) :].tolist()
            rows.append(
                {
                    "id": row["id"],
                    "step": index,
                    "kind": kind,
                    "messages": messages,
                    "expected": row["messages"][index],
                    "prompt_ids": prompt_ids,
                    "output_ids": output,
                    "output_text": tokenizer.decode(output, skip_special_tokens=False),
                }
            )
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (settings.run_dir / "contract.json").write_text(
        json.dumps({"tools": tools, "recommendation": data["schema"]}, ensure_ascii=False)
    )
    update_manifest(
        settings,
        reference_dtype=str(dtype),
        reference_steps=len(rows),
        reference_minutes=round((time.time() - started) / 60, 2),
    )
    print(f"{len(rows)} reference outputs saved to {path}")
    del model
    free_memory()
