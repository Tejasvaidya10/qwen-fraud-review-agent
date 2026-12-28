"""QLoRA training, adapter merge and reference outputs, run from the notebook."""

import gc
import json
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import torch
from traces import (
    TraceError,
    assistant_steps,
    encode_trace,
    is_sealed,
    load_contract,
    load_first_prompts,
    load_note_reading,
    load_traces,
    render,
    seal,
    sha256_file,
    summarize_first_replies,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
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
    start_adapter: str | None = None  # an earlier run's adapter folder to continue from, never written to
    data_file: str = "traces.jsonl"
    schema_file: str = "tool_schemas.json"
    prompt_file: str = "prompt_text.json"
    validation_file: str | None = None  # cases for check_first_replies
    first_replies: int = 40
    expected_train: int | None = None  # stops a run on the wrong file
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
    draft = path.with_suffix(".tmp")  # so an interruption cannot leave half a file
    draft.write_text(json.dumps(manifest, indent=2, default=str))
    draft.replace(path)
    return manifest


def start_units(settings, before):
    """Store the balance from the first session, so a resumed run counts all of it."""
    manifest = update_manifest(settings)
    if manifest.get("units_before") is None:
        manifest = update_manifest(settings, units_before=before)
    return manifest["units_before"]


def pin_revision(settings):
    """Fix the exact base model version, and reuse it when a run continues."""
    commit = update_manifest(settings).get("model_commit")
    if commit is None:
        from huggingface_hub import HfApi

        commit = HfApi().model_info(settings.model_id, revision=settings.model_revision).sha
        update_manifest(settings, model_commit=commit)
    settings.model_revision = commit
    print(f"Base model version: {commit}")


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
    train, held_out = load_traces(
        work / settings.data_file,
        tools,
        schema,
        settings.eval_count,
        reading=load_note_reading(work / settings.prompt_file),
    )
    if settings.expected_train not in (None, len(train)):
        raise TraceError(
            f"expected {settings.expected_train} training traces but found {len(train)}. "
            "Is this the right traces file?"
        )
    system = json.loads((work / settings.prompt_file).read_text(encoding="utf-8")).get(
        "system_prompt"
    )
    if system and any(r["messages"][0]["content"] != system for r in train + held_out if r["tools"]):
        raise TraceError("the traces use a different system prompt from the contract")
    first_prompts = []
    if settings.validation_file:
        first_prompts = load_first_prompts(
            work / settings.validation_file, system, held_out, settings.first_replies
        )
        both = {p["id"] for p in first_prompts} & {r["id"] for r in train}
        if both:
            raise TraceError(f"{len(both)} validation cases are also training cases")
    tokenizer = AutoTokenizer.from_pretrained(settings.model_id, revision=settings.model_revision)
    encoded, too_long = [], []
    for row in train:
        item = encode_trace(tokenizer, row["messages"], row["tools"])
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
        "encoded_held_out": [encode_trace(tokenizer, r["messages"], tools) for r in held_out],
        "first_prompts": first_prompts,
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
    """Newest complete checkpoint. Deletes newer ones that did not finish uploading."""
    found = sorted(
        Path(folder).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]), reverse=True
    )
    for checkpoint in found:
        if is_sealed(checkpoint):
            return checkpoint
        print(f"{checkpoint.name} did not finish uploading, so it is skipped.")
        shutil.rmtree(checkpoint)
    return None


class SaveProgress(TrainerCallback):
    """Seal each checkpoint, and record the time so far in case Colab disconnects."""

    def __init__(self, settings, minutes_before):
        self.settings, self.minutes_before = settings, minutes_before
        self.started = time.time()

    def minutes(self):
        return round(self.minutes_before + (time.time() - self.started) / 60, 2)

    def on_save(self, args, state, control, **kwargs):
        seal(Path(args.output_dir) / f"checkpoint-{state.global_step}")
        update_manifest(self.settings, training_minutes=self.minutes())


def _fingerprint(settings):
    """Everything that must be unchanged for a run to continue."""
    values = asdict(settings)
    for name in ("work_dir", "save_steps", "max_new_tokens", "validation_file", "first_replies"):
        values.pop(name)
    work = Path(settings.work_dir)
    if settings.start_adapter:
        values["start_adapter_sha256"] = sha256_file(
            Path(settings.start_adapter) / "adapter_model.safetensors"
        )
    values["data_sha256"] = sha256_file(work / settings.data_file)
    values["schema_sha256"] = sha256_file(work / settings.schema_file)
    values["prompt_sha256"] = sha256_file(work / settings.prompt_file)
    return values


def train(settings, data):
    """Train the adapter. Run it again after a disconnect to continue."""
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    if is_sealed(settings.adapter_dir):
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
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if settings.start_adapter:
        model = PeftModel.from_pretrained(model, settings.start_adapter, is_trainable=True)
    else:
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
    progress = SaveProgress(settings, manifest.get("training_minutes", 0) if resume_from else 0)
    trainer = AssistantOnlyTrainer(
        model=model,
        train_dataset=data["encoded"],
        eval_dataset=data["encoded_held_out"],
        callbacks=[progress],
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
            eval_strategy="epoch",
            per_device_eval_batch_size=1,
            prediction_loss_only=True,
            label_names=["labels"],
            remove_unused_columns=False,
            report_to="none",
            seed=settings.seed,
        ),
    )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    update_manifest(
        settings,
        training_minutes=progress.minutes(),
        training_steps=trainer.state.global_step,
        training_peak_memory_gb=peak_memory_gb(),
        loss_curve=[
            {"step": h["step"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h
        ],
        held_out_loss=[
            {"step": h["step"], "loss": h["eval_loss"]}
            for h in trainer.state.log_history
            if "eval_loss" in h
        ],
    )
    model.save_pretrained(settings.adapter_dir)
    seal(settings.adapter_dir)
    print(f"Adapter saved to {settings.adapter_dir}")
    del trainer, model
    free_memory()


def merge(settings, data):
    """Add the adapter to the full-precision base model and save the result."""
    from peft import PeftModel

    if is_sealed(settings.merged_dir, "MERGE_COMPLETE"):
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
    seal(settings.merged_dir, "MERGE_COMPLETE")
    print(f"Merged model saved to {settings.merged_dir}")
    del base, model
    free_memory()


def load_merged(settings, data):
    """Load the merged model for generation, in a number format that does not overflow."""
    dtype = compute_dtype()
    model = AutoModelForCausalLM.from_pretrained(
        settings.merged_dir,
        dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
    )
    model.eval()
    probe = torch.tensor([data["encoded"][0]["input_ids"]], device=model.device)
    with torch.inference_mode():
        if not torch.isfinite(model(probe, logits_to_keep=1).logits).all():
            # float16 can overflow. bfloat16 is slower on a T4 but does not.
            model.to(torch.bfloat16)
    return model


@torch.inference_mode()
def generate(settings, data, model, messages):
    """Greedy reply to some messages, as (prompt ids, output ids, output text)."""
    tokenizer = data["tokenizer"]
    prompt = render(tokenizer, messages, data["tools"], add_generation_prompt=True)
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
    return prompt_ids, output, tokenizer.decode(output, skip_special_tokens=False)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def save_reference(settings, data, model=None):
    """Record greedy outputs of the merged model, for comparison on the Mac."""
    path = settings.run_dir / "reference.jsonl"
    if "reference_steps" in update_manifest(settings) and path.exists():
        print("Reference outputs are already saved.")
        return
    model = model or load_merged(settings, data)
    started = time.time()
    rows = []
    for row in data["held_out"]:
        for index, kind in assistant_steps(row["messages"]):
            messages = row["messages"][:index]
            prompt_ids, output, text = generate(settings, data, model, messages)
            rows.append(
                {
                    "id": row["id"],
                    "step": index,
                    "kind": kind,
                    "messages": messages,
                    "expected": row["messages"][index],
                    "prompt_ids": prompt_ids,
                    "output_ids": output,
                    "output_text": text,
                }
            )
    write_rows(path, rows)
    (settings.run_dir / "contract.json").write_text(
        json.dumps({"tools": data["tools"], "recommendation": data["schema"]}, ensure_ascii=False)
    )
    update_manifest(
        settings,
        reference_dtype=str(model.dtype),
        reference_steps=len(rows),
        reference_minutes=round((time.time() - started) / 60, 2),
    )
    print(f"{len(rows)} reference outputs saved to {path}")


def check_first_replies(settings, data, model=None):
    """See whether the model still calls several tools at once when a case opens.

    The smoke-test model did this in 5 of 5 cases. The review service keeps only
    the first call, so its own results would not show the habit.
    """
    if "first_replies" in update_manifest(settings):
        print("First replies are already checked.")
        return
    model = model or load_merged(settings, data)
    rows = []
    for p in data["first_prompts"]:
        _, _, text = generate(settings, data, model, p["messages"])
        rows.append(
            {
                "id": p["id"],
                "expected_calls": p["expected_calls"],
                "calls": text.count("<tool_call>"),
                "output_text": text,
            }
        )
    write_rows(settings.run_dir / "first_replies.jsonl", rows)
    summary = summarize_first_replies(rows)
    update_manifest(settings, first_replies=summary)
    print(json.dumps(summary, indent=2))


def run_all(settings, data):
    """Every step of a full run. Finished steps are skipped, so it can be repeated."""
    train(settings, data)
    merge(settings, data)
    if "first_replies" in update_manifest(settings):
        return
    model = load_merged(settings, data)
    save_reference(settings, data, model)
    check_first_replies(settings, data, model)
