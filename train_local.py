import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, EarlyStoppingCallback
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

model_name = "bigcode/starcoder2-3b"

dataset = load_dataset(
    "json",
    data_files={
        "train": "python_260.jsonl",
        "validation": "python_valid_30.jsonl",
    },
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.model_max_length = 256

base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
)

base_model.config.use_cache = False
base_model.gradient_checkpointing_enable()

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

def formatting_func(example):
    instruction = example["instruction"].strip()
    response = example["response"].strip()
    return f"{instruction}\n{response}"

training_args = SFTConfig(
    output_dir="./starcoder2-python-ft-lora",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=2e-4,
    warmup_steps=25,
    lr_scheduler_type="cosine",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    formatting_func=formatting_func,
    processing_class=tokenizer,
    args=training_args,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=2,
            early_stopping_threshold=0.001,
        )
    ],
)

trainer.train()
trainer.save_model("./starcoder2-python-ft-lora")
tokenizer.save_pretrained("./starcoder2-python-ft-lora")