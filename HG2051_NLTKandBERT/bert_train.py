import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer

from src.utils import read_conllu, set_seed, get_pos_tag
from src.train_function import convert_to_hf_format, encode_labels, tokenize_and_align_labels, compute_metrics

set_seed(42)

datasets_path = "./datasets/"
ewt_train = read_conllu(datasets_path + 'et_ewt-ud-train.conllu')
ewt_dev = read_conllu(datasets_path + 'et_ewt-ud-dev.conllu')
edt_train = read_conllu(datasets_path + 'et_edt-ud-train.conllu')
edt_dev = read_conllu(datasets_path + 'et_edt-ud-dev.conllu')

train_dataset = convert_to_hf_format(edt_train + ewt_train)
dev_dataset = convert_to_hf_format(edt_dev + ewt_dev)

label_list = get_pos_tag()
num_labels = len(label_list)

train_dataset = train_dataset.map(lambda data: encode_labels(data, label_list))
dev_dataset = dev_dataset.map(lambda data: encode_labels(data, label_list))

model_name = "xlm-roberta-base"

tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)

train_dataset = train_dataset.map(lambda data: tokenize_and_align_labels(data, tokenizer), batched=True)
dev_dataset = dev_dataset.map(lambda data: tokenize_and_align_labels(data, tokenizer), batched=True)

model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"Training on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

training_args = TrainingArguments(
    output_dir="./models/roberta-pos-estonian-highlrr",
    eval_strategy="steps",
    eval_steps=1000,
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    save_total_limit=1,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

trainer.train()