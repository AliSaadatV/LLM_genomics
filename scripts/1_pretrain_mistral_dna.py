import os

import torch
import numpy as np

from transformers import AutoTokenizer
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
from transformers import AutoModelForCausalLM, AutoConfig
from transformers import DataCollatorForLanguageModeling
from datasets import load_dataset

# Tested with numpy==1.26.4
np.__version__

# Tested with transformers==4.47.1
import transformers
transformers.__version__

# Tested with flash_attn==2.6.0.post1 and 2.7.0.post2
import flash_attn
flash_attn.__version__

# Tested with accelerate==0.32.1
import accelerate
accelerate.__version__

# Control the use of ram by CUDA
torch.backends.cudnn.benchmark=True
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"

# SET DIRECTORY
os.chdir("Mistral-DNA/")
print(os.getcwd())

# CHOOSE THE LLM ARCHITECTURE
# To do during class:
# - look at the original archicture of Mixtral-8x7B-v0.1, discuss the model
# - change the model architecture by adding or removing transformer blocks, hidden states, number of attention heads, and number of experts
# - test BERT model architecture?
# NB: flash attention 2 does not work with T4 GPU
config = AutoConfig.from_pretrained("data/models/Mixtral-8x7B-v0.1") # Mixture of expert
#model = AutoModelForCausalLM.from_config(config,attn_implementation="flash_attention_2")
model = AutoModelForCausalLM.from_config(config,attn_implementation="eager")
model

# LOAD BPE LETTER TOKENIZER
# Question during class: what are UNK, CLS, SEP, PAD and MASK?
tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
tokenizer.padding_side  = 'left'
print(tokenizer)

# DNA ENCODING
# During class change the DNA sequence and see what happens.
# Change max_length, padding, truncation, ...
#encoding = tokenizer("ATTT", padding="longest", truncation=True, return_tensors="pt")
encoding = tokenizer("ATTGTGGGTCCCCGTAGATGATAGGGGCCCCCC", max_length=15, padding='max_length', truncation=True, return_tensors="pt")
print(encoding)

# NUMBER OF MODEL PARAMETERS
pytorch_total_params = sum(p.numel() for p in model.parameters())
print(f"Model size: {pytorch_total_params/1000**2:.1f}M parameters")

# LOAD DATA
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

#dataset_text = load_dataset("csv", data_files="data/genome_sequences/hg38/sequences_hg38_200b.csv")
#dataset_text = load_dataset("csv", data_files="data/genome_sequences/hg38/sequences_hg38_200b_small.csv.gz")
dataset_text = load_dataset("csv", data_files="data/genome_sequences/hg38/sequences_hg38_200b_verysmall.csv.gz")
dataset_text['train']['text'][0:5]

# TOKENIZE DATA
def tokenize_function(examples):
    return tokenizer(examples['text'], padding="longest", truncation=True, return_tensors="pt")

dataset = dataset_text.map(tokenize_function, batched=True)
print(dataset["train"])

train_size = int(0.8 * len(dataset["train"]))
test_size = len(dataset["train"]) - train_size
train_set, val_set = torch.utils.data.random_split(dataset["train"], [train_size, test_size])

# EXAMINE THE DATA
# What is input ids?
# What is attention mask?
train_set[1]

len(train_set)

train_set[1]["input_ids"]

# PARAMETERS FOR PRETRAINING
# During class, modify:
# - batchsize
# - number of epochs
# - learning rate
# - weight_decay
# - gradient accumulation steps

batchsize=32
training_args = TrainingArguments(
        output_dir='./results/models',
        eval_strategy='epoch',
        save_strategy='epoch',
        num_train_epochs=50,
        per_device_train_batch_size=batchsize,
        per_device_eval_batch_size=batchsize,
        learning_rate=5e-4,
        weight_decay=0.01,
        logging_dir='./logs',
        load_best_model_at_end=True,
        bf16=True,
        gradient_accumulation_steps=50,
)
import os
os.environ["WANDB_DISABLED"] = "true"

print(training_args)

# PRETRAIN MODEL
# During class, look at:
# - the use of CPU RAM, GPU RAM
# - estimates how long it takes for 1 epoch

# Don't train until the end as it takes too much time (20h).

# with 105Mb Mixtral model, 110h / 50 epochs (1M sequences) = 2h / epoch
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_set,
    eval_dataset=val_set,
    callbacks = [EarlyStoppingCallback(early_stopping_patience=3)]
)

print ('Start a trainer...')
# Start training
trainer.train()

# LOAD PREVIOUSLY TRAINED MISTRAL MODEL
model = AutoModelForCausalLM.from_pretrained("RaphaelMourad/Mistral-DNA-v1-17M-hg38")
model

# COMPUTE SEQUENCE EMBEDDING
dna = "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"
inputs = tokenizer(dna, return_tensors = 'pt')["input_ids"]
hidden_states = model(inputs)[0] # [1, sequence_length, 4096]
print(hidden_states)

# embedding with mean pooling
embedding_mean = torch.mean(hidden_states[0], dim=0)
print(embedding_mean.shape) # expect to be 4096
print(embedding_mean)

# embedding with max pooling
embedding_max = torch.max(hidden_states[0], dim=0)[0]
print(embedding_max.shape) # expect to be 4096
print(embedding_max)

hidden_states.shape

embedding_max