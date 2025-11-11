# Training on large language models for genomics

## Overview

In this repository, we will follow a training for large language models (LLMs) for genomics. 


### Data to pretrain the model

The data can be found in the file: 
- data/genome_sequences/hg38/sequences_hg38_200b_verysmall.csv.gz 

The file contains 100,000 non-overlapping DNA sequences of 200 bases, corresponding to around 1% of the human genome.

### 1: Pretraining of an LLM on DNA sequences

We will pretrain an LLM from scratch (a simplified mistral model, see folder data/models/Mixtral-8x7B-v0.1/) on the 100,000 DNA sequences from the human genome. 
The LLM is pretrained with causal language modeling using 200b DNA sequences from the human genome hg38 assembly.

### 2: Finetuning of an LLM for DNA sequence classification

We will use a pretrained LLM from huggingface [here](https://huggingface.co/RaphaelMourad/Mistral-DNA-v1-17M-hg38) and finetune it for DNA sequence classification. 
The aim is to classify a DNA sequence depending on whether it binds a protein or not (transcription factor), or if a histone mark is present, or if a promoter is active.

### 3: Zeroshot learning prediction of mutation effect

We will use a pretrained LLM from huggingface [here](https://huggingface.co/RaphaelMourad/Mistral-DNA-v1-17M-hg38) to predict the impact of mutations with zeroshot learning (directly using the pretrained model for DNA sequences).
Here, we compute the embedding of the wild type sequence and compare it to the embedding of the mutated sequence, and then compute a L2 distance between the two embeddings.
We expect that the higher the distance, the larger the mutation effect.


### 4: Synthetic DNA sequence generation

We will use a pretrained LLM from huggingface [here](https://huggingface.co/RaphaelMourad/Mistral-DNA-v1-138M-yeast) to generate artificial yeast DNA sequences.

### 5: DNA sequence optimization

We will use a finetuned LLM for promoter or transcription factor binding. 

Inspired by and adapted from [this repo](https://github.com/raphaelmourad/LLM-for-genomics-training)




