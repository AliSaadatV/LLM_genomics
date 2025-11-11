# IMPORT LIBRARIES
import torch
import pandas as pd
import numpy as np

from transformers import pipeline

from Bio import SeqIO
import random

import itertools
from collections import defaultdict

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Tested with transformers==4.46.3
import transformers
print(transformers.__version__)

# Tested with numpy==1.26.4
np.__version__

# SET MAX MEMORY
torch.backends.cudnn.benchmark=True
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32 "

### SPECIFY PARAMETERS
# During class, look at pipeline function
# Mistral-DNA-v1-138M-yeast is a model pretrained on 1000 yeast genomes from https://www.nature.com/articles/s41586-018-0030-5.
# The model and its tokenizer is downloaded from huggingface https://huggingface.co/RaphaelMourad.
model_name="RaphaelMourad/Mistral-DNA-v1-138M-yeast"
#model_name="RaphaelMourad/Mistral-DNA-v1-138M-hg38"
generator = pipeline("text-generation",model=model_name)
generator

# GENERATE RANDOM SEQUENCES
# Do in class:
# - look at all parameters, understand them and play with them.
# - go to BLAST and check that the generated sequence is novel.


synthetic_dna=generator("", max_new_tokens=30, do_sample=True, top_k=50, temperature=0.0001,
                            repetition_penalty=1.2, num_return_sequences=100, eos_token_id=0)

# PRINT SEQUENCES
artificial_sequences=[]
for seq in synthetic_dna:
        artificial_sequences.append(seq['generated_text'].replace(" ", ""))

# THESE ARE 5 ARTIFICIAL YEAST DNA SEQUENCES
artificial_sequences[0:5]

# PRINT THE LENGTH OF THE FIRST 5 SEQUENCES
for i in range(4):
  print(len(artificial_sequences[i]))

# Function to extract random sequences of a given length from the genome
def extract_random_sequences(genome_file, seq_length=100, num_seqs=100):
    # Load genome sequences from the FASTA file
    genome = []
    for record in SeqIO.parse(genome_file, "fasta"):
        genome.append(str(record.seq))

    # Join all chromosomes or scaffolds into one large sequence
    genome_seq = ''.join(genome)

    # List to store extracted sequences
    extracted_seqs = []

    genome_size = len(genome_seq)

    # Extract random sequences
    for _ in range(num_seqs):
        start_pos = random.randint(0, genome_size - seq_length)  # Random start position
        sequence = genome_seq[start_pos:start_pos + seq_length]  # Extract sequence
        extracted_seqs.append(sequence)

    return extracted_seqs

# EXTRACT RANDOM YEAST SEQUENCES
genome_file = "sacCer3.fa"  # Path to the yeast genome FASTA file
yeast_sequences = extract_random_sequences(genome_file, seq_length=100, num_seqs=1000)

# THESE ARE 5 REAL YEAST DNA SEQUENCES
yeast_sequences[0:5]

# HERE WE WILL USE KMER COUNTS AS A WAY TO NUMERICALLY DESCRIBE DNA SEQUENCES.
# It will allow to compare sequences assuming that sequences that very similar have similar kmer counts
# kmers can be seen as DNA words. If two dna sequences (=two paragraphs) are similar, then they are expected to share many words.

# CODE TO COMPUTE KMER COUNTS FROM A DNA SEQUENCE
# Function to generate all possible k-mers of a given length
def generate_all_kmers(k):
    return [''.join(p) for p in itertools.product('ACGT', repeat=k)]

# Function to compute k-mer counts for a list of sequences
def kmer_counts_matrix(sequences, k=6):
    all_kmers = generate_all_kmers(k)
    kmer_index = {kmer: idx for idx, kmer in enumerate(all_kmers)}  # Map k-mers to column indices
    matrix = np.zeros((len(sequences), len(all_kmers)), dtype=int)  # Initialize count matrix

    for seq_idx, seq in enumerate(sequences):
        kmer_dict = defaultdict(int)
        for i in range(len(seq) - k + 1):
            kmer = seq[i:i+k]
            kmer_dict[kmer] += 1

        # Fill in the matrix for this sequence
        for kmer, count in kmer_dict.items():
            if kmer in kmer_index:
                matrix[seq_idx, kmer_index[kmer]] = count

    return matrix, all_kmers

# COUNT KMERS FROM BOTH TYPES OF SEQUENCES
# As written above, kmer counts will be used to describre a DNA sequence
k=4
kmer_counts_artifseq, kmers = kmer_counts_matrix(artificial_sequences, k=k)
print(kmer_counts_artifseq)

kmer_counts_yeastseq, kmers = kmer_counts_matrix(yeast_sequences, k=k)
print(kmer_counts_yeastseq)

# PCA

# kmer counts
set1 = kmer_counts_yeastseq
set2 = kmer_counts_artifseq

# Fit PCA on set1 only
pca = PCA(n_components=2)
pca.fit(set1)  # Fit using only set1

# Project both set1 and set2 into the PCA space
pca_set1 = pca.transform(set1)  # Projection of set1
pca_set2 = pca.transform(set2)  # Projection of set2

# Plot the first two principal components
plt.figure(figsize=(8, 6))
plt.scatter(pca_set1[:, 0], pca_set1[:, 1], color='blue', label='Real sequences', alpha=0.7)
plt.scatter(pca_set2[:, 0], pca_set2[:, 1], color='red', label='Artificial sequences', alpha=0.7)

# Add labels and legend
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA Projection of Set1 and Set2 (PCA built from Set1)')
plt.legend()

# Show the plot
plt.show()

# CHANGE TEMPERATURE AND CHECK VARIANCE BETWEEN SEQUENCES
# FOR A TEMP=1, I OBTAINED A MEAN VAR=0.374619
# FOR A TEMP=0.001, I OBTAINED A MEAN VAR=0.025463
# HERE WE SEE THAT THE HIGHER THE TEMPERATURE, THE HIGHER THE VARIANCE (=THE HIGHER THE VARIABILITY)

np.mean(np.var(kmer_counts_artifseq,axis=0))

# GENERATE RANDOM SEQUENCES FROM A SEQUENCE SEED
# Here let's generate a DNA sequence starting by TATA

synthetic_dna=generator("GCGCGCGCGCGCGCGCGCGC", max_new_tokens=30, do_sample=True, top_k=50, temperature=0.4,
                            repetition_penalty=1.2, num_return_sequences=100, eos_token_id=0)

# PRINT SEQUENCES
artificial_sequences=[]
for seq in synthetic_dna:
        artificial_sequences.append(seq['generated_text'].replace(" ", ""))

# THESE ARE 5 ARTIFICIAL YEAST DNA SEQUENCES
artificial_sequences[0:5]

# MAKE SYNTHETIC GENES (HERE WE GENERATE LONGER SEQUENCES)

synthetic_dna=generator("", max_new_tokens=100, do_sample=True, top_k=50, temperature=0.4,
                            repetition_penalty=1.2, num_return_sequences=100, eos_token_id=0)

# PRINT SEQUENCES
artificial_sequences=[]
for seq in synthetic_dna:
        artificial_sequences.append(seq['generated_text'].replace(" ", ""))

# THESE ARE 5 ARTIFICIAL YEAST DNA SEQUENCES
print(artificial_sequences[0:5])

len(artificial_sequences[0])

# DETECT ORFs (ie GENES INSIDE THE GENERATED SEQUENCES)
import orfipy_core
seq=artificial_sequences[0] # Look at ORFs in first DNA sequence
start_l=[]
stop_l=[]
for start,stop,strand,description in orfipy_core.orfs(seq,minlen=100,maxlen=1000):
  start_l.append(start)
  stop_l.append(stop)
  print(start,stop,strand,description)

# GET FIRST ORF
ORFseq=seq[start_l[0]:stop_l[0]]
print(ORFseq)

# CONVERT TO PEPTIDE SEQUENCE (HERE IT IS A PEPTIDE AS THE AMINO ACID SEQUENCE IS SMALL)
from Bio.Seq import Seq
protein_seq = str(Seq(ORFseq).translate())
protein_seq



