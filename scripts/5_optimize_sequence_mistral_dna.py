# CHECK GPU
import torch
torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# CHECK PYTHON VERSION
import sys
print(sys.version)

# WHEN USING GOOGLE COLLAB
#!pip install torch==2.5.0
#!pip install transformers -U

### LOAD PYTHON MODULES
# Load basic modules
import os
import sys
import time
from os import path
import gc
import random

# Load data and machine learning modules
from progressbar import ProgressBar
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import numpy as np
from scipy.optimize import differential_evolution
import transformers

# Print numpy version for compatibility with spektral
print(np.__version__) # Becareful: numpy should be 1.19 (and not 1.2) for spektral to work!
#print(accelerate.__version__)
#print(triton.__version__)
print(transformers.__version__)
#print(torch.cuda.get_device_name(0))

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

### CHECK ENV
print(sys.prefix)

# SET DIRECTORY
os.chdir("LLM-for-genomics-training/")
print(os.getcwd())

# CHOOSE OPTIMIZATION TASK
optim_task="promoter" # "tf_binding" "promoter"

### SPECIFY PARAMETERS
# Tiny mistral model (1 M parameters) finetuned on whether a DNA sequence is a promoter or not.
# The model returns a value close to 1 => promoter
# The model returns a value close to 0 => no promoter
if optim_task=="promoter":
  model_name="data/models/Mistral-DNA-v1-1M-hg38-finetuned-prom"

# Tiny mistral model (1 M parameters) finetuned on transcription factor binding classification (binding / no binding).
# The model returns a value close to 1 => binding
# The model returns a value close to 0 => no binding
if optim_task=="tf_binding":
  model_name="data/models/Mistral-DNA-v1-1M-hg38-finetuned-tf1"

# LOAD MODEL
device="auto"
model=AutoModelForSequenceClassification.from_pretrained(
        model_name,
        device_map=device,
)

# LOAD TOKENIZER
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.padding_side  = 'left'
print(tokenizer)

# DEFINE THE OBJECTIVE FUNCTION TO OPTIMIZE
def objective_function(sequence):
    """
    Objective function to maximize. Minimize the negative score to maximize the score.
    """
    return -predict_score(sequence)

# Define the bounds and constraints for optimization
# This example assumes sequences of length 10 with characters 'A', 'C', 'G', 'T'
def sequence_to_bounds(seq):
    return [(0, 3)] * len(seq)  # Example bounds for each character position

# Convert the sequence to a format suitable for optimization
def num_to_seq(num):
    seq=''.join(['ACGT'[int(i)] for i in num])
    return seq

def seq_to_num(seq):
    # Define the mapping from integers to nucleotides
    decoding = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}

    reverse_decoding = {value: key for key, value in decoding.items()}

    number_list = []
    for char in seq:
        if char in reverse_decoding:
            number_list.append(reverse_decoding[char])
        else:
            return None  # Handle invalid characters

    return number_list

# FUNCTION TO GENERATE A RANDOM DNA SEQUENCE OF LENGTH K
def generate_random_dna(k):
    nucleotides = ['A', 'C', 'G', 'T']
    return ''.join(random.choice(nucleotides) for _ in range(k))

# PREDICT BINDING SCORE OF DNA SEQUENCE
def predict_score(num):

    sequence=num_to_seq(num)

    inputs = tokenizer(sequence, padding=True, truncation=True, return_tensors='pt')["input_ids"]

    with torch.no_grad():
        outputs = model(inputs)

    # Assuming the model outputs logits and we want the score
    score = torch.softmax(outputs.logits, dim=-1)[:,1].item()  # Example: maximum probability

    #print(score)

    return score

# TEST FINETUNED LLM PREDICTION WITH BOTH NEGATIVE SEQUENCE AND POSITIVE SEQUENCE FOR PROMOTER
if optim_task=="promoter":
  neg_seq="TGGCCAGCTACACTGACACGGTTCTCCAAGTGGAGGAGATCGTCCATAATGGTTGCGGGGTGCAGTTGCG"
  neg_seq_num=seq_to_num(neg_seq)
  print(neg_seq_num)
  print(predict_score(neg_seq_num))

  pos_seq="CCCGGCTCGGGCCGCGCAGGCGCACCAGGCGCGGTCCGGAGGCCGAGGGCGACCACAGCAGCCTCCGCCT"
  pos_seq_num=seq_to_num(pos_seq)
  print(pos_seq_num)
  print(predict_score(pos_seq_num))
# TEST FINETUNED LLM PREDICTION WITH BOTH NEGATIVE SEQUENCE AND POSITIVE SEQUENCE FOR TF BINDING
if optim_task=="tf_binding":
  neg_seq="CAGACTAGAGTGCAGTGGCATGATCTTGGCTCACTGCAACCTCCGCCTCCCGGGTTCAAGCGATTCTCCTGCTTCAGCCTCCCGAGTAGCTGGGACTACAG"
  neg_seq_num=seq_to_num(neg_seq)
  print(neg_seq_num)
  print(predict_score(neg_seq_num))

  pos_seq="TGGACCCGGACCGGTTTTGGGTACTGTACTGGGGGCAGGGCAGAGAGGTGGGCGGCAGTTGGGGTGCGGTGATTGTAGTAGGCTAGGGCGCTTTCGGGTCC"
  pos_seq_num=seq_to_num(pos_seq)
  print(pos_seq_num)
  print(predict_score(pos_seq_num))

# TEST OBJECTIVE FUNCTION
res=objective_function([0, 0, 0, 3, 0, 0, 1, 2, 0])
print(res)

# TEST num_to_seq FUNCTION
num_to_seq([0, 0, 0, 3, 0, 0, 1, 2, 0])

# TAKE A RANDOM SEQUENCE TO INITIALIZE
#initial_seq="AGAGTGCAGTGGCATGA"
initial_seq=generate_random_dna(15)
print(initial_seq)
initial_seq_num=seq_to_num(initial_seq)

print(initial_seq_num)
print(predict_score(initial_seq_num))

initial_seq_bounds=sequence_to_bounds(initial_seq)
print(initial_seq_bounds)
print(len(initial_seq_bounds))

# OPTIMIZE THE SEQUENCE
result = differential_evolution(objective_function, bounds=initial_seq_bounds,
                                x0=initial_seq_num, popsize=15, integrality=np.full((len(initial_seq)), True),
                                workers=1,maxiter=20)

print(result)

# CONVERT THE OPTIMIZED INDICES BACK TO THE DNA SEQUENCE
# I OBTAINED: GCGCCGCTGAAGGGCGC FOR TF
# I OBTAINED: CGGCGGCCCAGGGAT FOR PROMOTER
optimized_seq_num = result.x
optimized_seq = num_to_seq(optimized_seq_num)
print(optimized_seq)

# SCORE OF THE OPTIMIZED SEQUENCE
print(predict_score(optimized_seq_num))