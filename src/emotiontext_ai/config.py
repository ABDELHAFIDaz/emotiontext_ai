# Dataset
dataset_name= "dair-ai/emotion"

# Emotion labels
num_classes= 6
class_names= [
  "sadness",
  "joy",
  "love",
  "anger",
  "fear",
  "surprise"
]

# Reproducibility
random_seed= 42

# Text preprocessing
max_vocab_size= 10000
max_sequence_length= 41
oov_token= "<OOV>"

# Deep learning
embedding_dim= 128
rnn_units= 64
batch_size= 32
epochs= 15
learning_rate= 0.001