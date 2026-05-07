# tiny llm learning mini project first

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print(len(text))

chars = sorted(list(set(text)))
vocab_size = len(chars)
print(''.join(chars))
print(vocab_size)

# prints out all possible characters
# however we have to tokenize them (the atomic units of the model?)
# for this LLM, we are simply tokenizing by individual chars

stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])


# very simple encoding
print(encode("hello world"))
print(decode(encode("hello world")))

# now lets encode the entire text dataset via pytorch
import torch
data = torch.tensor(encode(text), dtype=torch.long)
print(data.shape, data.dtype)

# we should separate the data into a training set and a
# validation set
n = int(0.9 * len(data))
train_data = data[:n] # first 90% will be for training
val_data = data[n:]

# now we will be feeding the text into transformer
# only work with randomly sampled sets from the dataset at a time
block_size = 8 # max size of sets to train with
train_data[:block_size + 1]
# note that each set is not 1 training example, but rather
# n - 1 training examples. Since in the context of 0, predict 1,
# 1 predict 2, 2 -> 3, ...

x = train_data[:block_size]
y = train_data[1:block_size + 1]
for t in range(block_size):
    context = x[:t + 1]
    target = y[t]
    print(f"when input is {context} the target: {target}")

# not just a computational optimization, it also makes model preform 
# better at different lengths

# furthermore, during draining, many of these batches are processed
# as a single tensor for efficiency & parrallelism. We need to process
# many chunks at once

# sample code:
torch.manual_seed(1337)
batch_size = 4 # amount of independent sequences we processed in parallel
block_size = 8 # max context size

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y

xb, yb = get_batch('train')
print('inputs:')
print(xb.shape)
print(xb)
print('targets:')
print(yb.shape)
print(yb)
print('---')

for b in range(batch_size):
    for t in range(block_size):
        context = xb[b,:t + 1]
        target = yb[b,t]
        print(f"when input is {context.tolist()} the target: {target}")

# we are ready to input into transformers!
# staring with the simplist (bigram language model) idk how to spell it
# read ts https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=6225331

import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx) # batch time channel tensor

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples = 1)
            idx = torch.cat((idx, idx_next), dim = 1)
        return idx

m = BigramLanguageModel(vocab_size)
logits, loss= m(xb, yb)
print(logits.shape)
print(loss)

idx = torchzeros((1, 1), dtype=torch.long)
print(decode(m.generate(, max_new_tokens=100)[0].tolist()))







