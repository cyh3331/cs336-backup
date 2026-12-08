import pickle
from pathlib import Path

from cs336_basics.tokenizer import train_bpe

data_dir = Path(__file__).resolve().parent.parent / "data"
input_path = data_dir / "owt_train_sample_5m.txt"
output_path = data_dir / "owt_sample_tokenizer.pkl"

print("Training on:", input_path.name, flush=True)
vocab, merges = train_bpe(
    input_path=input_path,
    vocab_size=32_000,
    special_tokens=["<|endoftext|>"],
)

with output_path.open("wb") as file:
    pickle.dump((vocab, merges), file)

longest = max(vocab.values(), key=len)
print("Vocabulary size:", len(vocab))
print("Longest token:", repr(longest))
print("Length in bytes:", len(longest))
print("Saved:", output_path.name)