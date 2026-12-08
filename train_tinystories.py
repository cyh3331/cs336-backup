from pathlib import Path
import pickle
from time import perf_counter
import psutil


from cs336_basics.tokenizer import train_bpe
pdr=Path(__file__).resolve().parent
sumpath = pdr.parent / "data" / "TinyStoriesV2-GPT4-train.txt"
start=perf_counter()
vocab,merges=train_bpe(sumpath,10000,["<|endoftext|>"])
print(perf_counter()-start)
print("peak memory (MiB):", psutil.Process().memory_info().peak_wset / 1024**2)
longest = max(vocab.values(), key=len)
print(repr(longest))
print(len(longest))

print("vocab size:", len(vocab))
print("merges size:", len(merges))
output_path = pdr.parent / "data" / "tinystories_tokenizer.pkl"

with output_path.open("wb") as file:
    pickle.dump((vocab, merges), file)

with output_path.open("rb") as file:
    loaded_vocab, loaded_merges = pickle.load(file)

print("saved:", output_path.name)
print("round trip OK:", (loaded_vocab, loaded_merges) == (vocab, merges))

