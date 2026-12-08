from pathlib import Path
from random import Random

from cs336_basics.tokenizer import Tokenizer

data_dir = Path(__file__).resolve().parent.parent / "data"
sample_path = data_dir / "owt_train_sample_5m.txt"
model_path = data_dir / "owt_sample_tokenizer.pkl"

tokenizer = Tokenizer.from_files(
    model_path,
    special_tokens=["<|endoftext|>"],
)

text = sample_path.read_bytes().decode("utf-8")
documents = text.split("<|endoftext|>")
valid_documents = [part for part in documents if part.strip()]
sample_documents = Random(42).sample(valid_documents, 10)

total_bytes = 0
total_tokens = 0

for document in sample_documents:
    total_bytes += len(document.encode("utf-8"))
    total_tokens += len(tokenizer.encode(document))

print("Sampled documents:", len(sample_documents))
print("Total bytes:", total_bytes)
print("Total tokens:", total_tokens)
print(f"Bytes per token: {total_bytes / total_tokens:.3f}")