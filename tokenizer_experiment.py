import random
from pathlib import Path
from cs336_basics import *
from cs336_basics.tokenizer import Tokenizer
from random import Random

starter_dir=Path(__file__).resolve().parent
sample_path = starter_dir / "tests" / "fixtures" / "tinystories_sample_5M.txt"
model_path = starter_dir.parent / "data" / "tinystories_tokenizer.pkl"
tokenizer = Tokenizer.from_files(
    model_path,
    special_tokens=["<|endoftext|>"],
)
text=sample_path.read_bytes().decode("utf-8")
documents=text.split("<|endoftext|>")
document=[part for part in documents if part.strip()]
sample_documents=Random(1).sample(document, 10)
total_bytes=0
total_tokens=0
for document in sample_documents:
    total_bytes+=len(document.encode("utf-8"))
    total_tokens+=len(tokenizer.encode(document))
byte_per_token=total_bytes/total_tokens
print(f"Total bytes: {total_bytes}")
print(f"Total tokens: {total_tokens}")
print(f"Bytes per token: {byte_per_token}")