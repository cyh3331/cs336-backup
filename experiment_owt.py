from pathlib import Path
from random import Random
from time import perf_counter
import numpy as np
from cs336_basics.tokenizer import Tokenizer

data_dir = Path(__file__).resolve().parent.parent / "data"
sample_path = data_dir / "owt_train_sample_5m.txt"
special_tokens=["<|endoftext|>"]

owt_tokenizer = Tokenizer.from_files(
    data_dir / "owt_sample_tokenizer.pkl",
    special_tokens=special_tokens,
)
tiny_tokenizer = Tokenizer.from_files(
    data_dir / "tinystories_tokenizer.pkl",
    special_tokens=special_tokens,
)


text = sample_path.read_bytes().decode("utf-8")
documents = text.split("<|endoftext|>")
valid_documents = [part for part in documents if part.strip()]
sample_documents = Random(42).sample(valid_documents, 10)

total_bytes = 0
owt_tokens = 0
tiny_tokens = 0

for document in sample_documents:
    total_bytes += len(document.encode("utf-8"))
    owt_tokens += len(owt_tokenizer.encode(document))
    tiny_tokens += len(tiny_tokenizer.encode(document))

print("Documents:", len(sample_documents))
print("Total bytes:", total_bytes)
print("OpenWebText tokens:", owt_tokens)
print("TinyStories tokens:", tiny_tokens)
print(f"OpenWebText bytes/token: {total_bytes / owt_tokens:.3f}")
print(f"TinyStories bytes/token: {total_bytes / tiny_tokens:.3f}")


ids = owt_tokenizer.encode(text)
num=np.asarray(ids, dtype=np.uint16)
output_path = data_dir / "owt_sample_ids.bin"
num.tofile(output_path)

loaded = np.fromfile(output_path, dtype=np.uint16)
print("读回内容一致:", np.array_equal(num, loaded))
print("文件字节数:", output_path.stat().st_size)
print("预期字节数:", len(ids) * 2)



