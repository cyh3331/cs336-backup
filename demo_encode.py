import pickle
from pathlib import Path

from cs336_basics.tokenizer import _merge
from cs336_basics.tokenizer import PAT

data_dir = Path(__file__).resolve().parent.parent / "data"
with (data_dir / "tinystories_tokenizer.pkl").open("rb") as file:
    vocab, merges = pickle.load(file)

text ="the cat ate"
pieces=[]
for match in  PAT.finditer(text):
    pieces.append(match.group())
print("pieces:", pieces)
token_to_id={}
for token_id,token_byte in vocab.items():
    token_to_id[token_byte]=token_id
ids = []
for piece in pieces:
    tokens = tuple(bytes([byte]) for byte in piece.encode("utf-8"))

    while True:
        adjacent_pairs = list(zip(tokens, tokens[1:]))
        selected = None

        for pair in merges:
            if pair in adjacent_pairs:
                selected = pair
                break

        if selected is None:
            break

        merged_token = selected[0] + selected[1]
        tokens = _merge(tokens, selected, merged_token)

    print(repr(piece), "->", tokens)
    for token in tokens:
        ids.append(token_to_id[token])

print("IDs:", ids)
id2=[]
for id in ids:
    id2.append(vocab[id])
print("id2:", id2)
joined_bytes = b"".join(id2)
print("joined_bytes:", joined_bytes)
text_bytes = joined_bytes.decode("utf-8")
print("text_bytes:", text_bytes)
print("is equal", text_bytes == text)