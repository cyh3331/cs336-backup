from collections import Counter, defaultdict
from collections.abc import Iterator
from mmap import ACCESS_READ, mmap
from os import PathLike, fstat
import pickle
import regex



BYTE_TOKENS = tuple(bytes([value]) for value in range(256))
PAT = regex.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")


def _decode_document(data: bytes) -> str:
    # Use the same newline convention as Python's default text reader.
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _documents(input_path: str | PathLike[str], special_tokens: list[bytes]) -> Iterator[str]:
    with open(input_path, "rb") as file:
        if not special_tokens:
            yield _decode_document(file.read())
            return
        if fstat(file.fileno()).st_size == 0:
            return

        delimiters = sorted(special_tokens, key=len, reverse=True)
        separator = regex.compile(b"|".join(regex.escape(token) for token in delimiters))
        with mmap(file.fileno(), 0, access=ACCESS_READ) as data:
            start = 0
            for match in separator.finditer(data):
                yield _decode_document(data[start : match.start()])
                start = match.end()
            yield _decode_document(data[start:])


def _merge(tokens: tuple[bytes, ...], target: tuple[bytes, bytes], merged: bytes) -> tuple[bytes, ...]:
    result = []
    index = 0
    while index < len(tokens):
        if index + 1 < len(tokens) and (tokens[index], tokens[index + 1]) == target:
            result.append(merged)
            index += 2
        else:
            result.append(tokens[index])
            index += 1
    return tuple(result)


def train_bpe(
    input_path: str | PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE vocabulary and return the ordered merge rules."""
    specials = [token.encode("utf-8") for token in dict.fromkeys(special_tokens)]
    if b"" in specials:
        raise ValueError("Special tokens must be nonempty.")
    initial_tokens = dict.fromkeys((*BYTE_TOKENS, *specials))
    vocab = dict(enumerate(initial_tokens))
    if vocab_size < len(vocab):
        raise ValueError("Vocabulary size must fit the base bytes and special tokens.")
    merges = []
    if vocab_size == len(vocab):
        return vocab, merges

    pretoken_counts = Counter()
    for document in _documents(input_path, specials):
        pretoken_counts.update(match.group() for match in PAT.finditer(document))

    words = [tuple(BYTE_TOKENS[value] for value in piece.encode("utf-8")) for piece in pretoken_counts]
    frequencies = list(pretoken_counts.values())

    pair_counts = Counter()
    words_by_pair = defaultdict(set)
    for word_id, tokens in enumerate(words):
        for pair, occurrences in Counter(zip(tokens, tokens[1:])).items():
            pair_counts[pair] += occurrences * frequencies[word_id]
            words_by_pair[pair].add(word_id)

    while len(vocab) < vocab_size and pair_counts:
        target = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        merged = target[0] + target[1]
        vocab[len(vocab)] = merged
        merges.append(target)

        # Only fragments containing the selected pair need new counts.
        for word_id in tuple(words_by_pair[target]):
            old_tokens = words[word_id]
            frequency = frequencies[word_id]
            for pair, occurrences in Counter(zip(old_tokens, old_tokens[1:])).items():
                pair_counts[pair] -= occurrences * frequency
                words_by_pair[pair].remove(word_id)
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
                    del words_by_pair[pair]

            new_tokens = _merge(old_tokens, target, merged)
            words[word_id] = new_tokens
            for pair, occurrences in Counter(zip(new_tokens, new_tokens[1:])).items():
                pair_counts[pair] += occurrences * frequency
                words_by_pair[pair].add(word_id)

    return vocab, merges
class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab.copy()
        self.merges = list(merges)
        self.token_to_id={
            token_byte:token_id
            for token_id, token_byte in vocab.items()
        }
        self.merge_rank={}
        for rank,pair in enumerate(self.merges):
            self.merge_rank.setdefault(pair,rank)
        self.special_ids = {}
        next_id = max(self.vocab, default=-1) + 1
        for special in special_tokens or []:
            if not special:
                raise ValueError("Special tokens must be nonempty.")
            token_bytes=special.encode("utf-8")
            if token_bytes not in self.token_to_id:
                self.vocab[next_id] = token_bytes
                self.token_to_id[token_bytes]=next_id
                next_id+=1
            self.special_ids[special] = self.token_to_id[token_bytes]
        specials = sorted(self.special_ids, key=len, reverse=True)
        self.special_pattern = (
            regex.compile("|".join(regex.escape(token) for token in specials))
            if specials else None
        )
        self.lookahead = max(3, max(map(len, specials), default=0) + 1)
    @classmethod
    def from_files(cls,vocabfilepath,mergefilepath=None,special_tokens=None):
        with open(vocabfilepath,"rb") as f:
            if mergefilepath is None:
                vocab, merges = pickle.load(f)
            else : vocab=pickle.load(f)
        if mergefilepath is not None:
            with open(mergefilepath,"rb") as f:
                merges = pickle.load(f)
        return cls(vocab, merges, special_tokens=special_tokens)

    def _pieces(self, text):
        start = 0
        if self.special_pattern is not None:
            for special in self.special_pattern.finditer(text):
                for match in PAT.finditer(text,start,special.start()):
                    yield match.group(),match.end(),False
                yield special.group(),special.end(),True
                start = special.end()

        for match in PAT.finditer(text,start):
            yield match.group(),match.end(),False

    def _encode_piece(self, piece, is_special):
        if is_special:
            yield self.special_ids[piece]
            return
        tokens = tuple(BYTE_TOKENS[byte] for byte in piece.encode("utf-8"))
        while True:
            pairs=(pair for pair in zip(tokens, tokens[1:]) if pair in self.merge_rank)
            selected = min(pairs, key=self.merge_rank.__getitem__, default=None)
            if selected is None :
               break
            tokens = _merge(tokens, selected, selected[0] + selected[1])
        for token in tokens:
            yield self.token_to_id[token]

    def encode(self, text: str) -> list[int]:
        ids = []

        for piece, _, is_special in self._pieces(text):
            ids.extend(self._encode_piece(piece, is_special))

        return ids

    def encode_iterable(self, iterable):
        buffer=""
        for chunk in iterable:
            buffer+=chunk
            save_end=len(buffer)-self.lookahead
            consumed=0
            for piece, end, is_special in self._pieces(buffer):
                if end>save_end :
                    break
                yield from self._encode_piece(piece, is_special)
                consumed = end
            buffer=buffer[consumed:]
        for piece, _, is_special in self._pieces(buffer):
            yield from self._encode_piece(piece, is_special)

    def decode(self, ids: list[int]) -> str:
        byte_tokens = [self.vocab[token_id] for token_id in ids]
        return b"".join(byte_tokens).decode("utf-8", errors="replace")

