"""English BPE tokenizer trained only on the training split."""
from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


class TextTokenizer:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._t = tokenizer

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 8000) -> TextTokenizer:
        t = Tokenizer(models.BPE(unk_token="<unk>"))
        t.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
        t.pre_tokenizer = pre_tokenizers.ByteLevel()
        t.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        t.train_from_iterator(texts, trainer)
        return cls(t)

    @classmethod
    def load(cls, path: Path) -> TextTokenizer:
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: Path) -> None:
        self._t.save(str(path))

    def encode(self, text: str) -> list[int]:
        return self._t.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._t.decode(ids).strip()

    @property
    def size(self) -> int:
        return self._t.get_vocab_size()
