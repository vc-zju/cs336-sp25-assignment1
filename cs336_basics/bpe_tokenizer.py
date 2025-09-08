from typing import Iterable, Iterator

from torch import special


class BPETokenizer:

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.__merges: list[tuple[bytes, bytes]] = merges
        self.__special_tokens: list[str] | None = special_tokens
        self.__tokenid_to_bytes: dict[int, bytes] = vocab
        self.__bytes_to_tokenid: dict[bytes, int] = {}
        for token_id, token_bytes in vocab.items():
            self.__bytes_to_tokenid[token_bytes] = token_id
        new_index: int = len(self.__bytes_to_tokenid) # assume token id is continuous and start from 0
        for special_token in special_tokens:
            special_token_bytes: bytes = special_token.encode("utf-8")
            if special_token_bytes not in self.__bytes_to_tokenid:
                self.__bytes_to_tokenid[special_token_bytes] = new_index
                self.__tokenid_to_bytes[new_index] = special_token_bytes
                new_index += 1

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None) -> "BPETokenizer":
        pass

    def encode(self, text: str) -> list[str]:
        pass

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        pass

    def decode(self, ids: list[int]) -> str:
        all_bytes: bytes = b''
        for id in ids:
            all_bytes += self.__tokenid_to_bytes[id]
        return all_bytes.decode("utf-8", errors="replace")
