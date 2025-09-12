import regex as re
import ast
import os
import time

from typing import Iterable, Iterator

class BPETokenizer:

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.__merges: list[tuple[bytes, bytes]] = merges
        # Pre-compute merged bytes for performance
        self.__merge_lookup: list[tuple[bytes, bytes, bytes]] = [
            (bytes1, bytes2, bytes1 + bytes2) for bytes1, bytes2 in merges
        ]
        self.__special_tokens: list[str] | None = special_tokens
        if self.__special_tokens is not None:
            self.__special_tokens = sorted(self.__special_tokens, reverse=True)
        self.__tokenid_to_bytes: dict[int, bytes] = vocab
        self.__bytes_to_tokenid: dict[bytes, int] = {}
        for token_id, token_bytes in vocab.items():
            self.__bytes_to_tokenid[token_bytes] = token_id
        new_index: int = len(self.__bytes_to_tokenid) # assume token id is continuous and start from 0
        if special_tokens is not None:
            for special_token in special_tokens:
                special_token_bytes: bytes = special_token.encode("utf-8")
                if special_token_bytes not in self.__bytes_to_tokenid:
                    self.__bytes_to_tokenid[special_token_bytes] = new_index
                    self.__tokenid_to_bytes[new_index] = special_token_bytes
                    new_index += 1

    def __encode_pretokenize(self, text: str, special_tokens: list[str] | None) -> list[tuple[bytes]]:
        pretokenized_result: list[tuple[bytes]] = []
        if special_tokens is None:
            special_tokens = []
        special_tokens_stripped_pattern: str = "|".join([re.escape(special_token) for special_token in special_tokens])
        if special_tokens_stripped_pattern: # Handle empty pattern case (no special tokens)
            docs = re.split(f"({special_tokens_stripped_pattern})", text)
        else:
            docs = [text]  # Process entire content as single document

        for doc in docs:
            if doc in special_tokens:
                pretokenized_result.append((doc.encode("utf-8"),))
                continue
            pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
            for match in re.finditer(pattern, doc):
                matched_str: str = match.group()
                encoded_str: bytes = matched_str.encode("utf-8")
                if encoded_str in self.__bytes_to_tokenid:
                    pretokenized_result.append((encoded_str,))
                else:
                    pretokenized_result.append(tuple(bytes([b]) for b in encoded_str))
        return pretokenized_result

    def __merge(self, pretokenized_result: list[tuple[bytes]]) -> list[tuple[bytes]]:
        merged_pretokenized_result: list[tuple[bytes]] = []
        for res in pretokenized_result:
            if len(res) == 1:
                merged_pretokenized_result.append(res)
                continue
            bytes_list: list[bytes] = list(res)
            for (bytes1, bytes2, merged_bytes) in self.__merge_lookup:
                new_bytes_list = []
                i: int = 0
                n: int = len(bytes_list)
                found_merge: bool = False
                while i < n:
                    if i < n - 1 and bytes_list[i] == bytes1 and bytes_list[i + 1] == bytes2:
                        new_bytes_list.append(merged_bytes)
                        i += 2
                        found_merge = True
                    else:
                        new_bytes_list.append(bytes_list[i])
                        i += 1
                # Only update bytes_list if we found a merge
                if found_merge:
                    bytes_list = new_bytes_list
            merged_pretokenized_result.append(tuple(bytes_list))
        return merged_pretokenized_result

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None) -> "BPETokenizer":
        # Parse vocab file
        vocab: dict[int, bytes] = {}
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Split at first space to separate token_id from bytes literal
                parts = line.split(' ', 1)
                if len(parts) != 2:
                    continue
                token_id = int(parts[0])
                bytes_literal = parts[1]
                # Use ast.literal_eval to safely parse the bytes literal
                token_bytes = ast.literal_eval(bytes_literal)
                vocab[token_id] = token_bytes
        
        # Parse merges file  
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Use regex to extract two bytes literals from the line
                # Pattern matches: b'...' b'...'
                pattern = r"(b'(?:[^'\\]|\\.)*')\s+(b'(?:[^'\\]|\\.)*')"
                match = re.match(pattern, line)
                if not match:
                    continue
                bytes1_literal = match.group(1)
                bytes2_literal = match.group(2)
                # Use ast.literal_eval to safely parse the bytes literals
                bytes1 = ast.literal_eval(bytes1_literal)
                bytes2 = ast.literal_eval(bytes2_literal)
                merges.append((bytes1, bytes2))
        
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        pretokenized_result: list[tuple[bytes]] = self.__encode_pretokenize(text, self.__special_tokens)
        merged_pretokenized_result: list[tuple[bytes]] = self.__merge(pretokenized_result)
        token_ids: list[int] = []
        for tuple_bytes in merged_pretokenized_result:
            for token_bytes in tuple_bytes:
                token_ids.append(self.__bytes_to_tokenid[token_bytes])
        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            token_ids = self.encode(text)
            yield from token_ids

    def decode(self, ids: list[int]) -> str:
        all_bytes: bytes = b''
        for id in ids:
            all_bytes += self.__tokenid_to_bytes[id]
        return all_bytes.decode("utf-8", errors="replace")

if __name__ == "__main__":
    dir_path: str = os.path.dirname(os.path.abspath(__file__))
    vocab_filepath: str = os.path.join(dir_path, "../../tinystory_train_vocab.txt")
    merges_filepath: str = os.path.join(dir_path, "../../tinystory_train_merges.txt")
    special_tokens: list[str] = ["<|endoftext|>"]
    tiny_story_tokenizer: BPETokenizer = BPETokenizer.from_files(vocab_filepath, merges_filepath, special_tokens)
    vocab_filepath: str = os.path.join(dir_path, "../../openwrt_vocab.txt")
    merges_filepath: str = os.path.join(dir_path, "../../openwrt_merges.txt")
    special_tokens: list[str] = ["<|endoftext|>"]
    openwrt_tokenizer: BPETokenizer = BPETokenizer.from_files(vocab_filepath, merges_filepath, special_tokens)
    tiny_story_bytes_num: int = 0
    tiny_story_tokenizer_tiny_story_token_num: int = 0
    tiny_story_tokenizer_openwrt_token_num: int = 0
    openwrt_bytes_num: int = 0
    openwrt_tokenizer_openwrt_token_num: int = 0
    openwrt_tokenizer_tiny_story_token_num: int = 0
    start_time: float = time.time()
    with open(os.path.join(dir_path, "../../data/tinystory_sample.txt"), "r") as f:
        for line in f:
            tiny_story_bytes_num += len(line.encode("utf-8"))
            encoded_text: list[int] = tiny_story_tokenizer.encode(line)
            tiny_story_tokenizer_tiny_story_token_num += len(encoded_text)
            encoded_text: list[int] = openwrt_tokenizer.encode(line)
            openwrt_tokenizer_tiny_story_token_num += len(encoded_text)
    with open(os.path.join(dir_path, "../../data/owt_sample.txt"), "r") as f:
        for line in f:
            openwrt_bytes_num += len(line.encode("utf-8"))
            encoded_text: list[int] = openwrt_tokenizer.encode(line)
            openwrt_tokenizer_openwrt_token_num += len(encoded_text)
            encoded_text: list[int] = tiny_story_tokenizer.encode(line)
            tiny_story_tokenizer_openwrt_token_num += len(encoded_text)
    end_time: float = time.time()
    print("total bytes: ", tiny_story_bytes_num + openwrt_bytes_num)
    print("total time: ", end_time - start_time)
    print(f"Bytes per second: {(tiny_story_bytes_num + openwrt_bytes_num) / (end_time - start_time)}")
    tiny_story_tokenizer_overall_compression_ratio: float = (tiny_story_bytes_num + openwrt_bytes_num) / (tiny_story_tokenizer_tiny_story_token_num + tiny_story_tokenizer_openwrt_token_num) 
    openwrt_tokenizer_overall_compression_ratio: float = (openwrt_bytes_num + tiny_story_bytes_num) / (openwrt_tokenizer_openwrt_token_num + openwrt_tokenizer_tiny_story_token_num)
    tiny_story_tokenizer_openwrt_compression_ratio: float =  openwrt_bytes_num / tiny_story_tokenizer_openwrt_token_num
    openwrt_tokenizer_tiny_story_compression_ratio: float =  tiny_story_bytes_num / openwrt_tokenizer_tiny_story_token_num
    tiny_story_tokenizer_tiny_story_compression_ratio: float =  tiny_story_bytes_num / tiny_story_tokenizer_tiny_story_token_num
    openwrt_tokenizer_openwrt_compression_ratio: float =  openwrt_bytes_num / openwrt_tokenizer_openwrt_token_num
    print(f"TinyStory tokenizer overall compression ratio: {tiny_story_tokenizer_overall_compression_ratio}")
    print(f"OpenWrt tokenizer overall compression ratio: {openwrt_tokenizer_overall_compression_ratio}")
    print(f"TinyStory tokenizer openwrt compression ratio: {tiny_story_tokenizer_openwrt_compression_ratio}")
    print(f"OpenWrt tokenizer tiny story compression ratio: {openwrt_tokenizer_tiny_story_compression_ratio}")
    print(f"TinyStory tokenizer tiny story compression ratio: {tiny_story_tokenizer_tiny_story_compression_ratio}")
    print(f"OpenWrt tokenizer openwrt compression ratio: {openwrt_tokenizer_openwrt_compression_ratio}")