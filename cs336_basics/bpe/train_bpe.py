import multiprocessing
import os
import time
from collections import defaultdict
from typing import BinaryIO

import regex as re

BASE_LENGTH: int = 256


def get_initial_vocabulay_dict(special_tokens: list[str]) -> dict[int, bytes]:
    vocabulay_dict: dict[int, bytes] = defaultdict(bytes)
    for i in range(BASE_LENGTH):
        vocabulay_dict[i] = bytes([i])
    for i, special_token in enumerate(special_tokens):
        vocabulay_dict[i + BASE_LENGTH] = special_token.encode("utf-8")
    return vocabulay_dict


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(
        split_special_token, bytes
    ), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pretokenize(special_tokens: list[str], chunk: str) -> dict[tuple[bytes], int]:
    pretokenized_result: dict[tuple[bytes], int] = defaultdict(int)

    # strip out special tokens
    special_tokens_stripped_pattern: str = "|".join(
        [re.escape(special_token) for special_token in special_tokens]
    )
    if special_tokens_stripped_pattern:  # Handle empty pattern case (no special tokens)
        docs = re.split(special_tokens_stripped_pattern, chunk)
    else:
        docs = [chunk]  # Process entire content as single document
    # construct results
    for doc in docs:
        pattern = re.compile(
            r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        )
        for match in re.finditer(pattern, doc):
            matched_str: str = match.group()
            pretokenized_result[
                tuple(bytes([b]) for b in matched_str.encode("utf-8"))
            ] += 1
    return pretokenized_result


def worker(special_tokens: list[str], chunk: str, queue: multiprocessing.Queue):
    pretokenized_result: dict[tuple[bytes], int] = pretokenize(special_tokens, chunk)
    queue.put(pretokenized_result)


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    # init vocabulary dict & merges
    vocabulary_dict: dict[int, bytes] = get_initial_vocabulay_dict(special_tokens)
    merges: list[tuple[bytes, bytes]] = []

    # read file to chunks
    chunks: list[str] = []
    num_processes: int = 8
    with open(input_path, "rb") as file:
        boundaries: list[int] = find_chunk_boundaries(
            file, num_processes, b"<|endoftext|>"
        )
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            file.seek(start)
            chunk = file.read(end - start).decode("utf-8", errors="ignore")
            chunks.append(chunk)

    # multiprocess pretokenize
    processes: list[multiprocessing.Process] = []
    queue: multiprocessing.Queue = multiprocessing.Queue()
    for chunk in chunks:
        p: multiprocessing.Process = multiprocessing.Process(
            target=worker, args=(special_tokens, chunk, queue)
        )
        processes.append(p)
        p.start()
    pretokenized_results: list[dict[tuple[bytes], int]] = []
    for _ in range(len(processes)):
        pretokenized_results.append(queue.get())
    for p in processes:
        p.join()

    # main process merge the pretokenize result
    pretokenized_result: dict[tuple[bytes], int] = defaultdict(int)
    for current_result in pretokenized_results:
        for k, v in current_result.items():
            pretokenized_result[k] += v

    # convert pretokenized result to count pair
    counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
    indices: dict[tuple[bytes, bytes], set] = defaultdict(set)
    for bytes_tuple, freq in pretokenized_result.items():
        for bytes1, bytes2 in zip(bytes_tuple, bytes_tuple[1:]):
            counts[(bytes1, bytes2)] += freq
            indices[(bytes1, bytes2)].add(bytes_tuple)

    # get vocab and merge
    new_index_base: int = BASE_LENGTH + len(special_tokens)
    loops: int = vocab_size - new_index_base
    for i in range(loops):
        # find the most common pair
        pair: tuple[bytes, bytes] = max(counts, key=lambda x: (counts[x], x[0], x[1]))
        counts.pop(pair)
        bytes1, bytes2 = pair
        merged_bytes: bytes = bytes1 + bytes2

        # update result
        new_index: int = new_index_base + i
        merges.append((bytes1, bytes2))
        vocabulary_dict[new_index] = bytes1 + bytes2

        # Update counts & slices
        bytes_tuple_list: list[tuple[bytes]] = list(
            indices[pair]
        )  # copy to avoid indice change affect
        indices.pop(pair)
        for bytes_tuple in bytes_tuple_list:
            freq: int = pretokenized_result[bytes_tuple]
            new_bytes_list: list[bytes] = []
            j = 0
            merged_pos: int = 0
            merged_pos_list: list[int] = []
            while j < len(bytes_tuple):
                if j < len(bytes_tuple) - 1:
                    indices[(bytes_tuple[j], bytes_tuple[j + 1])].discard(bytes_tuple)
                # If we can merge the current and next byte, do so
                if (
                    j < len(bytes_tuple) - 1
                    and bytes_tuple[j] == bytes1
                    and bytes_tuple[j + 1] == bytes2
                ):
                    new_bytes_list.append(bytes1 + bytes2)
                    merged_pos_list.append(merged_pos)
                    if j >= 1:
                        counts[(bytes_tuple[j - 1], bytes1)] -= freq
                    j += 2  # Skip the next byte since we merged it
                    if j < len(bytes_tuple):
                        # make sure not substract twice
                        if not (
                            j < len(bytes_tuple) - 1
                            and bytes_tuple[j] == bytes1
                            and bytes_tuple[j + 1] == bytes2
                        ):
                            counts[(bytes2, bytes_tuple[j])] -= freq
                        indices[(bytes2, bytes_tuple[j])].discard(bytes_tuple)
                else:
                    new_bytes_list.append(bytes_tuple[j])
                    j += 1
                merged_pos += 1
            new_bytes_tuple: tuple[bytes] = tuple(new_bytes_list)
            for merged_pos in merged_pos_list:
                if merged_pos > 0:
                    if (
                        merged_pos - 1 not in merged_pos_list
                    ):  # avoid (merged_bytes, merged_bytes) count twice
                        counts[(new_bytes_tuple[merged_pos - 1], merged_bytes)] += freq
                if merged_pos + 1 < len(new_bytes_tuple):
                    counts[(merged_bytes, new_bytes_tuple[merged_pos + 1])] += freq

            j = 0
            while j < len(new_bytes_tuple) - 1:
                indices[(new_bytes_tuple[j], new_bytes_tuple[j + 1])].add(
                    new_bytes_tuple
                )
                j += 1

            pretokenized_result.pop(bytes_tuple)
            pretokenized_result[new_bytes_tuple] = freq

    return (vocabulary_dict, merges)


if __name__ == "__main__":
    current_dir: str = os.path.dirname(os.path.abspath(__file__))
    start_time: float = time.time()
    vocab, merges = train_bpe(
        input_path=os.path.join(current_dir, "../data", "TinyStoriesV2-GPT4-train.txt"),
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
    )
    end_time: float = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    # save to disk
    with open("vocab.txt", "w") as f:
        for k, v in vocab.items():
            f.write(f"{k} {v}\n")
    with open("merges.txt", "w") as f:
        for merge in merges:
            f.write(f"{merge[0]} {merge[1]}\n")
