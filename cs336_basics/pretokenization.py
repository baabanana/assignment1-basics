import os
from typing import BinaryIO, Iterator
import regex as re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from sortedcontainers import SortedSet
from collections import defaultdict
import logging
import sys

logger = logging.getLogger(__name__)


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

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



def split_to_token(chunk:str, special_tokens: list[str]) -> Counter:

    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    special_pattern ="|".join(re.escape(t) for t in special_tokens)
    docs = re.split(special_pattern, chunk)

    c = Counter()
    for doc in docs:
        c.update(re.findall(PAT, doc))

    return c

def split_and_merge(c: Counter, target_new_tokens: int) -> tuple[list[bytes], list[tuple[bytes, bytes]]]:
    # a dict to store the pair and the word contains it.
    pair_words = defaultdict(set)
    #  a set for store each pair with the number, to find the largest set in a fast speed
    pair_counts_s = SortedSet()
    pair_counts = {}

    word_seqs = {}

    merges = []
    new_vocabs = []


    for word, word_count in c.items():
        #init word seq
        word_seq = tuple(bytes([b]) for b in word.encode("utf-8"))
        word_seqs[word] = word_seq
        word_pairs = get_pairs_from_seq(word_seq)

    
        for pair in word_pairs:
            pair_words[pair].add(word)

            if pair in pair_counts:
                prev_count = pair_counts[pair]
                new_count = prev_count + word_count
                pair_counts[pair] = new_count
                pair_counts_s.discard((prev_count, pair))
                pair_counts_s.add((new_count, pair))
            else:
                pair_counts_s.add((word_count, pair))
                pair_counts[pair]=word_count

    logger.debug("pair_words", pair_words)
    logger.debug("pair_counts_s", pair_counts_s)
    logger.debug("pair_counts", pair_counts)
    logger.debug("word_seqs", word_seqs)
    logger.debug("merges", merges)

    for new_token_i in range(target_new_tokens):
        # get most frequent pair
        _, max_pair = pair_counts_s[-1]
        merges.append(max_pair)
        new_vocabs.append(b''.join(max_pair))

        logger.debug(f"Merge {new_token_i}: {max_pair} with count {pair_counts[max_pair]}")

        # delete related word count
        for word in pair_words[max_pair]:
            word_count = c[word]
            word_pairs = get_pairs_from_seq(word_seqs[word])
            for pair in word_pairs:
                prev_count = pair_counts[pair]
                new_count = prev_count - word_count
                pair_counts[pair] = new_count
                pair_counts_s.discard((prev_count, pair))
                if new_count > 0:
                    pair_counts_s.add((new_count, pair))

            # update using new pair
            new_seq =  new_word_seq(word_seqs[word], max_pair)
            logger.debug(f"Update word {word} from {word_seqs[word]} to {new_seq}")
            word_seqs[word] = new_seq
            new_word_pairs = get_pairs_from_seq(new_seq)
            logger.debug(f"New pairs for word {word}: {list(new_word_pairs)}")

            for pair in new_word_pairs:
                pair_words[pair].add(word)

                if pair in pair_counts:
                    prev_count = pair_counts[pair]
                    new_count = prev_count + word_count
                    pair_counts[pair] = new_count
                    pair_counts_s.discard((prev_count, pair))
                    if new_count > 0:
                        pair_counts_s.add((new_count, pair))
                else:
                    
                    pair_counts_s.add((word_count, pair))
                    pair_counts[pair]=word_count

    return new_vocabs, merges

def get_pairs_from_seq(word_seq: tuple[bytes,...]) -> list[tuple[bytes, bytes]]:
    return list(zip(word_seq, word_seq[1:]))

def new_word_seq(word_seq: tuple[bytes,...], pair: tuple[bytes, bytes]) -> tuple[bytes]:
    out = []
    i = 0
    n = len(word_seq)
    while i < n:
        if word_seq[i:i+2] == pair:
            #match
            out.append(b''.join(pair))
            i += 2
        else:
            out.append(word_seq[i])
            i += 1
    return tuple(out)

## Usage

def train_bpe(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        num_processes: int = 4,
)-> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        pool = ProcessPoolExecutor(max_workers=num_processes)
        futures=[]
        # by sending each start/end pair to a set of processes.
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # Run pre-tokenization on your chunk and store the counts for each pre-token
            futures.append(pool.submit(split_to_token, chunk, special_tokens))

        total = sum((fu.result() for fu in futures), Counter())
        pool.shutdown()

    target_new_tokens = vocab_size - len(special_tokens) - 256

    new_vocabs, merges = split_and_merge(total, target_new_tokens)


    vocabs = {}
    for t in special_tokens:
        vocabs[len(vocabs)] = bytes(t, "utf-8")
    for i in range(256):
        vocabs[len(vocabs)] = bytes([i])
    for vocab in new_vocabs:
        vocabs[len(vocabs)] = vocab

    logger.debug("Final vocabs", vocabs)

    return vocabs, merges

def main():
    
    demo_text = "u don't have to be scared of the loud dog, I'll protect you. The mole felt so safe with the little girl. She was very kind and the mole soon came to trust her. He leaned against her and she kept him safe. The mole had found his best friend. <|endoftext|> "
    demo_text_2 = "low low lowest biggest biggest newest<|endoftext|>"
    chunk = split_to_token(demo_text_2, ["<|endoftext|>"])
    logger.debug(chunk)

    demo_word="abcabc"
    word_seq = tuple(bytes([b]) for b in demo_word.encode("utf-8"))
    logger.debug(word_seq)
    logger.debug(list(get_pairs_from_seq(word_seq)))

    new_seq = new_word_seq(word_seq, (b'a', b'b'))
    logger.debug(new_seq)

    logger.debug(new_word_seq(word_seq, (b'x', b'y')))

    
    # logger.debug(split_and_merge(chunk, 10))

    

if __name__ == "__main__":
    logging.basicConfig(    
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()