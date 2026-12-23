import os
from typing import BinaryIO, Iterable, Iterator
from numpy import strings
import regex as re
import copy
import logging
import json
from sortedcontainers import SortedSet

from torch import chunk


class Tokenizer:
    token_to_id: dict[bytes, int]
    id_to_token: dict[int, bytes]
    merges_rank: dict[tuple[bytes, bytes], int]
    special_tokens: list[str]
    def __init__(self, id_to_token: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens:list[str]|None):
        self.id_to_token = copy.deepcopy(id_to_token)
        self.special_tokens = copy.deepcopy(special_tokens) if special_tokens is not None else []
        self.token_to_id = generate_token_to_id(self.id_to_token)
        self.merges_rank = {merge: i for i, merge in enumerate(merges)}

        return

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens=None):
        """
        Class method that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the 
        same format that your BPE training code output) and (optionally) a list of special tokens. 
        This method should accept the following additional parameters:
        vocab_filepath: str  
        merges_filepath: str  
        special_tokens: list[str] | None = None  
        """
        vocab = {}
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            for line in f:
                token, token_id = line.strip().split()
                vocab[token.encode("utf-8")] = int(token_id)

        merges = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                pair_1, pair_2 = tuple(line.strip().split())
                merges.append((pair_1.encode("utf-8"), pair_2.encode("utf-8")))

        logging.debug(f"Merges: {merges[:10]}")

        return cls(id_to_token=vocab, merges=merges, special_tokens=special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        Encode a string into a sequence of token IDs. This method should accept the following additional parameters:
        text: str  
        Returns: list[int]  
        """
    
        split_words = self.split(text)
        tokens = []
        for word in split_words:
            encoded_tokens = self.encode_per_token(word)
            tokens.extend(encoded_tokens)

        return tokens
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is 
        required for memory-efficient tokenization of large files that we cannot directly load into 
        memory.
        """
        for text in iterable:
            for token_id in self.encode(text):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        """
        Decode a sequence of token IDs into text.
        """
        chunks = []
        for token_id in ids:
            if token_id not in self.token_to_id.values():
                raise ValueError(f"Token ID {token_id} not found in vocabulary.")
            chunks.append(self.id_to_token[token_id])

        return b"".join(chunks).decode("utf-8", errors="replace")

    def split(self, text: str) -> list[str]:
        """
        Split a string into a list of tokens. This method should accept the following additional parameters:
        text: str  
        Returns: list[str]  
        """

        if self.special_tokens: # deal no special tokens

            specials = sorted(self.special_tokens, key=len, reverse=True) # should match the longest first

            special_pattern ="("+"|".join(re.escape(t) for t in specials)+")"
            logging.debug(f"Special pattern: {special_pattern}")
            special_segment_tokens = re.split(special_pattern, text)
        else:
            special_segment_tokens = [text]

        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        tokens = []
        for segment in special_segment_tokens:
            if segment in self.special_tokens:
                tokens.append(segment)
            else:
                tokens.extend(s for s in re.findall(PAT, segment))

        logging.debug(f"Tokens: {tokens}")
        return tokens

    def encode_per_token(self, token: str) -> list[int]:
        """
        Encode a single token into a sequence of token IDs. This method should accept the following additional parameters:
        token:  str  
        Returns: list[int]  
        """

        if token in self.special_tokens:
            return [self.token_to_id[token.encode("utf-8")]]
        else:
            return self.word_match_merge(token)

    def word_match_merge(self, word: str) -> list[int]:
        # word_seq = [b for b in word.encode("utf-8")]
        # logging.debug(f"{type(word_seq[0])} Initial word sequence: {word_seq}")
        logging.debug(word)
        word_seq = [bytes([b]) for b in word.encode("utf-8")] # the bytes is a int, or many int. 
        logging.debug(f"{type(word_seq[0])} Initial word sequence: {word_seq}")

        while True:
            if len(word_seq) < 2:
                break
            small_index, small_pair  = self.find_smallest_pair(word_seq)[0]
            if small_index == len(self.merges_rank):
                break
            logging.debug(f"Smallest pair: {small_pair}")
            word_seq = new_word_seq(word_seq, small_pair)
            logging.debug(f"Word sequence after merge: {word_seq}")


        # get tokens 
        encoded_tokens = []
        for token in word_seq:
            # logging.debug(type(token), token, repr(token))
            if token in self.token_to_id:
                encoded_tokens.append(self.token_to_id[token])
            else:
                raise ValueError(f"Token {token} not found in vocabulary.")

        return encoded_tokens

    def find_smallest_pair(self, word_seq: list[bytes]) -> SortedSet:
        """
        Find the smallest pair in the word sequence based on the order of merges.
        """

        word_pairs = list(zip(word_seq, word_seq[1:]))
        logging.debug(f"Word pairs: {word_pairs}")

        pair_indexs = SortedSet()
        for word_pair in word_pairs:
            if word_pair in self.merges_rank:
                rank = self.merges_rank[word_pair]
            else:
                rank = len(self.merges_rank)  # If the pair is not in merges, assign it a biggest rank
            
            pair_indexs.add((rank, word_pair))

        return pair_indexs



def generate_id_to_token(token_to_id: dict[bytes, int])-> dict[int, bytes]:
        """
        Generate the id_to_token mapping from the token_to_id mapping.
        """
        return {v: k for k, v in token_to_id.items()}

def generate_token_to_id(id_to_token: dict[int, bytes])-> dict[bytes, int]:
        """
        Generate the token_to_id mapping from the id_to_token mapping.
        """
        return {v: k for k, v in id_to_token.items()}
        
    
def new_word_seq(word_seq: list[bytes], pair: tuple[bytes, bytes]) -> list[bytes]:
    out = []
    i = 0
    n = len(word_seq)
    while i < n:
        if tuple(word_seq[i:i+2]) == pair:
            #match
            out.append(b''.join(pair))
            i += 2
        else:
            out.append(word_seq[i])
            i += 1
    return out
            
            
def main():
    token_to_id = {
            b" ": 0, b"a": 1, b"c": 2, b"e": 3, b"h": 4, b"t": 5,
            b"he": 6, b"the": 7, b" the": 8, b"at": 9, b" c": 10, b" cat": 11,
            b"<|end|>": 12, b"<|endoftext|>": 13
        }

    id_to_token = generate_id_to_token(token_to_id)
    merges = [
            (b"h", b"e"),
            (b"t", b"he"),
            (b" ", b"the"),
            (b"a", b"t"),
            (b" ", b"c"),
            (b" c", b"at"),
        ]

    t= Tokenizer(
        id_to_token=id_to_token,
        merges=merges,
        special_tokens=["<|endoftext|>"],)

    demo_text = "the cat at thec t <|endoftext|>"

    print(t.split(demo_text))

    print(t.word_match_merge("the"))
    # print(t.word_match_merge("原神启动"))

    print(t.encode(demo_text))

    tokens = []
    for token_id in t.encode_iterable(fake_file()):
        print(token_id)
        tokens.append(token_id)

    print(t.decode(tokens))

    



def fake_file():
    read = []
    for line in ["the cat", " the"]:
        read.append(line)
        yield line


if __name__ == "__main__":
    logging.basicConfig(    
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()

