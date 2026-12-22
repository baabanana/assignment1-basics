import cs336_basics.pretokenization as pretokenization
import logging

if __name__ == "__main__":
    logging.basicConfig(    
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    pretokenization.train_bpe(
        input_path="/Users/lipuze/School/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt",
        vocab_size=10000,
        special_tokens=["<|endoftext|>"],
        num_processes=4,
    )