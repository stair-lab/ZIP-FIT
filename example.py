from datasets import load_dataset
from zip_fit import ZIPFIT

source_dataset = "/path/to/source_data.jsonl"
target_dataset = "openai/openai_humaneval"


def target_load_dataset_fn(dataset):
    return load_dataset(dataset, split="test")


def target_parse_example_fn(ex):
    return f"Problem description: {ex['prompt']} \nCanonical solution: {ex['canonical_solution']}"


zip_fit_instance = ZIPFIT(
    source_dataset=source_dataset,
    target_dataset=target_dataset,
    target_load_fn=target_load_dataset_fn,
    target_parse_fn=target_parse_example_fn,
    k=100,
    output_file="top_k_sequences.jsonl",
    compression_algorithm="gzip",  # Or 'lz4' (default for ZIPFIT)
)

zip_fit_instance.run()

