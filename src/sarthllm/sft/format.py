# Prompt template, tokenization and loss mask for instruction fine-tuning.
from sarthllm.data.tokenizer import EOT_ID, decode, encode

PREAMBLE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request."
)


def build_prompt(instruction, input_text):
    return (
        f"{PREAMBLE}\n\n"
        f"### Instruction:\n{instruction}\n\n"
        f"### Input:\n{input_text}\n\n"
        f"### Response:\n"
    )


def format_example(instruction, input_text, response):
    return build_prompt(instruction, input_text) + response


def encode_example(instruction, input_text, response, max_length=1024):
    """Returns (input_ids, labels); prompt tokens are masked with -100."""
    prompt_ids = encode(build_prompt(instruction, input_text))
    response_ids = encode(response) + [EOT_ID]
    full = prompt_ids + response_ids
    input_ids = full[:-1]
    # the model at position i predicts full[i + 1]; only response tokens get a label
    labels = [-100] * (len(prompt_ids) - 1) + response_ids
    if len(full) > max_length:
        return None
    return input_ids, labels


def decode_response(input_ids, prompt_len):
    return decode(input_ids[prompt_len:])
