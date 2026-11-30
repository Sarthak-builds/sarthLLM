from sarthllm.data.tokenizer import EOT_ID, decode, encode, encode_doc
from sarthllm.train.checkpoint import list_checkpoints, save_checkpoint


def test_tokenizer_roundtrip_and_eot():
    text = "Hello, world! This is SarthLLM."
    assert decode(encode(text)) == text
    assert encode_doc("a document")[-1] == EOT_ID
    assert EOT_ID == 50256


def test_checkpoint_retention_and_atomic_write(tmp_path):
    for step in range(1, 5):
        save_checkpoint({"step": step}, tmp_path, step, keep_last=2)
    names = [path.name for path in list_checkpoints(tmp_path)]
    assert names == ["ckpt_000003.pt", "ckpt_000004.pt"]
    assert not list(tmp_path.glob("*.tmp"))
