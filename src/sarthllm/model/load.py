import torch
from huggingface_hub import hf_hub_download

from sarthllm.model.config import cfg
from sarthllm.model.llm import SarthLLM


def build_from_checkpoint(checkpoint, device):
    """Builds the model from the config stored in the checkpoint (SFT best.pt has one, pretrain
    best.pt does not); falls back to the default config."""
    model = SarthLLM(checkpoint.get("model_cfg") or cfg)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def load_checkpoint_file(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    print(f"loaded {path} from step {checkpoint.get('step')}")
    return build_from_checkpoint(checkpoint, device)


def load_model(repo_id, device, filename="best.pt"):
    weights_path = hf_hub_download(repo_id, filename, repo_type="model")
    return load_checkpoint_file(weights_path, device)
