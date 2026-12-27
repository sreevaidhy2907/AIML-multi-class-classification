from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="timm/seresnet50.a1_in1k",
    filename="model.safetensors"
)