import time
import torch
from transformers import AutoModel, AutoTokenizer

print("torch:", torch.__version__, flush=True)
print("cuda available:", torch.cuda.is_available(), flush=True)
print("cuda device count:", torch.cuda.device_count(), flush=True)
print("current device:", torch.cuda.current_device(), flush=True)
print("device name:", torch.cuda.get_device_name(0), flush=True)

print("[TEST] loading tokenizer", flush=True)
tokenizer = AutoTokenizer.from_pretrained("roberta-base")

print("[TEST] loading model on CPU", flush=True)
model = AutoModel.from_pretrained("roberta-base")
print("[TEST] model loaded on CPU", flush=True)

device = torch.device("cuda:0")

print("[TEST] moving roberta to cuda", flush=True)
t0 = time.time()
model = model.to(device)
torch.cuda.synchronize()
print("[TEST] moved roberta to cuda, time:", time.time() - t0, flush=True)

inputs = tokenizer(["a red car", "a blue shirt"], padding=True, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

print("[TEST] forward", flush=True)
model.eval()
out = model(**inputs)
torch.cuda.synchronize()

print("[TEST] forward ok:", out.last_hidden_state.shape, flush=True)
