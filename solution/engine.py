#!/usr/bin/env python3
"""Multi-LoRA packed training engine for 2x Tesla T4 GPUs.

Features:
- One frozen fp16 Qwen/Qwen3-0.6B base model per GPU.
- Unpadded sequence packing with block-diagonal causal mask + per-sequence RoPE position_ids.
- Per-job LoRA adapters (arbitrary r, alpha, targets) applied in the same forward/backward pass.
- Chunked lm_head + cross-entropy loss to slash peak VRAM on 15 GB T4s.
- Preemptive two-tier scheduler: fast jobs jump ahead of batch jobs; batch jobs use EDF packing.
- Exact AdamW + per-adapter gradient clipping (1.0) + PEFT-compatible safetensors export.
"""

import json
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from server import build_adapter_tar

MODEL_ID = os.environ.get("SOUP_MODEL_ID", "Qwen/Qwen3-0.6B")
MAX_PACKED_TOKENS = int(os.environ.get("SOUP_MAX_PACKED_TOKENS", "2048"))
MAX_JOBS_PER_BATCH = int(os.environ.get("SOUP_MAX_JOBS_PER_BATCH", "8"))
LOSS_CHUNK_TOKENS = int(os.environ.get("SOUP_LOSS_CHUNK_TOKENS", "512"))
USE_GRAD_CKPT = os.environ.get("SOUP_GRAD_CKPT", "0") == "1"

PROJ_TO_MODULE = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


# Thread-local context holding active packed batch LoRA segments for the current GPU worker.
_PACK_CTX = threading.local()


@dataclass
class LoraSegment:
    start: int
    end: int
    a_weight: torch.Tensor  # (r, in_features)
    b_weight: torch.Tensor  # (out_features, r)
    scale: float


class MultiLoraLinear(nn.Module):
    """Wraps a frozen nn.Linear to apply per-job LoRA deltas on contiguous token slices."""

    def __init__(self, base: nn.Linear, layer_idx: int, proj_name: str) -> None:
        super().__init__()
        self.base = base
        self.layer_idx = layer_idx
        self.proj_name = proj_name
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        ctx: Optional[Dict[Tuple[int, str], List[LoraSegment]]] = getattr(_PACK_CTX, "segments", None)
        if not ctx:
            return out
        segs = ctx.get((self.layer_idx, self.proj_name))
        if not segs:
            return out

        # Accumulate deltas in fp16/base dtype to use T4 Tensor Cores while master weights stay fp32.
        dt = out.dtype
        delta = torch.zeros_like(out)
        for seg in segs:
            x_slice = x[:, seg.start:seg.end, :]
            a_w = seg.a_weight.to(dt)
            b_w = seg.b_weight.to(dt)
            lora_out = F.linear(F.linear(x_slice, a_w), b_w) * seg.scale
            delta[:, seg.start:seg.end, :] = lora_out
        return out + delta


def inject_multilora_wrappers(model: nn.Module) -> Dict[Tuple[int, str], Tuple[int, int]]:
    """Replace target Linear layers on the frozen base with MultiLoraLinear wrappers."""
    dims: Dict[Tuple[int, str], Tuple[int, int]] = {}
    layers = model.model.layers
    for layer_idx, layer in enumerate(layers):
        for proj_name, attr_path in PROJ_TO_MODULE.items():
            parent_name, child_name = attr_path.split(".")
            parent = getattr(layer, parent_name)
            orig = getattr(parent, child_name)
            if isinstance(orig, MultiLoraLinear):
                wrapper = orig
            else:
                wrapper = MultiLoraLinear(orig, layer_idx, proj_name)
                setattr(parent, child_name, wrapper)
            dims[(layer_idx, proj_name)] = (wrapper.in_features, wrapper.out_features)
    return dims


@dataclass
class EncodedExample:
    input_ids: List[int]
    labels: List[int]
    answer_tokens: int


@dataclass
class AdapterState:
    job_id: str
    tier: str
    created_at: float
    deadline_at: float
    r: int
    alpha: float
    targets: List[str]
    lr: float
    epochs: int
    batch_size: int
    max_len: int
    seed: int
    examples: List[EncodedExample]
    total_steps: int

    # Training progress
    done_steps: int = 0
    current_epoch: int = 0
    order: List[int] = field(default_factory=list)
    cursor: int = 0
    last_loss: Optional[float] = None
    rng: Optional[random.Random] = None

    # Step accumulation state (when a job's step is split across micro-batches)
    step_examples: List[EncodedExample] = field(default_factory=list)
    step_cursor: int = 0
    step_total_ans_tokens: int = 0
    step_loss_sum: float = 0.0

    # LoRA weights & optimizer (stored on CPU RAM when inactive, moved to GPU when stepping)
    lora_params: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    optimizer: Optional[torch.optim.AdamW] = None
    on_device: Optional[torch.device] = None
    in_flight: bool = False


def encode_job_examples(raw_examples: List[Dict[str, Any]], max_len: int, tokenizer: Any) -> List[EncodedExample]:
    """Encode examples using exact Soup formatting and assistant-only loss masking."""
    from soup_cli.data.formats import format_to_messages
    from soup_cli.data.loss_mask import build_assistant_only_labels

    encoded: List[EncodedExample] = []
    for row in raw_examples:
        msg = format_to_messages(row, "alpaca")
        out = build_assistant_only_labels(msg["messages"], tokenizer, max_length=max_len)
        ids = out["input_ids"]
        labs = out["labels"]
        ans = sum(1 for x in labs[1:] if x != -100)
        encoded.append(EncodedExample(input_ids=ids, labels=labs, answer_tokens=ans))
    return encoded


def init_adapter_weights(
    adapter: AdapterState,
    layer_dims: Dict[Tuple[int, str], Tuple[int, int]],
    num_layers: int,
) -> None:
    """Initialize A (Kaiming uniform) and B (zeros) in fp32 on CPU using job seed."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(adapter.seed)

    params: List[torch.Tensor] = []
    for layer_idx in range(num_layers):
        for proj_name in adapter.targets:
            in_f, out_f = layer_dims[(layer_idx, proj_name)]
            a = torch.empty((adapter.r, in_f), dtype=torch.float32)
            # PEFT default: kaiming_uniform_(a=math.sqrt(5))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=gen)
            b = torch.zeros((out_f, adapter.r), dtype=torch.float32)
            a.requires_grad_(True)
            b.requires_grad_(True)
            adapter.lora_params[(layer_idx, proj_name)] = (a, b)
            params.extend((a, b))

    adapter.optimizer = torch.optim.AdamW(
        params,
        lr=adapter.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )


def move_adapter_to_device(adapter: AdapterState, device: torch.device) -> None:
    """Move LoRA weights and AdamW state to target GPU (or back to CPU RAM)."""
    if adapter.on_device == device:
        return
    for key, (a, b) in adapter.lora_params.items():
        a_new = a.detach().to(device).requires_grad_(True)
        b_new = b.detach().to(device).requires_grad_(True)
        if a.grad is not None:
            a_new.grad = a.grad.detach().to(device)
        if b.grad is not None:
            b_new.grad = b.grad.detach().to(device)
        adapter.lora_params[key] = (a_new, b_new)

    if adapter.optimizer is not None:
        new_params = []
        for layer_idx in sorted({k[0] for k in adapter.lora_params}):
            for proj_name in adapter.targets:
                a_p, b_p = adapter.lora_params[(layer_idx, proj_name)]
                new_params.extend((a_p, b_p))

        old_group = adapter.optimizer.param_groups[0]
        old_params = old_group["params"]
        new_state = {}
        for old_p, new_p in zip(old_params, new_params):
            if old_p in adapter.optimizer.state:
                st = adapter.optimizer.state[old_p]
                new_state[new_p] = {
                    k: (v.to(device) if isinstance(v, torch.Tensor) and k != "step" else v)
                    for k, v in st.items()
                }
        old_group["params"] = new_params
        adapter.optimizer.state.clear()
        adapter.optimizer.state.update(new_state)

    adapter.on_device = device


def export_adapter_tar(adapter: AdapterState) -> bytes:
    """Serialize adapter to PEFT-compatible adapter_config.json + adapter_model.safetensors tar."""
    from safetensors.torch import save as safetensors_save

    tensors: Dict[str, torch.Tensor] = {}
    for (layer_idx, proj_name), (a, b) in adapter.lora_params.items():
        attr = PROJ_TO_MODULE[proj_name]
        prefix = f"base_model.model.model.layers.{layer_idx}.{attr}"
        tensors[f"{prefix}.lora_A.weight"] = a.detach().cpu().contiguous()
        tensors[f"{prefix}.lora_B.weight"] = b.detach().cpu().contiguous()

    weights_bytes = safetensors_save(tensors)
    cfg = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": MODEL_ID,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": adapter.alpha,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": adapter.r,
        "rank_pattern": {},
        "revision": None,
        "target_modules": list(adapter.targets),
        "task_type": "CAUSAL_LM",
    }
    cfg_bytes = json.dumps(cfg, indent=2).encode("utf-8")
    return build_adapter_tar(cfg_bytes, weights_bytes)


def prepare_next_step(adapter: AdapterState) -> None:
    """Populate adapter.step_examples for the next optimizer step using adapter's own RNG."""
    if adapter.step_examples:
        return
    if adapter.rng is None:
        adapter.rng = random.Random(adapter.seed)
    if adapter.cursor >= len(adapter.order):
        adapter.order = list(range(len(adapter.examples)))
        adapter.rng.shuffle(adapter.order)
        adapter.cursor = 0
        adapter.current_epoch += 1

    end = min(adapter.cursor + adapter.batch_size, len(adapter.order))
    indices = adapter.order[adapter.cursor:end]
    adapter.cursor = end
    adapter.step_examples = [adapter.examples[i] for i in indices]
    adapter.step_cursor = 0
    adapter.step_total_ans_tokens = max(1, sum(ex.answer_tokens for ex in adapter.step_examples))
    adapter.step_loss_sum = 0.0


def build_packed_inputs(
    batch_slices: List[Tuple[AdapterState, List[EncodedExample]]],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[Tuple[int, str], List[LoraSegment]], List[Tuple[AdapterState, int, int, int]]]:
    """Pack multiple adapters' examples into a single unpadded sequence with block-diagonal causal mask."""
    all_ids: List[int] = []
    all_pos: List[int] = []
    all_labels: List[int] = []
    seg_ranges: List[Tuple[int, int]] = []  # per-example range for block-diagonal mask
    job_spans: List[Tuple[AdapterState, int, int, int]] = []  # (adapter, start, end, micro_ans_tokens)

    cur = 0
    for adapter, exs in batch_slices:
        job_start = cur
        micro_ans = 0
        for ex in exs:
            L = len(ex.input_ids)
            all_ids.extend(ex.input_ids)
            all_pos.extend(range(L))
            # Shift labels by 1 for causal LM next-token prediction
            shifted = ex.labels[1:] + [-100]
            all_labels.extend(shifted)
            seg_ranges.append((cur, cur + L))
            cur += L
            micro_ans += ex.answer_tokens
        job_spans.append((adapter, job_start, cur, micro_ans))

    total_len = cur
    input_ids = torch.tensor(all_ids, dtype=torch.long, device=device).unsqueeze(0)
    position_ids = torch.tensor(all_pos, dtype=torch.long, device=device).unsqueeze(0)
    labels = torch.tensor(all_labels, dtype=torch.long, device=device)

    # Build LoRA segment map per (layer_idx, proj_name)
    ctx_map: Dict[Tuple[int, str], List[LoraSegment]] = {}
    for adapter, j_start, j_end, _ in job_spans:
        scale = float(adapter.alpha) / float(adapter.r)
        for (layer_idx, proj_name), (a_w, b_w) in adapter.lora_params.items():
            ctx_map.setdefault((layer_idx, proj_name), []).append(
                LoraSegment(start=j_start, end=j_end, a_weight=a_w, b_weight=b_w, scale=scale)
            )

    return input_ids, position_ids, labels, ctx_map, job_spans


class GpuWorker:
    """Runs packed multi-LoRA training steps on one dedicated Tesla T4 GPU."""

    def __init__(self, gpu_idx: int, scheduler: "MultiLoraScheduler") -> None:
        self.gpu_idx = gpu_idx
        self.device = torch.device(f"cuda:{gpu_idx}")
        self.scheduler = scheduler
        self.dtype = torch.float16
        self.rng = random.Random(1000 + gpu_idx)

        from transformers import AutoModelForCausalLM

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        if USE_GRAD_CKPT:
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()

        self.layer_dims = inject_multilora_wrappers(self.model)
        self.num_layers = len(self.model.model.layers)
        neg_inf = torch.finfo(self.dtype).min
        self.neg_inf = neg_inf
        self.causal_template = torch.triu(
            torch.full((MAX_PACKED_TOKENS, MAX_PACKED_TOKENS), neg_inf, dtype=self.dtype, device=self.device),
            diagonal=1,
        )
        self._warmup()

    def _warmup(self) -> None:
        """Warm up CUDA kernels before GET /v1/stats reports ready."""
        dummy_ids = torch.ones((1, 64), dtype=torch.long, device=self.device)
        with torch.no_grad():
            _ = self.model.model(input_ids=dummy_ids, use_cache=False)
        torch.cuda.synchronize(self.device)

    def run_loop(self, stop_event: threading.Event) -> None:
        budget = MAX_PACKED_TOKENS
        while not stop_event.is_set():
            batch = self.scheduler.acquire_batch(self.gpu_idx, budget, self.rng)
            if not batch:
                time.sleep(0.005)
                continue

            try:
                self._run_packed_step(batch)
                budget = MAX_PACKED_TOKENS
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                budget = max(512, budget // 2)
                self.scheduler.handle_batch_error(batch, f"OOM: reducing budget to {budget}")
            except Exception:
                import traceback
                # Never leave jobs stuck in_flight on unexpected error
                self.scheduler.handle_batch_error(batch, traceback.format_exc())

    def _run_packed_step(self, batch: List[Tuple[AdapterState, List[EncodedExample]]]) -> None:
        for adapter, _ in batch:
            move_adapter_to_device(adapter, self.device)

        input_ids, position_ids, labels, ctx_map, job_spans = build_packed_inputs(
            batch, self.device, self.dtype
        )

        # Forward with 4D block-diagonal causal mask
        mask = self._build_mask(batch, input_ids.shape[1])
        _PACK_CTX.segments = ctx_map
        try:
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                use_cache=False,
            )
            hidden = outputs.last_hidden_state.squeeze(0)  # (total_len, hidden_size)
        finally:
            _PACK_CTX.segments = None

        # Chunked lm_head + cross-entropy loss per job span
        lm_head = self.model.lm_head
        total_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        pending_loss_tensors: List[Tuple[AdapterState, torch.Tensor]] = []
        for adapter, j_start, j_end, _ in job_spans:
            job_hidden = hidden[j_start:j_end]
            job_labels = labels[j_start:j_end]
            job_loss_sum = torch.zeros((), dtype=torch.float32, device=self.device)

            for c_start in range(0, j_end - j_start, LOSS_CHUNK_TOKENS):
                c_end = min(c_start + LOSS_CHUNK_TOKENS, j_end - j_start)
                chunk_labels = job_labels[c_start:c_end]
                if not torch.any(chunk_labels != -100):
                    continue
                logits = lm_head(job_hidden[c_start:c_end]).float()
                chunk_loss = F.cross_entropy(logits, chunk_labels, ignore_index=-100, reduction="sum")
                job_loss_sum = job_loss_sum + chunk_loss

            pending_loss_tensors.append((adapter, job_loss_sum.detach()))
            total_loss = total_loss + (job_loss_sum / float(adapter.step_total_ans_tokens))

        total_loss.backward()

        for adapter, loss_t in pending_loss_tensors:
            adapter.step_loss_sum += float(loss_t.item())

        # Step optimizers for any job that finished all micro-batches of its current step
        completed_adapters: List[AdapterState] = []
        for adapter, _, _, _ in job_spans:
            if adapter.step_cursor >= len(adapter.step_examples):
                params = [p for a, b in adapter.lora_params.values() for p in (a, b)]
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                adapter.optimizer.step()
                adapter.optimizer.zero_grad(set_to_none=True)

                adapter.last_loss = round(adapter.step_loss_sum / float(adapter.step_total_ans_tokens), 4)
                adapter.done_steps += 1
                adapter.step_examples = []
                adapter.step_cursor = 0
                if adapter.done_steps >= adapter.total_steps:
                    completed_adapters.append(adapter)

        self.scheduler.release_batch(batch, completed_adapters)

    def _build_mask(
        self,
        batch: List[Tuple[AdapterState, List[EncodedExample]]],
        total_len: int,
    ) -> torch.Tensor:
        mask = torch.full((1, 1, total_len, total_len), self.neg_inf, dtype=self.dtype, device=self.device)
        cur = 0
        for _, exs in batch:
            for ex in exs:
                L = len(ex.input_ids)
                if L <= MAX_PACKED_TOKENS:
                    mask[0, 0, cur:cur + L, cur:cur + L] = self.causal_template[:L, :L]
                else:
                    mask[0, 0, cur:cur + L, cur:cur + L] = torch.triu(
                        torch.full((L, L), self.neg_inf, dtype=self.dtype, device=self.device),
                        diagonal=1,
                    )
                cur += L
        return mask


class MultiLoraScheduler:
    """Coordinates 2 GPU workers with preemptive fast-tier priority and EDF batch packing."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._adapters: Dict[str, AdapterState] = {}

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        num_gpus = torch.cuda.device_count()
        if num_gpus < 1:
            raise RuntimeError("No CUDA GPUs found")

        self.workers = [GpuWorker(i, self) for i in range(num_gpus)]
        self.layer_dims = self.workers[0].layer_dims
        self.num_layers = self.workers[0].num_layers

    def submit_job(self, job_record: Dict[str, Any]) -> None:
        payload = job_record["payload"]
        max_len = payload["train"]["max_len"]
        encoded = encode_job_examples(payload["examples"], max_len, self.tokenizer)
        now = time.time()
        tier = payload["tier"]
        deadline_at = now + (60.0 if tier == "fast" else 360.0)

        adapter = AdapterState(
            job_id=job_record["job_id"],
            tier=tier,
            created_at=now,
            deadline_at=deadline_at,
            r=payload["lora"]["r"],
            alpha=float(payload["lora"]["alpha"]),
            targets=list(payload["lora"]["targets"]),
            lr=float(payload["train"]["lr"]),
            epochs=int(payload["train"]["epochs"]),
            batch_size=int(payload["train"]["batch_size"]),
            max_len=max_len,
            seed=int(payload["train"]["seed"]),
            examples=encoded,
            total_steps=job_record["total_steps"],
        )
        init_adapter_weights(adapter, self.layer_dims, self.num_layers)
        with self._lock:
            self._adapters[adapter.job_id] = adapter

    def acquire_batch(
        self,
        gpu_idx: int,
        token_budget: int,
        rng: random.Random,
    ) -> List[Tuple[AdapterState, List[EncodedExample]]]:
        with self._lock:
            candidates = [
                a for a in self._adapters.values()
                if not a.in_flight and a.done_steps < a.total_steps
            ]
            if not candidates:
                return []

            # Fast jobs always preempt batch jobs; within each tier, EDF (earliest deadline first).
            # Prefer adapters already on this GPU to avoid unnecessary CPU<->GPU transfers.
            target_dev = torch.device(f"cuda:{gpu_idx}")
            candidates.sort(
                key=lambda a: (
                    0 if a.tier == "fast" else 1,
                    0 if a.on_device == target_dev else 1,
                    a.deadline_at,
                    a.created_at,
                )
            )

            has_fast = any(a.tier == "fast" for a in candidates)
            picked: List[Tuple[AdapterState, List[EncodedExample]]] = []
            used_tokens = 0
            for adapter in candidates:
                if has_fast and adapter.tier != "fast":
                    continue
                prepare_next_step(adapter)
                remaining = adapter.step_examples[adapter.step_cursor:]
                if not remaining:
                    continue

                take: List[EncodedExample] = []
                for ex in remaining:
                    L = len(ex.input_ids)
                    if used_tokens + L <= token_budget or not picked and not take:
                        take.append(ex)
                        used_tokens += L
                    else:
                        break

                if take:
                    adapter.step_cursor += len(take)
                    adapter.in_flight = True
                    picked.append((adapter, take))
                    if adapter.done_steps == 0 and adapter.step_cursor == len(take):
                        self.store.update_job(adapter.job_id, status="running")

                if used_tokens >= token_budget or len(picked) >= MAX_JOBS_PER_BATCH:
                    break

            return picked

    def release_batch(
        self,
        batch: List[Tuple[AdapterState, List[EncodedExample]]],
        completed_adapters: List[AdapterState],
    ) -> None:
        done_ids = {a.job_id for a in completed_adapters}
        for adapter in completed_adapters:
            move_adapter_to_device(adapter, torch.device("cpu"))
            tar_bytes = export_adapter_tar(adapter)
            self.store.update_job(
                adapter.job_id,
                status="done",
                done_steps=adapter.done_steps,
                loss=adapter.last_loss,
                done_at=time.time(),
                adapter_tar=tar_bytes,
            )

        with self._lock:
            for adapter, _ in batch:
                adapter.in_flight = False
                if adapter.job_id in done_ids:
                    self._adapters.pop(adapter.job_id, None)
                else:
                    self.store.update_job(
                        adapter.job_id,
                        done_steps=adapter.done_steps,
                        loss=adapter.last_loss,
                    )

    def handle_batch_error(
        self,
        batch: List[Tuple[AdapterState, List[EncodedExample]]],
        err: str,
    ) -> None:
        print(f"[MultiLoraScheduler] batch error: {err}", flush=True)
        with self._lock:
            for adapter, take in batch:
                adapter.step_cursor = max(0, adapter.step_cursor - len(take))
                adapter.in_flight = False

    def start(self, stop_event: threading.Event) -> List[threading.Thread]:
        threads = []
        for worker in self.workers:
            t = threading.Thread(target=worker.run_loop, args=(stop_event,), daemon=True)
            t.start()
            threads.append(t)
        return threads
