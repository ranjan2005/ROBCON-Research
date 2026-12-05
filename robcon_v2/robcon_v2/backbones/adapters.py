"""Unified VLM backbone registry (BACON, LLaVA-1.5 7B/13B, BLIP-2, InstructBLIP, BLIP, CoCa, Qwen2.5-VL)."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image
import torch


BACON_PROMPT = (
    "Please describe this image in detail. Specifically, please list all important "
    "items and relationships in this image."
)


class CaptionBackbone(ABC):
    name: str
    scale_label: str
    status: str = "Ready"

    @abstractmethod
    def generate_caption(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        pass


def _apply_lora_weights_direct(
    peft_model: Any,
    adapter_dir: str,
    adapter_name: str,
    exec_device: torch.device,
    dtype: torch.dtype,
    is_trainable: bool = False,
) -> int:
    """Directly materialize and load LoRA A/B tensors onto exec_device without re-dispatching 4-bit CPU hooks."""
    import torch.nn as nn

    adir = Path(adapter_dir)
    sfile = adir / "adapter_model.safetensors"
    bfile = adir / "adapter_model.bin"
    if sfile.exists():
        from safetensors.torch import load_file
        raw_sd = load_file(str(sfile), device="cpu")
    elif bfile.exists():
        raw_sd = torch.load(str(bfile), map_location="cpu", weights_only=False)
    else:
        from huggingface_hub import hf_hub_download
        try:
            raw_sd = load_file(hf_hub_download(repo_id=adapter_dir, filename="adapter_model.safetensors"), device="cpu")
        except Exception:
            raw_sd = torch.load(hf_hub_download(repo_id=adapter_dir, filename="adapter_model.bin"), map_location="cpu", weights_only=False)

    # Normalize key map: strip leading 'base_model.model.' and trailing '.lora_A[.adapter].weight'
    loaded = 0
    for mod_name, mod in peft_model.named_modules():
        if not (hasattr(mod, "lora_A") and adapter_name in getattr(mod, "lora_A", {})):
            continue
        clean_prefix = mod_name
        # Checkpoint keys usually look like 'base_model.model.<path>.lora_A.weight'
        candidates_a = [
            f"{clean_prefix}.lora_A.{adapter_name}.weight",
            f"{clean_prefix}.lora_A.weight",
            f"base_model.model.{clean_prefix}.lora_A.weight",
        ]
        candidates_b = [
            f"{clean_prefix}.lora_B.{adapter_name}.weight",
            f"{clean_prefix}.lora_B.weight",
            f"base_model.model.{clean_prefix}.lora_B.weight",
        ]
        w_a = next((raw_sd[k] for k in candidates_a if k in raw_sd), None)
        w_b = next((raw_sd[k] for k in candidates_b if k in raw_sd), None)
        if w_a is not None:
            mod.lora_A[adapter_name].weight = nn.Parameter(
                w_a.to(device=exec_device, dtype=dtype), requires_grad=is_trainable
            )
            loaded += 1
        if w_b is not None:
            mod.lora_B[adapter_name].weight = nn.Parameter(
                w_b.to(device=exec_device, dtype=dtype), requires_grad=is_trainable
            )
            loaded += 1
    if loaded == 0:
        raise RuntimeError(f"Zero LoRA tensors matched for adapter '{adapter_name}' in {adapter_dir}")
    print(f"[{adapter_name}] Materialized {loaded} LoRA tensors on {exec_device}", flush=True)
    return loaded


def load_bacon_4bit_safe(
    captioner_dir: str,
    llava_base_dir: str,
    bacon_repo_dir: str,
    robcon_adapter_dir: Optional[str] = None,
    load_4bit: bool = True,
    max_gpu_mib: int = 4200,
):
    """Load BACON (LLaVA-1.5-13B + rank-128 BACON LoRA) safely in 4-bit NF4 + CPU offload on <=8GB GPUs."""
    import os
    import sys

    if str(bacon_repo_dir) not in sys.path:
        sys.path.insert(0, str(bacon_repo_dir))

    from transformers import AutoTokenizer, BitsAndBytesConfig, LlamaForCausalLM
    from bacon_modules.llava_module.constants import (
        DEFAULT_IMAGE_PATCH_TOKEN,
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
    )
    from bacon_modules.llava_module.model.language_model.llava_llama import (
        LlavaConfig,
        LlavaLlamaForCausalLM,
    )

    if not getattr(LlavaLlamaForCausalLM, "_robcon_tf5_patched", False):
        def _compat_llava_forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Any = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            images: Optional[torch.FloatTensor] = None,
            image_sizes: Any = None,
            return_dict: Optional[bool] = None,
            cache: Any = None,
            **kwargs,
        ):
            kv_cache = cache if cache is not None else past_key_values
            if inputs_embeds is None:
                (
                    input_ids,
                    position_ids,
                    attention_mask,
                    kv_cache,
                    inputs_embeds,
                    labels,
                ) = self.prepare_inputs_labels_for_multimodal(
                    input_ids,
                    position_ids,
                    attention_mask,
                    kv_cache,
                    labels,
                    images,
                    image_sizes,
                )
            return LlamaForCausalLM.forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=kv_cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                **kwargs,
            )

        LlavaLlamaForCausalLM.forward = _compat_llava_forward
        LlavaLlamaForCausalLM._robcon_tf5_patched = True

    merged_candidate = Path(captioner_dir).parent / "bacon_merged_13b"
    is_merged = (merged_candidate / "model.safetensors.index.json").exists()
    cfg_src = str(merged_candidate) if is_merged else captioner_dir
    weights_src = str(merged_candidate) if is_merged else llava_base_dir

    lora_cfg = LlavaConfig.from_pretrained(cfg_src)
    vt = getattr(lora_cfg, "mm_vision_tower", "")
    local_vt = Path(captioner_dir).parent / "clip-vit-large-patch14-336"
    if vt and not os.path.exists(vt):
        lora_cfg.mm_vision_tower = str(local_vt) if local_vt.exists() else "openai/clip-vit-large-patch14-336"

    tokenizer = AutoTokenizer.from_pretrained(weights_src, use_fast=False)
    has_cuda = torch.cuda.is_available()
    n_layers = int(getattr(lora_cfg, "num_hidden_layers", 40))
    if has_cuda and load_4bit:
        # Keep early layers in 4-bit NF4 on GPU 0 and remaining layers in plain fp16 on CPU
        # so accelerate never offloads Linear4bit weights onto meta/cpu.
        if is_merged:
            gpu_layers = min(n_layers, 30 if max_gpu_mib >= 4000 else 25)
        else:
            gpu_layers = min(n_layers, 22 if max_gpu_mib >= 4000 else 18)
        explicit_map: Dict[str, Any] = {
            "model.embed_tokens": 0,
            "model.norm": 0,
            "model.rotary_emb": 0,
            "model.vision_tower": 0,
            "model.mm_projector": 0,
            "lm_head": "cpu",
        }
        for i in range(n_layers):
            explicit_map[f"model.layers.{i}"] = 0 if i < gpu_layers else "cpu"
        dev_map: Any = explicit_map
    else:
        dev_map = "auto" if has_cuda else {"": "cpu"}

    load_kwargs: Dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "config": lora_cfg,
        "device_map": dev_map,
        "use_kernels": False,
    }
    if load_4bit and has_cuda:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=True,
            llm_int8_skip_modules=["mm_projector", "vision_tower", "lm_head"],
        )
        load_kwargs["torch_dtype"] = torch.float16
    else:
        load_kwargs["torch_dtype"] = torch.float16 if has_cuda else torch.float32

    model = LlavaLlamaForCausalLM.from_pretrained(weights_src, **load_kwargs)
    emb_dev = model.get_input_embeddings().weight.device
    proj_dev = emb_dev if emb_dev.type != "meta" else (torch.device("cuda:0") if has_cuda else torch.device("cpu"))
    proj_dtype = torch.float16 if proj_dev.type == "cuda" else torch.float32

    if not is_merged:
        # Load non-LoRA trainables (mm_projector, etc.) from local or HF captioner repo
        nlt_safe = Path(captioner_dir) / "non_lora_trainables.safetensors"
        nlt_bin = Path(captioner_dir) / "non_lora_trainables.bin"
        if nlt_safe.exists():
            from safetensors.torch import load_file
            non_lora_trainables = load_file(str(nlt_safe))
        elif nlt_bin.exists():
            non_lora_trainables = torch.load(str(nlt_bin), map_location="cpu", weights_only=False)
        else:
            from huggingface_hub import hf_hub_download
            try:
                cache_file = hf_hub_download(repo_id=captioner_dir, filename="non_lora_trainables.safetensors")
                from safetensors.torch import load_file
                non_lora_trainables = load_file(cache_file)
            except Exception:
                cache_file = hf_hub_download(repo_id=captioner_dir, filename="non_lora_trainables.bin")
                non_lora_trainables = torch.load(cache_file, map_location="cpu", weights_only=False)

        from bacon_modules.llava_module.model.multimodal_projector.builder import build_vision_projector

        proj_weights = {
            k.split("mm_projector.")[-1]: (v.to(proj_dtype) if torch.is_floating_point(v) else v)
            for k, v in non_lora_trainables.items()
            if "mm_projector." in k
        }
        proj = build_vision_projector(model.config)
        if proj_weights:
            proj.load_state_dict(proj_weights, strict=True)
        model.get_model().mm_projector = proj.to(device=proj_dev, dtype=proj_dtype)

        non_proj = {
            k[6:] if k.startswith("model.model.") else (k[11:] if k.startswith("base_model.") else k): v
            for k, v in non_lora_trainables.items()
            if "mm_projector." not in k
        }
        if non_proj:
            model.load_state_dict(non_proj, strict=False)

    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
    if mm_use_im_patch_token:
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device=proj_dev, dtype=proj_dtype)
    image_processor = vision_tower.image_processor

    # Wrap LoRA cleanly without calling load_adapter/dispatch_model
    from peft import LoraConfig, get_peft_model
    if not is_merged:
        bacon_lora_cfg = LoraConfig.from_pretrained(captioner_dir)
        bacon_lora_cfg.inference_mode = True
        bacon_lora_cfg.exclude_modules = ".*vision_tower.*"
        model = get_peft_model(model, bacon_lora_cfg, adapter_name="bacon", autocast_adapter_dtype=False)
        _apply_lora_weights_direct(model, captioner_dir, "bacon", proj_dev, proj_dtype, is_trainable=False)
    model.eval()
    if robcon_adapter_dir:
        rad = Path(robcon_adapter_dir)
        sub_rad = rad / "robcon"
        load_dir = str(sub_rad if sub_rad.exists() else rad)
        rob_cfg = LoraConfig.from_pretrained(load_dir)
        rob_cfg.inference_mode = True
        rob_cfg.exclude_modules = ".*vision_tower.*"
        if hasattr(model, "peft_config"):
            model.add_adapter("robcon", rob_cfg)
            _apply_lora_weights_direct(model, load_dir, "robcon", proj_dev, proj_dtype, is_trainable=False)
            model.base_model.set_adapter(["bacon", "robcon"])
        else:
            model = get_peft_model(model, rob_cfg, adapter_name="robcon", autocast_adapter_dtype=False)
            _apply_lora_weights_direct(model, load_dir, "robcon", proj_dev, proj_dtype, is_trainable=False)
        model.eval()

    context_len = int(getattr(model.config, "max_sequence_length", 2048))
    return tokenizer, model, image_processor, context_len


class BaconBackbone(CaptionBackbone):
    """BACON (LLaVA-1.5-13B + BACON LoRA) loaded in 4-bit NF4 for <=8GB VRAM."""

    def __init__(
        self,
        captioner_dir: str,
        llava_base_dir: str,
        bacon_repo_dir: str,
        robcon_adapter_dir: Optional[str] = None,
        load_4bit: bool = True,
    ):
        self.name = "ROBCON-BACON" if robcon_adapter_dir else "BACON"
        self.scale_label = "13B"
        import sys
        if str(bacon_repo_dir) not in sys.path:
            sys.path.insert(0, str(bacon_repo_dir))
        from bacon_modules.llava_module.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from bacon_modules.llava_module.conversation import conv_templates
        from bacon_modules.llava_module.mm_utils import process_images, tokenizer_image_token

        self._DEFAULT_IMAGE_TOKEN = DEFAULT_IMAGE_TOKEN
        self._IMAGE_TOKEN_INDEX = IMAGE_TOKEN_INDEX
        self._conv_templates = conv_templates
        self._process_images = process_images
        self._tokenizer_image_token = tokenizer_image_token

        self.tokenizer, self.model, self.image_processor, _ = load_bacon_4bit_safe(
            captioner_dir=captioner_dir,
            llava_base_dir=llava_base_dir,
            bacon_repo_dir=bacon_repo_dir,
            robcon_adapter_dir=robcon_adapter_dir,
            load_4bit=load_4bit,
            max_gpu_mib=4200,
        )
        self.model.eval()

    def generate_caption(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        emb_dev = self.model.get_input_embeddings().weight.device
        vt = self.model.get_vision_tower()
        vt_dev = vt.device if hasattr(vt, "device") else emb_dev
        qs = prompt or BACON_PROMPT
        conv = self._conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], self._DEFAULT_IMAGE_TOKEN + "\n" + qs)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = self._tokenizer_image_token(
            prompt_text, self.tokenizer, self._IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(emb_dev)
        img_tensor = self._process_images([image.convert("RGB")], self.image_processor, self.model.config)
        if isinstance(img_tensor, list):
            img_tensor = [x.to(device=vt_dev, dtype=torch.float16) for x in img_tensor]
        else:
            img_tensor = img_tensor.to(device=vt_dev, dtype=torch.float16)

        with torch.inference_mode():
            out_ids = self.model.generate(
                input_ids,
                images=img_tensor,
                image_sizes=[image.size],
                do_sample=False,
                max_new_tokens=320,
                use_cache=True,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        # Under transformers 5.x + inputs_embeds, generate() returns only generated token IDs
        if out_ids.shape[1] > input_ids.shape[1] and torch.equal(out_ids[0, : input_ids.shape[1]], input_ids[0]):
            gen_ids = out_ids[0, input_ids.shape[1] :]
        else:
            gen_ids = out_ids[0]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


class HFBlipFamilyBackbone(CaptionBackbone):
    """Unified adapter for BLIP, BLIP-2, and InstructBLIP (fits cleanly in <=8GB VRAM)."""

    def __init__(self, model_id: str, family: str = "blip", load_4bit: bool = False, device: str = "cuda"):
        self.name = family.upper()
        self.scale_label = "base" if family == "blip" else ("2.7B" if "2.7b" in model_id else "7B")
        self.family = family
        self.device = device if torch.cuda.is_available() else "cpu"

        if family == "blip":
            from transformers import BlipForConditionalGeneration, BlipProcessor
            try:
                self.processor = BlipProcessor.from_pretrained(model_id, local_files_only=True)
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.model = BlipForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, local_files_only=True).to(self.device)
            except Exception:
                self.processor = BlipProcessor.from_pretrained(model_id)
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.model = BlipForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        elif family == "blip2":
            from transformers import Blip2ForConditionalGeneration, Blip2Processor
            self.processor = Blip2Processor.from_pretrained(model_id)
            if load_4bit and self.device == "cuda":
                from transformers import BitsAndBytesConfig
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    llm_int8_skip_modules=["vision_model", "qformer", "language_projection", "lm_head"],
                )
                self.model = Blip2ForConditionalGeneration.from_pretrained(
                    model_id, quantization_config=qcfg, torch_dtype=torch.float16, device_map={"": 0}
                )
            else:
                dtype = torch.float16 if self.device == "cuda" else torch.float32
                self.model = Blip2ForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        elif family == "instructblip":
            from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
            self.processor = InstructBlipProcessor.from_pretrained(model_id)
            kwargs = {"device_map": "auto", "max_memory": {0: "6500MiB", "cpu": "24GiB"}, "use_kernels": False} if self.device == "cuda" else {"use_kernels": False}
            if load_4bit and self.device == "cuda":
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=["vision_model", "qformer", "language_projection", "lm_head"],
                )
                kwargs["torch_dtype"] = torch.float16
            else:
                kwargs["torch_dtype"] = torch.float16 if self.device == "cuda" else torch.float32
            self.model = InstructBlipForConditionalGeneration.from_pretrained(model_id, **kwargs)
        else:
            raise ValueError(f"Unknown BLIP family: {family}")
        self.model.eval()

    def generate_caption(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        text_prompt = prompt or "Describe all objects, their attributes, and relationships in this image."
        if self.family == "blip":
            inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
            txt = self.processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
            if txt.lower().startswith(text_prompt.lower()):
                txt = txt[len(text_prompt):].lstrip(" .:\n")
            return txt
        elif self.family == "blip2":
            # transformers 5.x requires an explicit QA prompt for blip2-opt-2.7b
            qa_q = prompt or "describe all objects, attributes, and relationships in this image."
            inputs = self.processor(images=image.convert("RGB"), text=f"Question: {qa_q} Answer:", return_tensors="pt").to(
                next(self.model.parameters()).device
            )
            if self.device == "cuda" and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
            if "input_ids" in inputs and out_ids.shape[1] > inputs["input_ids"].shape[1]:
                gen = out_ids[:, inputs["input_ids"].shape[1] :]
                txt = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                if txt:
                    return txt
            decoded = self.processor.batch_decode(out_ids, skip_special_tokens=True)[0]
            return decoded.split("Answer:")[-1].strip()
        else:
            inputs = self.processor(images=image.convert("RGB"), text=text_prompt, return_tensors="pt").to(
                next(self.model.parameters()).device
            )
            if self.device == "cuda" and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
            with torch.inference_mode():
                out_ids = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
            txt = self.processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
            if txt.lower().startswith(text_prompt.lower()):
                txt = txt[len(text_prompt):].lstrip(" .:\n")
            return txt


class HFLlavaOrQwenBackbone(CaptionBackbone):
    """Adapter for LLaVA-1.5 (7B/13B) and Qwen2.5-VL (3B/7B) via HuggingFace transformers."""

    def __init__(self, model_id: str, name: str, scale_label: str, load_4bit: bool = True):
        self.name = name
        self.scale_label = scale_label
        self.is_qwen = "qwen" in model_id.lower()
        from transformers import AutoProcessor, BitsAndBytesConfig

        self.processor = (
            AutoProcessor.from_pretrained(model_id, min_pixels=128 * 28 * 28, max_pixels=320 * 28 * 28)
            if self.is_qwen
            else AutoProcessor.from_pretrained(model_id)
        )
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16) if load_4bit else None
        max_mem = {0: "6500MiB", "cpu": "24GiB"} if torch.cuda.is_available() else None

        if self.is_qwen:
            from transformers import Qwen2_5_VLForConditionalGeneration
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id, quantization_config=qcfg, device_map="auto", max_memory=max_mem, use_kernels=False
            )
        else:
            from transformers import LlavaForConditionalGeneration
            self.model = LlavaForConditionalGeneration.from_pretrained(
                model_id, quantization_config=qcfg, device_map="auto", max_memory=max_mem, use_kernels=False
            )
        self.model.eval()

    def generate_caption(self, image: Image.Image, prompt: Optional[str] = None) -> str:
        qs = prompt or "Describe all objects, their attributes, and relationships in this image."
        if self.is_qwen:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qs}]}]
            formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted = f"USER: <image>\n{qs}\nASSISTANT:"
        inputs = self.processor(text=formatted, images=image.convert("RGB"), return_tensors="pt").to(
            next(self.model.parameters()).device
        )
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=96, do_sample=False)
        gen_tokens = out[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(gen_tokens, skip_special_tokens=True)[0].strip()


MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "BACON": {"kind": "bacon", "scale": "13B"},
    "LLaVA-1.5-7B": {"kind": "hf_vlm", "model_id": "llava-hf/llava-1.5-7b-hf", "scale": "7B"},
    "LLaVA-1.5-13B": {"kind": "hf_vlm", "model_id": "llava-hf/llava-1.5-13b-hf", "scale": "13B"},
    "BLIP": {"kind": "blip", "model_id": "Salesforce/blip-image-captioning-base", "scale": "base"},
    "BLIP-2": {"kind": "blip2", "model_id": "Salesforce/blip2-opt-2.7b", "scale": "2.7B"},
    "InstructBLIP": {"kind": "instructblip", "model_id": "Salesforce/instructblip-vicuna-7b", "scale": "7B"},
    "Qwen2.5-VL-3B": {"kind": "hf_vlm", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct", "scale": "3B"},
    "Qwen2.5-VL-7B": {"kind": "hf_vlm", "model_id": "Qwen/Qwen2.5-VL-7B-Instruct", "scale": "7B"},
}


def try_load_backbone(
    model_key: str,
    bacon_paths: Optional[Dict[str, str]] = None,
    load_4bit: bool = True,
) -> Optional[CaptionBackbone]:
    """Attempt to load a backbone; return None (logged as Not Run) if weights/deps unavailable."""
    spec = MODEL_REGISTRY.get(model_key)
    if not spec:
        return None
    try:
        kind = spec["kind"]
        if kind == "bacon":
            if not bacon_paths:
                return None
            return BaconBackbone(
                captioner_dir=bacon_paths["captioner_dir"],
                llava_base_dir=bacon_paths["llava_base_dir"],
                bacon_repo_dir=bacon_paths["bacon_repo_dir"],
                robcon_adapter_dir=bacon_paths.get("robcon_adapter_dir"),
                load_4bit=load_4bit,
            )
        if kind in ("blip", "blip2", "instructblip"):
            return HFBlipFamilyBackbone(spec["model_id"], family=kind, load_4bit=load_4bit)
        if kind == "hf_vlm":
            return HFLlavaOrQwenBackbone(spec["model_id"], name=model_key, scale_label=spec["scale"], load_4bit=load_4bit)
    except Exception as exc:
        print(f"[Not Run] Could not load {model_key}: {exc}")
        return None
    return None
