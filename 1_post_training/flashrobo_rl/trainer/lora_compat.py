"""What verl's LoRA path needs to work with PEAR's training kernels and replicas. verl's source is unchanged: this
module is one of the run's external modules (VERL_USE_EXTERNAL_MODULES, scripts/train.sh), imported in every process,
and it replaces two functions of verl when a LoRA actor is built. Without LoRA nothing differs.

1. FSDP2 wrapping: mixed_precision.fp32_modules names the vision tower as model.visual, the unwrapped model's name,
   which PEAR's training kernels require exactly. With LoRA the module handed to apply_fsdp2 is the PEFT model, which
   keeps the model under base_model.model, so the lookup fails. While apply_fsdp2 runs, the PEFT model's
   get_submodule falls back to the unwrapped model's.

2. The weight sync of merged LoRA weights (PEAR_LORA_DITHER=<the adapted modules' names, comma-separated>; without
   the variable verl's own function stays). verl's function casts EVERY weight to bf16 by rounding to nearest. That
   (a) drops most of a small LoRA update, whose merged weights lie a fraction of a bf16 step off the grid, and
   (b) rounds the weights the replicas keep in fp32 (rollout.fp32_modules: the vision tower, A_log), which PEAR's
   own sync sends in fp32. Here the adapted weights are cast by lora_dither.to_bf16 (unbiased, see there) and every
   other weight leaves in its own dtype, as in the sync without LoRA: PEAR's checkpoint engine then casts it to the
   replicas' dtype except rollout.fp32_modules. PEAR_LORA_DITHER_LOG=<file>: one JSON line per sync.

3. The pinned host memory of verl's activation offload (PEAR_HOST_CACHE_GB=<GB per trainer process>; without the
   variable nothing changes). The offload copies the activations of a micro-batch into pinned host tensors; PyTorch
   keeps freed pinned memory in a cache by size class and never returns it, so with sequences of ever new lengths
   a trainer process grows from update to update (measured with four processes: ~250 GB each after one
   update, 246-365 GB in the next, when the machine's 2 TB ran out twice). Here the cache is emptied after every
   update (at the weight sync, when nothing of it is in use) and before a micro-batch whenever the process's
   resident memory exceeds the variable's value. Before either, the offload's list of host copies that no backward
   took back (CheckpointInputOffload.pending) is dropped: at those two moments every backward that could want one
   is over, and what is still listed would stay pinned for the life of the process (measured: 123-185 GB per
   process were still in use after one update and after emptying the cache). The sync's log line says how much.
"""
import functools
import json
import os
import sys
import time

import torch
from verl.utils import fsdp_utils

DITHER_VARIABLE = "PEAR_LORA_DITHER"
HOST_CACHE_VARIABLE = "PEAR_HOST_CACHE_GB"
ENGINE_MODULE = "verl.workers.engine.fsdp.transformer_impl"
# of this process, since its last weight sync
HOST_CACHE = {"emptied_in_update": 0, "dropped_tensors": 0, "dropped_gb": 0.0}


def resident_gb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**30


def empty_host_cache() -> None:
    """Returns PyTorch's cached (unused) pinned host memory to the system."""
    torch._C._host_emptyCache()


def offload_of(engine):
    """The engine's activation offload that keeps a list of pending host copies (verl's CheckpointInputOffload,
    reached through a layer's wrapped checkpoint function), or None."""
    found = getattr(engine, "_pear_offload", False)
    if found is False:
        found = None
        module = getattr(engine, "module", None)
        for layer in module.modules() if module is not None else ():
            function = getattr(layer, "_gradient_checkpointing_func", None)
            owner = getattr(getattr(function, "func", None), "__self__", None)
            if owner is not None and isinstance(getattr(owner, "pending", None), list):
                found = owner
                break
        engine._pear_offload = found

    return found


def drop_pending(engine) -> None:
    """Drops the host copies no backward took back (only between micro-batches or after an update)."""
    offload = offload_of(engine)
    if offload is None or not offload.pending:
        return
    HOST_CACHE["dropped_tensors"] += len(offload.pending)
    HOST_CACHE["dropped_gb"] += sum(saved.host.numel() * saved.host.element_size() for saved in offload.pending) / 2**30
    offload.pending.clear()


def _install() -> None:
    inner = fsdp_utils.apply_fsdp2
    if getattr(inner, "_pear_lora_compat", False):
        return

    @functools.wraps(inner)
    def apply_fsdp2(model, *args, **kwargs):
        if not hasattr(model, "get_base_model"):
            return inner(model, *args, **kwargs)
        # a LoRA actor is being built in this process: the engine's module is imported by now
        _install_dithered_sync()
        _install_host_cache_bound()
        base, wrapper_lookup = model.get_base_model(), model.get_submodule

        def get_submodule(name):
            try:
                return wrapper_lookup(name)
            except AttributeError:
                return base.get_submodule(name)

        model.get_submodule = get_submodule
        try:
            return inner(model, *args, **kwargs)
        finally:
            del model.get_submodule

    apply_fsdp2._pear_lora_compat = True
    fsdp_utils.apply_fsdp2 = apply_fsdp2
    # a module that imported the function by name before this one was imported (its own namespace only: asking a
    # lazy package such as transformers for the attribute would import all of it)
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if isinstance(namespace, dict) and namespace.get("apply_fsdp2") is inner:
            namespace["apply_fsdp2"] = apply_fsdp2


def _install_dithered_sync() -> None:
    """Replaces FSDPEngine._merged_lora_per_tensor_param (see the module's text, 2)."""
    targets = [name for name in os.environ.get(DITHER_VARIABLE, "").split(",") if name]
    impl = sys.modules.get(ENGINE_MODULE)
    if not targets or impl is None:
        return
    if getattr(impl.FSDPEngine._merged_lora_per_tensor_param, "_pear_dither", False):
        return
    from pear.trainer import lora_dither

    suffixes = tuple(f".{name}.weight" for name in targets)

    # verl's generator but for the casts: the merge stays open until every tensor is materialized (full_tensor()
    # copies), and the model goes back to the CPU afterwards if the engine offloads it
    def _merged_lora_per_tensor_param(self):
        device = impl.get_device_id()
        dithered, first = 0, None
        # after an update: nothing of the activation offload's pinned memory is in use
        host = {"resident_gb_before": round(resident_gb(), 1)}
        if os.environ.get(HOST_CACHE_VARIABLE):
            drop_pending(self)
            empty_host_cache()
        host.update(resident_gb_after=round(resident_gb(), 1), emptied_in_update=HOST_CACHE["emptied_in_update"],
                    dropped_tensors=HOST_CACHE["dropped_tensors"], dropped_gb=round(HOST_CACHE["dropped_gb"], 1))
        HOST_CACHE.update(emptied_in_update=0, dropped_tensors=0, dropped_gb=0.0)
        try:
            with impl.merged_lora_context(self.module, backup_adapters=True):
                params = impl.normalize_peft_param_name(self.module.state_dict())
                params = impl.convert_weight_keys(params, getattr(self.module, "_fsdp_wrapped_module", self.module))
                for name, param in params.items():
                    if isinstance(param, impl.DTensor):
                        tensor = param.to(device, non_blocking=True).full_tensor()
                        if tensor.dtype == torch.float32 and name.endswith(suffixes) and ".visual." not in name:
                            cast = lora_dither.to_bf16(tensor, name)
                            if first is None:
                                first = {"name": name, **lora_dither.report(tensor, cast)}
                            dithered += 1
                            tensor = cast
                    else:
                        tensor = param.detach().clone()
                    yield name, tensor
        finally:
            impl.log_gpu_memory_usage("Before offload_fsdp_model_to_cpu", logger=impl.logger)
            if self._is_offload_param:
                impl.offload_fsdp_model_to_cpu(self.module)
            impl.log_gpu_memory_usage("After offload_fsdp_model_to_cpu", logger=impl.logger)
            _log_sync(dithered, first, host)

    _merged_lora_per_tensor_param._pear_dither = True
    impl.FSDPEngine._merged_lora_per_tensor_param = _merged_lora_per_tensor_param


def _install_host_cache_bound() -> None:
    """Wraps FSDPEngine.forward_step (one micro-batch's forward; see the module's text, 3)."""
    cap = float(os.environ.get(HOST_CACHE_VARIABLE) or 0)
    impl = sys.modules.get(ENGINE_MODULE)
    if cap <= 0 or impl is None or getattr(impl.FSDPEngine.forward_step, "_pear_host_cache", False):
        return
    inner = impl.FSDPEngine.forward_step

    @functools.wraps(inner)
    def forward_step(self, *args, **kwargs):
        # the previous micro-batch's backward is over: its offloaded activations are back in PyTorch's cache, but
        # for those no backward took back
        drop_pending(self)
        if resident_gb() > cap:
            empty_host_cache()
            HOST_CACHE["emptied_in_update"] += 1
        return inner(self, *args, **kwargs)

    forward_step._pear_host_cache = True
    impl.FSDPEngine.forward_step = forward_step


def _log_sync(dithered: int, first: dict | None, host: dict) -> None:
    path = os.environ.get("PEAR_LORA_DITHER_LOG")
    if not path:
        return
    try:  # a diagnostic: it never fails a sync
        with open(path, "a") as file:
            file.write(json.dumps({"time": round(time.time(), 1), "pid": os.getpid(), "host": host,
                                   "dithered_tensors": dithered, "first": first}) + "\n")
    except OSError:
        pass


_install()
