import logging
import os
import tempfile
import time
from contextlib import contextmanager

import torch
import torch.distributed as dist

from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.torchtitan_utils import compat
from miles.backends.torchtitan_utils.args_namespace import TorchtitanArgsNamespace
from miles.backends.torchtitan_utils.checkpoint_paths import latest_torchtitan_step_dir
from miles.backends.torchtitan_utils.compile_warmup import warmup_shard
from miles.backends.torchtitan_utils.config import build_trainer_config
from miles.backends.torchtitan_utils.hf_export import save_hf_checkpoint
from miles.backends.torchtitan_utils.hf_weight_iterator import TitanHfWeightIterator
from miles.backends.torchtitan_utils.lora_checkpoint import TorchtitanLoraCheckpoint
from miles.backends.torchtitan_utils.optimizer_state_on_disk import setup_adam_state_on_disk
from miles.backends.torchtitan_utils.parallel import create_titan_parallel_state, parallelism_context_from_config
from miles.backends.torchtitan_utils.routing_replay import install as install_routing_replay
from miles.backends.torchtitan_utils.routing_replay import router_top_k
from miles.backends.torchtitan_utils.trainer import TitanTrainer
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import read_training_state
from miles.backends.training_utils.checkpoint.pending_save import PendingSave
from miles.backends.training_utils.loss.hub.response_layout import response_layout_type
from miles.backends.training_utils.parallel import get_parallel_state, set_parallel_state
from miles.backends.training_utils.replay.routing_replay import enable as enable_routing_replay
from miles.backends.training_utils.torch_native.actor import TorchNativeTrainRayActor
from miles.backends.training_utils.torch_native.step_runner import StepRunner
from miles.platforms import current_platform
from miles.utils.args.runtime import TrainerConfig
from miles.utils.context_utils import with_defer
from miles.utils.disk_backed_tensor import optimizer_state_dir_root
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.lora.utils import is_lora_enabled
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

logger = logging.getLogger(__name__)


def _steps_per_rollout(args: TrainerConfig) -> int:
    return max(args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size, 1)


class TorchtitanTrainRayActor(TorchNativeTrainRayActor):
    backend_name = "torchtitan"

    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:  # type: ignore[override]
        assert ckpt_load_config is None, "torchtitan backend does not support checkpoint healing"
        assert isinstance(args.backend, TorchtitanArgsNamespace)
        compat.install()
        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)
        assert indep_dp_info.quorum_id == 0
        assert indep_dp_store_addr is None

        assert recv_ckpt_src_rank is None, "torchtitan backend does not support checkpoint healing"
        assert not with_opd_teacher, "torchtitan backend does not support on-policy distillation yet"

        config = build_trainer_config(
            args,
            hf_assets_path=args.hf_checkpoint,
            lr_total_steps=args.num_rollout * _steps_per_rollout(args),
            dump_subdir="actor",
            with_lora=is_lora_enabled(args),
        )

        enable_routing_replay(args)

        if args.debug_rollout_only:
            set_parallel_state(
                create_titan_parallel_state(
                    parallelism_context_from_config(config.parallelism, output_dir=config.output_dir)
                )
            )
            return 0

        self.prof = TrainProfiler(args)
        self.load_hf_assets()

        self.trainer = TitanTrainer(config)
        self.model_parts = self.trainer.model_parts
        self.optimizers = self.trainer.optimizers.optimizers
        self.align_token_side_channel = self.trainer.align_token_side_channel
        # a layout that scores each CP rank's own logit rows needs no [T, V] gather
        self._gather_cp_logits = not response_layout_type(args).scores_logit_row_shards
        self.trainer.configure_loss_reduction(gather_cp_logits=self._gather_cp_logits)
        self.trainer.set_tiled_sft_loss(args.loss_type == "sft_loss")
        # actor train and actor log-probs differ in grad mode; the frozen ref model differs in requires_grad
        actor_passes = 1 if (args.skip_actor_forward_only or args.loss_type == "sft_loss") else 2
        self.trainer.configure_fixed_shape_compile(num_passes=actor_passes + int(with_ref))
        set_parallel_state(
            create_titan_parallel_state(self.trainer.parallelism, is_pp_last_stage=self.trainer.has_last_stage())
        )
        install_routing_replay(self.trainer.model_parts)

        # torchtitan shards sequences inside the model, so CP peers hold the same rollout data
        cp_mesh = self.trainer.parallelism.get_optional_mesh("cp")
        cp_rank0 = cp_mesh is None or dist.get_rank(cp_mesh.get_group()) == 0
        self.dumps_train_data = cp_rank0
        if args.true_on_policy_mode:
            from miles.backends.torchtitan_utils import true_on_policy

            # the trainer pads each microbatch's tail, which is one more sequence
            self.max_samples_per_microbatch = true_on_policy.MAX_SEQUENCES - 1
        if cp_rank0 and get_parallel_state().is_metrics_rank:
            init_tracking(args, primary=False)

        _load_initial_checkpoint(
            self.trainer.engine,
            load=args.backend.load,
            model_parts=self.model_parts,
            device=self.trainer.device,
            require_row_norm_targets=bool(getattr(args.backend, "titan_row_norm_projection", False)),
        )
        self._maybe_attach_vision_tower(self.model_parts, args.hf_checkpoint, device=self.trainer.device)
        iteration = None
        # only saves and --lora-adapter-path use it, and building it probes the layout collectively
        if is_lora_enabled(args) and (args.backend.save is not None or args.lora_adapter_path is not None):
            self._lora_checkpoint = TorchtitanLoraCheckpoint(self.trainer, args, _steps_per_rollout(args))
            if args.lora_adapter_path is not None:
                iteration = self._lora_checkpoint.restore()
        # after the restore, which may set the step
        start_rollout_id = self.trainer.step // _steps_per_rollout(args) if iteration is None else iteration + 1
        # after the restore: setup keeps the moments it wrote
        if args.stream_optimizer_state_to_disk:
            setup_adam_state_on_disk(self.optimizers, state_dir_root=optimizer_state_dir_root(args))

        if with_ref:
            self.ref_runner = self._build_ref_runner(args)

        self.weight_updater = self._build_weight_updater(self.trainer, TitanHfWeightIterator.build)

        if args.compile_warmup:
            self._compile_warmup()

        clear_memory()
        if args.offload_train:
            self.sleep()
        start_rollout_id = args.start_rollout_id if args.start_rollout_id is not None else start_rollout_id
        self._restore_published_weight_version(start_rollout_id)
        self.prof.on_init_end()
        return start_rollout_id

    def _maybe_attach_vision_tower(self, model_parts, hf_checkpoint: str, *, device: torch.device) -> None:
        if not self.args.multimodal_token_space_processing or self.args.backend.titan_model_name != "inkling2":
            return
        import json
        from pathlib import Path

        from miles.backends.torchtitan_utils.models.inkling2.vision import (
            IMAGE_PLACEHOLDER_TOKEN,
            IMAGE_PLACEHOLDER_TOKEN_ID,
            load_frozen_inkling2_vision_tower,
        )

        config_path = Path(hf_checkpoint) / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Inkling2 checkpoint {hf_checkpoint} is missing config.json")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(cfg.get("vision_config"), dict):
            raise ValueError(
                f"--multimodal-token-space-processing with --titan-model-name inkling2 requires vision_config "
                f"in {config_path}"
            )
        image_token_id = IMAGE_PLACEHOLDER_TOKEN_ID
        tokenizer = getattr(self, "tokenizer", None)
        if tokenizer is not None:
            resolved = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER_TOKEN)
            if resolved is not None and resolved != getattr(tokenizer, "unk_token_id", None):
                image_token_id = int(resolved)
        tower = load_frozen_inkling2_vision_tower(hf_checkpoint, device=device)
        model_parts[0].attach_frozen_vision_tower(tower, image_placeholder_token_id=image_token_id)
        logger.info("Attached frozen Inkling2 vision tower on %s", device)

    def _move_vision_towers(self, model_parts, *, to_host: bool) -> None:
        towers = [part.__dict__.get("vision_tower") for part in model_parts if part.__dict__.get("vision_tower") is not None]
        if not towers:
            return
        target = torch.device("cpu") if to_host else current_platform.current_device()
        for tower in towers:
            tower.to(target)

    def _move_train_state(self, *, to_host: bool) -> None:
        self._move_vision_towers(self.model_parts, to_host=to_host)
        if not self.args.backend.optimizer_cpu_offload:
            super()._move_train_state(to_host=to_host)
            return
        # the training state already lives on the host; moving it would pull it all onto the GPU on wake
        where = "host" if to_host else "device"
        print_memory(f"before releasing the GPU cache for {where}")
        clear_memory()
        dist.barrier(group=get_gloo_group())
        print_memory(f"after releasing the GPU cache for {where}")

    def _compile_warmup(self) -> None:
        """Compile the first step's programs on a synthetic batch, before the engines are up."""
        start = time.monotonic()
        num_samples = self.args.backend.global_batch_size // get_parallel_state().effective_dp.size
        # the engine's rows: a stream per decoder layer (as rollout decodes them), top-k wide
        routed_experts_shape = (
            (self.args.backend.num_layers, router_top_k(self.model_parts))
            if self.args.use_rollout_routing_replay
            else None
        )
        self._compile_warmup_passes(warmup_shard(num_samples, routed_experts_shape=routed_experts_shape))
        logger.info(f"Compiled the first step's programs in {time.monotonic() - start:.1f} s")

    def _step_runner(self):
        return self.trainer.step_runner()

    def _build_ref_runner(self, args: TrainerConfig) -> StepRunner:
        if not args.ref_load:
            raise ValueError("--ref-load is required to build a torchtitan reference model")
        ref_config = build_trainer_config(args, hf_assets_path=args.ref_load, lr_total_steps=1, dump_subdir="ref")
        ref_trainer = TitanTrainer(ref_config, parallelism=self.trainer.parallelism)
        ref_trainer.configure_loss_reduction(gather_cp_logits=self._gather_cp_logits)
        ref_trainer.engine.load_checkpoint()
        self._maybe_attach_vision_tower(ref_trainer.model_parts, args.ref_load, device=torch.device("cpu"))
        for part in ref_trainer.model_parts:
            part.eval()
            part.requires_grad_(False)
            part.cpu()
        torch.accelerator.empty_cache()
        self._ref_parts = ref_trainer.model_parts
        logger.info(f"Built a torchtitan reference trainer from {args.ref_load}; it lives on the host between passes")
        return ref_trainer.step_runner()

    @contextmanager
    def _ref_context(self):
        for part in self._ref_parts:
            part.to(current_platform.current_device())
        self._move_vision_towers(self._ref_parts, to_host=False)
        try:
            yield
        finally:
            self._move_vision_towers(self._ref_parts, to_host=True)
            for part in self._ref_parts:
                part.cpu()
            torch.accelerator.empty_cache()

    def _restore_published_weight_version(self, start_rollout_id: int) -> None:
        # the rollout side resumes from the adapter's save, which --load may not be
        training_state = (
            None if self.args.lora_adapter_path is None else read_training_state(self.args.lora_adapter_path)
        )
        # adapters saved before the version was recorded lack it
        if (
            training_state is not None
            and "weight_version" in training_state
            and training_state["iteration"] == start_rollout_id - 1
        ):
            self._published_weight_version = training_state["weight_version"]
            return
        super()._restore_published_weight_version(start_rollout_id)

    def _save_checkpoint(self, rollout_id: int, *, save_root: str) -> PendingSave | None:
        if is_lora_enabled(self.args):
            self._lora_checkpoint.save(rollout_id, save_root=save_root, weight_version=self._published_weight_version)
            return None
        if self.args.save_hf is not None:
            from pathlib import Path

            hf_dst = self.args.save_hf.format(rollout_id=rollout_id)
            hf_p = Path(hf_dst).resolve()
            checkpointer = self.trainer.engine.checkpointer
            for root in (save_root, self.args.backend.save):
                if root:
                    root_p = Path(root).resolve()
                    titan_p = root_p / "torchtitan"
                    if hf_p == root_p or root_p.is_relative_to(hf_p) or hf_p.is_relative_to(titan_p) or titan_p.is_relative_to(hf_p):
                        raise ValueError(
                            f"Formatted --save-hf destination {hf_p} overlaps DCP checkpoint tree under {root_p}; "
                            "use a disjoint directory for --save-hf"
                        )
            ckpt_folder = getattr(checkpointer, "folder", None)
            if ckpt_folder:
                ckpt_p = Path(ckpt_folder).resolve()
                if hf_p == ckpt_p or hf_p.is_relative_to(ckpt_p) or ckpt_p.is_relative_to(hf_p):
                    raise ValueError(
                        f"Formatted --save-hf destination {hf_p} overlaps checkpointer folder {ckpt_p}; "
                        "use a disjoint directory for --save-hf"
                    )
            save_hf_checkpoint(
                self.trainer,
                hf_checkpoint=self.args.hf_checkpoint,
                path=hf_dst,
            )
        checkpointer = self.trainer.engine.checkpointer
        # save_root holds the layout --save would: <root>/torchtitan/<role>/checkpoint/step-N
        folder = os.path.join(save_root, os.path.relpath(checkpointer.folder, self.args.backend.save))
        with _checkpointer_folder(checkpointer, folder):
            self.trainer.engine.save_checkpoint(last_step=not self.args.backend.async_save)
        model_parts = getattr(self, "model_parts", None)
        if model_parts is not None:
            _save_row_norm_targets(model_parts, folder=folder)
        if checkpointer.save_future is None:
            return None
        # else torchtitan's next save re-raises a failure finalize_save already reported
        future, checkpointer.save_future = checkpointer.save_future, None
        return PendingSave(futures=[future], publish=lambda: None)

    def eval_offline_val_nll(self, rollout_id: int, *, step: int, epoch: float) -> dict[str, float | int] | None:
        val_dir = getattr(self.args.backend, "titan_val_nll_dir", None)
        if not val_dir:
            return None
        from pathlib import Path

        from miles.backends.torchtitan_utils.offline_val_nll import OfflineValNllDataset, evaluate_offline_val_nll

        cache = getattr(self, "_offline_val_nll_dataset", None)
        if cache is None or str(cache.val_dir) != str(val_dir):
            cache = OfflineValNllDataset(Path(val_dir))
            self._offline_val_nll_dataset = cache
        out_dir_raw = getattr(self.args.backend, "titan_val_nll_out_dir", None)
        if out_dir_raw:
            out_dir = Path(out_dir_raw)
        elif self.args.backend.save:
            out_dir = Path(self.args.backend.save).resolve().parent / "val_nll"
        else:
            out_dir = None
        tile_size = int(getattr(self.args.backend, "titan_val_nll_tile_size", 1024) or 1024)
        return evaluate_offline_val_nll(
            self.model_parts[0],
            cache,
            device=self.trainer.device,
            step=step,
            epoch=epoch,
            tile_size=tile_size,
            out_dir=out_dir,
            max_context_length=self.trainer.config.training.max_context_length,
            parallelism=self.trainer.parallelism,
            reshard_fn=self.trainer._reshard_kept_params,
        )


def _row_norm_targets_path(folder: str, rank: int) -> str:
    return os.path.join(folder, f"row_norm_targets_rank{rank}.pt")


def _save_row_norm_targets(model_parts, *, folder: str) -> None:
    payload = [
        {k: v.detach().cpu() for k, v in getattr(part, "_row_norm_targets", {}).items()} for part in model_parts
    ]
    if not any(payload):
        return
    os.makedirs(folder, exist_ok=True)
    rank = dist.get_rank() if dist.is_initialized() else 0
    dst = _row_norm_targets_path(folder, rank)
    tmp = f"{dst}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, dst)


def _restore_row_norm_targets(
    model_parts, *, folder: str, device: torch.device, required: bool = False
) -> bool:
    rank = dist.get_rank() if dist.is_initialized() else 0
    src = _row_norm_targets_path(folder, rank)
    if not os.path.isfile(src):
        if required:
            raise FileNotFoundError(
                f"Expected saved row_norm_targets file {src} when resuming with --titan-row-norm-projection"
            )
        return False
    payload = torch.load(src, map_location="cpu", weights_only=True)
    for part, saved in zip(model_parts, payload, strict=True):
        if hasattr(part, "_row_norm_targets"):
            if required and not saved:
                raise ValueError(f"Saved row_norm_targets file {src} is empty for a model part")
            if required and hasattr(part, "named_parameters"):
                from miles.backends.torchtitan_utils.models.inkling2.model import _ROW_NORM_PARAM

                expected = {n for n, p in part.named_parameters() if p.ndim >= 2 and _ROW_NORM_PARAM.search(n)}
                missing = sorted(expected - set(saved.keys()))
                if missing:
                    raise ValueError(
                        f"Saved row_norm_targets file {src} is missing {len(missing)} projected param(s), "
                        f"first missing: {missing[:5]}"
                    )
            if saved:
                part._row_norm_targets = {k: v.to(device=device) for k, v in saved.items()}
    return True


def _resolve_row_norm_folder(load: str | None, engine) -> str | None:
    if load:
        step_dir = latest_torchtitan_step_dir(load, "actor")
        if step_dir is not None:
            return os.path.dirname(step_dir)
        # Direct step-N or checkpoint folder fallback
        if os.path.basename(load).startswith("step-"):
            return os.path.dirname(load)
        return load
    folder = getattr(getattr(engine, "checkpointer", None), "folder", None)
    if folder and os.path.isdir(folder):
        has_completed = any(
            name.startswith("step-") and os.path.isfile(os.path.join(folder, name, ".metadata"))
            for name in os.listdir(folder)
        )
        if has_completed:
            return folder
    return None


def _load_initial_checkpoint(
    engine,
    *,
    load: str | None,
    model_parts=None,
    device: torch.device | None = None,
    require_row_norm_targets: bool = False,
) -> None:
    row_norm_folder = _resolve_row_norm_folder(load, engine)
    if load is None:
        engine.load_checkpoint()
    else:
        # empty folder: torchtitan loads the step --load names, not the newest step under --save
        with tempfile.TemporaryDirectory() as empty_folder, _checkpointer_folder(engine.checkpointer, empty_folder):
            engine.load_checkpoint()
    if model_parts is not None and device is not None and row_norm_folder is not None:
        # Only enforce required=True when a resumed step actually exists on disk.
        step_exists = any(
            name.startswith("step-") and os.path.isfile(os.path.join(row_norm_folder, name, ".metadata"))
            for name in (os.listdir(row_norm_folder) if os.path.isdir(row_norm_folder) else ())
        )
        _restore_row_norm_targets(
            model_parts, folder=row_norm_folder, device=device, required=require_row_norm_targets and step_exists
        )


@contextmanager
def _checkpointer_folder(checkpointer, folder: str):
    """torchtitan's checkpointer reads ``folder`` when a load picks its step and when a save starts (an async write
    keeps the directory it started with)."""
    previous, checkpointer.folder = checkpointer.folder, folder
    try:
        yield
    finally:
        checkpointer.folder = previous
