"""A whole music video in one process: every shot of a plan through the two-stage audio-to-video pipeline.

What this adds to :mod:`ltx_pipelines.a2vid_two_stage`, without touching the model:

* **One load of each model for the whole song.** Text encoder: every prompt of the plan in one call,
  cached on disk. Transformer: one allocation shared by both stages (``active_weights``); all the
  first stages run, then the distilled LoRA is switched in place and all the second stages run.
  The video decoder runs after the transformer is released.
* **A plan instead of a command line per shot** (JSON, written on the editing machine): for each
  shot its slot on the song, the stem that drives it, the still it starts from and its prompt.
* **Shots that go on from another shot** (``continue``): they start on the frame where the other
  shot's slot ends, so they wait for that shot's MP4 and run in a later wave.
* **Resume.** A shot whose MP4 exists is skipped; latents of finished stages are kept in
  ``<output-dir>/work`` with the random generator's state, so a resumed run draws the same noise.
* **Timing.** ``<output-dir>/timing.tsv``: seconds per shot and phase.

No character LoRA is needed: every shot starts on a still (first frame, strength 1.0). ``--lora``
still works for whoever has one. Shots come out clean: no subtitles, no titles; the cut, the full
mix and the subtitle track are made on the editing machine.

Plan::

    {
      "width": 1280, "height": 704, "fps": 24, "seed": 1, "steps": 30, "pad": 0.34,
      "audio": {"vocals": "audio/song_vocals.wav", "inst": "audio/song_inst.wav"},
      "negative": {"sing": "...", "act": "..."},
      "shots": [
        {"name": "c01", "start": 0.0, "end": 7.1, "audio": "inst", "image": "images/01.png",
         "prompt": "...", "negative": "act"},
        {"name": "c02", "start": 7.1, "end": 12.0, "audio": "inst", "continue": "c01",
         "prompt": "...", "negative": "act"},
        {"name": "c03", "start": 12.0, "end": 16.0, "audio": "inst", "image": "images/03.png",
         "keys": [{"image": "images/03_end.png", "at": "end", "strength": 1.0}],
         "prompt": "...", "negative": "act"}
      ]
    }

``keys`` (optional): stills the shot is guided towards -- guide keyframes, not replaced frames.
``at`` is seconds from the shot's start, or ``"end"`` (default) for the last generated frame
(``pad`` included: give the plan ``"pad": 0`` when the shot must end on the key); ``strength``
defaults to 1.0.

Paths are relative to the plan file. Every top-level number is optional (command line, then the
model's defaults). ``pad``: seconds generated beyond the slot, trimmed in the edit (lengths snap to
8k+1 frames).

Usage::

    python -m ltx_pipelines.music_video --plan plan.json --output-dir out \\
        --checkpoint-path ... --gemma-root ... --distilled-lora ... --spatial-upsampler-path ...
"""

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path

import av
import torch

from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.model.video_vae import AUTO_TILING
from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessorOutput
from ltx_core.types import VideoPixelShape
from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage, _A2VidRunContext, build_a2vid_arg_parser
from ltx_pipelines.chunks import (
    Chunk,
    decode_chunks,
    denoise_chunks,
    generate_uniform_chunks,
    replace_chunks_audio,
    spatially_upsample_chunks,
)
from ltx_pipelines.utils.args import resolve_cli_params
from ltx_pipelines.utils.blocks import PromptEncoder
from ltx_pipelines.utils.constants import STAGE_2_DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import GuidedDenoiser
from ltx_pipelines.utils.media_io import encode_media_segments
from ltx_pipelines.utils.types import ImageConditioningInput, VideoAudio

logger = logging.getLogger(__name__)

DEFAULT_PAD_SECONDS = 0.34
PROMPT_BATCH = 4  # prompts per call of the text encoder


@dataclass(frozen=True)
class Shot:
    """One shot of the plan, paths resolved."""

    name: str
    start: float
    end: float
    audio_path: str
    prompt: str
    negative: str
    image: str | None  # the still it starts from, or None when it goes on from another shot
    continue_from: str | None  # name of the shot it goes on from
    seed: int
    keys: tuple["Key", ...] = ()  # stills that guide later frames (the last one, or any second of the slot)

    @property
    def slot(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Key:
    """A still the shot should pass through: a guide keyframe, not a replaced frame."""

    image: str
    at: float | None  # seconds from the shot's start; None = the last generated frame
    strength: float


@dataclass(frozen=True)
class Plan:
    width: int
    height: int
    fps: float
    steps: int
    pad: float
    shots: tuple[Shot, ...]

    def shot(self, name: str) -> Shot:
        for shot in self.shots:
            if shot.name == name:
                return shot
        raise KeyError(f"the plan has no shot named {name!r}")


def load_plan(path: str | Path, args: argparse.Namespace) -> Plan:
    """Read the plan; numbers it leaves out come from the command line."""
    path = Path(path)
    root = path.parent
    data = json.loads(path.read_text(encoding="utf-8"))
    audio = {key: str((root / value).resolve()) for key, value in data.get("audio", {}).items()}
    negatives: dict[str, str] = data.get("negative", {})
    seed = int(data.get("seed", args.seed))
    shots: list[Shot] = []
    names: set[str] = set()
    for item in data["shots"]:
        name = item["name"]
        if name in names:
            raise ValueError(f"plan: two shots named {name!r}")
        names.add(name)
        image, goes_on = item.get("image"), item.get("continue")
        if (image is None) == (goes_on is None):
            raise ValueError(f"plan: shot {name!r} needs exactly one of 'image' and 'continue'")
        if goes_on is not None and goes_on not in names:
            raise ValueError(f"plan: shot {name!r} goes on from {goes_on!r}, which is not an earlier shot")
        stem = item["audio"]
        negative = item.get("negative", args.negative_prompt)
        keys = []
        for key in item.get("keys", []):
            at = key.get("at", "end")
            keys.append(
                Key(
                    image=str((root / key["image"]).resolve()),
                    at=None if at == "end" else float(at),
                    strength=float(key.get("strength", 1.0)),
                )
            )
        shots.append(
            Shot(
                name=name,
                start=float(item["start"]),
                end=float(item["end"]),
                audio_path=audio.get(stem) or str((root / stem).resolve()),
                prompt=item["prompt"],
                negative=negatives.get(negative, negative),
                image=None if image is None else str((root / image).resolve()),
                continue_from=goes_on,
                seed=int(item.get("seed", seed)),
                keys=tuple(keys),
            )
        )
    for shot in shots:
        for file in (shot.audio_path, shot.image, *(key.image for key in shot.keys)):
            if file is not None and not Path(file).is_file():
                raise FileNotFoundError(f"plan: shot {shot.name!r}: {file} does not exist")
    return Plan(
        width=int(data.get("width", args.width)),
        height=int(data.get("height", args.height)),
        fps=float(data.get("fps", args.frame_rate)),
        steps=int(data.get("steps", args.num_inference_steps)),
        pad=float(data.get("pad", DEFAULT_PAD_SECONDS)),
        shots=tuple(shots),
    )


class CachedPromptEncoder:
    """A :class:`PromptEncoder` that keeps every encoding on disk, keyed by the text.

    :meth:`prime` encodes whatever a list of prompts lacks in one call -- one load of the text
    encoder for the whole plan, none at all on a resumed run.
    """

    def __init__(self, inner: PromptEncoder, cache_dir: Path, device: torch.device) -> None:
        self._inner = inner
        self._dir = cache_dir
        self._device = device
        self._memory: dict[str, EmbeddingsProcessorOutput] = {}
        cache_dir.mkdir(parents=True, exist_ok=True)

    def _file(self, prompt: str) -> Path:
        return self._dir / f"prompt_{hashlib.sha1(prompt.encode('utf-8')).hexdigest()}.pt"

    def _lookup(self, prompt: str) -> EmbeddingsProcessorOutput | None:
        hit = self._memory.get(prompt)
        if hit is None and self._file(prompt).is_file():
            stored = torch.load(self._file(prompt), map_location=self._device, weights_only=True)
            hit = EmbeddingsProcessorOutput(stored["video"], stored.get("audio"), stored["mask"])
            self._memory[prompt] = hit
        return hit

    def prime(self, prompts: list[str]) -> int:
        """Encode the prompts not yet cached; returns how many that was."""
        missing = [p for p in dict.fromkeys(prompts) if self._lookup(p) is None]
        # The encoder keeps every layer's hidden states of a batch: a whole plan at once does not fit.
        for at in range(0, len(missing), PROMPT_BATCH):
            batch = missing[at : at + PROMPT_BATCH]
            for prompt, out in zip(batch, self._inner(batch), strict=True):
                stored = {"video": out.video_encoding.cpu(), "mask": out.attention_mask.cpu()}
                if out.audio_encoding is not None:
                    stored["audio"] = out.audio_encoding.cpu()
                torch.save(stored, self._file(prompt))
                self._memory[prompt] = out
        return len(missing)

    def __call__(self, prompts: list[str], **_: object) -> list[EmbeddingsProcessorOutput]:
        self.prime(list(prompts))
        return [self._memory[p] for p in prompts]


@dataclass
class _ShotRun:
    """A shot on its way through the phases."""

    shot: Shot
    image: str
    ctx: _A2VidRunContext
    chunks: list[Chunk]  # one chunk: the planned one, then stage 1's, then stage 2's
    stage: int = 0  # how many stages are done


class MusicVideoPipeline(A2VidPipelineTwoStage):
    """Runs a :class:`Plan`; see the module docstring."""

    def __init__(self, *args: object, work_dir: Path, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._work = work_dir
        self.max_batch_size = 1  # guidance passes of a step run together, up to this many
        work_dir.mkdir(parents=True, exist_ok=True)
        # One transformer allocation for both stages: stage 2 rewrites only what the distilled LoRA touches.
        shared: dict[str, torch.Tensor] = {}
        self.stage_1 = self.stage_1.with_active_weights(shared)
        self.stage_2 = self.stage_2.with_active_weights(shared)
        self.prompt_encoder = CachedPromptEncoder(self.prompt_encoder, work_dir, self.device)

    # -- files ---------------------------------------------------------------------------

    def _latent_file(self, shot: Shot, stage: int) -> Path:
        return self._work / f"{shot.name}.s{stage}.pt"

    def _save_stage(self, run: _ShotRun) -> None:
        file = self._latent_file(run.shot, run.stage)
        part = file.with_suffix(".part")
        torch.save({"video": run.chunks[0].video.cpu(), "generator": run.ctx.generator.get_state()}, part)
        part.replace(file)

    def _load_stage(self, run: _ShotRun) -> None:
        """Pick a shot up where a previous run left it: the latest stage's latent and the generator's state."""
        for stage in (2, 1):
            file = self._latent_file(run.shot, stage)
            if file.is_file():
                stored = torch.load(file, map_location="cpu", weights_only=True)
                video = stored["video"].to(device=self.device, dtype=run.chunks[0].video.dtype)
                run.ctx.generator.set_state(stored["generator"])
                run.chunks = [replace(run.chunks[0], video=video)]
                run.stage = stage
                return

    # -- phases --------------------------------------------------------------------------

    def _prepare(self, plan: Plan, shot: Shot, image: str) -> _ShotRun:
        ctx = self._prepare_run(
            prompt=shot.prompt,
            negative_prompt=shot.negative,
            seed=shot.seed,
            height=plan.height,
            width=plan.width,
            num_frames=None,
            frame_rate=plan.fps,
            images=[ImageConditioningInput.at(image, 0, 1.0)],
            color_space=None,
            audio_path=shot.audio_path,
            audio_start_time=shot.start,
            audio_max_duration=shot.slot + plan.pad,
            vae_dtype=None,
            tiling_config=AUTO_TILING,
            enhance_prompt=False,
            enhance_static_cache=False,
        )
        if shot.keys:
            # the frame count is known only now (it follows the audio): place the guides on it
            last = ctx.num_frames - 1
            guides = [
                ImageConditioningInput.guide(
                    key.image, last if key.at is None else min(last, max(1, round(key.at * plan.fps))), key.strength
                )
                for key in shot.keys
            ]
            ctx = replace(ctx, images=[*ctx.images, *self.image_conditioner.load_conditionings(guides, None)])
            logger.info(
                "shot %s: %d frames, guides at %s", shot.name, ctx.num_frames, [g.binding.frame_idx for g in guides]
            )
        target = VideoPixelShape(
            batch=1, frames=ctx.num_frames, height=ctx.stage_1_height, width=ctx.stage_1_width, fps=plan.fps
        )
        chunks = list(
            generate_uniform_chunks(
                target=target,
                context=VideoAudio(video=ctx.v_context_p, audio=ctx.a_context_p),
                device=self.device,
                dtype=ctx.dtype,
                config=ctx.chunk_config,
                video_scale_factors=self.stage_1.video_scale_factors,
                audio_latent=ctx.encoded_audio_latent,
                make_video_conditionings=self._video_conditionings(ctx.images, ctx.num_frames),
            )
        )
        if len(chunks) != 1:
            raise ValueError(f"shot {shot.name!r}: expected one chunk, the planner made {len(chunks)}")
        run = _ShotRun(shot=shot, image=image, ctx=ctx, chunks=chunks)
        self._load_stage(run)
        return run

    def _stage_1(self, run: _ShotRun, sigmas: torch.Tensor, guider: MultiModalGuiderParams, fps: float) -> None:
        run.chunks = list(
            denoise_chunks(
                iter(run.chunks),
                self.stage_1,
                sigmas=sigmas,
                noiser=run.ctx.noiser,
                fps=fps,
                denoiser=GuidedDenoiser(
                    video_guider=MultiModalGuider(params=guider, negative_context=run.ctx.v_context_n),
                    audio_guider=MultiModalGuider(params=MultiModalGuiderParams()),
                ),
                freeze_audio=True,
                max_batch_size=self.max_batch_size,
            )
        )
        run.stage = 1
        self._save_stage(run)

    def _stage_2(self, run: _ShotRun, sigmas: torch.Tensor, fps: float) -> None:
        upscaled = spatially_upsample_chunks(iter(run.chunks), self.upsampler)
        run.chunks = list(
            denoise_chunks(upscaled, self.stage_2, sigmas=sigmas, noiser=run.ctx.noiser, fps=fps, freeze_audio=True)
        )
        run.stage = 2
        self._save_stage(run)

    def _decode(self, run: _ShotRun, fps: float, output: Path) -> None:
        decoded = decode_chunks(
            iter(run.chunks),
            self.video_decoder,
            audio_decoder=None,
            fps=fps,
            tiling_config=run.ctx.tiling_config,
            generator=run.ctx.generator,
            dtype=run.ctx.vae_dtype,
        )
        part = output.with_name(output.stem + ".part.mp4")
        encode_media_segments(
            replace_chunks_audio(decoded, run.ctx.source_audio, fps),
            fps=fps,
            output_path=str(part),
            video_chunks_number=None,
        )
        part.replace(output)

    # -- the plan ------------------------------------------------------------------------

    def _first_frame(self, plan: Plan, shot: Shot, output_dir: Path) -> str | None:
        """The still a shot starts from, or None while the shot it goes on from has no MP4 yet."""
        if shot.image is not None:
            return shot.image
        before = plan.shot(shot.continue_from)
        source = output_dir / f"{before.name}.mp4"
        if not source.is_file():
            return None
        still = self._work / f"{shot.name}_first.png"
        if not still.is_file():
            save_frame(source, round(before.slot * plan.fps), still)
        return str(still)

    def run(  # noqa: PLR0913
        self,
        plan: Plan,
        output_dir: Path,
        video_guider_params: MultiModalGuiderParams,
        stage_2_sigmas: torch.Tensor = STAGE_2_DISTILLED_SIGMAS,
        only: set[str] | None = None,
    ) -> int:
        """Generate every shot of the plan that has no MP4 yet; returns how many are still missing."""
        output_dir.mkdir(parents=True, exist_ok=True)
        timing = _Timing(output_dir / "timing.tsv")
        sigmas_1 = self._scheduler.execute(steps=plan.steps).to(dtype=torch.float32, device=self.device)
        sigmas_2 = stage_2_sigmas.to(dtype=torch.float32, device=self.device)
        wanted = [s for s in plan.shots if only is None or s.name in only]

        with timing("-", "prompts"):
            new = self.prompt_encoder.prime([text for s in wanted for text in (s.prompt, s.negative)])
        logger.info("prompts: %d encoded, the rest from the cache", new)

        wave = 0
        while True:
            wave += 1
            ready = [
                (shot, image)
                for shot in wanted
                if not (output_dir / f"{shot.name}.mp4").is_file()
                and (image := self._first_frame(plan, shot, output_dir)) is not None
            ]
            if not ready:
                break
            logger.info("wave %d: %d shots", wave, len(ready))
            runs: list[_ShotRun] = []
            for shot, image in ready:
                with timing(shot.name, "prepare"):
                    runs.append(self._prepare(plan, shot, image))
            for run in runs:
                if run.stage < 1:
                    with timing(run.shot.name, "stage1"):
                        self._stage_1(run, sigmas_1, video_guider_params, plan.fps)
            for run in runs:
                if run.stage < 2:  # noqa: PLR2004
                    with timing(run.shot.name, "stage2"):
                        self._stage_2(run, sigmas_2, plan.fps)
            self.stage_2.release_transformer()  # the decoder gets the whole card
            for run in runs:
                with timing(run.shot.name, "decode"):
                    self._decode(run, plan.fps, output_dir / f"{run.shot.name}.mp4")
            del runs
        missing = [s.name for s in wanted if not (output_dir / f"{s.name}.mp4").is_file()]
        if missing:
            logger.warning("not generated (the shot they go on from is missing): %s", ", ".join(missing))
        return len(missing)


def save_frame(video: Path, index: int, still: Path) -> None:
    """Write frame ``index`` of ``video`` (its last frame when it is shorter) as a PNG."""
    frame = None
    with av.open(str(video)) as container:
        for number, decoded in enumerate(container.decode(video=0)):
            frame = decoded
            if number >= index:
                break
    if frame is None:
        raise ValueError(f"{video} has no video frames")
    part = still.with_suffix(".part.png")
    frame.to_image().save(part)
    part.replace(still)


class _Timing:
    """Seconds per shot and phase, appended to a TSV as they happen."""

    def __init__(self, path: Path) -> None:
        self._path = path
        if not path.is_file():
            path.write_text("shot\tphase\tseconds\n", encoding="utf-8")

    def __call__(self, shot: str, phase: str) -> "_Timing":
        self._shot, self._phase = shot, phase
        return self

    def __enter__(self) -> None:
        self._t0 = time.perf_counter()

    def __exit__(self, exc_type: object, *_: object) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - self._t0
        if exc_type is None:
            with self._path.open("a", encoding="utf-8") as f:
                f.write(f"{self._shot}\t{self._phase}\t{seconds:.2f}\n")
            logger.info("== %s %s: %.1f s", self._shot, self._phase, seconds)


def build_arg_parser() -> argparse.ArgumentParser:
    """The two-stage audio-to-video flags, with the per-shot ones replaced by a plan."""
    parser = build_a2vid_arg_parser(resolve_cli_params())
    for action in parser._actions:
        if {"--prompt", "--output-path", "--audio-path"} & set(action.option_strings):
            action.required = False
            action.help = argparse.SUPPRESS  # per shot: they come from the plan
    parser.add_argument("--plan", type=str, required=True, help="The shot plan (JSON; see the module docstring).")
    parser.add_argument("--output-dir", type=str, required=True, help="Where the shots' MP4s and work files go.")
    parser.add_argument("--shots", type=str, nargs="+", default=None, help="Only these shots (names in the plan).")
    return parser


@torch.inference_mode()
def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = build_arg_parser().parse_args()
    plan = load_plan(args.plan, args)
    output_dir = Path(args.output_dir)
    pipeline = MusicVideoPipeline(
        model_paths=args.model_paths,
        distilled_lora=args.distilled_lora,
        spatial_upsampler_path=args.spatial_upsampler_path,
        loras=tuple(args.lora) if args.lora else (),
        quantization=args.quantization,
        compilation_config=args.compile,
        offload_mode=args.offload_mode,
        diffvae_optimization=args.diffvae_optimization,
        work_dir=output_dir / "work",
    )
    pipeline.max_batch_size = args.max_batch_size
    missing = pipeline.run(
        plan,
        output_dir,
        MultiModalGuiderParams(
            cfg_scale=args.video_cfg_guidance_scale,
            stg_scale=args.video_stg_guidance_scale,
            rescale_scale=args.video_rescale_scale,
            modality_scale=args.a2v_guidance_scale,
            skip_step=args.video_skip_step,
            stg_blocks=args.video_stg_blocks,
        ),
        only=set(args.shots) if args.shots else None,
    )
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
