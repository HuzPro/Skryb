"""Time Qwen3-ASR and Parakeet on this PC's Intel graphics, NPU and CPU, one line per number.

    python scripts\\check_intel.py [--models DIR] [--only what,decoder,encoder,parakeet,clips,start] [--pause 5]

Needs Qwen3-ASR 1.7B and Phonon 2.5 downloaded in Skryb, and Skryb closed. The first run compiles everything
from scratch and takes 5 to 30 minutes; it opens no window and changes no setting.

- what:     the devices, their drivers, and whether the graphics have matrix units
- decoder:  Qwen's decoder: compile, load from cache, a 155-token prompt, a pass over 1 and 16 tokens
- encoder:  Qwen's audio encoder, one 8 s window
- parakeet: the 10 s Parakeet encoder, compiled whole, folded, and with the weights left out of the compiled file,
            and how far its output is from the CPU's; with --ready FILE also a file that another PC compiled
- clips:    spoken passages through the whole engine, with and without Phonon's draft: the wait, and wrong words
- start:    a new process from nothing to a loaded model, with everything in the cache
"""

import argparse
import ctypes
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
import check_npu as speech  # noqa: E402

from skryb.core.paths import AppPaths  # noqa: E402
from skryb.recording.audio_segment import AudioSegment  # noqa: E402
from skryb.transcription import openvino_parakeet_adapter as parakeet  # noqa: E402
from skryb.transcription import openvino_qwen3_asr_adapter as qwen  # noqa: E402
from skryb.transcription.hf_model_manager import loadable_snapshot_dir  # noqa: E402
from skryb.transcription.model_info import get_model_info  # noqa: E402
from skryb.transcription.openvino_devices import CPU, NPU, NPU_CONFIG, intel_graphics  # noqa: E402
from skryb.transcription.openvino_graph import opset  # noqa: E402
from skryb.transcription.openvino_qwen3_asr_graph import build  # noqa: E402

_CHECKS = ("what", "decoder", "encoder", "parakeet", "clips", "start")
_PROMPT_TOKENS, _WIDTH = 155, 2048
_FOLDED = {**NPU_CONFIG, **parakeet._FOLDED}
_SMALL_FILE = {**NPU_CONFIG, "CACHE_MODE": "OPTIMIZE_SIZE"}  # the weights stay in the graph's own file
_NO_TURBO = {"NPU_TURBO": "NO", "MODEL_PRIORITY": "MEDIUM"}
_BEST = {"NPUW_LLM_GENERATE_HINT": "BEST_PERF"}  # Intel: faster passes for a slower compile


def main() -> None:
    args = _arguments()
    ov = parakeet.import_openvino()
    core = ov.Core()
    graphics = sum(intel_graphics(core), [])
    devices = args.devices or [*graphics, *(device for device in core.available_devices if device == NPU), CPU]
    qwen_graphs = Path(args.qwen_graphs) if args.qwen_graphs else _qwen_graphs(ov, args.models)
    if "what" in args.only:
        _describe(core, graphics)
    if "decoder" in args.only:
        for device in devices:
            slow = [("decoder compiled slowly", {**qwen._NPU_DECODER_CONFIG, **_BEST})] if args.slow and device == NPU else []
            for label, config in _npu_variants("decoder", device, qwen._NPU_DECODER_CONFIG) + slow:
                _time_decoder(ov, core, qwen_graphs / qwen.DECODER_FILENAME, device, label, config, args.pause)
    if "encoder" in args.only:
        for device in devices:
            folded = [("encoder folded", _FOLDED)] if device == NPU else []
            for label, config in _npu_variants("encoder", device, NPU_CONFIG) + folded:
                feed = {"mel": np.zeros((1, 128, 800), np.float32), "valid": np.array([104], np.int64)}
                path = qwen_graphs / qwen.ENCODER_FILENAME
                compiled = _compile_twice(core, path, device, label, config, lambda c: np.asarray(c(feed)[0]).copy())
                if compiled is not None:
                    _time_runs(f"  {device} {label}, 8 s window", lambda: compiled(feed), args.pause)
    if "parakeet" in args.only:
        _time_parakeet(ov, core, args, devices)
    if "clips" in args.only:
        _time_clips(args.models, devices)
    if "start" in args.only:
        _time_start(args.models)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=None, help="models folder (default: the app's)")
    parser.add_argument("--only", type=lambda text: text.split(","), default=list(_CHECKS))
    parser.add_argument("--devices", nargs="+", help="OpenVINO names, such as GPU NPU CPU (default: all Intel ones)")
    parser.add_argument("--pause", type=float, default=5, help="seconds of idling before a pass, as between dictations")
    parser.add_argument("--slow", action="store_true", help="also time the NPU decoder compiled for speed, which may take 10 minutes")
    parser.add_argument("--ready", type=Path, help="the 10 s Parakeet encoder as another PC compiled it for this NPU")
    parser.add_argument("--qwen-graphs", help=argparse.SUPPRESS)
    parser.add_argument("--parakeet-graph", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.models = args.models or AppPaths().models_dir
    return args


def _describe(core: object, graphics: list[str]) -> None:
    for device in core.available_devices:
        print(f"{device}: {core.get_property(device, 'FULL_DEVICE_NAME')}, {core.get_property(device, 'DEVICE_ARCHITECTURE')}")
        if device.startswith("GPU"):
            able = core.get_property(device, "OPTIMIZATION_CAPABILITIES")
            print(f"  matrix units: {'GPU_HW_MATMUL' in able}, driver {core.get_property(device, 'GPU_DRIVER_VERSION')}"
                  if "GPU_DRIVER_VERSION" in core.get_property(device, "SUPPORTED_PROPERTIES")
                  else f"  matrix units: {'GPU_HW_MATMUL' in able}")
        if device == NPU:
            print(f"  driver {core.get_property('NPU', 'NPU_DRIVER_VERSION')}")
            for name, made_for in (("Core Series 3", "npu=5020;t=1;elf=2.2.0;mi=11.13.0"), ("Lunar Lake", "npu=4000;t=4;elf=1.2.2;mi=11.4.10")):
                needs = {"RUNTIME_REQUIREMENTS": f"meta=2.7;ov=2026.4.1;desc=[compiler=8.4;{made_for}]"}
                try:
                    answer = core.get_property("NPU", "COMPATIBILITY_CHECK", needs)
                except RuntimeError:
                    answer = "this driver can't say"
                print(f"  takes a file that another PC compiled for {name}: {answer}")
    print(f"Graphics Skryb would use: {graphics or 'none'}; it tries Qwen on {qwen.devices(core)} in that order")


def _npu_variants(part: str, device: str, config: dict) -> list[tuple[str, dict]]:
    if device != NPU:
        return [(part, {})]
    return [(f"{part} with turbo", config), (f"{part} without turbo", {**config, **_NO_TURBO})]


def _compile_twice(core: object, source: object, device: str, label: str, config: dict, probe: object) -> object | None:
    """*source* compiled from nothing and then from the cache it left, both timed; None when the device refuses.

    *probe* runs each of the two once: a graphics model loaded from its cache has given wrong results elsewhere.
    """
    with tempfile.TemporaryDirectory(prefix="skryb-intel-", ignore_cleanup_errors=True) as cache:
        options = {**config, "CACHE_DIR": cache, "CACHE_BLOB_ID": 1}
        source = str(source) if isinstance(source, Path) else source
        compiled, seconds, outputs = None, [], []
        try:
            for _ in range(2):
                compiled = None
                free = _free_memory()
                started = time.perf_counter()
                compiled = core.compile_model(source, device, options)
                seconds.append(time.perf_counter() - started)
                outputs.append(probe(compiled))
        except RuntimeError as refusal:
            print(f"  {device} {label}: refused, {str(refusal)[:200]}")
            return None
        size = sum(file.stat().st_size for file in Path(cache).rglob("*") if file.is_file()) / 2**20
        print(f"  {device} {label}: compile {seconds[0]:.1f} s, from the cache {seconds[1]:.2f} s, "
              f"{size:.0f} MB on disk, {free - _free_memory():.0f} MB of memory, "
              f"same output from the cache: {np.array_equal(*outputs)}")
        return compiled


def _free_memory() -> float:
    """MB Windows can still hand out, which graphics and NPU memory count against too."""
    status = (ctypes.c_ulonglong * 8)(64)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(status)
    return status[4] / 2**20


def _time_runs(label: str, run: object, pause: float) -> None:
    run()
    after_pause = []
    for _ in range(4):
        time.sleep(pause)
        after_pause.append(_ms(run))
    print(f"{label}: {statistics.median(_ms(run) for _ in range(12)):.1f} ms back to back, "
          f"{statistics.median(after_pause):.1f} ms after {pause:g} s idle")


def _ms(run: object) -> float:
    started = time.perf_counter()
    run()
    return (time.perf_counter() - started) * 1000


def _time_decoder(ov: object, core: object, path: Path, device: str, label: str, config: dict, pause: float) -> None:
    source = path if device == NPU else core.read_model(str(path))
    if device != NPU:
        qwen.score_last_rows_only(opset(ov), source)
    words = np.random.default_rng(0).normal(0, 0.02, (256, _WIDTH)).astype(np.float32)
    prompt = words[:_PROMPT_TOKENS]
    on_npu = device == NPU
    compiled = _compile_twice(core, source, device, label, config, lambda c: qwen._Decoder(c, on_npu).scores(prompt, 0)[-1].copy())
    if compiled is None:
        return
    decoder = qwen._Decoder(compiled, on_npu)

    def read_prompt(tokens: int = _PROMPT_TOKENS) -> None:
        decoder.start_over()
        decoder.scores(words[:tokens], 0)

    # Graphics are expected to be slow the first time they see a length: they compile kernels for each in the background.
    new, seen = [], []
    for tokens in (101, 187, 233):
        new.append(_ms(lambda: read_prompt(tokens)))
        time.sleep(3)
        seen.append(_ms(lambda: read_prompt(tokens)))
    print(f"  {device} {label}, prompts of 101, 187 and 233 tokens: {', '.join(f'{ms:.0f}' for ms in new)} ms the first time, "
          f"{', '.join(f'{ms:.0f}' for ms in seen)} the second")
    _time_runs(f"  {device} {label}, {_PROMPT_TOKENS}-token prompt", read_prompt, pause)
    for tokens in (1, qwen.PASS_WIDTH):
        _time_runs(f"  {device} {label}, pass over {tokens}", lambda: decoder.scores(prompt[:tokens], _PROMPT_TOKENS), pause)


def _time_parakeet(ov: object, core: object, args: argparse.Namespace, devices: list[str]) -> None:
    graph = Path(args.parakeet_graph) if args.parakeet_graph else _parakeet_graph(args.models)
    frames = parakeet.FIRST_BUCKET_FRAMES
    model = parakeet.at_length(core.read_model(str(graph)), frames)
    noise = np.random.default_rng(0).normal(0, 1, (1, 128, frames)).astype(np.float32)
    feed = [noise, np.array([frames - 100], np.int64)]
    outputs = {}
    for device in sorted(devices, key=lambda name: name != CPU):
        variants = [("parakeet whole", NPU_CONFIG), ("parakeet folded", _FOLDED),
                    ("parakeet small file", _SMALL_FILE)] if device == NPU else [("parakeet", {})]
        for label, config in variants:
            compiled = _compile_twice(core, model, device, label, config, lambda c: np.asarray(c(feed)[0]).copy())
            if compiled is None:
                continue
            _time_runs(f"  {device} {label}, 10 s", lambda: compiled(feed), args.pause)
            outputs[device, label] = np.asarray(compiled(feed)[0]).copy()
            if CPU in devices:
                reference = outputs[CPU, "parakeet"]
                far = np.abs(outputs[device, label] - reference).mean() / np.abs(reference).mean()
                print(f"  {device} {label}: output differs from the CPU's by {100 * far:.1f}%")
    if args.ready:
        _load_ready_made(core, model, args.ready, feed, outputs.get((NPU, "parakeet small file")))


def _load_ready_made(core: object, model: object, file: Path, feed: list, own: np.ndarray | None) -> None:
    """Start with *file* in the cache, as an app would that ships compiled files. OpenVINO deletes one it refuses."""
    with tempfile.TemporaryDirectory(prefix="skryb-intel-", ignore_cleanup_errors=True) as cache:
        inside = Path(shutil.copy2(file, Path(cache) / "1.blob"))
        written = inside.stat().st_mtime_ns
        started = time.perf_counter()
        compiled = core.compile_model(model, NPU, {**_SMALL_FILE, "CACHE_DIR": cache, "CACHE_BLOB_ID": 1})
        seconds = time.perf_counter() - started
        print(f"  NPU parakeet ready-made file: loaded in {seconds:.2f} s, "
              f"{'used as it is' if inside.stat().st_mtime_ns == written else 'REFUSED and compiled again'}, "
              f"same output as this PC's own: {np.array_equal(np.asarray(compiled(feed)[0]), own)}")


def _time_clips(models: Path, devices: list[str]) -> None:
    clips = speech._spoken_passages()
    for device in devices:
        qwen.devices = lambda core, only=device: [only, CPU]
        for drafted in (False, True):
            engine = _engine(models, drafted)
            engine.load_model()
            for thread in threading.enumerate():
                if thread.name == "drafter":
                    thread.join()
            if drafted and engine.drafter is None:
                print(f"  {device}: Qwen on {engine.encoder_device}, where it doesn't use drafts")
                engine.dispose()
                continue
            engine.transcribe(AudioSegment(clips[0][1], 16_000))
            print(f"  {device}: Qwen on {engine.encoder_device}, "
                  f"{'Phonon drafts on ' + str(engine._draft_engine.encoder_device) if drafted else 'no draft'}")
            wrong = 0
            for _, samples, text in clips:
                waits = []
                for _ in range(2):
                    time.sleep(2)
                    started = time.perf_counter()
                    heard = engine.transcribe(AudioSegment(samples, 16_000)).text
                    waits.append(time.perf_counter() - started)
                wrong += speech._word_errors(text, heard)
                print(f"    {samples.size / 16_000:5.1f} s spoken: {waits[0]:.2f} s wait, {waits[1]:.2f} s for the same again")
            print(f"    {wrong} words wrong of {sum(len(speech._words(text)) for _, _, text in clips)}")
            engine.dispose()


def _time_start(models: Path) -> None:
    code = (f"import sys, time; started = time.perf_counter(); sys.path[:0] = {sys.path[:2]!r}; import check_intel; "
            f"from pathlib import Path; engine = check_intel._engine(Path({str(models)!r}), True); engine.load_model(); "
            "print(f'  {time.perf_counter() - started:.2f} s from nothing to loaded, on {engine.encoder_device}', flush=True); "
            "import os; os._exit(0)")
    for _ in range(3):
        subprocess.run([sys.executable, "-c", code], check=False)


def _engine(models: Path, drafted: bool) -> qwen.OpenVinoQwen3AsrAdapter:
    info, phonon = get_model_info("qwen3-asr-1.7b"), get_model_info("phonon-2.5-english")
    drafter = parakeet.OpenVinoParakeetAdapter(models, phonon.repo_id, (parakeet.FIRST_BUCKET_FRAMES,)) if drafted else None
    return qwen.OpenVinoQwen3AsrAdapter(models, info.repo_id, info.revision, draft_engine=drafter)


def _qwen_graphs(ov: object, models: Path) -> Path:
    info = get_model_info("qwen3-asr-1.7b")
    snapshot = loadable_snapshot_dir(models, info.repo_id, info.revision)
    graphs = snapshot / qwen.EXPORT_DIRECTORY_NAME
    if not (graphs / qwen.DECODER_FILENAME).is_file():
        started = time.perf_counter()
        build(ov, snapshot, graphs)
        print(f"Built Qwen's graphs in {time.perf_counter() - started:.0f} s")
    return graphs


def _parakeet_graph(models: Path) -> Path:
    engine = parakeet.OpenVinoParakeetAdapter(models, get_model_info("phonon-2.5-english").repo_id)
    started = time.perf_counter()
    graph, _ = engine._converted_once(parakeet.import_openvino())
    print(f"Phonon's graph was ready after {time.perf_counter() - started:.0f} s")
    return graph


if __name__ == "__main__":
    main()
