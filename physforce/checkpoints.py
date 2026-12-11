import re
from pathlib import Path


def resolve_nft_checkpoint(path):
    path = Path(path).expanduser()
    if path.is_file() and path.suffix == ".safetensors":
        return path.resolve()
    for name in (
        "nft_adapters.safetensors",
        "nft_adapters_step55.safetensors",
        "checkpoint-00000055/nft_adapters.safetensors",
        "latest/nft_adapters.safetensors",
    ):
        candidate = path / name
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Stage 2 NFT adapter checkpoint not found: {path}")


def _nft_resume_files(path, training):
    if not training:
        return resolve_nft_checkpoint(path), None
    path = Path(path).expanduser()
    latest = path / "latest"
    if not any(
        (path / name).is_file()
        for name in ("nft_adapters.safetensors", "nft_adapters_step55.safetensors")
    ) and (latest.is_dir() or latest.is_symlink()):
        path = latest
    adapters = resolve_nft_checkpoint(path)
    if not re.fullmatch(r"nft_adapters(?:_step[0-9]+)?[.]safetensors", adapters.name):
        raise ValueError(f"Unrecognized Stage 2 training checkpoint filename: {adapters}")
    state = adapters.parent / "trainer_state.pt"
    if not state.is_file():
        raise FileNotFoundError(f"Stage 2 trainer state not found beside {adapters}: {state}")
    return adapters, state


def resolve_stage2_resume(checkpoint, output_template, *, training):
    if not isinstance(checkpoint, (str, Path)) or not str(checkpoint).strip():
        raise ValueError("Stage 2 checkpoint must be a nonempty path or 'latest'")
    if str(checkpoint) != "latest":
        return _nft_resume_files(checkpoint, training)

    output = Path(output_template).expanduser()
    if "yyyymmddtime" not in output.name:
        return _nft_resume_files(output / "latest", training)
    pattern = re.escape(output.name).replace("yyyymmddtime", r"[0-9]{14}")
    runs = []
    if output.parent.is_dir():
        runs = [
            entry for entry in output.parent.iterdir()
            if entry.is_dir() and re.fullmatch(pattern, entry.name)
        ]
    for run in sorted(runs, reverse=True):
        try:
            return _nft_resume_files(run / "latest", training)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(f"No Stage 2 latest checkpoint found for output template {output}")


def validate_stage2_step(adapters, step):
    if type(step) is not int or step < 0:
        raise ValueError(f"Invalid Stage 2 optimizer step {step!r} in {adapters.parent}")
    for name, pattern in (
        (adapters.name, r"nft_adapters_step([0-9]+)[.]safetensors"),
        (adapters.parent.name, r"checkpoint-([0-9]+)"),
    ):
        match = re.fullmatch(pattern, name)
        if match and int(match[1]) != step:
            raise ValueError(f"Stage 2 checkpoint {adapters} disagrees with trainer state step {step}")
