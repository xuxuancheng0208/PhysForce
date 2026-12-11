import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(os.environ.get("PHYSFORCE_METRIC_ASSET_ROOT", "cache/metric_assets")).expanduser()


def hf_files(repo, revision, folder, names):
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=30))
    rows = {r["rfilename"]: r for r in info["siblings"]}
    return [(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", folder / name,
             rows[name].get("lfs", {}).get("sha256")) for name in names]


def download(job):
    url, relative, checksum = job
    target = ROOT / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(block)
        return h.hexdigest()
    if not target.is_file():
        partial = target.with_suffix(target.suffix + ".partial")
        subprocess.run(["curl", "--fail", "--location", "--retry", "5", "--retry-delay", "5",
                        "--connect-timeout", "20", "--max-time", "7200", "--continue-at", "-",
                        "--silent", "--show-error", "--output", str(partial), url], check=True)
        if checksum and digest(partial) != checksum: raise ValueError(f"Checksum failed: {relative}")
        partial.replace(target)
    actual = digest(target)
    if checksum and actual != checksum: raise ValueError(f"Existing checksum failed: {relative}")
    if target.suffix == ".json": json.loads(target.read_text())
    result = dict(path=str(target), url=url, bytes=target.stat().st_size, sha256=actual)
    print(json.dumps(result), flush=True)
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    common = ["config.json", "preprocessor_config.json", "merges.txt", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
    jobs = hf_files("yuvalkirstain/PickScore_v1", "a4e4367c6dfa7288a00c550414478f865b875800",
                    Path("PickScore_v1"), common + ["model.safetensors"])
    jobs += hf_files("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
                     Path("CLIP-ViT-H-14-laion2B-s32B-b79K"), common)
    for name, checksum in [("ViT-B-32", "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"),
                            ("ViT-L-14", "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836")]:
        jobs.append((f"https://openaipublic.azureedge.net/clip/models/{checksum}/{name}.pt", Path("clip") / f"{name}.pt", checksum))
    jobs += [("https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth", Path("vbench_cache/amt_model/amt-s.pth"), None),
             ("https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth", Path("vbench_cache/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"), None),
             ("https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth", Path("vbench_cache/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"), None)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(download, jobs))
    (ROOT / "ASSET_MANIFEST.json").write_text(json.dumps(dict(completed_at=time.time(), files=results), indent=2) + "\n")


if __name__ == "__main__": main()
