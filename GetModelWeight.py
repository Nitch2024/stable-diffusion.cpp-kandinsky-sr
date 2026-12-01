#!/usr/bin/env python3
"""Download the Kandinsky ImageSR 2.0 weights.

Name          File                                                   Size
q8            models/kandinsky_image_sr/transformer-Q8_0.gguf        ~4.2 GB  (Q8_0 one-step DiT, default)
transformer   models/kandinsky_image_sr/transformer.safetensors      ~7.9 GB  (BF16 one-step DiT)
vae           models/kandinsky_image_sr/vae.safetensors              ~168 MB  (FLUX.1 VAE, required)

The Q8_0 transformer needs about 5.8 GB of VRAM instead of 9.3 GB and gives visually identical results.

Usage:
  python GetModelWeight.py                    # q8 + vae
  python GetModelWeight.py --models transformer vae
  python GetModelWeight.py --dir D:/models

Uses huggingface_hub when it is installed (faster for large files), otherwise only the Python
standard library. Existing complete files are skipped; interrupted standard library downloads
resume from the partial ".part" file.
"""

import argparse
import os
import shutil
import sys
import time
import urllib.request

BF16 = "kandinskylab/Kandinsky-ImageSR-2.0"
GGUF = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
# name -> (repository, file in the repository, local file)
MODELS = {
    "q8": (GGUF, "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf", "kandinsky_image_sr/transformer-Q8_0.gguf"),
    "transformer": (BF16, "transformer/diffusion_pytorch_model.safetensors", "kandinsky_image_sr/transformer.safetensors"),
    "vae": (BF16, "vae/diffusion_pytorch_model.safetensors", "kandinsky_image_sr/vae.safetensors"),
}
DEFAULT = ["q8", "vae"]
CHUNK = 1 << 20
USER_AGENT = "GetModelWeight/1.0"


def remote_size(url):
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        length = response.headers.get("Content-Length")
        return int(length) if length else None


def format_mb(size):
    return f"{size / (1 << 20):,.1f} MB"


def download_urllib(url, path, total):
    part = path + ".part"
    done = os.path.getsize(part) if os.path.isfile(part) else 0
    headers = {"User-Agent": USER_AGENT}
    if done and total and done < total:
        headers["Range"] = f"bytes={done}-"
    else:
        done = 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as response:
        if done and response.status != 206:
            done = 0
        start, received = time.time(), 0
        with open(part, "ab" if done else "wb") as out:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                current = done + received
                speed = received / max(time.time() - start, 1e-6)
                status = f"{100 * current / total:5.1f}%  {format_mb(current)} / {format_mb(total)}" if total else format_mb(current)
                print(f"\r  {status}  {format_mb(speed)}/s   ", end="", flush=True)
    print()
    if total and os.path.getsize(part) != total:
        raise RuntimeError(f"incomplete download ({os.path.getsize(part)} of {total} bytes), run again to resume")
    os.replace(part, path)


def download_hub(repository, remote, path):
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(repository, remote)
    shutil.copyfile(cached, path + ".part")
    os.replace(path + ".part", path)


def download(repository, remote, path):
    url = f"https://huggingface.co/{repository}/resolve/main/{remote}"
    total = remote_size(url)
    if os.path.isfile(path) and (total is None or os.path.getsize(path) == total):
        print(f"  already present: {path}")
        return
    try:
        import huggingface_hub  # noqa: F401

        print("  downloading with huggingface_hub ...")
        download_hub(repository, remote, path)
    except ImportError:
        download_urllib(url, path, total)
    print(f"  saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Download the Kandinsky ImageSR 2.0 weights.")
    parser.add_argument("--models", nargs="+", default=DEFAULT, choices=list(MODELS),
                        help="files to download (default: q8 vae)")
    parser.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
                        help="models directory (default: ./models next to this script)")
    args = parser.parse_args()

    failed = []
    for name in dict.fromkeys(args.models):
        repository, remote, local = MODELS[name]
        path = os.path.join(args.dir, local)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[{name}] {remote}")
        try:
            download(repository, remote, path)
        except Exception as error:  # report every file, then exit non-zero
            print(f"\n  failed: {error}")
            failed.append(name)
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    print("All requested model weights are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
