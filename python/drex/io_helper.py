#!/usr/bin/env python3
"""
DREX tokenizer & image I/O helper (python/drex/io_helper.py)
=============================================================
Invoked automatically by `drex_cli` when plain-text `--prompt` / `--neg-prompt`
or compressed images (`.png`, `.jpg`, `.webp`, `.bmp`) are supplied.

Subcommands:
  encode-prompt  --tokenizer <path_or_id> --prompt <str> [--chat] [--num-vis-tokens N]
  decode-tokens  --tokenizer <path_or_id> --tokens <id1,id2,...>
  img-to-pam     --input <img_path> --output <out.pam>
  pam-to-img     --input <in.pam>   --output <img_path>
"""

import argparse
import sys
from pathlib import Path


def cmd_encode_prompt(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    text = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt

    # Prepend vision placeholder tokens if encoding multimodal reference image(s)
    if args.num_vis_tokens > 0:
        vis_pad = "<|image_pad|>" * args.num_vis_tokens
        text = f"<|vision_start|>{vis_pad}<|vision_end|>{text}"

    if args.chat and hasattr(tok, "apply_chat_template") and tok.chat_template:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
    else:
        ids = tok.encode(text, add_special_tokens=True)

    # In newer transformers, apply_chat_template may return a BatchEncoding / dict
    if hasattr(ids, "input_ids"):
        ids = ids.input_ids
    elif isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]

    Path(args.output).write_text(",".join(str(int(x)) for x in ids), encoding="utf-8")
    return 0


def cmd_decode_tokens(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    ids = [int(x) for x in args.tokens.split(",") if x.strip()]
    text = tok.decode(ids, skip_special_tokens=True)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.buffer.write((text + "\n").encode("utf-8", errors="replace"))
    return 0


def cmd_img_to_pam(args: argparse.Namespace) -> int:
    from PIL import Image

    im = Image.open(args.input).convert("RGBA")
    w, h = im.size
    header = f"P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n".encode("ascii")
    Path(args.output).write_bytes(header + im.tobytes())
    return 0


def cmd_pam_to_img(args: argparse.Namespace) -> int:
    from PIL import Image

    raw = Path(args.input).read_bytes()
    hdr, body = raw.split(b"ENDHDR\n", 1)
    meta = {}
    for line in hdr.decode("ascii").splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) == 2:
            meta[parts[0]] = parts[1]
    w, h = int(meta["WIDTH"]), int(meta["HEIGHT"])
    depth = int(meta.get("DEPTH", "4"))
    mode = "RGBA" if depth == 4 else "RGB"
    im = Image.frombytes(mode, (w, h), body[: w * h * depth])
    out_ext = Path(args.output).suffix.lower()
    if out_ext not in (".png", ".webp", ".pam"):
        im = im.convert("RGB")
    im.save(args.output)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="DREX v3 Tokenizer & Image Helper")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_enc = sub.add_parser("encode-prompt")
    p_enc.add_argument("--tokenizer", required=True)
    p_enc.add_argument("--prompt", default="")
    p_enc.add_argument("--prompt-file", default="")
    p_enc.add_argument("--output", required=True)
    p_enc.add_argument("--chat", action="store_true")
    p_enc.add_argument("--num-vis-tokens", type=int, default=0)

    p_dec = sub.add_parser("decode-tokens")
    p_dec.add_argument("--tokenizer", required=True)
    p_dec.add_argument("--tokens", required=True)
    p_dec.add_argument("--output", default="")

    p_i2p = sub.add_parser("img-to-pam")
    p_i2p.add_argument("--input", required=True)
    p_i2p.add_argument("--output", required=True)

    p_p2i = sub.add_parser("pam-to-img")
    p_p2i.add_argument("--input", required=True)
    p_p2i.add_argument("--output", required=True)

    args = ap.parse_args()
    if args.subcmd == "encode-prompt":
        return cmd_encode_prompt(args)
    if args.subcmd == "decode-tokens":
        return cmd_decode_tokens(args)
    if args.subcmd == "img-to-pam":
        return cmd_img_to_pam(args)
    if args.subcmd == "pam-to-img":
        return cmd_pam_to_img(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
