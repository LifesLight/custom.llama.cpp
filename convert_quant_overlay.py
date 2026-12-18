#!/usr/bin/env python3
"""Build a quantized overlay for a GGUF: its BF16 matrices as Q8_0, loaded with --shard on top of the model."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf

# the input embedding is only gathered on the CPU: quantizing it saves RAM, not time
DEFAULT_EXCLUDE = r"token_embd\.weight|per_layer_token_embd\.weight"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="the model GGUF (one file)")
    parser.add_argument("outfile", type=Path)
    parser.add_argument("--min-mib", type=float, default=4.0, help="smallest BF16 matrix to quantize (default: 4)")
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="regex of tensor names to keep")
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.model)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    exclude = re.compile(args.exclude)

    writer = gguf.GGUFWriter(args.outfile, arch)
    writer.add_bool("general.quant_overlay", True)

    n, size_in, size_out = 0, 0, 0
    for t in reader.tensors:
        ne = [int(x) for x in t.shape]
        if (t.tensor_type != gguf.GGMLQuantizationType.BF16 or len(ne) != 2 or ne[0] % 32 != 0 or
                t.n_bytes < args.min_mib * 2**20 or exclude.fullmatch(t.name)):
            continue
        bf16 = np.ascontiguousarray(t.data).view(np.uint16).reshape(ne[1], ne[0])
        q = gguf.quants.quantize((bf16.astype(np.uint32) << 16).view(np.float32), gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(t.name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        n += 1
        size_in += t.n_bytes
        size_out += q.nbytes
        print(f"{t.name:48s} {ne} BF16 -> Q8_0", flush=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()
    print(f"{n} tensors, {size_in / 2**30:.2f} GiB BF16 -> {size_out / 2**30:.2f} GiB Q8_0: {args.outfile}")


if __name__ == "__main__":
    main()
