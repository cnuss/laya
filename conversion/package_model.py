# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "safetensors"]
# ///
"""Puts everything the server needs into one file: the compiled encoder, the word embeddings, the
scorer, the tokenizer and the settings.

    uv run package_model.py EXPORT_FOLDER COMPILED_ENCODER.hef OUTPUT.safetensors
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

# HailoRT 5.5.0 reads a compiled model's weights in place only when they exceed 512 MB. Smaller ones
# it copies into the chip's contiguous memory, which is too small for all of Laya.
IN_PLACE_WEIGHTS_SIZE = 512 * 1024 * 1024
# HailoRT maps the weights in buffers of this size and fails if the last one is empty.
MAPPED_BUFFER_SIZE = 2 * 1024 * 1024
# magic, version, description size, checksum, weights size with alignment, alignment size,
# additional info size, description checksum, reserved
HEF_HEADER = struct.Struct(">4sIIQQIQQQ")


def with_weights_read_in_place(hef):
    """The compiled model with zeros after its weights, which nothing refers to."""
    fields = list(HEF_HEADER.unpack_from(hef))
    magic, version, description_size, _, aligned_weights_size, alignment_size, info_size, description_checksum, _ = fields
    weights_end = HEF_HEADER.size + description_size + aligned_weights_size
    if magic != b"\x01HEF" or version != 3 or not description_checksum or weights_end + info_size != len(hef):
        raise SystemExit("not a compiled model of the known format")
    missing_size = IN_PLACE_WEIGHTS_SIZE + 1 - (aligned_weights_size - alignment_size)
    padding_size = max(0, -(-missing_size // MAPPED_BUFFER_SIZE)) * MAPPED_BUFFER_SIZE
    fields[4] = aligned_weights_size + padding_size
    return HEF_HEADER.pack(*fields) + hef[HEF_HEADER.size:weights_end] + bytes(padding_size) + hef[weights_end:]


export_folder, compiled_encoder, output_file = map(Path, sys.argv[1:])
config = json.loads((export_folder / "server_config.json").read_text())
chip_input_names = json.loads((export_folder / "chip_input_names.json").read_text())
config |= {f"{onnx_name}_input": chip_input_name for onnx_name, chip_input_name in chip_input_names.items()}
chip_output_names = json.loads((export_folder / "chip_output_names.json").read_text())
config |= {f"{onnx_name}_output": chip_output_name for onnx_name, chip_output_name in chip_output_names.items()}
tensors = {name: np.ascontiguousarray(weight, np.float32)
           for name, weight in np.load(export_folder / "host_weights.npz").items()}
tensors["encoder_hef"] = np.frombuffer(with_weights_read_in_place(compiled_encoder.read_bytes()), np.uint8)
tensors["tokenizer_json"] = np.frombuffer((export_folder / "tokenizer.json").read_bytes(), np.uint8)
save_file(tensors, output_file, metadata={"config": json.dumps(config)})
