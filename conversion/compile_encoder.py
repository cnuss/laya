"""Compiles encoder.onnx from export_laya.py for the Hailo-10H. Runs in the compiler's container.

    python compile_encoder.py FOLDER parse|quantize|finish_quantizing|compile [--layers N]

Each stage reads what the previous stage left in FOLDER. For all of Laya, quantize takes about 3
hours and 34 GB of memory. --layers keeps only the first N encoder
layers, to try a change quickly.
"""
import argparse
import json
import os
import pickle
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxsim

os.environ.setdefault("USER", "compiler")
from hailo_model_optimization.flows.optimization_flow import SupportedStops
from hailo_model_optimization.tools import inspection
from hailo_sdk_client import ClientRunner
from hailo_sdk_client.exposed_definitions import Dims

LOCAL_WINDOW = 64
HEADS = 16
# A few channels of the hidden states are about 100 times larger than the median value. 8 bits lose
# the small values next to them, so the normalizations and the residual adds have 16.
# The attention scores have a wide range too, and the softmax magnifies their rounding.
# So does the product of the gated feed-forward layers, which adds the most rounding error after those.
# The word rows need 16 bits: with 8, some sets of calibration prompts give a useless model.
SIXTEEN_BIT_OPERATION = re.compile(r"/encoder_layers\.\d+/((attention/)?Add(_1)?|feed_forward/Mul(_\d+)?)"
                                   r"|/decision_layers\.\d+/Add(_[12])?")
MODEL_SCRIPT = """\
model_optimization_config(calibration, batch_size=2, calibset_size={calibration_prompts})
pre_quantization_optimization(equalization, policy=enabled)
pre_quantization_optimization(ew_add_fusing, policy=disabled)
model_optimization_flavor(optimization_level=0, compression_level=0)
pre_quantization_optimization(matmul_correction, layers={{matmul*}}, correction_type=zp_comp_block)
model_optimization_config(negative_exponent, layers={{*}}, rank=0)
quantization_param({{normalization*}}, precision_mode=a16_w16)
quantization_param({word_rows_input}, precision_mode=a16_w16)
"""

parser = argparse.ArgumentParser()
parser.add_argument("folder", type=Path)
parser.add_argument("stage", choices=["parse", "quantize", "finish_quantizing", "compile"])
parser.add_argument("--layers", type=int)
arguments = parser.parse_args()
suffix = f"-{arguments.layers}-layers" if arguments.layers else ""
parsed_archive = str(arguments.folder / f"parsed{suffix}.har")
quantized_archive = str(arguments.folder / f"quantized{suffix}.har")
quantization_checkpoint = arguments.folder / f"quantization-checkpoint{suffix}"


def first_encoder_layers(encoder, layers):
    """The graph up to the output of this many encoder layers, without the weights of the others."""
    last_tensor = next(node.output[0] for node in reversed(encoder.graph.node)
                       if node.op_type == "Add" and node.name.startswith(f"/encoder_layers.{layers - 1}/Add"))
    needed_tensors, needed_nodes = {last_tensor}, []
    for node in reversed(encoder.graph.node):
        if needed_tensors.intersection(node.output):
            needed_nodes.append(node)
            needed_tensors.update(node.input)
    needed_weights = [weight for weight in encoder.graph.initializer if weight.name in needed_tensors]
    del encoder.graph.node[:], encoder.graph.initializer[:], encoder.graph.output[:]
    encoder.graph.node.extend(reversed(needed_nodes))
    encoder.graph.initializer.extend(needed_weights)
    hidden_states_shape = [dimension.dim_value for dimension in encoder.graph.input[0].type.tensor_type.shape.dim]
    encoder.graph.output.append(
        onnx.helper.make_tensor_value_info(last_tensor, onnx.TensorProto.FLOAT, hidden_states_shape))
    return encoder


def operations_at_16_bits(runner):
    """One model script line for each elementwise add and product that needs 16 bits."""
    operation_names = [name.removeprefix("encoder/") for name, layer in runner.get_hn_dict()["layers"].items()
                       if layer["type"] in ("ew_add", "ew_mult")
                       and any(map(SIXTEEN_BIT_OPERATION.fullmatch, layer["original_names"]))]
    print(f"{len(operation_names)} adds and products at 16 bits: {' '.join(operation_names)}")
    return "".join(f"quantization_param({name}, precision_mode=a16_w16)\n" for name in operation_names)


def calibration_inputs():
    """word_rows and the two biases, in the compiler's layout [prompts, 1, tokens, channels]."""
    prompts = np.load(arguments.folder / "calibration_prompts.npz")
    token_ids, prompt_lengths = prompts["token_ids"], prompts["prompt_lengths"]
    tokens = token_ids.shape[1]
    positions = np.arange(tokens)
    kept_keys = np.broadcast_to((positions < prompt_lengths[:, None])[:, None, :], (len(token_ids), tokens, tokens))
    in_window = np.abs(positions[:, None] - positions[None, :]) <= LOCAL_WINDOW
    word_embeddings = np.load(arguments.folder / "host_weights.npz")["word_embeddings"]

    dropped_key_bias = json.loads((arguments.folder / "server_config.json").read_text())["dropped_key_bias"]

    def bias(readable):
        one_head = np.where(readable, 0.0, dropped_key_bias).astype(np.float32)
        return np.tile(one_head, (1, 1, HEADS))[:, None]

    return word_embeddings[token_ids][:, None], bias(kept_keys), bias(kept_keys & in_window)


def restore_deleted_checkpoint_files():
    """The compiler deletes these two files when it resumes. Each has the same content as another."""
    flow_folder = next(quantization_checkpoint.glob("*/acceleras_params.hdf5")).parent
    for deleted_name, same_content_name in (("acceleras.hdf5", "acceleras_params.hdf5"),
                                            ("acceleras_model.hn", "quantize_model.hn")):
        if not (flow_folder / deleted_name).exists():
            shutil.copyfile(flow_folder / same_content_name, flow_folder / deleted_name)


if arguments.stage == "parse":
    # The compiler parses only the simplified graph, and does not simplify one of this size itself.
    simplified_path = arguments.folder / f"encoder{suffix}.simplified.onnx"
    simplified_encoder, matches_original = onnxsim.simplify(onnx.load(arguments.folder / "encoder.onnx"))
    if not matches_original:
        raise SystemExit("the simplified graph does not match encoder.onnx")
    if arguments.layers:
        simplified_encoder = first_encoder_layers(simplified_encoder, arguments.layers)
    onnx.save(simplified_encoder, simplified_path)
    runner = ClientRunner(hw_arch="hailo10h")
    bias_format = [Dims.BATCH, Dims.GROUPS, Dims.WIDTH, Dims.CHANNELS]
    runner.translate_onnx_model(
        str(simplified_path), "encoder",
        net_input_format={"word_rows": [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS],
                          "full_attention_bias": bias_format, "local_attention_bias": bias_format})
    chip_input_names = {layer["original_names"][0]: name
                        for name, layer in runner.get_hn_dict()["layers"].items() if layer["type"] == "input_layer"}
    (arguments.folder / "chip_input_names.json").write_text(json.dumps(chip_input_names))
    print("outputs", {name: layer["input"] for name, layer in runner.get_hn_dict()["layers"].items()
                      if layer["type"] == "output_layer"})
    runner.save_har(parsed_archive)
elif arguments.stage in ("quantize", "finish_quantizing"):
    runner = ClientRunner(har=parsed_archive)
    word_rows, full_attention_bias, local_attention_bias = calibration_inputs()
    chip_input_names = json.loads((arguments.folder / "chip_input_names.json").read_text())
    runner.load_model_script(
        MODEL_SCRIPT.format(calibration_prompts=len(word_rows),
                            word_rows_input=chip_input_names["word_rows"].removeprefix("encoder/"))
        + operations_at_16_bits(runner))
    input_values = {"word_rows": word_rows, "full_attention_bias": full_attention_bias,
                    "local_attention_bias": local_attention_bias}
    calibration = {chip_input_names[onnx_name]: values for onnx_name, values in input_values.items()}
    # The checkpoint refers to its files by path, in the folder that tempfile uses.
    quantization_checkpoint.mkdir(exist_ok=True)
    tempfile.tempdir = str(quantization_checkpoint)
    flow_state_path = quantization_checkpoint / "flow_state.pickle"
    if arguments.stage == "quantize":
        flow_state_path.write_bytes(pickle.dumps(runner.optimize(calibration, checkpoint=SupportedStops.QUANTIZE)))
    else:
        restore_deleted_checkpoint_files()
        # Without this function the compiler skips its report, which needs over 20 GB for all of Laya.
        del inspection.generate_model_report
        runner.optimize(calibration, memento=pickle.loads(flow_state_path.read_bytes()))
        runner.save_har(quantized_archive)
else:
    runner = ClientRunner(har=quantized_archive)
    # The runtime names an output after the layer that produces it.
    chip_output_names = {layer["original_names"][0]: layer["input"][0]
                         for layer in runner.get_hn_dict()["layers"].values() if layer["type"] == "output_layer"}
    (arguments.folder / "chip_output_names.json").write_text(json.dumps(chip_output_names))
    (arguments.folder / f"encoder{suffix}.hef").write_bytes(runner.compile())
