# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["laya==0.7.1", "transformers==5.27.1", "torch==2.16.0", "onnx==1.24.0", "onnxruntime==1.32.0", "onnxscript", "pyarrow"]
# ///
"""Exports Laya for the Hailo compiler: encoder.onnx for the chip, host_weights.npz for the
processor, calibration_prompts.npz for the compiler, server_config.json. The weights are Laya's own, unchanged.
Fails unless the export gives the original's logits on public test decisions. The calibration
prompts are public training decisions.

    uv run export_laya.py OUTPUT_FOLDER [--tokens 256]
"""
import argparse
import json
import sys
from pathlib import Path

import laya
import numpy as np
import onnxruntime
import torch
from laya.common import build_sequence

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
from community_decisions import ag_news, typed_decisions  # noqa: E402
from fixed_length_laya import CHOICE_QUESTION_TYPE, DROPPED_KEY_BIAS, FixedLengthLaya, attention_biases

MODEL_NAME = "convaiinnovations/laya"
MODEL_REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
LOGIT_TOLERANCE = 1e-2
CALIBRATION_PROMPTS_PER_DATASET = 32
CHECKED_PROMPTS_PER_DATASET = 10

parser = argparse.ArgumentParser()
parser.add_argument("output_folder", type=Path)
parser.add_argument("--tokens", type=int, default=256)
arguments = parser.parse_args()
arguments.output_folder.mkdir(parents=True, exist_ok=True)

torch.set_grad_enabled(False)
agent = laya.Agent(MODEL_NAME, device="cpu", revision=MODEL_REVISION)
decision_model = agent.model.float().eval()
encoder_config = decision_model.encoder.config
word_embeddings = decision_model.encoder.embeddings.tok_embeddings.weight


def prompt(case):
    """The token ids and the position of each option's marker, for the first choice question."""
    question = next(question for question in case.questions.values() if question["type"] == "choice")
    token_ids, marker_positions = build_sequence(
        agent.tok, case.state, {"t": "choice", "ins": question["instructions"], "crit": question["criteria"]},
        max_len=arguments.tokens, head_max_len=agent.cfg["head_max_len"])
    return torch.tensor(token_ids), torch.tensor(marker_positions)


def prompts(split, prompts_per_dataset):
    decisions = typed_decisions(split)
    workflows_mixed = decisions[::len(decisions) // prompts_per_dataset][:prompts_per_dataset]
    return [prompt(case) for case in ag_news(split, prompts_per_dataset) + workflows_mixed]


def padded(token_ids):
    """Positions past the prompt repeat its first token, so that padding does not widen the 8-bit ranges."""
    padded_ids = torch.full((arguments.tokens,), token_ids[0])
    padded_ids[:len(token_ids)] = token_ids
    return padded_ids


def chip_inputs(token_ids):
    return word_embeddings[padded(token_ids)][None], *attention_biases(
        len(token_ids), arguments.tokens, encoder_config.num_attention_heads, encoder_config.sliding_window)


fixed_length_laya = FixedLengthLaya(decision_model, arguments.tokens).eval()
encoder_path = arguments.output_folder / "encoder.onnx"
input_names = ["word_rows", "full_attention_bias", "local_attention_bias"]
torch.onnx.export(fixed_length_laya, chip_inputs(torch.tensor([agent.tok.cls_token_id])), str(encoder_path),
                  input_names=input_names, output_names=["decision_inputs", "hidden_states"], opset_version=17, dynamo=False)
np.savez(arguments.output_folder / "host_weights.npz", word_embeddings=word_embeddings.numpy(),
         **{name: weight.numpy() for name, weight in decision_model.state_dict().items() if name.startswith("scorer.")})
agent.tok.save_pretrained(arguments.output_folder)
(arguments.output_folder / "server_config.json").write_text(json.dumps({
    "model_name": MODEL_NAME, "model_revision": MODEL_REVISION, "tokens": arguments.tokens,
    "hidden": encoder_config.hidden_size, "heads": encoder_config.num_attention_heads,
    "dropped_key_bias": DROPPED_KEY_BIAS,
    "local_window": encoder_config.sliding_window, "max_question_tokens": agent.cfg["head_max_len"],
    "temperature": agent.temperature[CHOICE_QUESTION_TYPE], "temperature_by_options": agent.temperature_by_options}))
calibration_token_ids = [token_ids for token_ids, _ in prompts("train", CALIBRATION_PROMPTS_PER_DATASET)]
np.savez(arguments.output_folder / "calibration_prompts.npz",
         token_ids=torch.stack([padded(token_ids) for token_ids in calibration_token_ids]).numpy(),
         prompt_lengths=np.array([len(token_ids) for token_ids in calibration_token_ids]))

session = onnxruntime.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])
largest_difference, largest_decision_input_difference, prompt_lengths = 0.0, 0.0, []
for token_ids, marker_positions in prompts("test", CHECKED_PROMPTS_PER_DATASET):
    prompt_lengths.append(len(token_ids))
    original_logits, _ = decision_model(
        token_ids[None], torch.ones_like(token_ids)[None], marker_positions[None],
        torch.ones_like(marker_positions, dtype=torch.bool)[None], torch.tensor([CHOICE_QUESTION_TYPE]))
    feed = {name: value.numpy() for name, value in zip(input_names, chip_inputs(token_ids))}
    decision_inputs, hidden_states = (torch.from_numpy(states)[0] for states in session.run(None, feed))
    original_decision_inputs = (decision_model.encoder(token_ids[None], torch.ones_like(token_ids)[None]).last_hidden_state[0]
                                + decision_model.type_emb.weight[CHOICE_QUESTION_TYPE])
    largest_decision_input_difference = max(
        largest_decision_input_difference, float((decision_inputs[:len(token_ids)] - original_decision_inputs).abs().max()))
    export_logits = decision_model.scorer(hidden_states[marker_positions]).squeeze(-1)
    largest_difference = max(largest_difference, float((export_logits - original_logits[0]).abs().max()))
print(f"prompt lengths {min(prompt_lengths)} to {max(prompt_lengths)}")
print(f"largest logit difference over {len(prompt_lengths)} prompts: {largest_difference:.2g}")
print(f"largest decision input difference: {largest_decision_input_difference:.2g}")
if max(largest_difference, largest_decision_input_difference) > LOGIT_TOLERANCE:
    raise SystemExit("the export does not match the original")
