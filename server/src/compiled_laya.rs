//! The model compiled for the Hailo-10H, in one file with everything else it needs.
use crate::chip_encoder::ChipEncoder;
use crate::laya::{DecisionModel, Dense, ModelParts, ModelSettings, Scorer};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::ops::Range;

/// For model files whose config has no `dropped_key_bias`.
const DEFAULT_DROPPED_KEY_BIAS: f64 = -100.0;

struct ChipConfig {
    tokens: usize,
    hidden: usize,
    heads: usize,
    local_window: usize,
    dropped_key_bias: f32,
    word_rows_input: String,
    full_attention_bias_input: String,
    local_attention_bias_input: String,
    /// Empty for model files with one output.
    hidden_states_output: String,
}

pub struct CompiledLaya<'file> {
    config: ChipConfig,
    encoder: ChipEncoder,
    word_embeddings: &'file [u8],
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect()
}

fn read_config(text: &str) -> Result<(ModelSettings, ChipConfig), String> {
    let config: Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    let string = |name: &str| config[name].as_str().map(String::from).ok_or(format!("config has no {name}"));
    let number = |name: &str| config[name].as_u64().map(|n| n as usize).ok_or(format!("config has no {name}"));
    let settings = ModelSettings {
        model_name: string("model_name")?,
        tokens: number("tokens")?,
        hidden: number("hidden")?,
        max_question_tokens: number("max_question_tokens")?,
        temperature_by_type: ["choice", "noul"].map(|name| (name.into(), config["temperature"].clone())).into_iter().collect(),
        temperature_by_options: config["temperature_by_options"].as_object().cloned().unwrap_or_default(),
    };
    let chip_config = ChipConfig {
        tokens: settings.tokens,
        hidden: settings.hidden,
        heads: number("heads")?,
        local_window: number("local_window")?,
        dropped_key_bias: config["dropped_key_bias"].as_f64().unwrap_or(DEFAULT_DROPPED_KEY_BIAS) as f32,
        word_rows_input: string("word_rows_input")?,
        full_attention_bias_input: string("full_attention_bias_input")?,
        local_attention_bias_input: string("local_attention_bias_input")?,
        hidden_states_output: string("hidden_states_output").unwrap_or_default(),
    };
    Ok((settings, chip_config))
}

fn dense(file: &SafeTensors, name: &str) -> Result<Dense, String> {
    let tensor = |part: &str| {
        let view = file.tensor(&format!("{name}.{part}")).map_err(|error| format!("{name}.{part}: {error}"))?;
        if view.dtype() != Dtype::F32 { Err(format!("{name}.{part} is not F32")) } else { Ok(floats(view.data())) }
    };
    Ok(Dense { weight: tensor("weight")?, bias: tensor("bias")? })
}

pub fn load(model_file: &[u8]) -> Result<ModelParts<'_>, String> {
    let (_, header) = SafeTensors::read_metadata(model_file).map_err(|error| error.to_string())?;
    let metadata = header.metadata().as_ref().ok_or("the model file has no metadata")?;
    let (settings, config) = read_config(metadata.get("config").ok_or("the model file has no config")?)?;
    let file = SafeTensors::deserialize(model_file).map_err(|error| error.to_string())?;
    let bytes = |name: &str| file.tensor(name).map(|view| view.data()).map_err(|error| format!("{name}: {error}"));
    Ok(ModelParts {
        settings,
        tokenizer: tokenizers::from_bytes(bytes("tokenizer_json")?).map_err(|error| error.to_string())?,
        scorer: Scorer {
            norm: dense(&file, "scorer.0")?,
            projection: dense(&file, "scorer.1")?,
            logit: dense(&file, "scorer.3")?,
        },
        decision_model: Box::new(CompiledLaya {
            config,
            encoder: ChipEncoder::open(bytes("encoder_hef")?)?,
            word_embeddings: bytes("word_embeddings")?,
        }),
    })
}

impl CompiledLaya<'_> {
    fn word_row_bytes(&self, token: u32) -> Range<usize> {
        let row_size = self.config.hidden * 4;
        token as usize * row_size..(token as usize + 1) * row_size
    }

    fn write_chip_inputs(&mut self, token_ids: &[u32]) -> Result<(), String> {
        let ChipConfig { tokens, hidden, heads, local_window, dropped_key_bias, .. } = self.config;
        let word_embeddings = self.word_embeddings;
        // Positions past the prompt repeat its first token, as in calibration.
        let rows: Vec<_> = (0..tokens)
            .map(|position| self.word_row_bytes(*token_ids.get(position).unwrap_or(&token_ids[0])))
            .collect();
        let word_rows = self.encoder.input(&self.config.word_rows_input)?;
        if word_rows.len() != tokens * hidden {
            return Err(format!("the word rows input has {} values", word_rows.len()));
        }
        for (row, row_bytes) in word_rows.chunks_exact_mut(hidden).zip(rows) {
            for (value, bytes) in row.iter_mut().zip(word_embeddings[row_bytes].chunks_exact(4)) {
                *value = f32::from_le_bytes(bytes.try_into().unwrap());
            }
        }
        for (input, window) in
            [(&self.config.full_attention_bias_input, tokens), (&self.config.local_attention_bias_input, local_window)]
        {
            let bias = self.encoder.input(input)?;
            if bias.len() != tokens * heads * tokens {
                return Err(format!("the attention bias input {input} has {} values", bias.len()));
            }
            for (query, keys_of_heads) in bias.chunks_exact_mut(heads * tokens).enumerate() {
                for keys in keys_of_heads.chunks_exact_mut(tokens) {
                    for (key, value) in keys.iter_mut().enumerate() {
                        let readable = key < token_ids.len() && key.abs_diff(query) <= window;
                        *value = if readable { 0.0 } else { dropped_key_bias };
                    }
                }
            }
        }
        Ok(())
    }
}

impl DecisionModel for CompiledLaya<'_> {
    fn device_name(&self) -> &'static str {
        "hailo10h"
    }

    fn hidden_states(&mut self, token_ids: &[u32], _question_type: &str) -> Result<Vec<f32>, String> {
        self.write_chip_inputs(token_ids)?;
        let hidden_states = self.encoder.hidden_states(&self.config.hidden_states_output)?;
        if hidden_states.len() != self.config.tokens * self.config.hidden {
            return Err(format!("the encoder returned {} values", hidden_states.len()));
        }
        Ok(hidden_states)
    }
}
