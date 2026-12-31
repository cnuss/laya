//! The original weights, as `convaiinnovations/laya` publishes them: on the GPU of a Mac, elsewhere on the CPU.
use crate::laya::{DecisionModel, Dense, ModelParts, ModelSettings, Scorer};
use candle_core::{D, DType, Device, Tensor};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{
    Embedding, LayerNorm, Linear, Module, VarBuilder, embedding, layer_norm, layer_norm_no_bias, linear, linear_no_bias,
};
use serde_json::{Map, Value};
use std::path::Path;

const MODEL_NAME: &str = "convaiinnovations/laya";
/// The order of Laya's question types in its weights and temperatures.
const QUESTION_TYPES: [&str; 3] = ["choice", "score", "noul"];
/// Laya limits the temperatures of a model to this range.
const TEMPERATURE_RANGE: (f64, f64) = (0.5, 5.0);
const HEAD_LAYER_NORM_EPSILON: f64 = 1e-5;

struct EncoderConfig {
    vocabulary: usize,
    hidden: usize,
    heads: usize,
    layers: usize,
    feed_forward: usize,
    norm_epsilon: f64,
    /// The first layer and every such layer after it read the whole prompt, the others a local window.
    full_attention_interval: usize,
    local_window: usize,
    full_attention_rope_theta: f64,
    local_attention_rope_theta: f64,
}

/// The rotary embedding of each position, [tokens, head size].
struct RotaryEmbedding {
    cosine: Tensor,
    sine: Tensor,
}

struct Attention {
    query_key_value: Linear,
    output: Linear,
    heads: usize,
}

struct EncoderLayer {
    /// The first layer has none.
    attention_norm: Option<LayerNorm>,
    attention: Attention,
    feed_forward_norm: LayerNorm,
    gate_and_value: Linear,
    feed_forward_output: Linear,
    reads_local_window: bool,
}

struct HeadLayer {
    attention_norm: LayerNorm,
    attention: Attention,
    feed_forward_norm: LayerNorm,
    feed_forward_input: Linear,
    feed_forward_output: Linear,
}

pub struct OriginalLaya {
    word_embeddings: Embedding,
    embedding_norm: LayerNorm,
    encoder_layers: Vec<EncoderLayer>,
    final_norm: LayerNorm,
    full_attention_rotary: RotaryEmbedding,
    local_attention_rotary: RotaryEmbedding,
    local_window: usize,
    question_type_rows: Tensor,
    head_layers: Vec<HeadLayer>,
    device: Device,
}

impl RotaryEmbedding {
    fn new(
        theta: f64,
        tokens: usize,
        head_size: usize,
        number_type: DType,
        device: &Device,
    ) -> candle_core::Result<Self> {
        let frequencies: Vec<f64> =
            (0..head_size / 2).map(|pair| theta.powf(-2.0 * pair as f64 / head_size as f64)).collect();
        let table = |function: fn(f64) -> f64| {
            let values: Vec<f32> = (0..tokens)
                .flat_map(|position| frequencies.iter().chain(&frequencies).map(move |f| function(position as f64 * f) as f32))
                .collect();
            Tensor::from_vec(values, (tokens, head_size), device)?.to_dtype(number_type)
        };
        Ok(Self { cosine: table(f64::cos)?, sine: table(f64::sin)? })
    }

    /// `states` is [heads, tokens, head size].
    fn rotate(&self, states: &Tensor) -> candle_core::Result<Tensor> {
        let (_, tokens, head_size) = states.dims3()?;
        let first_half = states.narrow(D::Minus1, 0, head_size / 2)?;
        let second_half = states.narrow(D::Minus1, head_size / 2, head_size / 2)?;
        let quarter_turn = Tensor::cat(&[&second_half.neg()?, &first_half], D::Minus1)?;
        states.broadcast_mul(&self.cosine.narrow(0, 0, tokens)?)?
            + quarter_turn.broadcast_mul(&self.sine.narrow(0, 0, tokens)?)?
    }
}

impl Attention {
    /// `states` is [tokens, hidden]. `bias` is added to the scores, [tokens, tokens].
    fn forward(
        &self,
        states: &Tensor,
        rotary: Option<&RotaryEmbedding>,
        bias: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let (tokens, hidden) = states.dims2()?;
        let head_size = hidden / self.heads;
        let query_key_value =
            self.query_key_value.forward(states)?.reshape((tokens, 3, self.heads, head_size))?.permute((1, 2, 0, 3))?;
        let part = |index: usize| query_key_value.get(index)?.contiguous();
        let (mut query, mut key, value) = (part(0)?, part(1)?, part(2)?);
        if let Some(rotary) = rotary {
            (query, key) = (rotary.rotate(&query)?, rotary.rotate(&key)?);
        }
        let mut scores = (query.matmul(&key.transpose(1, 2)?.contiguous()?)? / (head_size as f64).sqrt())?;
        if let Some(bias) = bias {
            scores = scores.broadcast_add(bias)?;
        }
        let attended = softmax_last_dim(&scores)?.matmul(&value)?;
        self.output.forward(&attended.transpose(0, 1)?.reshape((tokens, hidden))?)
    }
}

impl EncoderLayer {
    fn load(weights: VarBuilder, config: &EncoderConfig, layer: usize) -> candle_core::Result<Self> {
        let EncoderConfig { hidden, heads, feed_forward, norm_epsilon, full_attention_interval, .. } = *config;
        let norm = |name: &str| layer_norm_no_bias(hidden, norm_epsilon, weights.pp(name));
        Ok(Self {
            attention_norm: if layer == 0 { None } else { Some(norm("attn_norm")?) },
            attention: Attention {
                query_key_value: linear_no_bias(hidden, 3 * hidden, weights.pp("attn.Wqkv"))?,
                output: linear_no_bias(hidden, hidden, weights.pp("attn.Wo"))?,
                heads,
            },
            feed_forward_norm: norm("mlp_norm")?,
            gate_and_value: linear_no_bias(hidden, 2 * feed_forward, weights.pp("mlp.Wi"))?,
            feed_forward_output: linear_no_bias(feed_forward, hidden, weights.pp("mlp.Wo"))?,
            reads_local_window: !layer.is_multiple_of(full_attention_interval),
        })
    }

    fn forward(&self, states: &Tensor, rotary: &RotaryEmbedding, bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let attention_input = match &self.attention_norm {
            Some(norm) => norm.forward(states)?,
            None => states.clone(),
        };
        let states = (states + self.attention.forward(&attention_input, Some(rotary), bias)?)?;
        let gate_and_value = self.gate_and_value.forward(&self.feed_forward_norm.forward(&states)?)?.chunk(2, D::Minus1)?;
        let gated = (gate_and_value[0].gelu_erf()? * &gate_and_value[1])?;
        &states + self.feed_forward_output.forward(&gated)?
    }
}

impl HeadLayer {
    fn load(weights: VarBuilder, hidden: usize, heads: usize) -> candle_core::Result<Self> {
        let attention = weights.pp("self_attn");
        Ok(Self {
            attention_norm: layer_norm(hidden, HEAD_LAYER_NORM_EPSILON, weights.pp("norm1"))?,
            attention: Attention {
                query_key_value: Linear::new(
                    attention.get((3 * hidden, hidden), "in_proj_weight")?,
                    Some(attention.get(3 * hidden, "in_proj_bias")?),
                ),
                output: linear(hidden, hidden, attention.pp("out_proj"))?,
                heads,
            },
            feed_forward_norm: layer_norm(hidden, HEAD_LAYER_NORM_EPSILON, weights.pp("norm2"))?,
            feed_forward_input: linear(hidden, 4 * hidden, weights.pp("linear1"))?,
            feed_forward_output: linear(4 * hidden, hidden, weights.pp("linear2"))?,
        })
    }

    fn forward(&self, states: &Tensor) -> candle_core::Result<Tensor> {
        let states = (states + self.attention.forward(&self.attention_norm.forward(states)?, None, None)?)?;
        let expanded = self.feed_forward_input.forward(&self.feed_forward_norm.forward(&states)?)?.relu()?;
        &states + self.feed_forward_output.forward(&expanded)?
    }
}

impl OriginalLaya {
    fn load(weights: VarBuilder, config: &EncoderConfig, tokens: usize, head_layers: usize) -> candle_core::Result<Self> {
        let EncoderConfig { hidden, heads, norm_epsilon, .. } = *config;
        let (encoder, device) = (weights.pp("encoder"), weights.device());
        let rotary = |theta: f64| RotaryEmbedding::new(theta, tokens, hidden / heads, weights.dtype(), device);
        Ok(Self {
            word_embeddings: embedding(config.vocabulary, hidden, encoder.pp("embeddings.tok_embeddings"))?,
            embedding_norm: layer_norm_no_bias(hidden, norm_epsilon, encoder.pp("embeddings.norm"))?,
            encoder_layers: (0..config.layers)
                .map(|layer| EncoderLayer::load(encoder.pp(format!("layers.{layer}")), config, layer))
                .collect::<Result<_, _>>()?,
            final_norm: layer_norm_no_bias(hidden, norm_epsilon, encoder.pp("final_norm"))?,
            full_attention_rotary: rotary(config.full_attention_rope_theta)?,
            local_attention_rotary: rotary(config.local_attention_rope_theta)?,
            local_window: config.local_window,
            question_type_rows: weights.get((QUESTION_TYPES.len(), hidden), "type_emb.weight")?,
            head_layers: (0..head_layers)
                .map(|layer| HeadLayer::load(weights.pp(format!("head.layers.{layer}")), hidden, heads))
                .collect::<Result<_, _>>()?,
            device: device.clone(),
        })
    }

    fn local_attention_bias(&self, tokens: usize) -> candle_core::Result<Tensor> {
        let bias: Vec<f32> = (0..tokens * tokens)
            .map(|index| if (index / tokens).abs_diff(index % tokens) <= self.local_window { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        Tensor::from_vec(bias, (tokens, tokens), &self.device)?.to_dtype(self.question_type_rows.dtype())
    }

    fn forward(&self, token_ids: &[u32], question_type_index: usize) -> candle_core::Result<Vec<f32>> {
        let local_attention_bias = self.local_attention_bias(token_ids.len())?;
        let word_rows = self.word_embeddings.forward(&Tensor::new(token_ids, &self.device)?)?;
        let mut states = self.embedding_norm.forward(&word_rows)?;
        for layer in &self.encoder_layers {
            states = if layer.reads_local_window {
                layer.forward(&states, &self.local_attention_rotary, Some(&local_attention_bias))?
            } else {
                layer.forward(&states, &self.full_attention_rotary, None)?
            };
        }
        states = self.final_norm.forward(&states)?.broadcast_add(&self.question_type_rows.get(question_type_index)?)?;
        for layer in &self.head_layers {
            states = layer.forward(&states)?;
        }
        states.flatten_all()?.to_dtype(DType::F32)?.to_vec1()
    }
}

impl DecisionModel for OriginalLaya {
    fn device_name(&self) -> &'static str {
        if self.device.is_metal() { "metal" } else { "cpu" }
    }

    fn hidden_states(&mut self, token_ids: &[u32], question_type: &str) -> Result<Vec<f32>, String> {
        let question_type_index =
            QUESTION_TYPES.iter().position(|name| *name == question_type).ok_or("unknown question type")?;
        self.forward(token_ids, question_type_index).map_err(|error| error.to_string())
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_slice(&text).map_err(|error| format!("{}: {error}", path.display()))
}

fn unsigned(config: &Value, name: &str) -> Result<usize, String> {
    config[name].as_u64().map(|number| number as usize).ok_or(format!("the model's configuration has no {name}"))
}

fn read_encoder_config(path: &Path) -> Result<EncoderConfig, String> {
    let config = read_json(path)?;
    let float = |pointer: &str| {
        config.pointer(pointer).and_then(Value::as_f64).ok_or(format!("the encoder's configuration has no {pointer}"))
    };
    Ok(EncoderConfig {
        vocabulary: unsigned(&config, "vocab_size")?,
        hidden: unsigned(&config, "hidden_size")?,
        heads: unsigned(&config, "num_attention_heads")?,
        layers: unsigned(&config, "num_hidden_layers")?,
        feed_forward: unsigned(&config, "intermediate_size")?,
        norm_epsilon: float("/norm_eps")?,
        full_attention_interval: unsigned(&config, "global_attn_every_n_layers")?,
        local_window: unsigned(&config, "local_attention")? / 2,
        full_attention_rope_theta: float("/rope_parameters/full_attention/rope_theta")?,
        local_attention_rope_theta: float("/rope_parameters/sliding_attention/rope_theta")?,
    })
}

fn limited_temperature(temperature: &Value) -> Option<Value> {
    temperature.as_f64().map(|temperature| temperature.clamp(TEMPERATURE_RANGE.0, TEMPERATURE_RANGE.1).into())
}

/// `tokens` is the longest prompt to read. The default is the length the model was trained with; the encoder can take more.
pub fn load(folder: &Path, tokens: Option<usize>) -> Result<ModelParts<'static>, String> {
    let decision_config = read_json(&folder.join("rl_agent_config.json"))?;
    let trained_prompt = unsigned(&decision_config, "max_len")?;
    let max_question_tokens = unsigned(&decision_config, "head_max_len")?;
    let encoder_path = folder.join("encoder/config.json");
    let longest_prompt = unsigned(&read_json(&encoder_path)?, "max_position_embeddings")?;
    let tokens = tokens.unwrap_or(trained_prompt);
    if tokens <= max_question_tokens || tokens > longest_prompt {
        return Err(format!("--tokens has to be from {} to {longest_prompt} for this model", max_question_tokens + 1));
    }
    let head_layers = unsigned(&decision_config, "head_layers")?;
    let encoder_config = read_encoder_config(&encoder_path)?;
    let hidden = encoder_config.hidden;
    let temperature_by_type: Map<String, Value> = QUESTION_TYPES
        .iter()
        .enumerate()
        .filter_map(|(index, name)| Some((name.to_string(), limited_temperature(&decision_config["temperature"][index])?)))
        .collect();
    let temperature_by_options = decision_config["temperature_by_options"].as_object().into_iter().flatten();
    let settings = ModelSettings {
        model_name: MODEL_NAME.into(),
        tokens,
        hidden,
        max_question_tokens,
        temperature_by_type,
        temperature_by_options: temperature_by_options
            .filter_map(|(key, temperature)| Some((key.clone(), limited_temperature(temperature)?)))
            .collect(),
    };
    let tokenizer_path = folder.join("tokenizer/tokenizer.json");
    let tokenizer_json = std::fs::read(&tokenizer_path).map_err(|error| format!("{}: {error}", tokenizer_path.display()))?;
    let tokenizer = tokenizers::from_bytes(&tokenizer_json).map_err(|error| error.to_string())?;
    let weights_path = folder.join("model.safetensors");
    let read_weights = || {
        // The weights are published as F16. The CPU has no fast F16 arithmetic.
        let (device, number_type) =
            if cfg!(target_os = "macos") { (Device::new_metal(0)?, DType::F16) } else { (Device::Cpu, DType::F32) };
        // Safety: nothing may change the weights while they are read.
        let on_device = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], number_type, &device)? };
        let on_cpu = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights_path], DType::F32, &Device::Cpu)? };
        let dense = |name: &str, weight_shape: &[usize], outputs: usize| {
            candle_core::Result::Ok(Dense {
                weight: on_cpu.get(weight_shape, &format!("{name}.weight"))?.flatten_all()?.to_vec1()?,
                bias: on_cpu.get(outputs, &format!("{name}.bias"))?.to_vec1()?,
            })
        };
        let scorer = Scorer {
            norm: dense("scorer.0", &[hidden], hidden)?,
            projection: dense("scorer.1", &[hidden, hidden], hidden)?,
            logit: dense("scorer.3", &[1, hidden], 1)?,
        };
        let original_laya = OriginalLaya::load(on_device, &encoder_config, tokens, head_layers)?;
        candle_core::Result::Ok((original_laya, scorer))
    };
    let (original_laya, scorer) = read_weights().map_err(|error| format!("{}: {error}", weights_path.display()))?;
    Ok(ModelParts { settings, tokenizer, scorer, decision_model: Box::new(original_laya) })
}
