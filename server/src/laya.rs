//! Laya's choice and yes/no (`noul`) questions: their prompt, and its scorer on the encoder's hidden states.
//! Both follow laya 0.7.1 (`common.py`), so that answers match the original's.
use crate::chip_encoder::ChipEncoder;
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Map, Value, json};
use std::io::{self, Write};
use std::ops::Range;
use tokenizers::{EncodeOptions, Tokenizer};

/// For model files whose config has no `dropped_key_bias`.
const DEFAULT_DROPPED_KEY_BIAS: f64 = -100.0;
const LAYER_NORM_EPSILON: f32 = 1e-5;
const MAX_OPTION_TOKENS: usize = 48;
const MIN_INSTRUCTION_BUDGET: usize = 16;

#[derive(Debug)]
pub enum AnswerError {
    InvalidRequest(String),
    Inference(String),
}

struct Config {
    model_name: String,
    tokens: usize,
    hidden: usize,
    heads: usize,
    local_window: usize,
    dropped_key_bias: f32,
    max_question_tokens: usize,
    temperature: f32,
    temperature_by_options: Map<String, Value>,
    word_rows_input: String,
    full_attention_bias_input: String,
    local_attention_bias_input: String,
    /// Empty for model files with one output.
    hidden_states_output: String,
}

/// Row-major weights of a dense layer, [outputs, inputs].
struct Dense {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Scorer {
    norm: Dense,
    projection: Dense,
    logit: Dense,
}

pub struct Laya<'file> {
    config: Config,
    encoder: ChipEncoder,
    tokenizer: Tokenizer,
    cls_token: u32,
    sep_token: u32,
    mask_token: u32,
    word_embeddings: &'file [u8],
    scorer: Scorer,
}

struct Prompt {
    token_ids: Vec<u32>,
    option_positions: Vec<usize>,
    dropped_state_tokens: usize,
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect()
}

fn read_config(metadata: &std::collections::HashMap<String, String>) -> Result<Config, String> {
    let text = metadata.get("config").ok_or("the model file has no config")?;
    let config: Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    let string = |name: &str| config[name].as_str().map(String::from).ok_or(format!("config has no {name}"));
    let number = |name: &str| config[name].as_u64().map(|n| n as usize).ok_or(format!("config has no {name}"));
    Ok(Config {
        model_name: string("model_name")?,
        tokens: number("tokens")?,
        hidden: number("hidden")?,
        heads: number("heads")?,
        local_window: number("local_window")?,
        dropped_key_bias: config["dropped_key_bias"].as_f64().unwrap_or(DEFAULT_DROPPED_KEY_BIAS) as f32,
        max_question_tokens: number("max_question_tokens")?,
        temperature: config["temperature"].as_f64().ok_or("config has no temperature")? as f32,
        temperature_by_options: config["temperature_by_options"].as_object().cloned().unwrap_or_default(),
        word_rows_input: string("word_rows_input")?,
        full_attention_bias_input: string("full_attention_bias_input")?,
        local_attention_bias_input: string("local_attention_bias_input")?,
        hidden_states_output: string("hidden_states_output").unwrap_or_default(),
    })
}

impl Dense {
    fn read(file: &SafeTensors, name: &str) -> Result<Self, String> {
        let tensor = |part: &str| {
            let view = file.tensor(&format!("{name}.{part}")).map_err(|error| format!("{name}.{part}: {error}"))?;
            if view.dtype() != Dtype::F32 { Err(format!("{name}.{part} is not F32")) } else { Ok(floats(view.data())) }
        };
        Ok(Self { weight: tensor("weight")?, bias: tensor("bias")? })
    }

    fn apply(&self, input: &[f32]) -> Vec<f32> {
        self.weight
            .chunks_exact(input.len())
            .zip(&self.bias)
            .map(|(row, bias)| row.iter().zip(input).map(|(weight, value)| weight * value).sum::<f32>() + bias)
            .collect()
    }
}

/// The exact GELU, x * Phi(x), with erf by its series or, for large x, its limit.
fn gelu(x: f32) -> f32 {
    let scaled = f64::from(x) / std::f64::consts::SQRT_2;
    let erf = if scaled.abs() > 5.0 {
        scaled.signum()
    } else {
        let mut term = scaled;
        let mut sum = scaled;
        for n in 1..200 {
            term *= -scaled * scaled / f64::from(n);
            let addend = term / f64::from(2 * n + 1);
            sum += addend;
            if addend.abs() < 1e-17 {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    };
    (f64::from(x) * 0.5 * (1.0 + erf)) as f32
}

impl Scorer {
    fn logit(&self, state: &[f32]) -> f32 {
        let mean = state.iter().sum::<f32>() / state.len() as f32;
        let variance = state.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / state.len() as f32;
        let deviation = (variance + LAYER_NORM_EPSILON).sqrt();
        let normalized: Vec<f32> = state
            .iter()
            .zip(self.norm.weight.iter().zip(&self.norm.bias))
            .map(|(value, (weight, bias))| (value - mean) / deviation * weight + bias)
            .collect();
        let activated: Vec<f32> = self.projection.apply(&normalized).into_iter().map(gelu).collect();
        self.logit.apply(&activated)[0]
    }
}

/// JSON spaced as Python's `json.dumps` does, which is how Laya read it in training.
struct PythonSpacing;

impl Formatter for PythonSpacing {
    fn begin_array_value<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }
}

fn json_text(value: &Value) -> String {
    if let Value::String(text) = value {
        return text.clone();
    }
    let mut json = Vec::new();
    value.serialize(&mut Serializer::with_formatter(&mut json, PythonSpacing)).expect("a JSON value serializes");
    String::from_utf8(json).expect("JSON is UTF-8")
}

/// How sure an answer is, by the formula of Jev's own client.
fn jev_confidence(probabilities: &[f32]) -> f32 {
    let uniform = 1.0 / probabilities.len() as f32;
    if probabilities.len() == 1 { 1.0 } else { (largest(probabilities) - uniform) / (1.0 - uniform) }
}

/// Laya's `confidence`: 1 minus the normalized entropy.
fn entropy_confidence(probabilities: &[f32]) -> f32 {
    if probabilities.len() < 2 {
        return 1.0;
    }
    let entropy: f32 = probabilities.iter().map(|p| -p * p.max(1e-12).ln()).sum();
    (1.0 - entropy / (probabilities.len() as f32).ln()).clamp(0.0, 1.0)
}

fn largest(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

fn rounded(value: f32) -> f64 {
    (f64::from(value) * 1e4).round() / 1e4
}

/// The key of a question's temperature in `temperature_by_options`.
fn temperature_key(question_type: &str, options: usize) -> String {
    let options_range = match options {
        0..=2 => "2",
        3..=5 => "3-5",
        6..=10 => "6-10",
        _ => "11+",
    };
    format!("{question_type}:{options_range}")
}

fn has_text(description: &Value) -> bool {
    !description.is_null() && description != ""
}

fn choice_option_texts(criteria: &Map<String, Value>) -> Vec<String> {
    criteria
        .iter()
        .map(|(label, description)| {
            if has_text(description) { format!("{label}: {}", json_text(description)) } else { label.clone() }
        })
        .collect()
}

/// The two options of a yes/no question: false, then true.
fn noul_option_texts(criteria: &Value) -> Vec<String> {
    [("false", "no, the statement does not hold"), ("true", "yes, the statement holds")]
        .into_iter()
        .map(|(label, default_description)| {
            let description = &criteria[label];
            let text = if has_text(description) { json_text(description) } else { default_description.to_string() };
            format!("{label}: {text}")
        })
        .collect()
}

fn choice_answer(criteria: &Map<String, Value>, probabilities: &[f32]) -> Value {
    let chosen = probabilities.iter().position(|p| *p == largest(probabilities)).expect("a largest probability");
    json!({
        "type": "choice",
        "choice": criteria.keys().nth(chosen),
        "probabilities": criteria.keys().cloned().zip(probabilities.iter().map(|p| json!(rounded(*p)))).collect::<Map<_, _>>(),
        "confidence": rounded(entropy_confidence(probabilities)),
        "answer_confidence": rounded(largest(probabilities)),
        "x_jev_confidence": rounded(jev_confidence(probabilities)),
    })
}

/// `noul` is the probability of true.
fn noul_answer(probabilities: &[f32]) -> Value {
    json!({
        "type": "noul",
        "noul": rounded(probabilities[1]),
        "confidence": rounded(largest(probabilities)),
        "answer_confidence": rounded(largest(probabilities)),
        "x_jev_confidence": rounded(jev_confidence(probabilities)),
    })
}

impl<'file> Laya<'file> {
    pub fn load(model_file: &'file [u8]) -> Result<Self, String> {
        let (_, header) = SafeTensors::read_metadata(model_file).map_err(|error| error.to_string())?;
        let config = read_config(header.metadata().as_ref().ok_or("the model file has no metadata")?)?;
        let file = SafeTensors::deserialize(model_file).map_err(|error| error.to_string())?;
        let bytes = |name: &str| file.tensor(name).map(|view| view.data()).map_err(|error| format!("{name}: {error}"));
        let tokenizer = tokenizers::from_bytes(bytes("tokenizer_json")?).map_err(|error| error.to_string())?;
        let special_token = |token: &str| tokenizer.token_to_id(token).ok_or(format!("the tokenizer has no {token}"));
        let (cls_token, sep_token, mask_token) =
            (special_token("[CLS]")?, special_token("[SEP]")?, special_token("[MASK]")?);
        Ok(Self {
            encoder: ChipEncoder::open(bytes("encoder_hef")?)?,
            word_embeddings: bytes("word_embeddings")?,
            scorer: Scorer {
                norm: Dense::read(&file, "scorer.0")?,
                projection: Dense::read(&file, "scorer.1")?,
                logit: Dense::read(&file, "scorer.3")?,
            },
            config,
            tokenizer,
            cls_token,
            sep_token,
            mask_token,
        })
    }

    pub fn model_name(&self) -> &str {
        &self.config.model_name
    }

    fn token_ids(&self, text: &str) -> Result<Vec<u32>, AnswerError> {
        let options = EncodeOptions::no_specials().without_padding().without_truncation();
        let encodings = self.tokenizer.encode(text.replace("[MASK]", " "), &options).wait();
        Ok(encodings.map_err(|error| AnswerError::Inference(error.to_string()))?[0].ids().to_vec())
    }

    /// [CLS] type question: instructions [SEP] [MASK] option [MASK] option ... [SEP] state [SEP]
    fn prompt(
        &self,
        state: &str,
        question_type: &str,
        instructions: &str,
        option_texts: &[String],
    ) -> Result<Prompt, AnswerError> {
        let budget = self.config.max_question_tokens;
        let mut options = Vec::new();
        for text in option_texts {
            let mut option = self.token_ids(&format!(" {text}"))?;
            option.truncate(MAX_OPTION_TOKENS);
            option.insert(0, self.mask_token);
            options.push(option);
        }
        let option_tokens = |options: &[Vec<u32>]| options.iter().map(Vec::len).sum::<usize>();
        if budget < option_tokens(&options) + MIN_INSTRUCTION_BUDGET {
            let tokens_per_option = ((budget - MIN_INSTRUCTION_BUDGET) / options.len()).max(4);
            options.iter_mut().for_each(|option| option.truncate(tokens_per_option));
        }
        let mut question = self.token_ids(&format!("{question_type} question: {instructions}"))?;
        question.truncate(budget.saturating_sub(option_tokens(&options)).max(8));

        let mut token_ids = vec![self.cls_token];
        token_ids.extend(question);
        token_ids.push(self.sep_token);
        let mut option_positions = Vec::new();
        for option in options {
            option_positions.push(token_ids.len());
            token_ids.extend(option);
        }
        token_ids.push(self.sep_token);
        if token_ids.len() >= self.config.tokens {
            return Err(AnswerError::InvalidRequest(format!(
                "the question and its options take {} tokens; the model reads {}",
                token_ids.len(),
                self.config.tokens
            )));
        }
        let mut state_ids = self.token_ids(state)?;
        let state_room = self.config.tokens - token_ids.len() - 1;
        let dropped_state_tokens = state_ids.len().saturating_sub(state_room);
        state_ids.truncate(state_room);
        token_ids.extend(state_ids);
        token_ids.push(self.sep_token);
        Ok(Prompt { token_ids, option_positions, dropped_state_tokens })
    }

    fn word_row_bytes(&self, token: u32) -> Range<usize> {
        let row_size = self.config.hidden * 4;
        token as usize * row_size..(token as usize + 1) * row_size
    }

    fn write_chip_inputs(&mut self, token_ids: &[u32]) -> Result<(), String> {
        let Config { tokens, hidden, heads, local_window, dropped_key_bias, .. } = self.config;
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

    /// What the scorer reads: the hidden state at the marker of each option.
    fn option_states(&mut self, prompt: &Prompt) -> Result<Vec<Vec<f32>>, String> {
        self.write_chip_inputs(&prompt.token_ids)?;
        let hidden_states = self.encoder.hidden_states(&self.config.hidden_states_output)?;
        let hidden = self.config.hidden;
        if hidden_states.len() != self.config.tokens * hidden {
            return Err(format!("the encoder returned {} values", hidden_states.len()));
        }
        let state_at = |position: &usize| hidden_states[position * hidden..(position + 1) * hidden].to_vec();
        Ok(prompt.option_positions.iter().map(state_at).collect())
    }

    fn option_probabilities(&self, question_type: &str, option_states: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let temperature = self
            .config
            .temperature_by_options
            .get(&temperature_key(question_type, option_states.len()))
            .and_then(Value::as_f64)
            .map_or(self.config.temperature, |temperature| temperature as f32);
        let logits: Vec<f32> = option_states.iter().map(|state| self.scorer.logit(state) / temperature).collect();
        if logits.iter().any(|logit| !logit.is_finite()) {
            return Err("the scores are not numbers".into());
        }
        let largest_logit = largest(&logits);
        let shares: Vec<f32> = logits.iter().map(|logit| (logit - largest_logit).exp()).collect();
        let total: f32 = shares.iter().sum();
        Ok(shares.iter().map(|share| share / total).collect())
    }

    /// The body of a `POST /v1/systemone` response.
    pub fn answer(&mut self, request: &Value) -> Result<Value, AnswerError> {
        let invalid = |message: String| AnswerError::InvalidRequest(message);
        let questions = request["questions"].as_object().filter(|questions| !questions.is_empty());
        let questions = questions.ok_or(invalid("the request needs a 'questions' object".into()))?;
        let state = json_text(request.get("state").ok_or(invalid("the request needs a 'state'".into()))?);
        let (mut answers, mut input_tokens, mut dropped_state_tokens) = (Map::new(), 0, 0);
        for (id, question) in questions {
            let question_type = question["type"].as_str().unwrap_or_default();
            let criteria = &question["criteria"];
            let option_texts = match question_type {
                "choice" => criteria.as_object().map(choice_option_texts).filter(|texts| !texts.is_empty()),
                "noul" if !question["labels"].is_null() => {
                    return Err(invalid(format!("question '{id}': this server does not support 'labels'")));
                }
                "noul" => (criteria.is_null() || criteria.is_object()).then(|| noul_option_texts(criteria)),
                _ => return Err(invalid(format!("question '{id}': this server answers only types 'choice' and 'noul'"))),
            };
            let option_texts = option_texts.ok_or(invalid(format!("question '{id}' needs a 'criteria' object")))?;
            let prompt = self.prompt(&state, question_type, &json_text(&question["instructions"]), &option_texts)?;
            input_tokens += prompt.token_ids.len();
            dropped_state_tokens = dropped_state_tokens.max(prompt.dropped_state_tokens);
            let option_states = self.option_states(&prompt).map_err(AnswerError::Inference)?;
            let probabilities =
                self.option_probabilities(question_type, &option_states).map_err(AnswerError::Inference)?;
            let mut answer = match criteria.as_object() {
                Some(criteria) if question_type == "choice" => choice_answer(criteria, &probabilities),
                _ => noul_answer(&probabilities),
            };
            if request["option_states"] == true {
                answer["option_states"] = json!(option_states);
            }
            answers.insert(id.clone(), answer);
        }
        Ok(json!({
            "model": self.config.model_name,
            "answers": answers,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "truncated": dropped_state_tokens > 0,
                "state_tokens_dropped": dropped_state_tokens,
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_text_is_spaced_as_python_does() {
        let state = json!({"article": "Zürich \"wins\"\n", "tags": ["a", 1, null], "empty": {}});
        assert_eq!(json_text(&state), r#"{"article": "Zürich \"wins\"\n", "tags": ["a", 1, null], "empty": {}}"#);
        assert_eq!(json_text(&json!("plain text")), "plain text");
    }

    #[test]
    fn noul_options_are_worded_as_laya_does() {
        let default_texts = ["false: no, the statement does not hold", "true: yes, the statement holds"];
        assert_eq!(noul_option_texts(&Value::Null), default_texts);
        assert_eq!(noul_option_texts(&json!({"true": "fraud", "false": ""})), [default_texts[0], "true: fraud"]);
    }
}
