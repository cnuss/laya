//! Laya's choice and yes/no (`noul`) questions: their prompt, and its scorer on the encoder's hidden states.
//! Both follow laya 0.7.1 (`common.py`), so that answers match the original's.
use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::io::{self, Write};
use tokenizers::{EncodeOptions, Tokenizer};

const LAYER_NORM_EPSILON: f32 = 1e-5;
const MAX_OPTION_TOKENS: usize = 48;
const MIN_INSTRUCTION_BUDGET: usize = 16;

/// What the scorer read for each question: the hidden state of each option.
pub type OptionStates = HashMap<String, Vec<Vec<f32>>>;

#[derive(Debug)]
pub enum AnswerError {
    InvalidRequest(String),
    Inference(String),
}

pub struct ModelSettings {
    pub model_name: String,
    /// The longest prompt.
    pub tokens: usize,
    pub hidden: usize,
    pub max_question_tokens: usize,
    pub temperature_by_type: Map<String, Value>,
    /// Keys as in `temperature_key`. These go before those by type.
    pub temperature_by_options: Map<String, Value>,
}

/// The encoder and the decision head.
pub trait DecisionModel {
    fn device_name(&self) -> &'static str;

    /// A row of hidden values for each token of the prompt. Rows of padding may follow.
    fn hidden_states(&mut self, token_ids: &[u32], question_type: &str) -> Result<Vec<f32>, String>;
}

pub struct ModelParts<'file> {
    pub settings: ModelSettings,
    pub tokenizer: Tokenizer,
    pub scorer: Scorer,
    pub decision_model: Box<dyn DecisionModel + 'file>,
}

/// Row-major weights of a dense layer, [outputs, inputs].
pub struct Dense {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Scorer {
    pub norm: Dense,
    pub projection: Dense,
    pub logit: Dense,
}

pub struct Laya<'file> {
    settings: ModelSettings,
    decision_model: Box<dyn DecisionModel + 'file>,
    tokenizer: Tokenizer,
    cls_token: u32,
    sep_token: u32,
    mask_token: u32,
    scorer: Scorer,
}

struct Prompt {
    token_ids: Vec<u32>,
    option_positions: Vec<usize>,
    dropped_state_tokens: usize,
}

impl Dense {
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

pub fn json_text(value: &Value) -> String {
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
    pub fn new(parts: ModelParts<'file>) -> Result<Self, String> {
        let ModelParts { settings, tokenizer, scorer, decision_model } = parts;
        let special_token = |token: &str| tokenizer.token_to_id(token).ok_or(format!("the tokenizer has no {token}"));
        let (cls_token, sep_token, mask_token) =
            (special_token("[CLS]")?, special_token("[SEP]")?, special_token("[MASK]")?);
        Ok(Self { settings, decision_model, tokenizer, cls_token, sep_token, mask_token, scorer })
    }

    pub fn model_name(&self) -> &str {
        &self.settings.model_name
    }

    pub fn device_name(&self) -> &'static str {
        self.decision_model.device_name()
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
        let budget = self.settings.max_question_tokens;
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
        if token_ids.len() >= self.settings.tokens {
            return Err(AnswerError::InvalidRequest(format!(
                "the question and its options take {} tokens; the model reads {}",
                token_ids.len(),
                self.settings.tokens
            )));
        }
        let mut state_ids = self.token_ids(state)?;
        let state_room = self.settings.tokens - token_ids.len() - 1;
        let dropped_state_tokens = state_ids.len().saturating_sub(state_room);
        state_ids.truncate(state_room);
        token_ids.extend(state_ids);
        token_ids.push(self.sep_token);
        Ok(Prompt { token_ids, option_positions, dropped_state_tokens })
    }

    /// What the scorer reads: the hidden state at the marker of each option.
    fn option_states(&mut self, prompt: &Prompt, question_type: &str) -> Result<Vec<Vec<f32>>, String> {
        let hidden_states = self.decision_model.hidden_states(&prompt.token_ids, question_type)?;
        let hidden = self.settings.hidden;
        if hidden_states.len() < prompt.token_ids.len() * hidden {
            return Err(format!("the model returned {} values", hidden_states.len()));
        }
        let state_at = |position: &usize| hidden_states[position * hidden..(position + 1) * hidden].to_vec();
        Ok(prompt.option_positions.iter().map(state_at).collect())
    }

    fn option_probabilities(&self, question_type: &str, option_states: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        let ModelSettings { temperature_by_options, temperature_by_type, .. } = &self.settings;
        let temperature = temperature_by_options
            .get(&temperature_key(question_type, option_states.len()))
            .or(temperature_by_type.get(question_type))
            .and_then(Value::as_f64)
            .ok_or(format!("the model has no temperature for {question_type}"))? as f32;
        let logits: Vec<f32> = option_states.iter().map(|state| self.scorer.logit(state) / temperature).collect();
        if logits.iter().any(|logit| !logit.is_finite()) {
            return Err("the scores are not numbers".into());
        }
        let largest_logit = largest(&logits);
        let shares: Vec<f32> = logits.iter().map(|logit| (logit - largest_logit).exp()).collect();
        let total: f32 = shares.iter().sum();
        Ok(shares.iter().map(|share| share / total).collect())
    }

    fn question_prompt(&self, state: &str, id: &str, question: &Value) -> Result<Prompt, AnswerError> {
        let invalid = |message: String| AnswerError::InvalidRequest(message);
        let (question_type, criteria) = (question["type"].as_str().unwrap_or_default(), &question["criteria"]);
        let option_texts = match question_type {
            "choice" => criteria.as_object().map(choice_option_texts).filter(|texts| !texts.is_empty()),
            "noul" if !question["labels"].is_null() => {
                return Err(invalid(format!("question '{id}': this server does not support 'labels'")));
            }
            "noul" => (criteria.is_null() || criteria.is_object()).then(|| noul_option_texts(criteria)),
            _ => return Err(invalid(format!("question '{id}': this server answers only types 'choice' and 'noul'"))),
        };
        let option_texts = option_texts.ok_or(invalid(format!("question '{id}' needs a 'criteria' object")))?;
        self.prompt(state, question_type, &json_text(&question["instructions"]), &option_texts)
    }

    pub fn reads_all_of(&self, state: &Value, id: &str, question: &Value) -> bool {
        self.question_prompt(&json_text(state), id, question).is_ok_and(|prompt| prompt.dropped_state_tokens == 0)
    }

    /// The body of a `POST /v1/systemone` response, and what its answers are based on.
    pub fn answer(&mut self, request: &Value) -> Result<(Value, OptionStates), AnswerError> {
        let invalid = |message: String| AnswerError::InvalidRequest(message);
        let questions = request["questions"].as_object().filter(|questions| !questions.is_empty());
        let questions = questions.ok_or(invalid("the request needs a 'questions' object".into()))?;
        let state = json_text(request.get("state").ok_or(invalid("the request needs a 'state'".into()))?);
        let mut states_by_question = OptionStates::new();
        let (mut answers, mut input_tokens, mut dropped_state_tokens) = (Map::new(), 0, 0);
        for (id, question) in questions {
            let (question_type, criteria) = (question["type"].as_str().unwrap_or_default(), &question["criteria"]);
            let prompt = self.question_prompt(&state, id, question)?;
            input_tokens += prompt.token_ids.len();
            dropped_state_tokens = dropped_state_tokens.max(prompt.dropped_state_tokens);
            let option_states = self.option_states(&prompt, question_type).map_err(AnswerError::Inference)?;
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
            states_by_question.insert(id.clone(), option_states);
        }
        let body = json!({
            "model": self.settings.model_name,
            "answers": answers,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": 0,
                "truncated": dropped_state_tokens > 0,
                "state_tokens_dropped": dropped_state_tokens,
            },
        });
        Ok((body, states_by_question))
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
