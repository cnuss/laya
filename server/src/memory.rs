//! Memory: a person's answers to similar past requests, given to the model next to the new state.
//!
//! The model largely repeats the answers that it is given, so a wrong one does harm. A past request only counts if
//! its words are alike and the model, without memory, saw both in the same way: "the build failed" and "the build
//! succeeded" have nearly the same words.
use crate::history::History;
use crate::laya::{AnswerError, Laya, OptionStates, json_text};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashSet};
use std::sync::Mutex;

/// Of 1; how much the probabilities of two answers have in common.
const MIN_SHARED_PROBABILITY: f64 = 0.8;
const MAX_PAST_EVENT_CHARACTERS: usize = 160;
const MAX_PARTITIONS: usize = 16;
const MAX_PARTITION_BYTES: usize = 256;

pub struct MemorySettings {
    /// How many past answers the model gets for a question, at most. 0 is off.
    pub max_past_answers: usize,
    /// From 0 to 1, the words that two states have in common.
    pub min_similarity: f64,
}

pub struct PastAnswer {
    pub request_id: u64,
    pub similarity: f64,
    pub state: Value,
    pub label: String,
}

/// `without_memory` is what the history keeps: past requests are compared by it, and the scorer is trained on it.
pub struct ModelAnswers {
    pub without_memory: Value,
    pub option_states: OptionStates,
    /// By question, only those that got past answers.
    pub with_memory: Map<String, Value>,
}

/// The names in `partitions`, a list, and in `partition`, a single one. The client chooses them.
/// None if they are not short texts.
pub fn partition_names(request: &Value) -> Option<BTreeSet<String>> {
    let listed_names = match &request["partitions"] {
        Value::Null => &[],
        Value::Array(names) if names.len() <= MAX_PARTITIONS => names.as_slice(),
        _ => return None,
    };
    let single_name = Some(&request["partition"]).filter(|name| !name.is_null());
    let is_short = |name: &&str| (1..=MAX_PARTITION_BYTES).contains(&name.len());
    listed_names.iter().chain(single_name).map(|name| name.as_str().filter(is_short).map(Into::into)).collect()
}

/// Requests without partitions only share with each other.
pub fn have_common_partition(partitions: &BTreeSet<String>, other_partitions: &BTreeSet<String>) -> bool {
    !partitions.is_disjoint(other_partitions) || partitions.is_empty() && other_partitions.is_empty()
}

pub fn words(state: &Value) -> HashSet<String> {
    let text = json_text(state).to_lowercase();
    text.split(|character: char| !character.is_alphanumeric()).filter(|word| !word.is_empty()).map(Into::into).collect()
}

/// The cosine of the two sets of words.
pub fn word_similarity(words: &HashSet<String>, other_words: &HashSet<String>) -> f64 {
    let sizes = (words.len() * other_words.len()) as f64;
    if sizes == 0.0 { 0.0 } else { words.intersection(other_words).count() as f64 / sizes.sqrt() }
}

fn shared_probability(answer: &Value, other_answer: &Value) -> f64 {
    if let (Some(probability), Some(other_probability)) = (answer["noul"].as_f64(), other_answer["noul"].as_f64()) {
        return 1.0 - (probability - other_probability).abs();
    }
    let probabilities = answer["probabilities"].as_object();
    probabilities.into_iter().flatten().fold(0.0, |shared, (label, probability)| {
        let other_probability = other_answer["probabilities"][label].as_f64().unwrap_or(0.0);
        shared + probability.as_f64().unwrap_or(0.0).min(other_probability)
    })
}

/// Whether the model, without memory, answered in nearly the same way.
pub fn is_seen_the_same_way(answers: &Map<String, Value>, other_answers: &Map<String, Value>) -> bool {
    let shared: Vec<f64> = answers
        .iter()
        .filter_map(|(question_id, answer)| Some(shared_probability(answer, other_answers.get(question_id)?)))
        .collect();
    !shared.is_empty() && shared.iter().sum::<f64>() / shared.len() as f64 >= MIN_SHARED_PROBABILITY
}

fn past_event_text(state: &Value) -> String {
    let only_field = state.as_object().filter(|fields| fields.len() == 1).and_then(|fields| fields.values().next());
    json_text(only_field.unwrap_or(state)).chars().take(MAX_PAST_EVENT_CHARACTERS).collect()
}

/// The past answers go last: the new state is the part that has to fit.
fn state_with_past_answers(state: &Value, past_answers: &[PastAnswer]) -> Value {
    let mut fields = state.as_object().cloned().unwrap_or_else(|| Map::from_iter([("event".to_string(), state.clone())]));
    let past_events = past_answers
        .iter()
        .map(|past| json!({"event": past_event_text(&past.state), "right_answer": past.label}))
        .collect();
    fields.insert("similar_past_events".into(), past_events);
    Value::Object(fields)
}

/// The response, and what the history keeps. A request can have its own `memory`, the most past answers it gets.
pub fn answer(
    laya: &mut Laya,
    history: &Mutex<History>,
    settings: &MemorySettings,
    request: &Value,
) -> Result<(Value, ModelAnswers), AnswerError> {
    if partition_names(request).is_none() {
        let detail = format!(
            "'partition' has to be a text of 1 to {MAX_PARTITION_BYTES} bytes, 'partitions' a list of up to {MAX_PARTITIONS}"
        );
        return Err(AnswerError::InvalidRequest(detail));
    }
    let (mut response, option_states) = laya.answer(request)?;
    let mut answers = ModelAnswers { without_memory: response["answers"].clone(), option_states, with_memory: Map::new() };
    let max_past_answers = request["memory"].as_u64().map_or(settings.max_past_answers, |past_answers| past_answers as usize);
    if max_past_answers == 0 {
        return Ok((response, answers));
    }
    let past_answers_by_question = history.lock().expect("the history is intact").similar_past_answers(
        request,
        &answers.without_memory,
        max_past_answers,
        settings.min_similarity,
    );
    for (question_id, past_answers) in past_answers_by_question {
        let question = &request["questions"][&question_id];
        let mut states = (1..=past_answers.len()).rev().map(|count| {
            let state = state_with_past_answers(&request["state"], &past_answers[..count]);
            (count, state)
        });
        let fitting = states.find(|(_, state)| laya.reads_all_of(state, &question_id, question));
        let Some((count, state)) = fitting else { continue };
        let (with_memory, _) = laya.answer(&json!({"state": state, "questions": {&question_id: question}}))?;
        let mut answer = with_memory["answers"][&question_id].clone();
        answer["memory"] = past_answers[..count]
            .iter()
            .map(|past| json!({"id": past.request_id, "label": past.label, "similarity": (past.similarity * 100.0).round() / 100.0}))
            .collect();
        answers.with_memory.insert(question_id.clone(), answer.clone());
        if let Some(option_states) = response["answers"][&question_id].get("option_states") {
            answer["option_states"] = option_states.clone();
        }
        response["answers"][&question_id] = answer;
        let input_tokens = [&response, &with_memory].map(|body| body["usage"]["input_tokens"].as_u64().unwrap_or(0));
        response["usage"]["input_tokens"] = json!(input_tokens.iter().sum::<u64>());
    }
    Ok((response, answers))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_is_the_share_of_common_words() {
        let similarity = |a: &str, b: &str| word_similarity(&words(&json!(a)), &words(&json!(b)));
        assert_eq!(similarity("The build failed.", "the BUILD failed"), 1.0);
        assert_eq!(similarity("a b c d", "a b x y"), 0.5);
        assert_eq!(similarity("a", ""), 0.0);
    }

    #[test]
    fn opposite_answers_are_not_seen_the_same_way() {
        let answers = |problem: f64| {
            let answer = json!({"kind": {"probabilities": {"problem": problem, "finished": 1.0 - problem}}});
            answer.as_object().unwrap().clone()
        };
        assert!(is_seen_the_same_way(&answers(0.9), &answers(0.8)));
        assert!(!is_seen_the_same_way(&answers(0.9), &answers(0.1)));
        assert!(!is_seen_the_same_way(&answers(0.9), &Map::new()));
    }

    #[test]
    fn partitions_are_short_texts_or_absent() {
        let count = |request: Value| partition_names(&request).map(|names| names.len());
        assert_eq!([json!({}), json!({"partitions": []})].map(count), [Some(0), Some(0)]);
        assert_eq!(count(json!({"partition": "a"})), Some(1));
        assert_eq!(count(json!({"partition": "a", "partitions": ["b", "a", "b"]})), Some(2));
        for partitions in [json!("github"), json!([1]), json!([""]), json!(["x".repeat(257)]), json!(vec!["x"; 17])] {
            assert_eq!(count(json!({"partitions": partitions})), None);
        }
        for partition in [json!(1), json!(""), json!(["github"])] {
            assert_eq!(count(json!({"partition": partition})), None);
        }
    }

    #[test]
    fn one_common_partition_is_enough() {
        let have_common = |request: Value, other_request: Value| {
            have_common_partition(&partition_names(&request).unwrap(), &partition_names(&other_request).unwrap())
        };
        assert!(have_common(json!({"partitions": ["github", "work"]}), json!({"partition": "work"})));
        assert!(have_common(json!({"partitions": []}), json!({})));
        assert!(!have_common(json!({"partition": "github"}), json!({"partition": "email"})));
        assert!(!have_common(json!({"partition": "github"}), json!({})));
    }

    #[test]
    fn past_answers_follow_the_state() {
        let past = PastAnswer { request_id: 1, similarity: 0.7, state: json!({"event": "é".repeat(200)}), label: "news".into() };
        let state = state_with_past_answers(&json!({"event": "new"}), &[past]);
        let expected = json!({"event": "new", "similar_past_events": [{"event": "é".repeat(160), "right_answer": "news"}]});
        assert_eq!(json_text(&state), json_text(&expected));
    }
}
