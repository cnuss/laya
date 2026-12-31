//! The last requests, with their answers and the labels that a person or an LLM gives them.
use crate::history_folder::{HistoryFolder, utc_text};
use crate::laya::{OptionStates, json_text};
use crate::memory::{
    ModelAnswers, PastAnswer, have_common_partition, is_seen_the_same_way, partition_names, word_similarity, words,
};
use serde_json::{Map, Value, json};
use std::collections::{BTreeSet, HashMap};
use std::time::{SystemTime, UNIX_EPOCH};

/// The model reads at most 512 tokens, so larger requests are of no use here.
const MAX_KEPT_REQUEST_BYTES: usize = 64 << 10;
const MAX_LINK_BYTES: usize = 2048;
/// An LLM's client cuts off or refuses a longer list.
const MAX_LISTED_BYTES: usize = 48 << 10;

pub const LABELED_BY_PERSON: &str = "person";
pub const LABELED_BY_LLM: &str = "llm";

struct AnsweredRequest {
    id: u64,
    model: Value,
    unix_seconds: u64,
    partitions: BTreeSet<String>,
    state: Value,
    questions: Map<String, Value>,
    /// Where a person can read more. The model does not see it.
    link: Value,
    /// By question, without memory.
    answers: Map<String, Value>,
    answers_with_memory: Map<String, Value>,
    option_states: OptionStates,
    /// By question.
    labels: Map<String, Value>,
    /// Every label that a question had, oldest first, with its time and who gave it. Null is a label that was taken away.
    label_history: HashMap<String, Vec<Value>>,
}

pub struct History {
    model: Value,
    max_requests: usize,
    requests: Vec<AnsweredRequest>,
    next_id: u64,
    folder: Option<HistoryFolder>,
}

fn is_choice_of(question: &Value, label: &str) -> bool {
    match question["type"].as_str() {
        Some("noul") => ["true", "false"].contains(&label),
        _ => question["criteria"].get(label).is_some(),
    }
}

/// Null for anything but a web address: the page makes a link of it, and a `javascript:` address would run there.
fn web_link(link: &Value) -> Value {
    let is_web_address = |address: &&str| {
        address.len() <= MAX_LINK_BYTES && (address.starts_with("https://") || address.starts_with("http://"))
    };
    link.as_str().filter(is_web_address).into()
}

fn unix_seconds_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |duration| duration.as_secs())
}

impl AnsweredRequest {
    fn listed(&self, details: Value) -> Value {
        let mut listed = json!({
            "id": self.id,
            "received": utc_text(self.unix_seconds),
            "partitions": self.partitions,
            "state": self.state,
            "link": self.link,
        });
        if let (Value::Object(listed), Value::Object(details)) = (&mut listed, details) {
            listed.extend(details);
        }
        listed
    }

    fn training_line(&self, question_id: &str) -> String {
        let line = json!({
            "id": self.id,
            "model": self.model,
            "time": self.unix_seconds,
            "partitions": self.partitions,
            "state": self.state,
            "question_id": question_id,
            "question": self.questions.get(question_id),
            "link": self.link,
            "label": self.labels.get(question_id),
            "label_history": self.label_history.get(question_id).map_or(&[][..], Vec::as_slice),
            "answer": self.answers.get(question_id),
            "answer_with_memory": self.answers_with_memory.get(question_id),
            "option_states": self.option_states.get(question_id),
        });
        format!("{line}\n")
    }

    fn training_lines(&self, only_labeled: bool) -> String {
        let question_ids = self.questions.keys().filter(|question_id| !only_labeled || self.labels.contains_key(*question_id));
        question_ids.map(|question_id| self.training_line(question_id)).collect()
    }

    /// A later line for the same question replaces an earlier one.
    fn from_training_lines(id: u64, lines: Vec<Value>) -> Result<Self, String> {
        let (first, last) = lines.first().zip(lines.last()).ok_or(format!("request {id} has no questions"))?;
        let mut request = Self {
            id,
            model: last["model"].clone(),
            unix_seconds: first["time"].as_u64().unwrap_or(0),
            partitions: partition_names(first).unwrap_or_default(),
            state: first["state"].clone(),
            questions: Map::new(),
            link: web_link(&first["link"]),
            answers: Map::new(),
            answers_with_memory: Map::new(),
            option_states: OptionStates::new(),
            labels: Map::new(),
            label_history: HashMap::new(),
        };
        for mut line in lines {
            let question_id = line["question_id"].as_str().ok_or(format!("request {id} has no question_id"))?.to_string();
            if !line["option_states"].is_null() {
                let option_states = serde_json::from_value(line["option_states"].take());
                let option_states = option_states.map_err(|error| format!("request {id}: {error}"))?;
                request.option_states.insert(question_id.clone(), option_states);
            }
            if let Value::Array(label_history) = line["label_history"].take() {
                request.label_history.insert(question_id.clone(), label_history);
            }
            if line["label"].is_string() {
                request.labels.insert(question_id.clone(), line["label"].take());
            } else {
                request.labels.remove(&question_id);
            }
            if line["answer_with_memory"].is_object() {
                request.answers_with_memory.insert(question_id.clone(), line["answer_with_memory"].take());
            }
            request.answers.insert(question_id.clone(), line["answer"].take());
            request.questions.insert(question_id, line["question"].take());
        }
        Ok(request)
    }
}

impl History {
    /// Continues with what `folder` has. Without a folder, the history is only in memory.
    pub fn new(
        max_requests: usize,
        model_name: &str,
        device_name: &str,
        folder: Option<HistoryFolder>,
    ) -> Result<Self, String> {
        let stored = folder.as_ref().map(|folder| folder.read_last(max_requests)).transpose()?;
        let (last_id, stored_requests) = stored.map_or_else(Default::default, |stored| (stored.last_id, stored.requests));
        Ok(Self {
            model: json!({"name": model_name, "device": device_name}),
            max_requests,
            next_id: last_id + 1,
            requests: stored_requests
                .into_iter()
                .map(|(id, lines)| AnsweredRequest::from_training_lines(id, lines))
                .collect::<Result<_, _>>()?,
            folder,
        })
    }

    /// Labels are work: labeled requests go last.
    fn drop_one(&mut self) {
        let oldest_without_label = self.requests.iter().position(|kept| kept.labels.is_empty());
        self.requests.remove(oldest_without_label.unwrap_or(0));
    }

    /// A request with `"history": false` is not kept.
    pub fn add(&mut self, request: &Value, model_answers: ModelAnswers) {
        let ModelAnswers { without_memory: answers, option_states, with_memory } = model_answers;
        let (state, questions) = (&request["state"], &request["questions"]);
        let (Some(questions), Some(answers)) = (questions.as_object(), answers.as_object()) else { return };
        if self.max_requests == 0
            || request["history"] == false
            || json_text(state).len() + json_text(&request["questions"]).len() > MAX_KEPT_REQUEST_BYTES {
            return;
        }
        let partitions = partition_names(request).unwrap_or_default();
        let same_request = self.requests.iter().position(|kept| {
            kept.state == *state && kept.questions == *questions && kept.partitions == partitions
        });
        let index = if let Some(index) = same_request {
            let kept = &mut self.requests[index];
            if kept.model == self.model {
                return;
            }
            (kept.model, kept.answers, kept.option_states) = (self.model.clone(), answers.clone(), option_states);
            kept.answers_with_memory = with_memory;
            index
        } else {
            if self.requests.len() == self.max_requests {
                self.drop_one();
            }
            self.requests.push(AnsweredRequest {
                id: self.next_id,
                model: self.model.clone(),
                unix_seconds: unix_seconds_now(),
                partitions,
                state: state.clone(),
                questions: questions.clone(),
                link: web_link(&request["link"]),
                answers: answers.clone(),
                answers_with_memory: with_memory,
                option_states,
                labels: Map::new(),
                label_history: HashMap::new(),
            });
            self.next_id += 1;
            self.requests.len() - 1
        };
        let kept = &self.requests[index];
        if let Some(folder) = &self.folder
            && let Err(error) = folder.append(unix_seconds_now(), &kept.training_lines(false), &kept.training_lines(true))
        {
            eprintln!("a request is only in memory: {error}");
        }
    }

    /// By question, the labels of the most similar requests with the same question, the most similar first.
    pub fn similar_past_answers(
        &self,
        request: &Value,
        answers: &Value,
        max_past_answers: usize,
        min_similarity: f64,
    ) -> Vec<(String, Vec<PastAnswer>)> {
        let (Some(questions), Some(answers)) = (request["questions"].as_object(), answers.as_object()) else { return Vec::new() };
        let request_words = words(&request["state"]);
        let partitions = partition_names(request).unwrap_or_default();
        let mut similar: Vec<(f64, &AnsweredRequest)> = self
            .requests
            .iter()
            .filter(|kept| !kept.labels.is_empty() && have_common_partition(&kept.partitions, &partitions))
            .map(|kept| (word_similarity(&request_words, &words(&kept.state)), kept))
            .filter(|(similarity, kept)| *similarity >= min_similarity && is_seen_the_same_way(answers, &kept.answers))
            .collect();
        similar.sort_by(|(similarity, _), (other_similarity, _)| other_similarity.total_cmp(similarity));
        let past_answer = |question_id: &str, question: &Value, similarity: f64, kept: &AnsweredRequest| {
            let label = kept.labels.get(question_id).filter(|_| kept.questions.get(question_id) == Some(question))?;
            Some(PastAnswer { request_id: kept.id, similarity, state: kept.state.clone(), label: label.as_str()?.into() })
        };
        let past_answers = |question_id: &str, question: &Value| -> Vec<PastAnswer> {
            let found = similar.iter().filter_map(|(similarity, kept)| past_answer(question_id, question, *similarity, kept));
            found.take(max_past_answers).collect()
        };
        questions
            .iter()
            .map(|(question_id, question)| (question_id.clone(), past_answers(question_id, question)))
            .filter(|(_, past_answers)| !past_answers.is_empty())
            .collect()
    }

    /// The ids and labels of all kept requests, and the contents of those after `last_seen_id`.
    pub fn requests_after(&self, last_seen_id: u64) -> Value {
        let new_requests = self.requests.iter().filter(|kept| kept.id > last_seen_id);
        let labeled = self.requests.iter().filter(|kept| !kept.labels.is_empty());
        let labels: Map<String, Value> = labeled.map(|kept| (kept.id.to_string(), kept.labels.clone().into())).collect();
        json!({
            "model": self.model,
            "max_history": self.max_requests,
            "folder": self.folder.as_ref().map(|folder| folder.path().display().to_string()),
            "ids": self.requests.iter().map(|kept| kept.id).collect::<Vec<_>>(),
            "labels": labels,
            "requests": new_requests.map(|kept| json!({
                "id": kept.id,
                "time": kept.unix_seconds,
                "state": kept.state,
                "questions": kept.questions,
                "link": kept.link,
                "answers": kept.answers,
                "answers_with_memory": kept.answers_with_memory,
            })).collect::<Vec<_>>(),
        })
    }

    /// The first `max_count` of `listed`, but no more than an LLM's client takes; at least one.
    fn listed_requests(listed: impl Iterator<Item = Value>, max_count: usize) -> Vec<Value> {
        let mut listed_bytes = 0;
        let fits = |request: &Value| {
            let is_first = listed_bytes == 0;
            listed_bytes += request.to_string().len();
            is_first || listed_bytes <= MAX_LISTED_BYTES
        };
        listed.take(max_count).take_while(fits).collect()
    }

    /// For an LLM to label, oldest first, without the model's answers: it would tend to repeat them.
    pub fn unlabeled_requests(&self, after_id: u64, max_count: usize) -> Value {
        let is_unlabeled = |kept: &&AnsweredRequest| {
            kept.id > after_id && kept.questions.keys().any(|question_id| !kept.labels.contains_key(question_id))
        };
        let unlabeled = self.requests.iter().filter(is_unlabeled);
        let count = unlabeled.clone().count();
        let requests = Self::listed_requests(
            unlabeled.map(|kept| {
                let questions = kept.questions.iter().filter(|(question_id, _)| !kept.labels.contains_key(*question_id));
                let questions: Map<String, Value> = questions.map(|(id, question)| (id.clone(), question.clone())).collect();
                kept.listed(json!({"questions": questions}))
            }),
            max_count,
        );
        json!({"unlabeled_after_these": count - requests.len(), "requests": requests})
    }

    /// Newest first.
    pub fn labeled_requests(&self, max_count: usize) -> Value {
        let labeled = self.requests.iter().rev().filter(|kept| !kept.labels.is_empty());
        json!({"requests": Self::listed_requests(labeled.map(|kept| kept.listed(json!({"labels": kept.labels}))), max_count)})
    }

    /// Adds to what is on disk; the newest label counts. A null label takes the label away.
    pub fn set_label(&mut self, submitted: &Value, labeled_by: &str) -> Result<(), String> {
        let id = submitted["id"].as_u64().ok_or("the label needs the 'id' of a request")?;
        let question_id = submitted["question"].as_str().ok_or("the label needs a 'question'")?;
        let index = self.requests.iter().position(|kept| kept.id == id).ok_or("this request is no longer in the history")?;
        let kept = &mut self.requests[index];
        let question = kept.questions.get(question_id).ok_or("the request has no such question")?;
        let replaced_label = kept.labels.get(question_id).cloned().unwrap_or_default();
        match submitted["label"].as_str() {
            Some(label) if is_choice_of(question, label) => {
                kept.labels.insert(question_id.into(), label.into());
            }
            None if submitted["label"].is_null() => {
                kept.labels.remove(question_id);
            }
            _ => return Err("the question has no such answer".into()),
        }
        if replaced_label != submitted["label"] {
            let given_label = json!({"label": submitted["label"], "time": unix_seconds_now(), "labeled_by": labeled_by});
            kept.label_history.entry(question_id.into()).or_default().push(given_label);
        }
        let line = kept.training_line(question_id);
        let stored = self.folder.as_ref().map_or(Ok(()), |folder| folder.append(unix_seconds_now(), &line, &line));
        stored.map_err(|error| format!("the label is only in memory: {error}"))
    }

    /// One line of JSON for each question. `option_states` is what the scorer read: a row for each option, in
    /// the order of the question's criteria; false, then true, for yes/no questions.
    pub fn training_lines(&self, only_labeled: bool) -> String {
        self.requests.iter().map(|kept| kept.training_lines(only_labeled)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;
    use std::io::Write;

    fn request(event: &str) -> Value {
        json!({"state": {"event": event}, "questions": {
            "kind": {"type": "choice", "instructions": "What?", "criteria": {"problem": "broken", "news": null}},
            "urgent": {"type": "noul", "instructions": "Urgent."}}})
    }

    fn add(history: &mut History, event: &str) {
        let option_states = OptionStates::from([("kind".into(), vec![vec![0.5], vec![0.25]])]);
        let without_memory = json!({"kind": {"choice": "news", "probabilities": {"problem": 0.1, "news": 0.9}}});
        history.add(&request(event), ModelAnswers { without_memory, option_states, with_memory: Map::new() });
    }

    #[test]
    fn labeled_requests_are_dropped_last() {
        let mut history = History::new(2, "laya", "cpu", None).unwrap();
        ["first", "first", "second"].map(|event| add(&mut history, event));
        history.set_label(&json!({"id": 1, "question": "kind", "label": "problem"}), LABELED_BY_PERSON).unwrap();
        add(&mut history, "third");
        assert_eq!(history.requests_after(0)["ids"], json!([1, 3]));
        assert_eq!(history.requests_after(1)["requests"][0]["state"]["event"], "third");
    }

    #[test]
    fn labels_are_checked_and_exported() {
        let mut history = History::new(2, "laya", "cpu", None).unwrap();
        add(&mut history, "first");
        assert!(history.set_label(&json!({"id": 1, "question": "kind", "label": "other"}), LABELED_BY_PERSON).is_err());
        assert!(history.set_label(&json!({"id": 1, "question": "kind", "label": 1}), LABELED_BY_PERSON).is_err());
        assert!(history.set_label(&json!({"id": 2, "question": "kind", "label": "news"}), LABELED_BY_PERSON).is_err());
        history.set_label(&json!({"id": 1, "question": "kind", "label": "problem"}), LABELED_BY_PERSON).unwrap();
        let line: Value = serde_json::from_str(history.training_lines(true).trim()).unwrap();
        assert_eq!((&line["label"], &line["option_states"]), (&json!("problem"), &json!([[0.5], [0.25]])));
        assert_eq!(history.training_lines(false).lines().count(), 2);
        history.set_label(&json!({"id": 1, "question": "kind", "label": null}), LABELED_BY_PERSON).unwrap();
        assert_eq!(history.training_lines(true), "");
    }

    #[test]
    fn history_survives_a_restart() {
        let path = std::env::temp_dir().join(format!("laya-history-{}", std::process::id()));
        let restarted = |max_requests, device_name| {
            History::new(max_requests, "laya", device_name, Some(HistoryFolder::open(path.clone()).unwrap())).unwrap()
        };
        let dated_file = |prefix: &str| {
            let mut paths = std::fs::read_dir(&path).unwrap().map(|entry| entry.unwrap().path());
            paths.find(|path| path.file_name().unwrap().to_str().unwrap().starts_with(prefix)).unwrap()
        };
        let mut history = restarted(3, "cpu");
        assert!(HistoryFolder::open(path.clone()).is_err());
        ["first", "second", "third"].map(|event| add(&mut history, event));
        history.set_label(&json!({"id": 1, "question": "kind", "label": "problem"}), LABELED_BY_PERSON).unwrap();
        let downloaded = history.training_lines(false);
        drop(history);

        let mut history = restarted(3, "metal");
        assert_eq!(history.training_lines(false), downloaded);
        add(&mut history, "first");
        let first_line: Value = serde_json::from_str(history.training_lines(true).trim()).unwrap();
        assert_eq!((&first_line["model"]["device"], &first_line["label"]), (&json!("metal"), &json!("problem")));
        add(&mut history, "fourth");
        assert_eq!(history.requests_after(0)["ids"], json!([1, 3, 4]));
        drop(history);

        assert_eq!(restarted(2, "metal").requests_after(0)["ids"], json!([1, 4]));
        OpenOptions::new().append(true).open(dated_file("history-")).unwrap().write_all(b"{\"id\": 5, \"mo").unwrap();
        let mut history = restarted(9, "metal");
        assert_eq!(history.requests_after(0)["ids"], json!([1, 2, 3, 4]));
        for label in [json!("news"), json!("news"), Value::Null] {
            history.set_label(&json!({"id": 1, "question": "kind", "label": label}), LABELED_BY_PERSON).unwrap();
        }
        add(&mut history, "fifth");
        let downloaded = history.training_lines(false);
        drop(history);
        let history = restarted(9, "metal");
        assert_eq!((history.training_lines(false), history.training_lines(true)), (downloaded, String::new()));
        assert_eq!(history.requests_after(0)["ids"], json!([1, 2, 3, 4, 5]));
        let answers = std::fs::read_to_string(dated_file("labeled-")).unwrap();
        let labels: Vec<Value> = answers.lines().map(|line| serde_json::from_str::<Value>(line).unwrap()["label"].take()).collect();
        assert_eq!(labels, [json!("problem"), json!("problem"), json!("news"), json!("news"), Value::Null]);
        let last_line: Value = serde_json::from_str(answers.lines().last().unwrap()).unwrap();
        let given_labels: Vec<&Value> = last_line["label_history"].as_array().unwrap().iter().map(|given| &given["label"]).collect();
        assert_eq!(given_labels, [&json!("problem"), &json!("news"), &Value::Null]);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn only_web_addresses_become_links() {
        assert_eq!(web_link(&json!("https://github.com/cnuss/laya")), "https://github.com/cnuss/laya");
        for link in [json!("javascript:alert(1)"), json!(1), Value::Null] {
            assert_eq!(web_link(&link), Value::Null);
        }
    }

    #[test]
    fn past_answers_are_labeled_and_similar_and_seen_the_same_way() {
        let mut history = History::new(9, "laya", "cpu", None).unwrap();
        ["the bot skipped a review", "the bot skipped this review", "lunch"].map(|event| add(&mut history, event));
        let past = |history: &History, problem: f64, max_past_answers| -> Vec<(String, Vec<u64>)> {
            let answers = json!({"kind": {"probabilities": {"problem": problem, "news": 1.0 - problem}}});
            let found = history.similar_past_answers(&request("the bot skipped one review"), &answers, max_past_answers, 0.5);
            found.into_iter().map(|(id, past)| (id, past.iter().map(|past| past.request_id).collect())).collect()
        };
        assert!(past(&history, 0.1, 9).is_empty());
        for id in 1..=3 {
            history.set_label(&json!({"id": id, "question": "kind", "label": "news"}), LABELED_BY_PERSON).unwrap();
        }
        assert_eq!(past(&history, 0.1, 9), [("kind".to_string(), vec![1, 2])]);
        assert_eq!(past(&history, 0.1, 1), [("kind".to_string(), vec![1])]);
        assert!(past(&history, 0.9, 9).is_empty());
    }

    #[test]
    fn past_answers_stay_in_their_partition() {
        let path = std::env::temp_dir().join(format!("laya-partitions-{}", std::process::id()));
        let restarted = || History::new(9, "laya", "cpu", Some(HistoryFolder::open(path.clone()).unwrap())).unwrap();
        let in_partitions = |partitions: Value| {
            let mut request = request("the bot skipped a review");
            request["partitions"] = partitions;
            request
        };
        let answers = json!({"kind": {"choice": "news", "probabilities": {"problem": 0.1, "news": 0.9}}});
        let mut history = restarted();
        for partitions in [Value::Null, json!(["github", "work"]), json!(["messages"])] {
            let model_answers = ModelAnswers {
                without_memory: answers.clone(),
                option_states: OptionStates::new(),
                with_memory: Map::new(),
            };
            history.add(&in_partitions(partitions), model_answers);
        }
        for id in 1..=2 {
            history.set_label(&json!({"id": id, "question": "kind", "label": "news"}), LABELED_BY_PERSON).unwrap();
        }
        drop(history);
        let history = restarted();
        let past_ids = |partitions: Value| -> Vec<u64> {
            let found = history.similar_past_answers(&in_partitions(partitions), &answers, 9, 0.5);
            found.iter().flat_map(|(_, past)| past.iter().map(|past| past.request_id)).collect()
        };
        let found = [Value::Null, json!(["work", "email"]), json!(["messages"])].map(past_ids);
        assert_eq!(found, [vec![1], vec![2], vec![]]);
        drop(history);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn unwanted_requests_are_not_kept() {
        let mut history = History::new(9, "laya", "cpu", None).unwrap();
        let mut unwanted = request("a test");
        unwanted["history"] = json!(false);
        let model_answers =
            ModelAnswers { without_memory: json!({}), option_states: OptionStates::new(), with_memory: Map::new() };
        history.add(&unwanted, model_answers);
        assert_eq!(history.requests_after(0)["ids"], json!([]));
    }

    #[test]
    fn zero_keeps_nothing() {
        let mut history = History::new(0, "laya", "cpu", None).unwrap();
        add(&mut history, "first");
        assert_eq!(history.requests_after(0)["ids"], json!([]));
    }
}
