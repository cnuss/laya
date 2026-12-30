//! The history on disk, as training lines in two files that only grow: `everything.jsonl` has the questions of all
//! requests, `my-answers.jsonl` has the answered ones. The last line for an id and a question_id is the valid one;
//! with a null label, the answer was taken away.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub struct HistoryFolder {
    path: PathBuf,
    /// Locked as long as the server runs: two servers would give the same ids to different requests.
    everything: File,
    my_answers: File,
}

pub struct StoredHistory {
    pub last_id: u64,
    /// The training lines of each request, by id.
    pub requests: BTreeMap<u64, Vec<Value>>,
}

/// `laya` in the user's cache folder, by the rules of Go's `os.UserCacheDir`.
pub fn default_path() -> Option<PathBuf> {
    let folder_from = |variable: &str| std::env::var_os(variable).map(PathBuf::from).filter(|path| path.is_absolute());
    let cache_folder = if cfg!(target_os = "macos") {
        folder_from("HOME")?.join("Library/Caches")
    } else {
        folder_from("XDG_CACHE_HOME").or_else(|| Some(folder_from("HOME")?.join(".cache")))?
    };
    Some(cache_folder.join("laya"))
}

fn open_to_append(path: &Path) -> std::io::Result<File> {
    OpenOptions::new().read(true).append(true).create(true).mode(0o600).open(path)
}

/// A power cut can leave a line without its end. The next line would be joined to it.
fn remove_unfinished_line(mut file: &File) -> std::io::Result<()> {
    let mut end = file.metadata()?.len();
    let mut block = [0; 8192];
    while end > 0 {
        let start = end.saturating_sub(block.len() as u64);
        let block = &mut block[..(end - start) as usize];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(block)?;
        if let Some(position) = block.iter().rposition(|byte| *byte == b'\n') {
            end = start + position as u64 + 1;
            break;
        }
        end = start;
    }
    if end < file.metadata()?.len() { file.set_len(end) } else { Ok(()) }
}

/// Adds all of `lines`, or nothing.
fn append(mut file: &File, lines: &str) -> std::io::Result<()> {
    let length = file.metadata()?.len();
    file.write_all(lines.as_bytes()).inspect_err(|_| {
        let _ = file.set_len(length);
    })
}

impl HistoryFolder {
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let describe = |error: std::io::Error| format!("{}: {error}", path.display());
        DirBuilder::new().recursive(true).mode(0o700).create(&path).map_err(describe)?;
        let everything = open_to_append(&path.join("everything.jsonl")).map_err(describe)?;
        everything.try_lock().map_err(|_| format!("{}: another server uses this folder", path.display()))?;
        let my_answers = open_to_append(&path.join("my-answers.jsonl")).map_err(describe)?;
        for file in [&everything, &my_answers] {
            remove_unfinished_line(file).map_err(describe)?;
        }
        Ok(Self { path, everything, my_answers })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append(&self, lines: &str, answered_lines: &str) -> Result<(), String> {
        append(&self.everything, lines)
            .and_then(|()| append(&self.my_answers, answered_lines))
            .map_err(|error| format!("{}: {error}", self.path.display()))
    }

    fn for_each_line(&self, mut visit: impl FnMut(u64, Value)) -> Result<(), String> {
        let describe = |error: std::io::Error| format!("{}: {error}", self.path.display());
        let mut file = &self.everything;
        file.seek(SeekFrom::Start(0)).map_err(describe)?;
        for (index, line) in BufReader::new(file).split(b'\n').enumerate() {
            let line: Option<Value> = serde_json::from_slice(&line.map_err(describe)?).ok();
            match line.and_then(|line| Some((line["id"].as_u64()?, line))) {
                Some((id, line)) => visit(id, line),
                None => eprintln!("{}/everything.jsonl: line {} is skipped", self.path.display(), index + 1),
            }
        }
        Ok(())
    }

    /// At most `max_requests` requests: the newest answered ones, then the newest others. Reads the file twice, to
    /// hold only these in memory.
    pub fn read_last(&self, max_requests: usize) -> Result<StoredHistory, String> {
        let mut answered_questions: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
        self.for_each_line(|id, line| {
            let questions = answered_questions.entry(id).or_default();
            let question_id = line["question_id"].as_str().unwrap_or_default();
            if line["label"].is_string() {
                questions.insert(question_id.into());
            } else {
                questions.remove(question_id);
            }
        })?;
        let mut ids: Vec<u64> = answered_questions.keys().copied().collect();
        ids.sort_by_key(|id| (!answered_questions[id].is_empty(), *id));
        let mut requests: BTreeMap<u64, Vec<Value>> =
            ids.into_iter().rev().take(max_requests).map(|id| (id, Vec::new())).collect();
        self.for_each_line(|id, line| {
            if let Some(lines) = requests.get_mut(&id) {
                lines.push(line);
            }
        })?;
        Ok(StoredHistory { last_id: answered_questions.keys().last().copied().unwrap_or(0), requests })
    }
}
