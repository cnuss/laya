//! The history on disk, as training lines in files that only grow, two for each day (UTC):
//! `history-2026-12-30.jsonl` has the questions of all requests, `labeled-2026-12-30.jsonl` the labeled ones.
//! The last line for an id and a question_id, in the newest file, is the valid one; with a null label, the label
//! was taken away.
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const HISTORY_FILE_PREFIX: &str = "history-";
const LABELED_FILE_PREFIX: &str = "labeled-";
const SECONDS_PER_DAY: u64 = 86_400;

pub struct HistoryFolder {
    path: PathBuf,
    /// Held as long as the server runs: two servers would give the same ids to different requests.
    _lock: File,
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

/// `2026-12-30`, by Howard Hinnant's `civil_from_days`, for days after 1970-01-01.
fn date_text(days_since_1970: u64) -> String {
    let days = days_since_1970 + 719_468;
    let (era, day_of_era) = (days / 146_097, days % 146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 { month_from_march + 3 } else { month_from_march - 9 };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// `2026-12-30 19:04 UTC`
pub fn utc_text(unix_seconds: u64) -> String {
    let minutes = unix_seconds % SECONDS_PER_DAY / 60;
    format!("{} {:02}:{:02} UTC", date_text(unix_seconds / SECONDS_PER_DAY), minutes / 60, minutes % 60)
}

fn is_date(text: &str) -> bool {
    let has_date_shape = |(index, byte): (usize, u8)| if index == 4 || index == 7 { byte == b'-' } else { byte.is_ascii_digit() };
    text.len() == 10 && text.bytes().enumerate().all(has_date_shape)
}

impl HistoryFolder {
    pub fn open(path: PathBuf) -> Result<Self, String> {
        let describe = |error: std::io::Error| format!("{}: {error}", path.display());
        DirBuilder::new().recursive(true).mode(0o700).create(&path).map_err(describe)?;
        let lock = open_to_append(&path.join("lock")).map_err(describe)?;
        lock.try_lock().map_err(|_| format!("{}: another server uses this folder", path.display()))?;
        Ok(Self { path, _lock: lock })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn dates(&self) -> std::io::Result<BTreeSet<String>> {
        let mut dates = BTreeSet::new();
        for entry in std::fs::read_dir(&self.path)? {
            let file_name = entry?.file_name();
            let date = file_name.to_str().and_then(|name| name.strip_prefix(HISTORY_FILE_PREFIX)?.strip_suffix(".jsonl"));
            dates.extend(date.filter(|date| is_date(date)).map(Into::into));
        }
        Ok(dates)
    }

    /// Never a day before the newest file: a clock that is behind would put new lines before old ones.
    fn append_on_day(&self, days_since_1970: u64, lines: &str, labeled_lines: &str) -> std::io::Result<()> {
        let date = self.dates()?.pop_last().unwrap_or_default().max(date_text(days_since_1970));
        for (prefix, lines) in [(HISTORY_FILE_PREFIX, lines), (LABELED_FILE_PREFIX, labeled_lines)] {
            if !lines.is_empty() {
                let file = open_to_append(&self.path.join(format!("{prefix}{date}.jsonl")))?;
                remove_unfinished_line(&file)?;
                append(&file, lines)?;
            }
        }
        Ok(())
    }

    pub fn append(&self, unix_seconds: u64, lines: &str, labeled_lines: &str) -> Result<(), String> {
        self.append_on_day(unix_seconds / SECONDS_PER_DAY, lines, labeled_lines)
            .map_err(|error| format!("{}: {error}", self.path.display()))
    }

    /// Oldest first.
    fn for_each_line(&self, mut visit: impl FnMut(u64, Value)) -> Result<(), String> {
        let describe = |error: std::io::Error| format!("{}: {error}", self.path.display());
        for date in self.dates().map_err(describe)? {
            let file_name = format!("{HISTORY_FILE_PREFIX}{date}.jsonl");
            let file = File::open(self.path.join(&file_name)).map_err(describe)?;
            for (index, line) in BufReader::new(file).split(b'\n').enumerate() {
                let line: Option<Value> = serde_json::from_slice(&line.map_err(describe)?).ok();
                match line.and_then(|line| Some((line["id"].as_u64()?, line))) {
                    Some((id, line)) => visit(id, line),
                    None => eprintln!("{}/{file_name}: line {} is skipped", self.path.display(), index + 1),
                }
            }
        }
        Ok(())
    }

    /// At most `max_requests` requests: the newest labeled ones, then the newest others. Reads the files twice, to
    /// hold only these in memory.
    pub fn read_last(&self, max_requests: usize) -> Result<StoredHistory, String> {
        let mut labeled_questions: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
        self.for_each_line(|id, line| {
            let questions = labeled_questions.entry(id).or_default();
            let question_id = line["question_id"].as_str().unwrap_or_default();
            if line["label"].is_string() {
                questions.insert(question_id.into());
            } else {
                questions.remove(question_id);
            }
        })?;
        let mut ids: Vec<u64> = labeled_questions.keys().copied().collect();
        ids.sort_by_key(|id| (!labeled_questions[id].is_empty(), *id));
        let mut requests: BTreeMap<u64, Vec<Value>> =
            ids.into_iter().rev().take(max_requests).map(|id| (id, Vec::new())).collect();
        self.for_each_line(|id, line| {
            if let Some(lines) = requests.get_mut(&id) {
                lines.push(line);
            }
        })?;
        Ok(StoredHistory { last_id: labeled_questions.keys().last().copied().unwrap_or(0), requests })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_those_of_the_calendar() {
        let dates = [0, 11_016, 19_782, 19_783, 20_817, 20_818].map(date_text);
        assert_eq!(dates, ["1970-01-01", "2000-02-29", "2024-02-29", "2024-03-01", "2026-12-30", "2026-12-31"]);
        assert_eq!(utc_text(20_817 * SECONDS_PER_DAY + 68_699), "2026-12-30 19:04 UTC");
    }

    #[test]
    fn each_day_has_its_files_and_all_are_read_in_order() {
        let path = std::env::temp_dir().join(format!("laya-dated-history-{}", std::process::id()));
        let folder = HistoryFolder::open(path.clone()).unwrap();
        let line = |label: &str| format!("{{\"id\": 1, \"question_id\": \"kind\", \"label\": \"{label}\"}}\n");
        folder.append(20_817 * SECONDS_PER_DAY, &line("first day"), "").unwrap();
        folder.append(20_818 * SECONDS_PER_DAY + 5, &line("second day"), &line("second day")).unwrap();
        folder.append(20_000 * SECONDS_PER_DAY, &line("clock is behind"), "").unwrap();

        let mut file_names: Vec<String> =
            std::fs::read_dir(&path).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
        file_names.sort();
        let expected = ["history-2026-12-30.jsonl", "history-2026-12-31.jsonl", "labeled-2026-12-31.jsonl", "lock"];
        assert_eq!(file_names, expected);
        let stored = folder.read_last(9).unwrap();
        let labels: Vec<&str> = stored.requests[&1].iter().map(|line| line["label"].as_str().unwrap()).collect();
        assert_eq!(labels, ["first day", "second day", "clock is behind"]);
        std::fs::remove_dir_all(path).unwrap();
    }
}
