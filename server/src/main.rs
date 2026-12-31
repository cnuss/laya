//! Serves one Laya model:
//!
//!     laya --model PATH [--host 127.0.0.1] [--port 8080] [--tokens N] [--max-history N]
//!          [--history-folder FOLDER] [--memory N] [--memory-similarity 0.5]
//!
//! PATH is a model file compiled for the Hailo-10H, or a folder with the original weights.
//! --tokens is the longest prompt that the original weights read; the default is 512, which they were trained with.
//! --max-history is how many answered requests are kept, for a person to label at `/`, or an LLM at `/mcp`; 0 is off.
//! --history-folder is where their copy on disk is; the default is `laya` in the user's cache folder.
//! --memory is how many labels of similar requests the model gets with a new one; 0, the default, is off.
//! --memory-similarity is how much of their words they have in common, from 0 to 1.
//!
//! GET /health, POST /v1/systemone, POST /mcp
#[cfg(target_os = "linux")]
mod chip_encoder;
#[cfg(target_os = "linux")]
mod compiled_laya;
mod history;
mod history_folder;
mod laya;
mod mcp;
mod memory;
mod original_laya;

use history::{History, LABELED_BY_PERSON};
use history_folder::HistoryFolder;
use laya::{AnswerError, Laya, ModelParts};
use mcp::{McpHeaders, McpResponse};
use memory::MemorySettings;
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server};

const MAX_REQUEST_BYTES: u64 = 1 << 20;
const DEFAULT_MAX_HISTORY: usize = 500;
const DEFAULT_MEMORY_SIMILARITY: f64 = 0.5;
const LABEL_APP: &str = include_str!("label_app.html");

struct Arguments {
    model: String,
    host: String,
    port: String,
    tokens: Option<usize>,
    max_history: usize,
    history_folder: Option<String>,
    memory: MemorySettings,
}

fn parse_arguments() -> Result<Arguments, String> {
    let (mut model, mut host, mut port) = (None, "127.0.0.1".to_string(), "8080".to_string());
    let (mut tokens, mut max_history, mut history_folder) = (None, DEFAULT_MAX_HISTORY, None);
    let mut memory = MemorySettings { max_past_answers: 0, min_similarity: DEFAULT_MEMORY_SIMILARITY };
    let number = |flag: &str, value: String| value.parse().map_err(|_| format!("{flag} {value} is not a number"));
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let value = arguments.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model" => model = Some(value),
            "--host" => host = value,
            "--port" => port = value,
            "--history-folder" => history_folder = Some(value),
            "--max-history" => max_history = number(&flag, value)?,
            "--memory" => memory.max_past_answers = number(&flag, value)?,
            "--memory-similarity" => {
                let similarity = value.parse().ok().filter(|similarity| (0.0..=1.0).contains(similarity));
                memory.min_similarity = similarity.ok_or(format!("{flag} {value} is not a number from 0 to 1"))?;
            }
            "--tokens" => tokens = Some(number(&flag, value)?),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    if memory.max_past_answers > 0 && max_history == 0 {
        return Err("--memory needs the history, which --max-history 0 turns off".into());
    }
    let model = model.ok_or("--model is required")?;
    Ok(Arguments { model, host, port, tokens, max_history, history_folder, memory })
}

struct ErrorResponse {
    status: u16,
    detail: String,
}

struct HttpResponse {
    status: u16,
    content_type: &'static str,
    body: String,
}

impl From<Value> for HttpResponse {
    fn from(body: Value) -> Self {
        Self { status: 200, content_type: "application/json", body: body.to_string() }
    }
}

fn error_response(status: u16, detail: impl ToString) -> ErrorResponse {
    ErrorResponse { status, detail: detail.to_string() }
}

fn read_json_body(request: &mut Request) -> Result<Value, ErrorResponse> {
    let mut body = Vec::new();
    let read = request.as_reader().take(MAX_REQUEST_BYTES + 1).read_to_end(&mut body);
    read.map_err(|error| error_response(400, error))?;
    if body.len() as u64 > MAX_REQUEST_BYTES {
        return Err(error_response(413, "the request is over 1 MiB"));
    }
    serde_json::from_slice(&body).map_err(|error| error_response(400, error))
}

fn header_value<'request>(request: &'request Request, name: &'static str) -> &'request str {
    request.headers().iter().find(|header| header.field.equiv(name)).map_or("", |header| header.value.as_str())
}

/// The history has everything that was sent to the server, and there is no login: only programs on this machine
/// may read it. The Host header keeps out websites that point their own name at this machine.
fn is_from_this_machine(request: &Request) -> bool {
    let host = header_value(request, "Host");
    let host_name = host.rsplit_once(':').filter(|(_, port)| port.parse::<u16>().is_ok()).map_or(host, |(name, _)| name);
    request.remote_addr().is_some_and(|address| address.ip().to_canonical().is_loopback())
        && ["localhost", "127.0.0.1", "[::1]"].contains(&host_name)
}

fn answer(
    request: &mut Request,
    laya: &mut Laya,
    history: &Mutex<History>,
    memory: &MemorySettings,
) -> Result<HttpResponse, ErrorResponse> {
    let parsed = read_json_body(request)?;
    let (body, model_answers) = memory::answer(laya, history, memory, &parsed).map_err(|error| match error {
        AnswerError::InvalidRequest(detail) => error_response(422, detail),
        AnswerError::Inference(detail) => {
            eprintln!("inference failed: {detail}");
            error_response(500, "inference failed")
        }
    })?;
    history.lock().expect("the history is intact").add(&parsed, model_answers);
    Ok(body.into())
}

fn set_label(request: &mut Request, history: &Mutex<History>) -> Result<Value, ErrorResponse> {
    // Browsers do not let other websites send this type.
    if header_value(request, "Content-Type") != "application/json" {
        return Err(error_response(415, "the label has to be application/json"));
    }
    let submitted = read_json_body(request)?;
    let mut history = history.lock().expect("the history is intact");
    history.set_label(&submitted, LABELED_BY_PERSON).map_err(|detail| error_response(422, detail))?;
    Ok(json!({"status": "ok"}))
}

/// Browsers name the website that a request comes from. Programs do not.
fn is_from_another_website(request: &Request) -> bool {
    let origin = header_value(request, "Origin");
    !origin.is_empty() && origin.strip_prefix("http://") != Some(header_value(request, "Host"))
}

fn answer_mcp(request: &mut Request, history: &Mutex<History>) -> Result<HttpResponse, ErrorResponse> {
    if is_from_another_website(request) {
        return Err(error_response(403, "other websites may not use the tools"));
    }
    if !header_value(request, "Content-Type").starts_with("application/json") {
        return Err(error_response(415, "the request has to be application/json"));
    }
    let McpResponse { status, body } = match read_json_body(request) {
        Ok(message) => {
            let headers = McpHeaders {
                protocol_version: header_value(request, "MCP-Protocol-Version"),
                method: header_value(request, "Mcp-Method"),
                name: header_value(request, "Mcp-Name"),
            };
            mcp::response_to(&headers, &message, &mut history.lock().expect("the history is intact"))
        }
        Err(error) => mcp::parse_error(&error.detail),
    };
    let body = body.map_or_else(String::new, |body| body.to_string());
    Ok(HttpResponse { status, content_type: "application/json", body })
}

fn is_for_the_model(request: &Request) -> bool {
    *request.method() == Method::Post && request.url().split('?').next() == Some("/v1/systemone")
}

fn response_without_model(
    request: &mut Request,
    history: &Mutex<History>,
    health: &Value,
) -> Result<HttpResponse, ErrorResponse> {
    let url = request.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    match (request.method().clone(), path) {
        (Method::Get, "/health") => Ok(health.clone().into()),
        (_, "/" | "/history" | "/history.jsonl" | "/labels" | "/mcp") if !is_from_this_machine(request) => {
            Err(error_response(403, "the history can only be opened at localhost, on the machine of the server"))
        }
        (Method::Get, "/") => Ok(HttpResponse { status: 200, content_type: "text/html; charset=utf-8", body: LABEL_APP.into() }),
        (Method::Get, "/history") => {
            let last_seen_id = query.strip_prefix("after=").and_then(|id| id.parse().ok()).unwrap_or(0);
            Ok(history.lock().expect("the history is intact").requests_after(last_seen_id).into())
        }
        (Method::Get, "/history.jsonl") => Ok(HttpResponse {
            status: 200,
            content_type: "application/jsonl",
            body: history.lock().expect("the history is intact").training_lines(query == "labeled=true"),
        }),
        (Method::Post, "/labels") => set_label(request, history).map(Into::into),
        (Method::Post, "/mcp") => answer_mcp(request, history),
        (_, "/mcp") => Err(error_response(405, "the tools take POST requests")),
        _ => Err(error_response(404, "not found")),
    }
}

fn respond(request: Request, start: Instant, result: Result<HttpResponse, ErrorResponse>) {
    let HttpResponse { status, content_type, body } = result.unwrap_or_else(|ErrorResponse { status, detail }| HttpResponse {
        status,
        ..json!({"detail": detail}).into()
    });
    let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
    let content_type = Header::from_bytes("Content-Type", content_type).expect("a valid header");
    let duration = Header::from_bytes("X-Inference-Time-Ms", format!("{milliseconds:.2}")).expect("a valid header");
    let response = Response::from_data(body).with_status_code(status).with_header(content_type).with_header(duration);
    if let Err(error) = request.respond(response) {
        eprintln!("the client left before its response: {error}");
    }
}

/// The default folder is a convenience: without it, the server still works. A folder that was asked for has to open.
fn open_history_folder(arguments: &Arguments) -> Result<Option<HistoryFolder>, String> {
    if arguments.max_history == 0 {
        return Ok(None);
    }
    if let Some(folder) = &arguments.history_folder {
        return HistoryFolder::open(folder.into()).map(Some);
    }
    let opened = history_folder::default_path().ok_or("no home folder".to_string()).and_then(HistoryFolder::open);
    Ok(opened.inspect_err(|error| eprintln!("the history is only in memory: {error}")).ok())
}

#[cfg(target_os = "linux")]
fn load_compiled_model(model_bytes: &[u8]) -> Result<ModelParts<'_>, String> {
    compiled_laya::load(model_bytes)
}

#[cfg(not(target_os = "linux"))]
fn load_compiled_model(_model_bytes: &[u8]) -> Result<ModelParts<'_>, String> {
    Err("a model file for the Hailo-10H only runs on Linux; for the original weights, --model takes their folder".into())
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let arguments = parse_arguments()?;
    let model_path = Path::new(&arguments.model);
    let model_bytes;
    let model_parts = if model_path.is_dir() {
        original_laya::load(model_path, arguments.tokens)?
    } else if arguments.tokens.is_some() {
        return Err("--tokens is only for the original weights; a compiled model has a fixed length".into());
    } else {
        // Safety: nothing may change the model file while it is served.
        model_bytes = unsafe { memmap2::Mmap::map(&std::fs::File::open(model_path)?)? };
        load_compiled_model(&model_bytes)?
    };
    let mut laya = Laya::new(model_parts)?;
    let history_folder = open_history_folder(&arguments)?;
    let history = History::new(arguments.max_history, laya.model_name(), laya.device_name(), history_folder)?;
    let history = Arc::new(Mutex::new(history));
    let health = json!({
        "status": "ok",
        "model": laya.model_name(),
        "device": laya.device_name(),
        "memory": arguments.memory.max_past_answers,
    });
    let server = Server::http(format!("{}:{}", arguments.host, arguments.port))?;
    eprintln!("serving {} from {} on http://{}", laya.model_name(), laya.device_name(), server.server_addr());

    // The model answers one request at a time. Everything else is answered meanwhile.
    let (model_queue, model_requests) = mpsc::channel::<Request>();
    let shared_history = Arc::clone(&history);
    std::thread::spawn(move || {
        for mut request in server.incoming_requests() {
            if is_for_the_model(&request) {
                model_queue.send(request).expect("the process ends with the model's thread");
                continue;
            }
            let start = Instant::now();
            let result = response_without_model(&mut request, &shared_history, &health);
            respond(request, start, result);
        }
    });
    // On the main thread, so that the process ends if the model panics.
    for mut request in model_requests {
        let start = Instant::now();
        let result = answer(&mut request, &mut laya, &history, &arguments.memory);
        respond(request, start, result);
    }
    Err("the server no longer receives requests".into())
}
