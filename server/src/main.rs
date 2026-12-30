//! Serves one Laya model:
//!
//!     laya --model PATH [--host 127.0.0.1] [--port 8080] [--tokens N]
//!
//! PATH is a model file compiled for the Hailo-10H, or a folder with the original weights.
//! --tokens limits the prompt of the original weights.
//!
//! GET /health, POST /v1/systemone
#[cfg(target_os = "linux")]
mod chip_encoder;
#[cfg(target_os = "linux")]
mod compiled_laya;
mod laya;
mod original_laya;

use laya::{AnswerError, Laya, ModelParts};
use serde_json::{Value, json};
use std::io::Read;
use std::path::Path;
use std::time::Instant;
use tiny_http::{Header, Method, Request, Response, Server};

const MAX_REQUEST_BYTES: u64 = 1 << 20;

struct Arguments {
    model: String,
    host: String,
    port: String,
    tokens: Option<usize>,
}

fn parse_arguments() -> Result<Arguments, String> {
    let (mut model, mut host, mut port) = (None, "127.0.0.1".to_string(), "8080".to_string());
    let mut tokens = None;
    let mut arguments = std::env::args().skip(1);
    while let Some(flag) = arguments.next() {
        let value = arguments.next().ok_or(format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--model" => model = Some(value),
            "--host" => host = value,
            "--port" => port = value,
            "--tokens" => tokens = Some(value.parse().map_err(|_| format!("--tokens {value} is not a number"))?),
            _ => return Err(format!("unknown option {flag}")),
        }
    }
    Ok(Arguments { model: model.ok_or("--model is required")?, host, port, tokens })
}

fn response_to(request: &mut Request, laya: &mut Laya) -> (u16, Value) {
    match (request.method(), request.url()) {
        (Method::Get, "/health") => (200, json!({"status": "ok", "model": laya.model_name(), "device": laya.device_name()})),
        (Method::Post, "/v1/systemone") => {
            let mut body = Vec::new();
            if let Err(error) = request.as_reader().take(MAX_REQUEST_BYTES + 1).read_to_end(&mut body) {
                return (400, json!({"detail": error.to_string()}));
            }
            if body.len() as u64 > MAX_REQUEST_BYTES {
                return (413, json!({"detail": "the request is over 1 MiB"}));
            }
            let parsed = match serde_json::from_slice(&body) {
                Ok(parsed) => parsed,
                Err(error) => return (400, json!({"detail": error.to_string()})),
            };
            match laya.answer(&parsed) {
                Ok(answer) => (200, answer),
                Err(AnswerError::InvalidRequest(detail)) => (422, json!({"detail": detail})),
                Err(AnswerError::Inference(detail)) => {
                    eprintln!("inference failed: {detail}");
                    (500, json!({"detail": "inference failed"}))
                }
            }
        }
        _ => (404, json!({"detail": "not found"})),
    }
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
    let server = Server::http(format!("{}:{}", arguments.host, arguments.port))?;
    eprintln!("serving {} from {} on http://{}", laya.model_name(), laya.device_name(), server.server_addr());
    for mut request in server.incoming_requests() {
        let start = Instant::now();
        let (status, body) = response_to(&mut request, &mut laya);
        let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
        let json_type = Header::from_bytes("Content-Type", "application/json").expect("a valid header");
        let duration = Header::from_bytes("X-Inference-Time-Ms", format!("{milliseconds:.2}")).expect("a valid header");
        let response = Response::from_data(body.to_string()).with_status_code(status).with_header(json_type).with_header(duration);
        if let Err(error) = request.respond(response) {
            eprintln!("the client left before its response: {error}");
        }
    }
    Ok(())
}
