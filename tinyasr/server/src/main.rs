//! The speech server of the Jetson: OpenAI-compatible HTTP for the clients that send files, Wyoming for
//! Home Assistant.
//!
//! Recognition, the same over HTTP and Wyoming: audio up to STT_SHORT_MAX_SECONDS (commands) goes to tinyasr
//! on the CPU: on short Italian clips it beats Whisper and Parakeet, which also switches language on them.
//! Longer audio (dictation, voice messages, video) goes as WAV to STT_LONG_URL (Parakeet on nemo-speech,
//! which decodes only WAV, FLAC and MP3). When that server fails or answers in a non-Latin script, tinyasr
//! answers instead.
//!
//! The speaker's language is unknown, so the language a client asks for is ignored. tinyasr gets a first
//! pass in the first of TINYASR_LANGUAGES (Italian). In Italian it hears nothing in English speech, so an
//! empty text gets a second pass in the language that tinylid detects among the others. The other way
//! round fails: in English, tinyasr writes English words for Italian speech, and tinylid takes many short
//! Italian commands for English.
//!
//! HTTP `POST /v1/audio/transcriptions` form fields: `file` (any format ffmpeg reads), `prompt` (text whose
//! rare words bias tinyasr; nemo-speech gets no prompt, because Parakeet has no word boosting). `model` and
//! `language` are accepted and ignored, so clients written for Whisper servers work unchanged.
//!
//! HTTP `POST /v1/audio/speech` goes to Kokoro (KOKORO_URL) unchanged, so Kokoro needs no port of its own.
//!
//! Wyoming (WYOMING_PORT): speech to text, and text to speech through Kokoro, streamed by sentence, with the
//! voice picked by the language of each sentence.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server};

const MAX_BODY: usize = 64 * 1024 * 1024;
const VERSION: &str = env!("CARGO_PKG_VERSION");

struct Engine {
    models: tinyasr::Models,
    lid: tinyasr::lid::Model,
    /// The first gets the first pass.
    languages: Vec<String>,
    beam: usize,
    long: Option<Long>,
    agent: ureq::Agent,
}

struct Long {
    url: String,
    model: String,
}

struct Speech {
    url: String,
    agent: ureq::Agent,
    voice_it: String,
    voice_en: String,
}

struct Heard {
    text: String,
    language: Option<String>,
}

fn env(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_string())
}

fn main() {
    let models_dir = env("TINYASR_MODELS", "/models");
    let model = env("TINYASR_MODEL", "en-es-it-pt.tzf");
    let vad = format!("{models_dir}/silero_vad.onnx");
    let mut models = tinyasr::Models::load_file(format!("{models_dir}/{model}"), &vad).expect("load the recognizer");
    models.set_threads(env("TINYASR_THREADS", "4").parse().expect("TINYASR_THREADS"));
    let mut lid = tinyasr::lid::Model::from_bytes(&std::fs::read(format!("{models_dir}/tinylid.bin")).expect("read tinylid.bin"))
        .expect("load tinylid");
    lid.set_vad(&std::fs::read(&vad).expect("read the vad")).expect("load the vad into tinylid");
    let languages: Vec<String> = env("TINYASR_LANGUAGES", "it,en").split(',').map(|l| l.trim().to_string()).collect();
    if let Some(unknown) = languages.iter().find(|l| !models.langs().contains(&l.as_str())) {
        panic!("TINYASR_LANGUAGES: {unknown} is not one of {:?}", models.langs());
    }
    let engine: &'static Engine = Box::leak(Box::new(Engine {
        models,
        lid,
        languages,
        beam: env("TINYASR_BEAM", "4").parse().expect("TINYASR_BEAM"),
        long: std::env::var("STT_LONG_URL").ok().filter(|u| !u.is_empty()).map(|url| Long {
            url,
            model: env("STT_LONG_MODEL", "parakeet-tdt-0.6b-v3.oss-align.q8_0"),
        }),
        agent: ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(600))).build().into(),
    }));
    eprintln!("tinyasr {model} languages {:?}", engine.models.langs());

    let speech: Option<&'static Speech> = std::env::var("KOKORO_URL").ok().filter(|u| !u.is_empty()).map(|url| {
        &*Box::leak(Box::new(Speech {
            url: format!("{}/audio/speech", url.trim_end_matches('/')),
            agent: ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(60))).build().into(),
            voice_it: env("VOICE_IT", "im_nicola"),
            voice_en: env("VOICE_EN", "am_michael"),
        }))
    });
    let short_max: f32 = env("STT_SHORT_MAX_SECONDS", "4").parse().expect("STT_SHORT_MAX_SECONDS");
    let wyoming = format!("0.0.0.0:{}", env("WYOMING_PORT", "10300"));
    let listener = TcpListener::bind(&wyoming).expect("bind the wyoming port");
    eprintln!("wyoming on {wyoming}, tts {}", if speech.is_some() { "on" } else { "off" });
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            std::thread::spawn(move || {
                let peer = stream.peer_addr().map(|a| a.to_string()).unwrap_or_default();
                if let Err(e) = serve_wyoming(stream, engine, speech, short_max) {
                    eprintln!("wyoming {peer}: {e}");
                }
            });
        }
    });

    let addr = format!("0.0.0.0:{}", env("PORT", "8030"));
    let server = Server::http(&addr).expect("bind");
    eprintln!("http on {addr}");
    for mut request in server.incoming_requests() {
        // A thread per request: a spoken answer streams for seconds, and must not hold up a command.
        std::thread::spawn(move || {
            if request.method() == &Method::Post && request.url().split('?').next() == Some("/v1/audio/speech") {
                return proxy_speech(request, speech);
            }
            let response = handle(&mut request, engine, short_max);
            reply(request, response);
        });
    }
}

impl Engine {
    fn recognize(&self, pcm: &[f32], prompt: &str, short_max: f32) -> Result<Heard, String> {
        let start = Instant::now();
        let duration = pcm.len() as f32 / tinyasr::SAMPLE_RATE as f32;
        if let Some(long) = self.long.as_ref().filter(|_| duration > short_max) {
            match self.transcribe_long(long, pcm) {
                Ok(heard) if is_usable(&heard.text) => {
                    eprintln!("parakeet {duration:.1}s in {:.3}s", start.elapsed().as_secs_f32());
                    return Ok(heard);
                }
                Ok(heard) => eprintln!("parakeet heard {:?}, tinyasr answers", heard.text),
                Err(e) => eprintln!("parakeet failed, tinyasr answers: {e}"),
            }
        }
        let mut language = self.languages[0].clone();
        let mut text = self.transcribe_short(pcm, &language, prompt)?;
        if text.is_empty() {
            let others: Vec<&str> = self.languages[1..].iter().map(String::as_str).collect();
            // None when tinylid finds no speech: then the empty text is right.
            if let Some((other, _)) = self.lid.detect(pcm, &others) {
                text = self.transcribe_short(pcm, &other, prompt)?;
                language = other;
            }
        }
        eprintln!("tinyasr {duration:.1}s of {language} in {:.3}s", start.elapsed().as_secs_f32());
        Ok(Heard { text, language: Some(language) })
    }

    fn transcribe_short(&self, pcm: &[f32], language: &str, prompt: &str) -> Result<String, String> {
        let mut transcription = tinyasr::Transcription::new(&self.models, language, self.beam)?;
        if !prompt.trim().is_empty() {
            transcription.set_context(&[(prompt, 1.0)], 0.0);
        }
        transcription.push(pcm);
        transcription.finish();
        Ok(join_words(transcription.by_ref().flatten()))
    }

    fn transcribe_long(&self, long: &Long, pcm: &[f32]) -> Result<Heard, String> {
        let boundary = "tinyasr-server-boundary-7f3a9c";
        let mut fields = vec![("model", long.model.as_bytes().to_vec(), None), ("response_format", b"verbose_json".to_vec(), None)];
        fields.push(("file", wav_bytes(pcm), Some("audio.wav")));
        let body = multipart(boundary, &fields);
        let mut response = self
            .agent
            .post(&long.url)
            .header("Content-Type", format!("multipart/form-data; boundary={boundary}"))
            .send(&body[..])
            .map_err(|e| e.to_string())?;
        let reply: Value = serde_json::from_str(&response.body_mut().read_to_string().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let text = reply["text"].as_str().map(|t| t.trim().to_string()).ok_or_else(|| format!("no text in {reply}"))?;
        Ok(Heard { text, language: reply["language"].as_str().filter(|l| !l.is_empty()).map(str::to_string) })
    }
}

/// Reject what a recognizer returns for speech it did not understand: nothing, or a non-Latin script.
fn is_usable(text: &str) -> bool {
    let mut letters = text.chars().filter(|c| c.is_alphabetic()).peekable();
    letters.peek().is_some() && letters.all(|c| c <= '\u{024f}')
}

type Reply = (u16, Value);

fn handle(request: &mut Request, engine: &Engine, short_max: f32) -> Result<Reply, Reply> {
    let path = request.url().split('?').next().unwrap_or("").to_string();
    match (request.method().clone(), path.as_str()) {
        (Method::Get, "/health") => Ok((200, json!({"status": "ok"}))),
        (Method::Get, "/v1/models") => Ok((200, json!({"object": "list", "data": [{"id": "tinyasr", "object": "model", "owned_by": "local"}]}))),
        (Method::Post, "/v1/audio/transcriptions") => transcribe(request, engine, short_max),
        _ => Err(error(404, "not found")),
    }
}

fn error(status: u16, message: &str) -> Reply {
    (status, json!({"error": {"message": message}}))
}

fn transcribe(request: &mut Request, engine: &Engine, short_max: f32) -> Result<Reply, Reply> {
    let content_type = request.headers().iter().find(|h| h.field.equiv("Content-Type")).map(|h| h.value.as_str().to_string()).unwrap_or_default();
    let boundary = boundary(&content_type).ok_or_else(|| error(400, "expected multipart/form-data"))?;
    let length = request.body_length().unwrap_or(0);
    if length > MAX_BODY {
        return Err(error(413, "body too large"));
    }
    let mut body = Vec::with_capacity(length);
    request.as_reader().take(MAX_BODY as u64 + 1).read_to_end(&mut body).map_err(|_| error(400, "cannot read the body"))?;
    if body.len() > MAX_BODY {
        return Err(error(413, "body too large"));
    }
    let form = parse_multipart(&body, &boundary);
    let field = |name: &str| form.get(name).map(|v| String::from_utf8_lossy(v).trim().to_string()).unwrap_or_default();
    let file = form.get("file").ok_or_else(|| error(400, "missing file"))?;
    let pcm = decode(file).map_err(|e| error(400, &e))?;
    let duration = pcm.len() as f32 / tinyasr::SAMPLE_RATE as f32;
    let heard = engine.recognize(&pcm, &field("prompt"), short_max).map_err(|e| error(400, &e))?;
    Ok((200, json!({"text": heard.text, "language": heard.language, "duration": duration})))
}

/// OpenAI `POST /v1/audio/speech`, passed to Kokoro as it is, with its audio streamed back.
fn proxy_speech(mut request: Request, speech: Option<&Speech>) {
    let Some(speech) = speech else { return reply(request, Err(error(404, "no KOKORO_URL"))) };
    let mut body = Vec::new();
    if request.as_reader().take(1024 * 1024).read_to_end(&mut body).is_err() {
        return reply(request, Err(error(400, "cannot read the body")));
    }
    match speech.agent.post(&speech.url).header("Content-Type", "application/json").send(&body[..]) {
        Ok(response) => {
            let content_type = response.headers().get("Content-Type").and_then(|v| v.to_str().ok()).unwrap_or("application/octet-stream");
            let header = Header::from_bytes("Content-Type", content_type).expect("header");
            let audio = response.into_body().into_reader();
            let _ = request.respond(Response::new(200.into(), vec![header], audio, None, None));
        }
        Err(ureq::Error::StatusCode(status)) => reply(request, Err(error(status, "kokoro refused the request"))),
        Err(e) => reply(request, Err(error(502, &format!("kokoro: {e}")))),
    }
}

fn reply(request: Request, result: Result<Reply, Reply>) {
    let (status, body) = result.unwrap_or_else(|e| e);
    let json = Header::from_bytes("Content-Type", "application/json").expect("header");
    let _ = request.respond(Response::from_string(body.to_string()).with_status_code(status).with_header(json));
}

struct Event {
    kind: String,
    data: Value,
    payload: Vec<u8>,
}

/// A Wyoming event: a JSON header line, then `data_length` bytes of JSON data, then `payload_length` bytes.
fn read_event(reader: &mut impl BufRead) -> Result<Option<Event>, String> {
    let mut line = Vec::new();
    reader.by_ref().take(1024 * 1024).read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
    if line.is_empty() {
        return Ok(None);
    }
    let header: Value = serde_json::from_slice(&line).map_err(|e| format!("bad header: {e}"))?;
    let length = |key: &str| header[key].as_u64().unwrap_or(0) as usize;
    let mut data = header.get("data").cloned().unwrap_or_else(|| json!({}));
    if length("data_length") > 0 {
        let mut bytes = vec![0; length("data_length").min(MAX_BODY)];
        reader.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let extra: Value = serde_json::from_slice(&bytes).map_err(|e| format!("bad data: {e}"))?;
        if let (Some(data), Some(extra)) = (data.as_object_mut(), extra.as_object()) {
            data.extend(extra.clone());
        }
    }
    if length("payload_length") > MAX_BODY {
        return Err("payload too large".into());
    }
    let mut payload = vec![0; length("payload_length")];
    reader.read_exact(&mut payload).map_err(|e| e.to_string())?;
    let kind = header["type"].as_str().ok_or("header without a type")?.to_string();
    Ok(Some(Event { kind, data, payload }))
}

fn write_event(writer: &mut impl Write, kind: &str, data: Value, payload: &[u8]) -> std::io::Result<()> {
    let data = data.to_string();
    let header = json!({"type": kind, "version": "1.7.2", "data_length": data.len(), "payload_length": payload.len()});
    let mut bytes = header.to_string().into_bytes();
    bytes.push(b'\n');
    bytes.extend(data.as_bytes());
    bytes.extend(payload);
    writer.write_all(&bytes)
}

fn info(engine: &Engine, speech: Option<&Speech>) -> Value {
    let attribution = json!({"name": "tinyasr", "url": "https://github.com/dkaraush/tinyasr"});
    let languages = engine.models.langs();
    let mut info = json!({"asr": [{
        "name": "tinyasr-server", "attribution": attribution, "installed": true, "version": VERSION,
        "description": "tinyasr for commands, Parakeet for long speech",
        "models": [{"name": "tinyasr", "attribution": attribution, "installed": true, "version": VERSION,
                    "description": "tinyasr en-es-it-pt", "languages": languages}],
        "supports_transcript_streaming": false,
    }]});
    if let Some(speech) = speech {
        let kokoro = json!({"name": "Kokoro", "url": "https://github.com/hexgrad/kokoro"});
        let voice = |name: &str, language: &str| {
            json!({"name": name, "attribution": kokoro, "installed": true, "version": null, "description": name,
                   "languages": [language], "speakers": null})
        };
        info["tts"] = json!([{
            "name": "kokoro", "attribution": kokoro, "installed": true, "version": VERSION,
            "description": "Kokoro, voice by language", "voices": [voice(&speech.voice_it, "it"), voice(&speech.voice_en, "en")],
            "supports_synthesize_streaming": true,
        }]);
    }
    info
}

#[derive(Default)]
struct Session {
    language: String,
    format: (u32, u16, u16),
    audio: Vec<u8>,
    streaming: bool,
    text: String,
    speaking: bool,
    last_language: Option<&'static str>,
}

fn serve_wyoming(stream: TcpStream, engine: &Engine, speech: Option<&Speech>, short_max: f32) -> Result<(), String> {
    let mut writer = stream.try_clone().map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut session = Session { format: (16000, 2, 1), ..Default::default() };
    while let Some(event) = read_event(&mut reader)? {
        let text = |key: &str| event.data[key].as_str().unwrap_or("").to_string();
        let w = &mut writer;
        let sent = match event.kind.as_str() {
            "describe" => write_event(w, "info", info(engine, speech), &[]),
            "ping" => write_event(w, "pong", json!({"text": event.data["text"]}), &[]),
            "transcribe" => {
                session.language = text("language");
                Ok(())
            }
            "audio-start" => {
                let number = |key: &str, default: u64| event.data[key].as_u64().unwrap_or(default);
                session.format = (number("rate", 16000) as u32, number("width", 2) as u16, number("channels", 1) as u16);
                session.audio.clear();
                Ok(())
            }
            "audio-chunk" if session.audio.len() + event.payload.len() <= MAX_BODY => {
                session.audio.extend(&event.payload);
                Ok(())
            }
            "audio-chunk" => Ok(()),
            "audio-stop" => {
                let (rate, width, channels) = session.format;
                let mut wav = wav_header(rate, width, channels, session.audio.len() as u32);
                wav.append(&mut session.audio);
                let heard = decode(&wav).and_then(|pcm| engine.recognize(&pcm, "", short_max));
                match heard {
                    Ok(heard) => {
                        let language = heard.language.unwrap_or_else(|| session.language.clone());
                        write_event(w, "transcript", json!({"text": heard.text, "language": language}), &[])
                    }
                    Err(e) => write_event(w, "error", json!({"text": e, "code": "stt"}), &[]),
                }
            }
            "synthesize" | "synthesize-start" | "synthesize-chunk" | "synthesize-stop" if speech.is_none() => {
                write_event(w, "error", json!({"text": "no KOKORO_URL", "code": "tts"}), &[])
            }
            // Streaming clients send the whole text once more for older servers: it was spoken already.
            "synthesize" if session.streaming => Ok(()),
            "synthesize" => speak(w, speech.expect("checked"), &mut session, &text("text"))
                .and_then(|()| finish_audio(w, &mut session)),
            "synthesize-start" => {
                session.streaming = true;
                session.text.clear();
                Ok(())
            }
            "synthesize-chunk" => {
                session.text.push_str(&text("text"));
                let mut result = Ok(());
                while let Some(sentence) = take_sentence(&mut session.text) {
                    result = speak(w, speech.expect("checked"), &mut session, &sentence);
                    if result.is_err() {
                        break;
                    }
                }
                result
            }
            "synthesize-stop" => {
                let rest = std::mem::take(&mut session.text);
                session.streaming = false;
                speak(w, speech.expect("checked"), &mut session, &rest)
                    .and_then(|()| finish_audio(w, &mut session))
                    .and_then(|()| write_event(w, "synthesize-stopped", json!({}), &[]))
            }
            _ => Ok(()),
        };
        sent.map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Speak one piece of text: Kokoro streams 24 kHz 16-bit mono PCM, sent on as audio chunks as it arrives.
fn speak(w: &mut impl Write, speech: &Speech, session: &mut Session, text: &str) -> std::io::Result<()> {
    if !text.chars().any(char::is_alphanumeric) {
        return Ok(());
    }
    let language = detect_language(text, session.last_language.unwrap_or("it"));
    session.last_language = Some(language);
    let voice = if language == "en" { &speech.voice_en } else { &speech.voice_it };
    let format = json!({"rate": 24000, "width": 2, "channels": 1});
    let body = json!({"model": "kokoro", "input": text, "voice": voice, "response_format": "pcm", "stream": true}).to_string();
    let start = Instant::now();
    let response = speech.agent.post(&speech.url).header("Content-Type", "application/json").send(body.as_bytes());
    let mut response = match response {
        Ok(response) => response,
        Err(e) => return write_event(w, "error", json!({"text": format!("kokoro: {e}"), "code": "tts"}), &[]),
    };
    if !session.speaking {
        write_event(w, "audio-start", format.clone(), &[])?;
        session.speaking = true;
    }
    let mut reader = response.body_mut().as_reader();
    let (mut buffer, mut filled) = (vec![0u8; 8192], 0);
    loop {
        let read = reader.read(&mut buffer[filled..])?;
        filled += read;
        // A chunk holds whole samples; an odd byte waits for the next read.
        let whole = if read == 0 { filled } else { filled & !1 };
        if whole > 0 {
            write_event(w, "audio-chunk", format.clone(), &buffer[..whole])?;
            buffer.copy_within(whole..filled, 0);
            filled -= whole;
        }
        if read == 0 {
            break;
        }
    }
    eprintln!("kokoro {voice} {} chars in {:.3}s", text.len(), start.elapsed().as_secs_f32());
    Ok(())
}

fn finish_audio(w: &mut impl Write, session: &mut Session) -> std::io::Result<()> {
    if std::mem::take(&mut session.speaking) {
        write_event(w, "audio-stop", json!({}), &[])?;
    }
    Ok(())
}

/// Remove and return the first complete sentence of the text: up to a full stop, question or exclamation
/// mark followed by a space, or up to a line break.
fn take_sentence(text: &mut String) -> Option<String> {
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let end = match (c, chars.peek()) {
            ('\n', _) => Some(at + 1),
            ('.' | '!' | '?', Some((_, next))) if next.is_whitespace() => Some(at + 1),
            _ => None,
        };
        if let Some(end) = end {
            let sentence = text[..end].trim().to_string();
            let rest = text[end..].trim_start().len();
            text.drain(..text.len() - rest);
            return Some(sentence);
        }
    }
    None
}

const EN_WORDS: &str = "a about all an and are at be been by can could currently degrees do does done don't for from has have \
hello how i i'm in is it it's its kitchen light lights living me my no not now of off office on open \
please room set sorry stop temperature that the there they this time timer to turn turned volume was \
what what's when where which who will with yes you your";
const IT_WORDS: &str = "abbassa accendi accese acceso adesso ai al alla alle alza anche apri c'è che chi chiudi ciao come con \
cosa cucina da dal dalla dei del della delle di dove è e ed fatto gli gradi grazie ho i il imposta in \
la le lo luce luci ma metti mi nel nella no non o ora ore per più quale quali quando quanti quanto \
questo sei si sì soggiorno sono spegni spente spento stanza su sul sulla ti trovo tutte tutti tutto \
ufficio un una vuoi";
const ITALIAN_ELISIONS: [&str; 13] = ["l", "un", "dell", "nell", "all", "dall", "sull", "quell", "c", "d", "cos", "com", "dov"];

/// Tell Italian from English, as assist-gateway does for its answers; a tie, such as a bare device name,
/// gives the default.
fn detect_language(text: &str, default: &'static str) -> &'static str {
    let lowered = text.to_lowercase().replace('’', "'");
    let words: Vec<&str> = lowered.split(|c: char| !(c.is_alphabetic() || c == '\'')).filter(|w| !w.is_empty()).collect();
    let count = |list: &str| words.iter().filter(|w| list.split(' ').any(|known| known == **w)).count();
    let english = count(EN_WORDS);
    let elisions = words.iter().filter(|w| w.split_once('\'').is_some_and(|(head, tail)| !tail.is_empty() && ITALIAN_ELISIONS.contains(&head))).count();
    let accents = lowered.chars().filter(|c| "àèéìòù".contains(*c)).count();
    let italian = count(IT_WORDS) + elisions + accents;
    match english.cmp(&italian) {
        std::cmp::Ordering::Equal => default,
        std::cmp::Ordering::Greater => "en",
        std::cmp::Ordering::Less => "it",
    }
}

fn multipart(boundary: &str, fields: &[(&str, Vec<u8>, Option<&str>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value, filename) in fields {
        let filename = filename.map(|f| format!("; filename=\"{f}\"")).unwrap_or_default();
        body.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"{filename}\r\n\r\n").as_bytes());
        body.extend(value);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{boundary}--\r\n").as_bytes());
    body
}

/// The header of a PCM WAV with `data` bytes of samples.
fn wav_header(rate: u32, width: u16, channels: u16, data: u32) -> Vec<u8> {
    let mut wav = Vec::with_capacity(44);
    wav.extend(b"RIFF");
    wav.extend((36 + data).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0");
    wav.extend(channels.to_le_bytes());
    wav.extend(rate.to_le_bytes());
    wav.extend((rate * (width * channels) as u32).to_le_bytes());
    wav.extend((width * channels).to_le_bytes());
    wav.extend((width * 8).to_le_bytes());
    wav.extend(b"data");
    wav.extend(data.to_le_bytes());
    wav
}

/// 16 kHz mono 16-bit PCM WAV.
fn wav_bytes(pcm: &[f32]) -> Vec<u8> {
    let mut wav = wav_header(16000, 2, 1, (pcm.len() * 2) as u32);
    pcm.iter().for_each(|s| wav.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    wav
}

fn boundary(content_type: &str) -> Option<String> {
    if !content_type.to_ascii_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    content_type.split(';').map(str::trim).find_map(|p| p.strip_prefix("boundary=")).map(|b| b.trim_matches('"').to_string())
}

/// The fields of a multipart/form-data body, by name.
fn parse_multipart(body: &[u8], boundary: &str) -> HashMap<String, Vec<u8>> {
    let delimiter = format!("--{boundary}");
    let mut fields = HashMap::new();
    for part in split(body, delimiter.as_bytes()).into_iter().skip(1) {
        if part.starts_with(b"--") {
            break;
        }
        let part = part.strip_prefix(b"\r\n").unwrap_or(part);
        let Some(end) = find(part, b"\r\n\r\n") else { continue };
        let headers = String::from_utf8_lossy(&part[..end]);
        let value = &part[end + 4..];
        let value = value.strip_suffix(b"\r\n").unwrap_or(value);
        let name = headers.lines().filter(|l| l.to_ascii_lowercase().starts_with("content-disposition")).find_map(|l| {
            l.split(';').map(str::trim).find_map(|p| p.strip_prefix("name=")).map(|n| n.trim_matches('"').to_string())
        });
        if let Some(name) = name {
            fields.insert(name, value.to_vec());
        }
    }
    fields
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn split<'a>(mut body: &'a [u8], delimiter: &[u8]) -> Vec<&'a [u8]> {
    let mut parts = Vec::new();
    while let Some(at) = find(body, delimiter) {
        parts.push(&body[..at]);
        body = &body[at + delimiter.len()..];
    }
    parts.push(body);
    parts
}

/// Any audio ffmpeg reads, as 16 kHz mono float samples.
fn decode(audio: &[u8]) -> Result<Vec<f32>, String> {
    // Starting ffmpeg costs more than recognizing a short command, and Home Assistant already sends this.
    if let Some(pcm) = wav_16k_mono(audio) {
        return Ok(pcm);
    }
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg: {e}"))?;
    let mut stdin = child.stdin.take().expect("stdin");
    let input = audio.to_vec();
    // Write from another thread: ffmpeg fills its stdout pipe before it reads all of a long input.
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let output = child.wait_with_output().map_err(|e| format!("ffmpeg: {e}"))?;
    let _ = writer.join();
    if !output.status.success() {
        return Err(format!("cannot decode the audio: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    Ok(output.stdout.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// The samples of a 16 kHz mono WAV in 16-bit PCM or 32-bit float; None for any other audio.
fn wav_16k_mono(audio: &[u8]) -> Option<Vec<f32>> {
    if audio.len() < 12 || &audio[..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return None;
    }
    let (mut format, mut at) = (None, 12);
    while at + 8 <= audio.len() {
        let id = &audio[at..at + 4];
        let size = u32::from_le_bytes(audio[at + 4..at + 8].try_into().ok()?) as usize;
        let body = &audio[at + 8..(at + 8).saturating_add(size).min(audio.len())];
        if id == b"fmt " && body.len() >= 16 {
            let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
            format = Some((u16_at(0), u16_at(2), u32::from_le_bytes(body[4..8].try_into().ok()?), u16_at(14)));
        } else if id == b"data" {
            return match format? {
                (1, 1, 16000, 16) => Some(body.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect()),
                (3, 1, 16000, 32) => Some(body.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
                _ => None,
            };
        }
        at += 8 + size + (size & 1);
    }
    None
}

fn join_words(words: impl Iterator<Item = tinyasr::Word>) -> String {
    let mut text = String::new();
    for word in words {
        if !word.join && !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_fields_of_a_form() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nit\r\n\
--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n\x00\x01\r\n\
--XyZ--\r\n";
        let form = parse_multipart(body, "XyZ");
        assert_eq!(form["language"], b"it");
        assert_eq!(form["file"], b"RIFF\r\n\x00\x01");
        assert_eq!(form.len(), 2);
    }

    #[test]
    fn reads_a_16k_mono_wav_and_leaves_others_to_ffmpeg() {
        let wav = |rate: u32, channels: u16| {
            let mut w = wav_header(rate, 2, channels, 4);
            [16384i16, -32768].iter().for_each(|s| w.extend(s.to_le_bytes()));
            w
        };
        assert_eq!(wav_16k_mono(&wav(16000, 1)), Some(vec![0.5, -1.0]));
        assert_eq!(wav_16k_mono(&wav(24000, 1)), None);
        assert_eq!(wav_16k_mono(&wav(16000, 2)), None);
        assert_eq!(wav_16k_mono(b"OggS"), None);
    }

    #[test]
    fn builds_a_form_and_a_wav_that_read_back() {
        let wav = wav_bytes(&[0.5, -1.0]);
        let back = wav_16k_mono(&wav).unwrap();
        assert!((back[0] - 0.5).abs() < 1e-3 && (back[1] + 1.0).abs() < 1e-3);
        let body = multipart("B", &[("model", b"m".to_vec(), None), ("file", wav.clone(), Some("audio.wav"))]);
        let form = parse_multipart(&body, "B");
        assert_eq!(form["model"], b"m");
        assert_eq!(form["file"], wav);
    }

    #[test]
    fn finds_the_boundary() {
        assert_eq!(boundary("multipart/form-data; boundary=abc").as_deref(), Some("abc"));
        assert_eq!(boundary("multipart/form-data; boundary=\"a b\"").as_deref(), Some("a b"));
        assert_eq!(boundary("application/json"), None);
    }

    #[test]
    fn rejects_empty_and_non_latin_text() {
        assert!(is_usable("Metti i Pink Floyd"));
        assert!(is_usable("Così è, 3 volte"));
        assert!(!is_usable(""));
        assert!(!is_usable(" 42 ."));
        assert!(!is_usable("Мэтти Пинк Флойда"));
    }

    #[test]
    fn cuts_sentences_as_the_text_arrives() {
        let mut text = String::from("Ho acceso la luce. Sono le 3.5");
        assert_eq!(take_sentence(&mut text).as_deref(), Some("Ho acceso la luce."));
        assert_eq!(take_sentence(&mut text), None);
        text.push_str("0! Altro?\nok");
        assert_eq!(take_sentence(&mut text).as_deref(), Some("Sono le 3.50!"));
        assert_eq!(take_sentence(&mut text).as_deref(), Some("Altro?"));
        assert_eq!(text, "ok");
    }

    #[test]
    fn tells_italian_from_english() {
        assert_eq!(detect_language("Ho acceso la luce del soggiorno.", "en"), "it");
        assert_eq!(detect_language("I turned on the kitchen lights.", "it"), "en");
        assert_eq!(detect_language("L'ufficio è a 21 gradi.", "en"), "it");
        assert_eq!(detect_language("Symfonium", "en"), "en");
        assert_eq!(detect_language("Symfonium", "it"), "it");
    }

    #[test]
    fn writes_and_reads_wyoming_events() {
        let mut wire = Vec::new();
        write_event(&mut wire, "audio-chunk", json!({"rate": 16000}), b"\x01\x02").unwrap();
        // A header with inline data and no payload, as some clients send it.
        wire.extend(b"{\"type\": \"transcribe\", \"data\": {\"language\": \"it\"}}\n");
        let mut reader = &wire[..];
        let chunk = read_event(&mut reader).unwrap().unwrap();
        assert_eq!((chunk.kind.as_str(), chunk.data["rate"].as_u64(), chunk.payload.as_slice()), ("audio-chunk", Some(16000), &b"\x01\x02"[..]));
        let transcribe = read_event(&mut reader).unwrap().unwrap();
        assert_eq!((transcribe.kind.as_str(), transcribe.data["language"].as_str()), ("transcribe", Some("it")));
        assert!(read_event(&mut reader).unwrap().is_none());
    }
}
