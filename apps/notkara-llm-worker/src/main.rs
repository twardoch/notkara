//! Notkara's GGUF helper. llama.cpp runs here, in its own process, because its bundled ggml
//! clashes with whisper.cpp's inside the app. Protocol (see `notkara_llm::worker`): one JSON
//! request on stdin; JSON lines on stdout (`{"progress":f}` …, then `{"ok":{…}}` or
//! `{"error":"…"}`); logs on stderr.

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .target(env_logger::Target::Stderr)
        .init();
    let code = notkara_llm::worker::serve_stdio();
    notkara_llm::worker::exit_now(code);
}
