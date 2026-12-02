use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    NotInstalled { looked: Vec<String> },
    Unreachable { base: String, reason: String },
    NotReady { status: String },
    Server { status: u16, message: String },
    Decode(String),
    Stream(String),
    File { path: String, reason: String },
    Spawn(String),
    Exited { status: String, log: String },
}

impl Error {
    pub fn no_speech_model(&self) -> bool {
        matches!(self, Error::Server { status: 404, .. })
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotInstalled { looked } => write!(
                f,
                "speech needs the inference-bench tool and it is not installed (looked in {}). Install it from the Bench Suite launcher, or set INFERENCE_BENCH_BIN to the inference-bench program",
                looked.join(", ")
            ),
            Error::Unreachable { base, reason } => write!(f, "no inference-bench server answered at {base}: {reason}"),
            Error::NotReady { status } => write!(f, "the inference-bench server is up but not ready (status {status:?})"),
            Error::Server { status, message } => write!(f, "the inference-bench server refused the request ({status}): {message}"),
            Error::Decode(m) => write!(f, "unexpected answer from the inference-bench server: {m}"),
            Error::Stream(m) => write!(f, "the audio stream broke: {m}"),
            Error::File { path, reason } => write!(f, "{path}: {reason}"),
            Error::Spawn(m) => write!(f, "could not start inference-bench: {m}"),
            Error::Exited { status, log } => write!(f, "inference-bench exited ({status}) before it was ready; its log is {log}"),
        }
    }
}

impl std::error::Error for Error {}
