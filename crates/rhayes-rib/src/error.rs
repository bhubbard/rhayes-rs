//! Error types for RIB lexing, parsing, and writing.

use std::fmt::{self, Write as _};
use std::io;
use std::path::PathBuf;

/// Errors returned by [`crate::RibParser`] and [`crate::catrib`].
#[derive(Debug, thiserror::Error)]
pub enum RibError {
    /// Underlying I/O failure.
    #[error("I/O error{}: {source}", format_location(*.line, .path.as_deref()))]
    Io {
        /// Line number in the RIB stream where the error occurred, if known.
        line: Option<usize>,
        /// File path being read, if known.
        path: Option<PathBuf>,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },

    /// Unexpected or malformed token in RIB input.
    #[error("line {line}: {message}")]
    Syntax {
        /// 1-based line number where the syntax error occurred.
        line: usize,
        /// Human-readable description of the error.
        message: String,
    },

    /// String literal reached EOF before its closing quote.
    #[error("line {line}: unterminated string literal")]
    UnterminatedString {
        /// 1-based line number where the string literal started.
        line: usize,
    },

    /// Nested `ReadArchive` directives exceeded the maximum depth limit.
    #[error("line {line}: ReadArchive nesting depth exceeded limit ({max_depth})")]
    ArchiveDepthExceeded {
        /// 1-based line number of the `ReadArchive` directive.
        line: usize,
        /// Maximum allowed nesting depth.
        max_depth: usize,
    },
}

impl RibError {
    /// Create a syntax error at the given 1-based line number.
    pub fn syntax(line: usize, message: impl Into<String>) -> Self {
        Self::Syntax {
            line,
            message: message.into(),
        }
    }

    /// Create an I/O error with optional line and path context.
    pub fn io(source: io::Error, line: Option<usize>, path: Option<PathBuf>) -> Self {
        Self::Io { line, path, source }
    }

    /// Return the 1-based line number associated with this error, if available.
    pub fn line(&self) -> Option<usize> {
        match self {
            Self::Io { line, .. } => *line,
            Self::Syntax { line, .. }
            | Self::UnterminatedString { line }
            | Self::ArchiveDepthExceeded { line, .. } => Some(*line),
        }
    }
}

fn format_location(line: Option<usize>, path: Option<&std::path::Path>) -> String {
    let mut out = String::new();
    if let Some(p) = path {
        out.push_str(" in ");
        out.push_str(&p.display().to_string());
    }
    if let Some(l) = line {
        let _ = write!(out, " at line {l}");
    }
    out
}

impl From<io::Error> for RibError {
    fn from(source: io::Error) -> Self {
        Self::Io {
            line: None,
            path: None,
            source,
        }
    }
}

/// Result alias for RIB operations.
pub type Result<T> = std::result::Result<T, RibError>;

// Keep fmt import used if needed in future Display tweaks; verify no unused warning.
const _: fn(&RibError, &mut fmt::Formatter<'_>) -> fmt::Result = <RibError as fmt::Display>::fmt;
