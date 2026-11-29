//! Streaming lexer for ASCII RIB streams.

use std::io::Read;

use crate::error::{Result, RibError};

/// Token produced by [`Lexer`].
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    /// End of input stream.
    Eof,
    /// Numeric literal (integer or floating-point).
    Number(f64),
    /// Quoted string literal (with escape sequences resolved).
    String(String),
    /// Unquoted RIB command or identifier.
    Command(String),
    /// Opening bracket `[`.
    LBracket,
    /// Closing bracket `]`.
    RBracket,
}

/// Buffered streaming lexer over any `R: Read`.
pub struct Lexer<R: Read> {
    reader: R,
    buf: [u8; 8192],
    pos: usize,
    len: usize,
    eof: bool,
    line: usize,
}

impl<R: Read> Lexer<R> {
    /// Create a new lexer positioned at line 1.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf: [0; 8192],
            pos: 0,
            len: 0,
            eof: false,
            line: 1,
        }
    }

    /// Current 1-based line number.
    #[inline]
    pub const fn line(&self) -> usize {
        self.line
    }

    fn refill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        loop {
            match self.reader.read(&mut self.buf) {
                Ok(0) => {
                    self.eof = true;
                    self.pos = 0;
                    self.len = 0;
                    return Ok(false);
                }
                Ok(n) => {
                    self.pos = 0;
                    self.len = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(RibError::io(e, Some(self.line), None)),
            }
        }
    }

    #[inline]
    fn peek_byte(&mut self) -> Result<Option<u8>> {
        if self.pos < self.len {
            return Ok(Some(self.buf[self.pos]));
        }
        if self.refill()? {
            Ok(Some(self.buf[self.pos]))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_byte(&mut self) -> Result<Option<u8>> {
        let Some(b) = self.peek_byte()? else {
            return Ok(None);
        };
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
        }
        Ok(Some(b))
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<()> {
        while let Some(b) = self.peek_byte()? {
            if b.is_ascii_whitespace() {
                self.read_byte()?;
                continue;
            }
            if b == b'#' {
                while let Some(c) = self.read_byte()? {
                    if c == b'\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    /// Skip remaining bytes up to (but not consuming) the next newline or EOF.
    pub fn skip_to_eol(&mut self) -> Result<()> {
        while let Some(b) = self.peek_byte()? {
            if b == b'\n' {
                break;
            }
            self.read_byte()?;
        }
        Ok(())
    }

    fn read_string(&mut self) -> Result<Token> {
        let start_line = self.line;
        // Consume opening quote.
        self.read_byte()?;

        let mut bytes = Vec::with_capacity(32);
        loop {
            let Some(b) = self.read_byte()? else {
                return Err(RibError::UnterminatedString { line: start_line });
            };
            if b == b'"' {
                break;
            }
            if b == b'\\' {
                let Some(esc) = self.read_byte()? else {
                    return Err(RibError::UnterminatedString { line: start_line });
                };
                let mapped = match esc {
                    b'n' => b'\n',
                    b't' => b'\t',
                    b'r' => b'\r',
                    b'\\' => b'\\',
                    b'"' => b'"',
                    other => other,
                };
                bytes.push(mapped);
            } else {
                bytes.push(b);
            }
        }

        let s = match String::from_utf8(bytes) {
            Ok(valid) => valid,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        };
        Ok(Token::String(s))
    }

    fn read_number_or_command(&mut self) -> Result<Token> {
        let mut bytes = Vec::with_capacity(32);
        while let Some(b) = self.peek_byte()? {
            if b.is_ascii_whitespace() || matches!(b, b'[' | b']' | b'"' | b'#') {
                break;
            }
            self.read_byte()?;
            bytes.push(b);
        }

        let text = match String::from_utf8(bytes) {
            Ok(valid) => valid,
            Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
        };

        if let Ok(num) = text.parse::<f64>()
            && !text.eq_ignore_ascii_case("inf")
            && !text.eq_ignore_ascii_case("-inf")
            && !text.eq_ignore_ascii_case("+inf")
            && !text.eq_ignore_ascii_case("infinity")
            && !text.eq_ignore_ascii_case("nan")
        {
            Ok(Token::Number(num))
        } else {
            Ok(Token::Command(text))
        }
    }

    /// Read and return the next token in the stream.
    pub fn next_token(&mut self) -> Result<Token> {
        self.skip_whitespace_and_comments()?;

        let Some(b) = self.peek_byte()? else {
            return Ok(Token::Eof);
        };

        match b {
            b'"' => self.read_string(),
            b'[' => {
                self.read_byte()?;
                Ok(Token::LBracket)
            }
            b']' => {
                self.read_byte()?;
                Ok(Token::RBracket)
            }
            _ => self.read_number_or_command(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_comments_strings_and_escapes() {
        let src = r#"
            ##RenderMan RIB-Structure 1.1
            # A comment
            Display "out\"file\n\t\\" "file" "rgba"
            Color [0.2 -0.5 1e-2]
        "#;
        let mut lex = Lexer::new(src.as_bytes());
        let mut tokens = Vec::new();
        loop {
            let tok = lex.next_token().expect("lex");
            if tok == Token::Eof {
                break;
            }
            tokens.push(tok);
        }
        assert_eq!(
            tokens,
            vec![
                Token::Command("Display".into()),
                Token::String("out\"file\n\t\\".into()),
                Token::String("file".into()),
                Token::String("rgba".into()),
                Token::Command("Color".into()),
                Token::LBracket,
                Token::Number(0.2),
                Token::Number(-0.5),
                Token::Number(1e-2),
                Token::RBracket,
            ]
        );
    }

    #[test]
    fn detects_unterminated_string() {
        let mut lex = Lexer::new(b"Display \"unterminated".as_slice());
        assert_eq!(
            lex.next_token().expect("Display"),
            Token::Command("Display".into())
        );
        let err = lex.next_token().unwrap_err();
        assert!(matches!(err, RibError::UnterminatedString { line: 1 }));
    }
}
