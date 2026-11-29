//! Hand-written tokenizer for the RenderMan Shading Language (RSL).

use std::fmt;

/// Token types produced by the RSL lexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    /// End of input.
    Eof,
    /// Lexer error token.
    Error,

    /// Integer literal (stored as `f32`).
    IntLit,
    /// Floating-point literal.
    FloatLit,
    /// Quoted string literal.
    StringLit,

    /// Identifier.
    Ident,

    /// `surface` keyword.
    Surface,
    /// `light` keyword.
    Light,
    /// `displacement` keyword.
    Displacement,
    /// `volume` keyword.
    Volume,

    /// `float` keyword.
    Float,
    /// `color` keyword.
    Color,
    /// `point` keyword.
    Point,
    /// `vector` keyword.
    Vector,
    /// `normal` keyword.
    Normal,
    /// `matrix` keyword.
    Matrix,
    /// `string` keyword.
    String,
    /// `void` keyword.
    Void,

    /// `uniform` storage qualifier.
    Uniform,
    /// `varying` storage qualifier.
    Varying,
    /// `output` parameter qualifier.
    Output,
    /// `extern` qualifier.
    Extern,

    /// `if` keyword.
    If,
    /// `else` keyword.
    Else,
    /// `while` keyword.
    While,
    /// `for` keyword.
    For,
    /// `return` keyword.
    Return,
    /// `break` keyword.
    Break,
    /// `continue` keyword.
    Continue,

    /// `illuminance` keyword.
    Illuminance,
    /// `illuminate` keyword.
    Illuminate,
    /// `solar` keyword.
    Solar,

    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `.`
    Dot,
    /// `^`
    Caret,
    /// `=`
    Assign,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `<`
    Lt,
    /// `>`
    Gt,
    /// `<=`
    Le,
    /// `>=`
    Ge,
    /// `&&`
    And,
    /// `||`
    Or,
    /// `!`
    Not,
    /// `?`
    Question,
    /// `:`
    Colon,
    /// `+=`
    PlusAssign,
    /// `-=`
    MinusAssign,
    /// `*=`
    StarAssign,
    /// `/=`
    SlashAssign,

    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `;`
    Semicolon,
    /// `,`
    Comma,
}

impl TokenType {
    /// Return a human-readable name for this token type.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eof => "EOF",
            Self::Error => "ERROR",
            Self::IntLit => "INT_LIT",
            Self::FloatLit => "FLOAT_LIT",
            Self::StringLit => "STRING_LIT",
            Self::Ident => "IDENT",
            Self::Surface => "surface",
            Self::Light => "light",
            Self::Displacement => "displacement",
            Self::Volume => "volume",
            Self::Float => "float",
            Self::Color => "color",
            Self::Point => "point",
            Self::Vector => "vector",
            Self::Normal => "normal",
            Self::Matrix => "matrix",
            Self::String => "string",
            Self::Void => "void",
            Self::Uniform => "uniform",
            Self::Varying => "varying",
            Self::Output => "output",
            Self::Extern => "extern",
            Self::If => "if",
            Self::Else => "else",
            Self::While => "while",
            Self::For => "for",
            Self::Return => "return",
            Self::Break => "break",
            Self::Continue => "continue",
            Self::Illuminance => "illuminance",
            Self::Illuminate => "illuminate",
            Self::Solar => "solar",
            Self::Plus => "+",
            Self::Minus => "-",
            Self::Star => "*",
            Self::Slash => "/",
            Self::Dot => ".",
            Self::Caret => "^",
            Self::Assign => "=",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Gt => ">",
            Self::Le => "<=",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
            Self::Not => "!",
            Self::Question => "?",
            Self::Colon => ":",
            Self::PlusAssign => "+=",
            Self::MinusAssign => "-=",
            Self::StarAssign => "*=",
            Self::SlashAssign => "/=",
            Self::LParen => "(",
            Self::RParen => ")",
            Self::LBrace => "{",
            Self::RBrace => "}",
            Self::LBracket => "[",
            Self::RBracket => "]",
            Self::Semicolon => ";",
            Self::Comma => ",",
        }
    }
}

impl fmt::Display for TokenType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A scanned token with source location.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token kind.
    pub kind: TokenType,
    /// Token text (identifier name, string content, operator, or error message).
    pub text: String,
    /// Numeric value for `IntLit` and `FloatLit`.
    pub float_val: f32,
    /// 1-based source line number.
    pub line: usize,
    /// 1-based source column number.
    pub col: usize,
}

impl Default for Token {
    fn default() -> Self {
        Self {
            kind: TokenType::Eof,
            text: String::new(),
            float_val: 0.0,
            line: 1,
            col: 1,
        }
    }
}

/// Saved lexer position for parser lookahead/backtracking.
#[derive(Debug, Clone)]
pub(crate) struct LexerSnapshot {
    pos: usize,
    line: usize,
    col: usize,
    current: Token,
    error: Option<String>,
}

/// Streaming RSL lexer.
#[derive(Debug, Clone)]
pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    current: Token,
    error: Option<String>,
}

impl<'a> Lexer<'a> {
    /// Create and prime a new lexer over `source`.
    pub fn new(source: &'a str) -> Self {
        let mut lex = Self {
            src: source.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            current: Token::default(),
            error: None,
        };
        lex.next_token();
        lex
    }

    /// Peek at the current token without advancing.
    #[inline]
    pub fn peek(&self) -> &Token {
        &self.current
    }

    /// Current byte offset in the source buffer (used for error-recovery progress checks).
    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    /// Save the lexer state for backtracking.
    pub(crate) fn snapshot(&self) -> LexerSnapshot {
        LexerSnapshot {
            pos: self.pos,
            line: self.line,
            col: self.col,
            current: self.current.clone(),
            error: self.error.clone(),
        }
    }

    /// Restore a previously saved lexer state.
    pub(crate) fn restore(&mut self, snap: LexerSnapshot) {
        self.pos = snap.pos;
        self.line = snap.line;
        self.col = snap.col;
        self.current = snap.current;
        self.error = snap.error;
    }

    /// Return the most recent lexer error message, if any.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[inline]
    fn at_end(&self) -> bool {
        self.pos >= self.src.len()
    }

    #[inline]
    fn peek_byte(&self) -> u8 {
        self.src.get(self.pos).copied().unwrap_or(0)
    }

    #[inline]
    fn peek_byte2(&self) -> u8 {
        self.src.get(self.pos + 1).copied().unwrap_or(0)
    }

    #[inline]
    fn advance_byte(&mut self) -> u8 {
        let Some(&b) = self.src.get(self.pos) else {
            return 0;
        };
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        b
    }

    fn skip_whitespace_and_comments(&mut self) {
        while !self.at_end() {
            let b = self.peek_byte();
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.advance_byte();
                continue;
            }
            if b == b'/' && self.peek_byte2() == b'*' {
                self.advance_byte();
                self.advance_byte();
                while !self.at_end() {
                    if self.peek_byte() == b'*' && self.peek_byte2() == b'/' {
                        self.advance_byte();
                        self.advance_byte();
                        break;
                    }
                    self.advance_byte();
                }
                continue;
            }
            if b == b'/' && self.peek_byte2() == b'/' {
                self.advance_byte();
                self.advance_byte();
                while !self.at_end() && self.peek_byte() != b'\n' {
                    self.advance_byte();
                }
                continue;
            }
            if b == b'#' {
                while !self.at_end() && self.peek_byte() != b'\n' {
                    self.advance_byte();
                }
                continue;
            }
            break;
        }
    }

    fn set_error(&mut self, msg: &str) {
        let formatted = format!("line {} col {}: {}", self.line, self.col, msg);
        self.current.kind = TokenType::Error;
        self.current.text.clone_from(&formatted);
        self.error = Some(formatted);
    }

    fn scan_number(&mut self) {
        let start = self.pos;
        let mut is_float = false;

        while !self.at_end() && self.peek_byte().is_ascii_digit() {
            self.advance_byte();
        }

        if !self.at_end() && self.peek_byte() == b'.' {
            let after_dot = self.peek_byte2();
            if after_dot.is_ascii_digit()
                || after_dot == b'e'
                || after_dot == b'E'
                || !after_dot.is_ascii_alphabetic()
            {
                is_float = true;
                self.advance_byte();
                while !self.at_end() && self.peek_byte().is_ascii_digit() {
                    self.advance_byte();
                }
            }
        }

        if !self.at_end() && matches!(self.peek_byte(), b'e' | b'E') {
            is_float = true;
            self.advance_byte();
            if !self.at_end() && matches!(self.peek_byte(), b'+' | b'-') {
                self.advance_byte();
            }
            while !self.at_end() && self.peek_byte().is_ascii_digit() {
                self.advance_byte();
            }
        }

        let text = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        self.current.float_val = text.parse::<f32>().unwrap_or(0.0);
        self.current.text = text;
        self.current.kind = if is_float {
            TokenType::FloatLit
        } else {
            TokenType::IntLit
        };
    }

    fn scan_string(&mut self) {
        self.advance_byte(); // opening '"'
        let mut out = String::new();

        while !self.at_end() && self.peek_byte() != b'"' {
            let mut b = self.advance_byte();
            if b == b'\\' && !self.at_end() {
                let esc = self.advance_byte();
                b = match esc {
                    b'n' => b'\n',
                    b't' => b'\t',
                    b'\\' => b'\\',
                    b'"' => b'"',
                    other => other,
                };
            }
            out.push(b as char);
        }

        if self.at_end() {
            self.set_error("unterminated string literal");
            // Keep matching C behavior where kind is STRING_LIT unless we want error;
            // actually in C: set_error sets TOK_ERROR, then line 199 overwrites type = TOK_STRING_LIT!
            // Preserving exact behavior:
            self.current.text = out;
            self.current.kind = TokenType::StringLit;
        } else {
            self.advance_byte(); // closing '"'
            self.current.text = out;
            self.current.kind = TokenType::StringLit;
        }
    }

    fn scan_ident_or_keyword(&mut self) {
        let start = self.pos;
        while !self.at_end() {
            let b = self.peek_byte();
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance_byte();
            } else {
                break;
            }
        }

        let text = String::from_utf8_lossy(&self.src[start..self.pos]).into_owned();
        let kind = match text.as_str() {
            "surface" => TokenType::Surface,
            "light" => TokenType::Light,
            "displacement" => TokenType::Displacement,
            "volume" => TokenType::Volume,
            "float" => TokenType::Float,
            "color" => TokenType::Color,
            "point" => TokenType::Point,
            "vector" => TokenType::Vector,
            "normal" => TokenType::Normal,
            "matrix" => TokenType::Matrix,
            "string" => TokenType::String,
            "void" => TokenType::Void,
            "uniform" => TokenType::Uniform,
            "varying" => TokenType::Varying,
            "output" => TokenType::Output,
            "extern" => TokenType::Extern,
            "if" => TokenType::If,
            "else" => TokenType::Else,
            "while" => TokenType::While,
            "for" => TokenType::For,
            "return" => TokenType::Return,
            "break" => TokenType::Break,
            "continue" => TokenType::Continue,
            "illuminance" => TokenType::Illuminance,
            "illuminate" => TokenType::Illuminate,
            "solar" => TokenType::Solar,
            _ => TokenType::Ident,
        };
        self.current.text = text;
        self.current.kind = kind;
    }

    /// Advance to the next token and return its [`TokenType`].
    pub fn next_token(&mut self) -> TokenType {
        self.skip_whitespace_and_comments();

        self.current.line = self.line;
        self.current.col = self.col;
        self.current.text.clear();
        self.current.float_val = 0.0;

        if self.at_end() {
            self.current.kind = TokenType::Eof;
            return TokenType::Eof;
        }

        let b = self.peek_byte();
        if b.is_ascii_digit() || (b == b'.' && self.peek_byte2().is_ascii_digit()) {
            self.scan_number();
            return self.current.kind;
        }

        if b == b'"' {
            self.scan_string();
            return self.current.kind;
        }

        if b.is_ascii_alphabetic() || b == b'_' {
            self.scan_ident_or_keyword();
            return self.current.kind;
        }

        self.advance_byte();
        let b2 = self.peek_byte();

        match b {
            b'+' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::PlusAssign, "+=");
                } else {
                    self.set_tok(TokenType::Plus, "+");
                }
            }
            b'-' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::MinusAssign, "-=");
                } else {
                    self.set_tok(TokenType::Minus, "-");
                }
            }
            b'*' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::StarAssign, "*=");
                } else {
                    self.set_tok(TokenType::Star, "*");
                }
            }
            b'/' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::SlashAssign, "/=");
                } else {
                    self.set_tok(TokenType::Slash, "/");
                }
            }
            b'.' => self.set_tok(TokenType::Dot, "."),
            b'^' => self.set_tok(TokenType::Caret, "^"),
            b'=' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::Eq, "==");
                } else {
                    self.set_tok(TokenType::Assign, "=");
                }
            }
            b'!' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::Ne, "!=");
                } else {
                    self.set_tok(TokenType::Not, "!");
                }
            }
            b'<' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::Le, "<=");
                } else {
                    self.set_tok(TokenType::Lt, "<");
                }
            }
            b'>' => {
                if b2 == b'=' {
                    self.advance_byte();
                    self.set_tok(TokenType::Ge, ">=");
                } else {
                    self.set_tok(TokenType::Gt, ">");
                }
            }
            b'&' => {
                if b2 == b'&' {
                    self.advance_byte();
                    self.set_tok(TokenType::And, "&&");
                } else {
                    self.set_error("unexpected '&' (did you mean '&&'?)");
                }
            }
            b'|' => {
                if b2 == b'|' {
                    self.advance_byte();
                    self.set_tok(TokenType::Or, "||");
                } else {
                    self.set_error("unexpected '|' (did you mean '||'?)");
                }
            }
            b'?' => self.set_tok(TokenType::Question, "?"),
            b':' => self.set_tok(TokenType::Colon, ":"),
            b'(' => self.set_tok(TokenType::LParen, "("),
            b')' => self.set_tok(TokenType::RParen, ")"),
            b'{' => self.set_tok(TokenType::LBrace, "{"),
            b'}' => self.set_tok(TokenType::RBrace, "}"),
            b'[' => self.set_tok(TokenType::LBracket, "["),
            b']' => self.set_tok(TokenType::RBracket, "]"),
            b';' => self.set_tok(TokenType::Semicolon, ";"),
            b',' => self.set_tok(TokenType::Comma, ","),
            other => {
                let msg = format!("unexpected character '{}' (0x{:02x})", other as char, other);
                self.set_error(&msg);
            }
        }

        self.current.kind
    }

    #[inline]
    fn set_tok(&mut self, kind: TokenType, text: &str) {
        self.current.kind = kind;
        self.current.text.clear();
        self.current.text.push_str(text);
    }
}
