//! Port of `tests/test_sl_lex.c`.

use rhayes_sl::lex::{Lexer, TokenType};

#[test]
fn test_keywords() {
    let mut lex = Lexer::new(
        "surface light displacement float color point vector normal \
         matrix string void uniform varying output if else while for \
         return break continue illuminance illuminate solar",
    );

    let expected = [
        TokenType::Surface,
        TokenType::Light,
        TokenType::Displacement,
        TokenType::Float,
        TokenType::Color,
        TokenType::Point,
        TokenType::Vector,
        TokenType::Normal,
        TokenType::Matrix,
        TokenType::String,
        TokenType::Void,
        TokenType::Uniform,
        TokenType::Varying,
        TokenType::Output,
        TokenType::If,
        TokenType::Else,
        TokenType::While,
        TokenType::For,
        TokenType::Return,
        TokenType::Break,
        TokenType::Continue,
        TokenType::Illuminance,
        TokenType::Illuminate,
        TokenType::Solar,
    ];

    for (i, &want) in expected.iter().enumerate() {
        assert_eq!(lex.peek().kind, want, "keyword[{i}] = {}", want.name());
        lex.next_token();
    }
    assert_eq!(lex.peek().kind, TokenType::Eof);
}

#[test]
fn test_numbers() {
    let mut lex = Lexer::new("42 3.14 0.5 .25 1e3 2.5e-2 0");

    assert_eq!(lex.peek().kind, TokenType::IntLit);
    assert!((lex.peek().float_val - 42.0).abs() < 1e-6);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::FloatLit);
    #[expect(clippy::approx_constant, reason = "literal 3.14 from source text")]
    let expected_pi = 3.14;
    assert!((lex.peek().float_val - expected_pi).abs() < 1e-4);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::FloatLit);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::FloatLit);
    assert!((lex.peek().float_val - 0.25).abs() < 1e-6);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::FloatLit);
    assert!((lex.peek().float_val - 1000.0).abs() < 1e-2);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::FloatLit);
    assert!((lex.peek().float_val - 0.025).abs() < 1e-6);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::IntLit);
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::Eof);
}

#[test]
fn test_strings() {
    let mut lex = Lexer::new(r#""hello" "world\n" "with \"quotes\"""#);

    assert_eq!(lex.peek().kind, TokenType::StringLit);
    assert_eq!(lex.peek().text, "hello");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::StringLit);
    assert_eq!(lex.peek().text, "world\n");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::StringLit);
    assert_eq!(lex.peek().text, "with \"quotes\"");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::Eof);
}

#[test]
fn test_operators() {
    let mut lex = Lexer::new("+ - * / . ^ = == != < > <= >= && || ! ? : += -= *= /=");

    let expected = [
        TokenType::Plus,
        TokenType::Minus,
        TokenType::Star,
        TokenType::Slash,
        TokenType::Dot,
        TokenType::Caret,
        TokenType::Assign,
        TokenType::Eq,
        TokenType::Ne,
        TokenType::Lt,
        TokenType::Gt,
        TokenType::Le,
        TokenType::Ge,
        TokenType::And,
        TokenType::Or,
        TokenType::Not,
        TokenType::Question,
        TokenType::Colon,
        TokenType::PlusAssign,
        TokenType::MinusAssign,
        TokenType::StarAssign,
        TokenType::SlashAssign,
    ];

    for (i, &want) in expected.iter().enumerate() {
        assert_eq!(lex.peek().kind, want, "op[{i}] = {}", want.name());
        lex.next_token();
    }
    assert_eq!(lex.peek().kind, TokenType::Eof);
}

#[test]
fn test_comments() {
    let mut lex = Lexer::new("a /* block comment */ b // line comment\nc");

    assert_eq!(lex.peek().kind, TokenType::Ident);
    assert_eq!(lex.peek().text, "a");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::Ident);
    assert_eq!(lex.peek().text, "b");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::Ident);
    assert_eq!(lex.peek().text, "c");
    lex.next_token();

    assert_eq!(lex.peek().kind, TokenType::Eof);
}

#[test]
fn test_matte_shader() {
    let src = "\
surface matte(float Ka = 1; float Kd = 1)
{
    normal Nf = faceforward(normalize(N), I);
    Oi = Os;
    Ci = Os * Cs * (Ka * ambient() + Kd * diffuse(Nf));
}
";
    let mut lex = Lexer::new(src);
    assert_eq!(lex.peek().kind, TokenType::Surface);
    lex.next_token();
    assert_eq!(lex.peek().kind, TokenType::Ident);
    assert_eq!(lex.peek().text, "matte");
    lex.next_token();
    assert_eq!(lex.peek().kind, TokenType::LParen);

    let mut count = 3;
    while lex.peek().kind != TokenType::Eof && lex.peek().kind != TokenType::Error {
        lex.next_token();
        count += 1;
    }
    assert_eq!(lex.peek().kind, TokenType::Eof);
    assert!(count > 30);
}

#[test]
fn test_line_numbers() {
    let mut lex = Lexer::new("a\nb\n\nc");
    assert_eq!(lex.peek().line, 1);
    lex.next_token();
    assert_eq!(lex.peek().line, 2);
    lex.next_token();
    assert_eq!(lex.peek().line, 4);
}
