//! Recursive-descent parser for RenderMan Shading Language (RSL).

use crate::ast::{
    BinOp, Block, CompoundOp, Expr, ExprKind, FormalParam, FunctionDecl, ParamDecl, ShaderNode,
    SlType, Stmt, StorageClass, UnaryOp,
};
use crate::lex::{Lexer, TokenType};
use crate::opcodes::ShaderType;

/// Maximum number of diagnostics accumulated before the parser aborts.
pub const MAX_PARSE_ERRORS: usize = 32;

/// Recursive-descent RSL parser.
pub struct Parser<'a> {
    lex: Lexer<'a>,
    errors: Vec<String>,
}

impl<'a> Parser<'a> {
    /// Initialize a parser over `source`.
    pub fn new(source: &'a str) -> Self {
        Self {
            lex: Lexer::new(source),
            errors: Vec::new(),
        }
    }

    /// Return all accumulated parse error messages.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    fn parse_error(&mut self, msg: &str) {
        if self.errors.len() < MAX_PARSE_ERRORS {
            let tok = self.lex.peek();
            let snippet: String = tok.text.chars().take(30).collect();
            self.errors
                .push(format!("line {}: {} (got '{}')", tok.line, msg, snippet));
        }
    }

    #[inline]
    fn too_many_errors(&self) -> bool {
        self.errors.len() >= MAX_PARSE_ERRORS
    }

    #[inline]
    fn peek(&self) -> TokenType {
        self.lex.peek().kind
    }

    #[inline]
    fn peek_line(&self) -> usize {
        self.lex.peek().line
    }

    #[inline]
    fn advance(&mut self) {
        self.lex.next_token();
    }

    #[inline]
    fn match_tok(&mut self, kind: TokenType) -> bool {
        if self.peek() == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: TokenType) -> bool {
        if self.peek() == kind {
            self.advance();
            true
        } else {
            self.parse_error(&format!("expected '{}'", kind.name()));
            false
        }
    }

    const fn is_type_token(t: TokenType) -> bool {
        matches!(
            t,
            TokenType::Float
                | TokenType::Color
                | TokenType::Point
                | TokenType::Vector
                | TokenType::Normal
                | TokenType::Matrix
                | TokenType::String
                | TokenType::Void
        )
    }

    const fn token_to_type(t: TokenType) -> SlType {
        match t {
            TokenType::Float => SlType::Float,
            TokenType::Color => SlType::Color,
            TokenType::Point => SlType::Point,
            TokenType::Vector => SlType::Vector,
            TokenType::Normal => SlType::Normal,
            TokenType::Matrix => SlType::Matrix,
            TokenType::String => SlType::String,
            _ => SlType::Void,
        }
    }

    const fn is_shader_type(t: TokenType) -> bool {
        matches!(
            t,
            TokenType::Surface | TokenType::Light | TokenType::Displacement | TokenType::Volume
        )
    }

    const fn binop_prec(t: TokenType) -> i32 {
        match t {
            TokenType::Or => 1,
            TokenType::And => 2,
            TokenType::Eq | TokenType::Ne => 3,
            TokenType::Lt | TokenType::Gt | TokenType::Le | TokenType::Ge => 4,
            TokenType::Plus | TokenType::Minus => 5,
            TokenType::Star | TokenType::Slash => 6,
            TokenType::Dot | TokenType::Caret => 7,
            _ => -1,
        }
    }

    const fn token_to_binop(t: TokenType) -> BinOp {
        match t {
            TokenType::Minus => BinOp::Sub,
            TokenType::Star => BinOp::Mul,
            TokenType::Slash => BinOp::Div,
            TokenType::Dot => BinOp::Dot,
            TokenType::Caret => BinOp::Cross,
            TokenType::Eq => BinOp::Eq,
            TokenType::Ne => BinOp::Ne,
            TokenType::Lt => BinOp::Lt,
            TokenType::Gt => BinOp::Gt,
            TokenType::Le => BinOp::Le,
            TokenType::Ge => BinOp::Ge,
            TokenType::And => BinOp::And,
            TokenType::Or => BinOp::Or,
            _ => BinOp::Add,
        }
    }

    fn parse_comma_exprs(&mut self) -> Vec<Expr> {
        let mut args = Vec::new();
        if self.peek() != TokenType::RParen {
            args.push(self.parse_expression());
            while self.peek() == TokenType::Comma {
                let pos_before = self.lex.pos();
                self.advance();
                args.push(self.parse_expression());
                if self.lex.pos() == pos_before {
                    break;
                }
            }
        }
        args
    }

    fn parse_primary(&mut self) -> Expr {
        let line = self.peek_line();

        if matches!(self.peek(), TokenType::IntLit | TokenType::FloatLit) {
            let val = self.lex.peek().float_val;
            self.advance();
            return Expr::new(ExprKind::FloatLit(val), line);
        }

        if self.peek() == TokenType::StringLit {
            let val = self.lex.peek().text.clone();
            self.advance();
            return Expr::new(ExprKind::StringLit(val), line);
        }

        if Self::is_type_token(self.peek()) {
            let ty = Self::token_to_type(self.peek());
            self.advance();

            let mut space = String::new();
            if self.peek() == TokenType::StringLit {
                space.clone_from(&self.lex.peek().text);
                self.advance();
            }

            if self.peek() == TokenType::LParen {
                self.expect(TokenType::LParen);
                let args = self.parse_comma_exprs();
                self.expect(TokenType::RParen);
                return Expr::new(ExprKind::Typecast { ty, space, args }, line);
            }

            if self.peek() == TokenType::Ident {
                let inner = self.parse_primary();
                return Expr::new(
                    ExprKind::Typecast {
                        ty,
                        space,
                        args: vec![inner],
                    },
                    line,
                );
            }

            self.parse_error("expected '(' after type in constructor");
            return Expr::new(ExprKind::FloatLit(0.0), line);
        }

        if self.peek() == TokenType::Ident {
            let name = self.lex.peek().text.clone();
            self.advance();

            if self.peek() == TokenType::LParen {
                self.expect(TokenType::LParen);
                let args = self.parse_comma_exprs();
                self.expect(TokenType::RParen);
                return Expr::new(ExprKind::Call { name, args }, line);
            }

            if self.peek() == TokenType::LBracket {
                self.advance();
                let idx = self.parse_expression();
                self.expect(TokenType::RBracket);
                return Expr::new(
                    ExprKind::ArrayAccess {
                        array: Box::new(Expr::new(ExprKind::Ident(name), line)),
                        index: Box::new(idx),
                    },
                    line,
                );
            }

            return Expr::new(ExprKind::Ident(name), line);
        }

        if self.peek() == TokenType::LParen {
            self.advance();
            let expr = self.parse_expression();
            self.expect(TokenType::RParen);
            return expr;
        }

        self.parse_error("expected expression");
        Expr::new(ExprKind::FloatLit(0.0), line)
    }

    fn parse_unary(&mut self) -> Expr {
        let line = self.peek_line();
        if self.peek() == TokenType::Minus {
            self.advance();
            let operand = self.parse_unary();
            return Expr::new(
                ExprKind::UnaryOp {
                    op: UnaryOp::Neg,
                    operand: Box::new(operand),
                },
                line,
            );
        }
        if self.peek() == TokenType::Not {
            self.advance();
            let operand = self.parse_unary();
            return Expr::new(
                ExprKind::UnaryOp {
                    op: UnaryOp::Not,
                    operand: Box::new(operand),
                },
                line,
            );
        }
        self.parse_primary()
    }

    fn parse_binop(&mut self, min_prec: i32) -> Expr {
        let mut left = self.parse_unary();
        loop {
            let prec = Self::binop_prec(self.peek());
            if prec < min_prec {
                break;
            }
            let line = self.peek_line();
            let op = Self::token_to_binop(self.peek());
            self.advance();
            let right = self.parse_binop(prec + 1);
            left = Expr::new(
                ExprKind::BinOp {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                line,
            );
        }
        left
    }

    fn parse_ternary(&mut self) -> Expr {
        let cond = self.parse_binop(0);
        if self.peek() == TokenType::Question {
            let line = self.peek_line();
            self.advance();
            let then_expr = self.parse_expression();
            self.expect(TokenType::Colon);
            let else_expr = self.parse_expression();
            return Expr::new(
                ExprKind::Ternary {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
                line,
            );
        }
        cond
    }

    fn parse_expression(&mut self) -> Expr {
        self.parse_ternary()
    }

    fn parse_storage_qualifiers(&mut self) -> (StorageClass, bool) {
        let mut storage = StorageClass::Default;
        let mut is_output = false;
        loop {
            match self.peek() {
                TokenType::Uniform => {
                    storage = StorageClass::Uniform;
                    self.advance();
                }
                TokenType::Varying => {
                    storage = StorageClass::Varying;
                    self.advance();
                }
                TokenType::Output => {
                    is_output = true;
                    self.advance();
                }
                TokenType::Extern => {
                    self.advance();
                }
                _ => break,
            }
        }
        (storage, is_output)
    }

    fn try_parse_var_decl(&mut self) -> Option<Vec<Stmt>> {
        let snap = self.lex.snapshot();
        let (storage, _is_output) = self.parse_storage_qualifiers();

        if !Self::is_type_token(self.peek()) || self.peek() == TokenType::Void {
            self.lex.restore(snap);
            return None;
        }

        let ty = Self::token_to_type(self.peek());
        let line = self.peek_line();
        self.advance();

        if self.peek() != TokenType::Ident {
            self.lex.restore(snap);
            return None;
        }

        let mut decls = Vec::new();
        loop {
            if self.peek() != TokenType::Ident {
                self.parse_error("expected variable name");
                break;
            }
            let name = self.lex.peek().text.clone();
            self.advance();

            let mut array_size = 0;
            if self.peek() == TokenType::LBracket {
                self.advance();
                if matches!(self.peek(), TokenType::IntLit | TokenType::FloatLit) {
                    array_size = self.lex.peek().float_val as usize;
                    self.advance();
                }
                self.expect(TokenType::RBracket);
            }

            let init = if self.peek() == TokenType::Assign {
                self.advance();
                Some(self.parse_expression())
            } else {
                None
            };

            decls.push(Stmt::VarDecl {
                ty,
                storage,
                name,
                init,
                space: String::new(),
                array_size,
                resolved_type: SlType::Void,
                line,
            });

            if !self.match_tok(TokenType::Comma) {
                break;
            }
        }

        self.expect(TokenType::Semicolon);
        Some(decls)
    }

    fn parse_block(&mut self) -> Block {
        let line = self.peek_line();
        self.expect(TokenType::LBrace);
        let mut stmts = Vec::new();

        while self.peek() != TokenType::RBrace
            && self.peek() != TokenType::Eof
            && !self.too_many_errors()
        {
            let pos_before = self.lex.pos();
            self.parse_statement_into(&mut stmts);
            if self.lex.pos() == pos_before {
                self.parse_error("unexpected token");
                self.advance();
            }
        }

        self.expect(TokenType::RBrace);
        Block { stmts, line }
    }

    fn parse_if_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::If);
        self.expect(TokenType::LParen);
        let cond = self.parse_expression();
        self.expect(TokenType::RParen);

        let then_body = Box::new(self.parse_body_stmt());
        let else_body = if self.peek() == TokenType::Else {
            self.advance();
            Some(Box::new(self.parse_body_stmt()))
        } else {
            None
        };

        Stmt::If {
            cond,
            then_body,
            else_body,
            line,
        }
    }

    fn parse_while_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::While);
        self.expect(TokenType::LParen);
        let cond = self.parse_expression();
        self.expect(TokenType::RParen);
        let body = Box::new(self.parse_body_stmt());
        Stmt::While { cond, body, line }
    }

    fn parse_for_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::For);
        self.expect(TokenType::LParen);

        let init = if let Some(decls) = self.try_parse_var_decl() {
            decls
        } else {
            let expr = self.parse_expression();
            let stmt =
                if self.peek() == TokenType::Assign && matches!(expr.kind, ExprKind::Ident(_)) {
                    self.advance();
                    let val = self.parse_expression();
                    Stmt::Assign {
                        target: expr,
                        value: val,
                        line,
                    }
                } else {
                    Stmt::Expr(expr)
                };
            self.expect(TokenType::Semicolon);
            vec![stmt]
        };

        let cond = Some(self.parse_expression());
        self.expect(TokenType::Semicolon);

        let inc_expr = self.parse_expression();
        let inc_stmt =
            if self.peek() == TokenType::Assign && matches!(inc_expr.kind, ExprKind::Ident(_)) {
                self.advance();
                let val = self.parse_expression();
                Stmt::Assign {
                    target: inc_expr,
                    value: val,
                    line,
                }
            } else if let Some(cop) = Self::compound_op(self.peek()) {
                self.advance();
                let val = self.parse_expression();
                Stmt::CompoundAssign {
                    op: cop,
                    target: inc_expr,
                    value: val,
                    line,
                }
            } else {
                Stmt::Expr(inc_expr)
            };

        self.expect(TokenType::RParen);
        let body = Box::new(self.parse_body_stmt());

        Stmt::For {
            init,
            cond,
            inc: Some(Box::new(inc_stmt)),
            body,
            line,
        }
    }

    const fn compound_op(t: TokenType) -> Option<CompoundOp> {
        match t {
            TokenType::PlusAssign => Some(CompoundOp::Add),
            TokenType::MinusAssign => Some(CompoundOp::Sub),
            TokenType::StarAssign => Some(CompoundOp::Mul),
            TokenType::SlashAssign => Some(CompoundOp::Div),
            _ => None,
        }
    }

    fn parse_illuminance_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::Illuminance);
        self.expect(TokenType::LParen);
        let position = self.parse_expression();
        let mut normal = None;
        let mut angle = None;
        if self.peek() == TokenType::Comma {
            self.advance();
            normal = Some(self.parse_expression());
            if self.peek() == TokenType::Comma {
                self.advance();
                angle = Some(self.parse_expression());
            }
        }
        self.expect(TokenType::RParen);
        let body = self.parse_block();
        Stmt::Illuminance {
            position,
            normal,
            angle,
            body,
            line,
        }
    }

    fn parse_illuminate_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::Illuminate);
        self.expect(TokenType::LParen);
        let position = self.parse_expression();
        let mut axis = None;
        let mut angle = None;
        if self.peek() == TokenType::Comma {
            self.advance();
            axis = Some(self.parse_expression());
            if self.peek() == TokenType::Comma {
                self.advance();
                angle = Some(self.parse_expression());
            }
        }
        self.expect(TokenType::RParen);
        let body = self.parse_block();
        Stmt::Illuminate {
            position,
            axis,
            angle,
            body,
            line,
        }
    }

    fn parse_solar_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::Solar);
        self.expect(TokenType::LParen);
        let mut axis = None;
        let mut angle = None;
        if self.peek() != TokenType::RParen {
            axis = Some(self.parse_expression());
            if self.peek() == TokenType::Comma {
                self.advance();
                angle = Some(self.parse_expression());
            }
        }
        self.expect(TokenType::RParen);
        let body = self.parse_block();
        Stmt::Solar {
            axis,
            angle,
            body,
            line,
        }
    }

    fn parse_return_stmt(&mut self) -> Stmt {
        let line = self.peek_line();
        self.expect(TokenType::Return);
        let value = if self.peek() == TokenType::Semicolon {
            None
        } else {
            Some(self.parse_expression())
        };
        self.expect(TokenType::Semicolon);
        Stmt::Return { value, line }
    }

    fn parse_expr_statement(&mut self) -> Stmt {
        let line = self.peek_line();
        let expr = self.parse_expression();

        if self.peek() == TokenType::Assign {
            self.advance();
            let value = self.parse_expression();
            self.expect(TokenType::Semicolon);
            return Stmt::Assign {
                target: expr,
                value,
                line,
            };
        }

        if let Some(op) = Self::compound_op(self.peek()) {
            self.advance();
            let value = self.parse_expression();
            self.expect(TokenType::Semicolon);
            return Stmt::CompoundAssign {
                op,
                target: expr,
                value,
                line,
            };
        }

        self.expect(TokenType::Semicolon);
        Stmt::Expr(expr)
    }

    fn parse_body_stmt(&mut self) -> Stmt {
        if self.peek() == TokenType::LBrace {
            Stmt::Block(self.parse_block())
        } else {
            let mut tmp = Vec::new();
            self.parse_statement_into(&mut tmp);
            match tmp.len() {
                0 => Stmt::Block(Block::default()),
                1 => tmp.pop().expect("len == 1"),
                _ => Stmt::Block(Block {
                    line: 0,
                    stmts: tmp,
                }),
            }
        }
    }

    fn parse_statement_into(&mut self, out: &mut Vec<Stmt>) {
        if self.peek() == TokenType::Error {
            self.parse_error("invalid character");
            self.advance();
            return;
        }

        match self.peek() {
            TokenType::If => out.push(self.parse_if_stmt()),
            TokenType::While => out.push(self.parse_while_stmt()),
            TokenType::For => out.push(self.parse_for_stmt()),
            TokenType::Return => out.push(self.parse_return_stmt()),
            TokenType::Illuminance => out.push(self.parse_illuminance_stmt()),
            TokenType::Illuminate => out.push(self.parse_illuminate_stmt()),
            TokenType::Solar => out.push(self.parse_solar_stmt()),
            TokenType::LBrace => out.push(Stmt::Block(self.parse_block())),
            TokenType::Break => {
                let line = self.peek_line();
                self.advance();
                self.expect(TokenType::Semicolon);
                out.push(Stmt::Break { line });
            }
            TokenType::Continue => {
                let line = self.peek_line();
                self.advance();
                self.expect(TokenType::Semicolon);
                out.push(Stmt::Continue { line });
            }
            _ => {
                if let Some(decls) = self.try_parse_var_decl() {
                    out.extend(decls);
                } else {
                    out.push(self.parse_expr_statement());
                }
            }
        }
    }

    fn parse_shader_params(&mut self) -> Vec<ParamDecl> {
        let mut params = Vec::new();
        self.expect(TokenType::LParen);
        if self.peek() == TokenType::RParen {
            self.advance();
            return params;
        }

        loop {
            if self.too_many_errors() {
                break;
            }
            let line = self.peek_line();
            let (storage, is_output) = self.parse_storage_qualifiers();

            if !Self::is_type_token(self.peek()) {
                self.parse_error("expected parameter type");
                break;
            }
            let ty = Self::token_to_type(self.peek());
            self.advance();

            loop {
                if self.peek() != TokenType::Ident {
                    self.parse_error("expected parameter name");
                    break;
                }
                let name = self.lex.peek().text.clone();
                self.advance();

                let mut array_size = 0;
                if self.peek() == TokenType::LBracket {
                    self.advance();
                    if matches!(self.peek(), TokenType::IntLit | TokenType::FloatLit) {
                        array_size = self.lex.peek().float_val as usize;
                        self.advance();
                    }
                    self.expect(TokenType::RBracket);
                }

                let default_val = if self.peek() == TokenType::Assign {
                    self.advance();
                    Some(self.parse_expression())
                } else {
                    None
                };

                params.push(ParamDecl {
                    ty,
                    storage,
                    is_output,
                    name,
                    default_val,
                    space: String::new(),
                    array_size,
                    line,
                });

                if !self.match_tok(TokenType::Comma) {
                    break;
                }
            }

            if self.peek() == TokenType::RParen {
                break;
            }
            if !self.match_tok(TokenType::Semicolon) {
                self.parse_error("expected ';' or ')' in parameter list");
                break;
            }
            if self.peek() == TokenType::RParen {
                break;
            }
        }

        self.expect(TokenType::RParen);
        params
    }

    fn parse_function_formals(&mut self) -> Vec<FormalParam> {
        let mut formals = Vec::new();
        self.expect(TokenType::LParen);
        if self.peek() == TokenType::RParen {
            self.advance();
            return formals;
        }

        loop {
            if self.too_many_errors() {
                break;
            }
            let line = self.peek_line();
            let (storage, is_output) = self.parse_storage_qualifiers();

            if !Self::is_type_token(self.peek()) {
                self.parse_error("expected parameter type");
                break;
            }
            let ty = Self::token_to_type(self.peek());
            self.advance();

            loop {
                if self.peek() != TokenType::Ident {
                    self.parse_error("expected parameter name");
                    break;
                }
                let name = self.lex.peek().text.clone();
                self.advance();
                formals.push(FormalParam {
                    ty,
                    storage,
                    is_output,
                    name,
                    line,
                });
                if !self.match_tok(TokenType::Comma) {
                    break;
                }
            }

            if self.peek() == TokenType::RParen {
                break;
            }
            if !self.match_tok(TokenType::Semicolon) {
                self.parse_error("expected ';' or ')' in formal parameter list");
                break;
            }
            if self.peek() == TokenType::RParen {
                break;
            }
        }

        self.expect(TokenType::RParen);
        formals
    }

    /// Parse the full source into a [`ShaderNode`].
    ///
    /// Returns `None` if a fatal header error prevents constructing a shader AST.
    /// Non-fatal diagnostics are accessible via [`Parser::errors`].
    pub fn parse(&mut self) -> Option<ShaderNode> {
        let mut functions = Vec::new();

        while self.peek() != TokenType::Eof
            && !Self::is_shader_type(self.peek())
            && !self.too_many_errors()
        {
            let line = self.peek_line();
            if !Self::is_type_token(self.peek()) {
                self.parse_error("expected shader type or function return type");
                self.advance();
                continue;
            }
            let return_type = Self::token_to_type(self.peek());
            self.advance();

            if self.peek() != TokenType::Ident {
                self.parse_error("expected function name");
                self.advance();
                continue;
            }
            let name = self.lex.peek().text.clone();
            self.advance();

            let formals = self.parse_function_formals();
            let body = self.parse_block();
            functions.push(FunctionDecl {
                return_type,
                name,
                formals,
                body,
                line,
            });
        }

        if !Self::is_shader_type(self.peek()) {
            self.parse_error("expected shader type (surface, light, displacement, volume)");
            return None;
        }

        let line = self.peek_line();
        let shader_type = match self.peek() {
            TokenType::Surface => ShaderType::Surface,
            TokenType::Light => ShaderType::Light,
            TokenType::Displacement => ShaderType::Displacement,
            _ => ShaderType::Volume,
        };
        self.advance();

        if self.peek() != TokenType::Ident {
            self.parse_error("expected shader name");
            return None;
        }
        let name = self.lex.peek().text.clone();
        self.advance();

        let params = self.parse_shader_params();
        let body = self.parse_block();

        Some(ShaderNode {
            shader_type,
            name,
            params,
            body,
            functions,
            line,
        })
    }
}

/// Parse RSL source text into a [`ShaderNode`], returning all parse errors on failure.
pub fn parse_source(source: &str) -> Result<ShaderNode, Vec<String>> {
    let mut parser = Parser::new(source);
    let ast = parser.parse();
    if !parser.errors().is_empty() {
        return Err(parser.errors().to_vec());
    }
    ast.ok_or_else(|| vec!["parse failed".to_string()])
}
