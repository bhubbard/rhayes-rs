//! Port of `tests/test_sl_parse.c`.

use rhayes_sl::ShaderType;
use rhayes_sl::ast::{BinOp, ExprKind, SlType, Stmt, UnaryOp};
use rhayes_sl::parse::{Parser, parse_source};

#[test]
fn test_matte() {
    let src = "\
surface matte(float Ka = 1; float Kd = 1)
{
    normal Nf = faceforward(normalize(N), I);
    Oi = Os;
    Ci = Os * Cs * (Ka * ambient() + Kd * diffuse(Nf));
}
";
    let ast = parse_source(src).expect("parse matte");
    assert_eq!(ast.shader_type, ShaderType::Surface);
    assert_eq!(ast.name, "matte");
    assert_eq!(ast.params.len(), 2);

    let ka = &ast.params[0];
    assert_eq!(ka.name, "Ka");
    assert_eq!(ka.ty, SlType::Float);
    let def = ka.default_val.as_ref().expect("Ka default");
    assert!(matches!(def.kind, ExprKind::FloatLit(v) if (v - 1.0).abs() < 1e-6));

    let kd = &ast.params[1];
    assert_eq!(kd.name, "Kd");

    assert_eq!(ast.body.stmts.len(), 3);
    match &ast.body.stmts[0] {
        Stmt::VarDecl { name, ty, init, .. } => {
            assert_eq!(name, "Nf");
            assert_eq!(*ty, SlType::Normal);
            let init = init.as_ref().expect("Nf init");
            assert!(matches!(&init.kind, ExprKind::Call { name, .. } if name == "faceforward"));
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_plastic() {
    let src = "\
surface plastic(float Ka = 1; float Kd = 0.5; float Ks = 0.5;
                float roughness = 0.1;
                color specularcolor = 1)
{
    normal Nf = faceforward(normalize(N), I);
    Oi = Os;
    Ci = Os * (Cs * (Ka * ambient() + Kd * diffuse(Nf))
         + specularcolor * Ks * specular(Nf, -normalize(I), roughness));
}
";
    let ast = parse_source(src).expect("parse plastic");
    assert_eq!(ast.name, "plastic");
    assert_eq!(ast.params.len(), 5);
    let spec = ast
        .params
        .iter()
        .find(|p| p.name == "specularcolor")
        .expect("specularcolor param");
    assert_eq!(spec.ty, SlType::Color);
}

#[test]
fn test_pointlight() {
    let src = "\
light pointlight(float intensity = 1;
                 color lightcolor = 1;
                 point from = point \"shader\" (0, 0, 0))
{
    illuminate(from) {
        Cl = intensity * lightcolor;
        L = Ps - from;
    }
}
";
    let ast = parse_source(src).expect("parse pointlight");
    assert_eq!(ast.shader_type, ShaderType::Light);
    assert_eq!(ast.name, "pointlight");
    assert_eq!(ast.params.len(), 3);

    let from = ast
        .params
        .iter()
        .find(|p| p.name == "from")
        .expect("from param");
    assert_eq!(from.ty, SlType::Point);
    match &from.default_val.as_ref().expect("from default").kind {
        ExprKind::Typecast { space, .. } => assert_eq!(space, "shader"),
        other => panic!("expected Typecast, got {other:?}"),
    }
    assert!(matches!(ast.body.stmts[0], Stmt::Illuminate { .. }));
}

#[test]
fn test_control_flow() {
    let src = "\
surface test_cf()
{
    float x = 0.5;
    if (x > 0) {
        x = 1;
    } else {
        x = 0;
    }
    float i;
    for (i = 0; i < 10; i += 1) {
        x += 0.1;
    }
    while (x > 0) {
        x -= 0.1;
        if (x < 0.5)
            break;
    }
    Ci = color(x, x, x);
}
";
    let ast = parse_source(src).expect("parse control flow");
    assert_eq!(ast.body.stmts.len(), 6);
    assert!(matches!(ast.body.stmts[0], Stmt::VarDecl { .. }));
    assert!(matches!(
        ast.body.stmts[1],
        Stmt::If {
            else_body: Some(_),
            ..
        }
    ));
    assert!(matches!(ast.body.stmts[2], Stmt::VarDecl { .. }));
    assert!(matches!(ast.body.stmts[3], Stmt::For { .. }));
    assert!(matches!(ast.body.stmts[4], Stmt::While { .. }));
    assert!(matches!(ast.body.stmts[5], Stmt::Assign { .. }));
}

#[test]
fn test_user_function() {
    let src = "\
color my_blend(color a, b; float t)
{
    return mix(a, b, t);
}

surface test_func()
{
    color c = my_blend(Cs, color(1, 0, 0), 0.5);
    Ci = c;
}
";
    let ast = parse_source(src).expect("parse user function");
    assert_eq!(ast.functions.len(), 1);
    let f = &ast.functions[0];
    assert_eq!(f.name, "my_blend");
    assert_eq!(f.return_type, SlType::Color);
    assert_eq!(f.formals.len(), 3);
    assert_eq!(f.formals[0].name, "a");
    assert_eq!(f.formals[0].ty, SlType::Color);
    assert_eq!(f.formals[1].name, "b");
    assert_eq!(f.formals[1].ty, SlType::Color);
    assert_eq!(f.formals[2].name, "t");
    assert_eq!(f.formals[2].ty, SlType::Float);

    match &f.body.stmts[0] {
        Stmt::Return { value: Some(v), .. } => {
            assert!(matches!(&v.kind, ExprKind::Call { name, .. } if name == "mix"));
        }
        other => panic!("expected Return, got {other:?}"),
    }
}

#[test]
fn test_expressions() {
    let src = "\
surface test_expr()
{
    float a = 1 + 2 * 3;
    float b = (1 + 2) * 3;
    float c = a > 0 ? 1 : 0;
    float d = -a;
    float e = !0;
    Ci = Cs * Os;
}
";
    let ast = parse_source(src).expect("parse expressions");
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => match &init.kind {
            ExprKind::BinOp {
                op: BinOp::Add,
                right,
                ..
            } => {
                assert!(matches!(right.kind, ExprKind::BinOp { op: BinOp::Mul, .. }));
            }
            other => panic!("expected Add, got {other:?}"),
        },
        other => panic!("expected VarDecl, got {other:?}"),
    }

    match &ast.body.stmts[2] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => {
            assert!(matches!(init.kind, ExprKind::Ternary { .. }));
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }

    match &ast.body.stmts[3] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => {
            assert!(matches!(
                init.kind,
                ExprKind::UnaryOp {
                    op: UnaryOp::Neg,
                    ..
                }
            ));
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_illuminance() {
    let src = "\
surface test_illum()
{
    normal Nf = faceforward(normalize(N), I);
    color C = 0;
    illuminance(P, Nf, 1.5707963) {
        C += Cl * normalize(L) . Nf;
    }
    Ci = C;
}
";
    let ast = parse_source(src).expect("parse illuminance");
    match &ast.body.stmts[2] {
        Stmt::Illuminance {
            normal,
            angle,
            body,
            ..
        } => {
            assert!(normal.is_some());
            assert!(angle.is_some());
            assert_eq!(body.stmts.len(), 1);
        }
        other => panic!("expected Illuminance, got {other:?}"),
    }
}

#[test]
fn test_error_lexer_error_in_block() {
    let mut parser = Parser::new("surface foo() { @ }");
    let _ast = parser.parse();
    assert_ne!(parser.errors().len(), 0);
}

#[test]
fn test_error_missing_semicolon() {
    let mut parser = Parser::new("surface foo() { x = 1 y = 2; }");
    let _ast = parser.parse();
    assert_ne!(parser.errors().len(), 0);
}

#[test]
fn test_error_unexpected_paren() {
    let mut parser = Parser::new("surface foo() { ) }");
    let _ast = parser.parse();
    assert_ne!(parser.errors().len(), 0);
}

#[test]
fn test_error_extra_comma() {
    let mut parser = Parser::new("surface foo() { float x = color(1, , 3); }");
    let _ast = parser.parse();
    assert_ne!(parser.errors().len(), 0);
}

#[test]
fn test_error_truncated_input() {
    let mut parser = Parser::new("surface foo(");
    let _ast = parser.parse();
    assert_ne!(parser.errors().len(), 0);
}
