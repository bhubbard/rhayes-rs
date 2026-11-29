//! Port of `tests/test_sl_sema.c`.

use rhayes_sl::ast::{ShaderNode, SlType, Stmt};
use rhayes_sl::parse::parse_source;
use rhayes_sl::sema;

fn parse_and_analyze(src: &str) -> Result<ShaderNode, Vec<String>> {
    let mut ast = parse_source(src)?;
    sema::analyze(&mut ast)?;
    Ok(ast)
}

#[test]
fn test_type_resolution() {
    let ast = parse_and_analyze("surface test() { float x = 1.0; }").unwrap();
    assert!(matches!(
        ast.body.stmts[0],
        Stmt::VarDecl {
            resolved_type: SlType::Float,
            ..
        }
    ));

    let ast = parse_and_analyze("surface test() { Ci = Cs; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::Assign { target, value, .. } => {
            assert_eq!(target.resolved_type, SlType::Color);
            assert_eq!(value.resolved_type, SlType::Color);
        }
        other => panic!("expected Assign, got {other:?}"),
    }

    let ast =
        parse_and_analyze("surface test(float Ka = 1; color spec = 1) { float x = Ka; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Float),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    let ast = parse_and_analyze("surface test() { vector V = I; }").unwrap();
    assert!(matches!(
        ast.body.stmts[0],
        Stmt::VarDecl {
            resolved_type: SlType::Vector,
            ..
        }
    ));
}

#[test]
fn test_binops() {
    let cases = [
        ("surface test() { float x = 1.0 + 2.0; }", SlType::Float),
        ("surface test() { color c = Cs * Cs; }", SlType::Color),
        ("surface test() { color c = 0.5 * Cs; }", SlType::Color),
        ("surface test() { color c = Cs * 0.5; }", SlType::Color),
        ("surface test() { float d = N . I; }", SlType::Float),
        ("surface test() { vector c = I ^ I; }", SlType::Vector),
        ("surface test() { float b = 1.0 < 2.0; }", SlType::Float),
        ("surface test() { float b = 1.0 && 0.0; }", SlType::Float),
        ("surface test() { vector v = P - E; }", SlType::Vector),
    ];

    for (src, expected) in cases {
        let ast = parse_and_analyze(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
        match &ast.body.stmts[0] {
            Stmt::VarDecl {
                init: Some(init), ..
            } => assert_eq!(init.resolved_type, expected, "{src}"),
            other => panic!("expected VarDecl, got {other:?}"),
        }
    }
}

#[test]
fn test_unops() {
    parse_and_analyze("surface test() { float x = -1.0; }").unwrap();

    let ast = parse_and_analyze("surface test() { vector v = -I; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Vector),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    let ast = parse_and_analyze("surface test() { float b = !1.0; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Float),
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_ternary() {
    let ast = parse_and_analyze("surface test() { float x = 1.0 > 0.0 ? 1.0 : 0.0; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Float),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    let ast = parse_and_analyze("surface test() { color c = 1.0 > 0.0 ? 1.0 : Cs; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Color),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    let ast = parse_and_analyze("surface test() { color c = 1.0 > 0.0 ? Cs : Os; }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Color),
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_type_constructors() {
    let ast = parse_and_analyze("surface test() { color c = color(1,0,0); }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Color),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    parse_and_analyze("surface test() { color c = color(0.5); }").unwrap();

    let ast = parse_and_analyze("surface test() { point p = point(1,2,3); }").unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Point),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    parse_and_analyze("surface test() { vector v = vector(0,1,0); }").unwrap();
    assert!(parse_and_analyze("surface test() { color c = color(1,2); }").is_err());
}

#[test]
fn test_builtin_functions() {
    let ok_cases = [
        "surface test() { float x = sqrt(2.0); }",
        "surface test() { float x = pow(2.0, 3.0); }",
        "surface test() { float x = clamp(0.5, 0.0, 1.0); }",
        "surface test() { float x = smoothstep(0.0, 1.0, 0.5); }",
        "surface test() { normal Nf = normalize(N); }",
        "surface test() { vector v = normalize(I); }",
        "surface test() { normal Nf = faceforward(N, I); }",
        "surface test() { float d = dot(I, N); }",
        "surface test() { color c = ambient(); }",
        "surface test() { color c = diffuse(N); }",
        "surface test() { color c = specular(N, -normalize(I), 0.1); }",
        "surface test() { float l = length(I); }",
        "surface test() { float d = distance(P, E); }",
        "surface test() { color c = mix(Cs, Os, 0.5); }",
        "surface test() { float n = noise(s); }",
        "surface test() { float n = noise(P); }",
        r#"surface test() { color c = texture("foo.tex", s, t); }"#,
        r#"surface test() { color c = texture("foo.tex", s, t, "blur", 0.05); }"#,
        r#"surface test() { color c = texture("foo.tex", s, t, "width", 2.0, "blur", 0.01); }"#,
        r#"surface test() { float s0=s, t0=t; color c = texture("foo.tex", s0, t0, s0, t0, s0, t0, s0, t0); }"#,
    ];

    for src in ok_cases {
        parse_and_analyze(src).unwrap_or_else(|e| panic!("{src}: {e:?}"));
    }

    assert!(parse_and_analyze("surface test() { float x = bogus(1.0); }").is_err());
}

#[test]
fn test_user_functions() {
    let ast = parse_and_analyze(
        "float square(float x) { return x * x; }\n\
         surface test() { float y = square(3.0); }",
    )
    .unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Float),
        other => panic!("expected VarDecl, got {other:?}"),
    }

    assert!(
        parse_and_analyze(
            "float square(float x) { return x * x; }\n\
             surface test() { float y = square(1.0, 2.0); }"
        )
        .is_err()
    );

    let ast = parse_and_analyze(
        "color tint(color base; float amt) { return base * amt; }\n\
         surface test() { color c = tint(Cs, 0.5); }",
    )
    .unwrap();
    match &ast.body.stmts[0] {
        Stmt::VarDecl {
            init: Some(init), ..
        } => assert_eq!(init.resolved_type, SlType::Color),
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_assignment_and_readwrite() {
    parse_and_analyze("surface test() { Ci = Cs; }").unwrap();
    parse_and_analyze("surface test() { Ci = 1.0; }").unwrap();
    assert!(parse_and_analyze(r#"surface test() { float x = 1.0; x = "hello"; }"#).is_err());

    assert!(parse_and_analyze("surface test() { Ng = N; }").is_err());
    assert!(parse_and_analyze("surface test() { u = 0.5; }").is_err());
    parse_and_analyze("surface test() { P = P; }").unwrap();
    assert!(parse_and_analyze("surface test() { I = I; }").is_err());
}

#[test]
fn test_compound_assign_and_scoping() {
    parse_and_analyze("surface test() { float x = 1.0; x += 2.0; }").unwrap();
    parse_and_analyze("surface test() { Ci *= 0.5; }").unwrap();

    parse_and_analyze(
        "surface test() {\n\
         float x = 1.0;\n\
         { color x = Cs; Ci = x; }\n\
         }",
    )
    .unwrap();

    assert!(
        parse_and_analyze(
            "surface test() {\n\
             { float inner = 1.0; }\n\
             float x = inner;\n\
             }"
        )
        .is_err()
    );

    assert!(
        parse_and_analyze(
            "surface test() {\n\
             float x = 1.0;\n\
             float x = 2.0;\n\
             }"
        )
        .is_err()
    );
}

#[test]
fn test_construct_validation() {
    parse_and_analyze("surface test() { illuminance(P, N, 1.57) { Ci += Cl; } }").unwrap();
    assert!(parse_and_analyze("light test() { illuminance(P, N, 1.57) { Cl = 1; } }").is_err());
    parse_and_analyze("light test(point from = point(0,0,0)) { illuminate(from) { Cl = 1; } }")
        .unwrap();
    assert!(parse_and_analyze("surface test() { illuminate(P) { Ci = 1; } }").is_err());
    parse_and_analyze("light test() { solar() { Cl = 1; } }").unwrap();
    assert!(parse_and_analyze("surface test() { solar() { Ci = 1; } }").is_err());
}

#[test]
fn test_control_flow_and_undeclared() {
    parse_and_analyze("surface test() { float i = 0; while (i < 10) { break; i += 1; } }").unwrap();
    parse_and_analyze("surface test() { float i = 0; while (i < 10) { continue; } }").unwrap();
    assert!(parse_and_analyze("surface test() { break; }").is_err());
    assert!(parse_and_analyze("surface test() { continue; }").is_err());

    parse_and_analyze(
        "float square(float x) { return x * x; }\n\
         surface test() { float y = square(2.0); }",
    )
    .unwrap();
    assert!(
        parse_and_analyze(
            "float bad() { return \"hello\"; }\n\
             surface test() { float y = bad(); }"
        )
        .is_err()
    );

    parse_and_analyze(
        "surface test() {\n\
         float sum = 0;\n\
         for (float i = 0; i < 10; i += 1) { sum += i; }\n\
         }",
    )
    .unwrap();

    assert!(parse_and_analyze("surface test() { float x = bogus_var; }").is_err());
}

#[test]
fn test_full_shaders_and_light_globals() {
    parse_and_analyze(
        "surface matte(float Ka = 1; float Kd = 1) {\n\
         normal Nf = faceforward(normalize(N), I);\n\
         Oi = Os;\n\
         Ci = Os * Cs * (Ka * ambient() + Kd * diffuse(Nf));\n\
         }",
    )
    .unwrap();

    parse_and_analyze(
        "surface plastic(float Ka = 1; float Kd = 0.5; float Ks = 0.5;\n\
         float roughness = 0.1; color specularcolor = 1) {\n\
         normal Nf = faceforward(normalize(N), I);\n\
         Oi = Os;\n\
         Ci = Os * (Cs * (Ka * ambient() + Kd * diffuse(Nf))\n\
         + specularcolor * Ks * specular(Nf, -normalize(I), roughness));\n\
         }",
    )
    .unwrap();

    parse_and_analyze(
        "light pointlight(float intensity = 1; color lightcolor = 1; point from = point(0,0,0)) {\n\
         illuminate(from) { Cl = intensity * lightcolor; }\n\
         }",
    )
    .unwrap();

    parse_and_analyze(
        "displacement bumpy(float Km = 1) {\n\
         float mag = Km * noise(s * 10);\n\
         P = P + mag * normalize(N);\n\
         N = calculatenormal(P);\n\
         }",
    )
    .unwrap();

    parse_and_analyze(
        "light test(point from = point(0,0,0)) { illuminate(from) { L = L; Cl = 1; } }",
    )
    .unwrap();
    assert!(parse_and_analyze("surface test() { illuminance(P, N, 1.57) { L = I; } }").is_err());

    parse_and_analyze("surface test() { if (s > 0.5) { Ci = Cs; } else { Ci = Os; } }").unwrap();
}
