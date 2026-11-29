//! RenderMan variable declarations (`Declare` and inline token declarations).

use std::collections::HashMap;

use rhayes_core::{StorageClass, VarType};

/// Parsed RenderMan variable declaration (`[class] [type] ['[' n ']']`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeclSpec {
    /// Interpolation storage class.
    pub sclass: StorageClass,
    /// Element data type.
    pub var_type: VarType,
    /// Fixed array length (`1` for scalar variables).
    pub array_size: usize,
}

impl Default for DeclSpec {
    fn default() -> Self {
        Self {
            sclass: StorageClass::Uniform,
            var_type: VarType::Float,
            array_size: 1,
        }
    }
}

impl DeclSpec {
    /// Create a new declaration specification.
    pub const fn new(sclass: StorageClass, var_type: VarType, array_size: usize) -> Self {
        Self {
            sclass,
            var_type,
            array_size: if array_size == 0 { 1 } else { array_size },
        }
    }

    /// Parse a RenderMan declaration string such as `"vertex point"`, `"uniform float[3]"`, or `"float"`.
    pub fn parse(declaration: &str) -> Self {
        let mut sclass = StorageClass::Uniform;
        let mut var_type = VarType::Float;
        let mut array_size = 1usize;

        let tokens: Vec<&str> = declaration.split_whitespace().take(4).collect();
        if tokens.is_empty() {
            return Self::default();
        }

        let mut type_tok_idx = 0usize;
        if let Some(parsed_class) = parse_storage_class(tokens[0]) {
            sclass = parsed_class;
            type_tok_idx = 1;
        }

        if let Some(type_tok) = tokens.get(type_tok_idx) {
            if let Some((base, bracket)) = type_tok.split_once('[') {
                var_type = parse_var_type(base);
                if let Some(n) = parse_array_len(bracket) {
                    array_size = n;
                }
            } else {
                var_type = parse_var_type(type_tok);
            }
        }

        for tok in tokens.iter().skip(type_tok_idx + 1) {
            if let Some(rest) = tok.strip_prefix('[')
                && let Some(n) = parse_array_len(rest)
            {
                array_size = n;
            }
        }

        Self {
            sclass,
            var_type,
            array_size,
        }
    }

    /// Number of scalar components per logical element (e.g., 3 for `color` or `point`).
    #[inline]
    pub const fn component_count(self) -> usize {
        self.var_type.component_count()
    }

    /// Total scalar components per item (`component_count() * array_size`).
    #[inline]
    pub const fn total_components(self) -> usize {
        self.component_count() * self.array_size
    }

    /// Return `true` if this declaration is string-typed.
    #[inline]
    pub const fn is_string(self) -> bool {
        matches!(self.var_type, VarType::String)
    }

    /// Return `true` if this declaration is integer-typed.
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self.var_type, VarType::Integer)
    }
}

fn parse_storage_class(s: &str) -> Option<StorageClass> {
    match s {
        "constant" => Some(StorageClass::Constant),
        "uniform" => Some(StorageClass::Uniform),
        "varying" => Some(StorageClass::Varying),
        "vertex" => Some(StorageClass::Vertex),
        _ => None,
    }
}

fn parse_var_type(s: &str) -> VarType {
    match s {
        "integer" => VarType::Integer,
        "string" => VarType::String,
        "color" => VarType::Color,
        "point" => VarType::Point,
        "vector" => VarType::Vector,
        "normal" => VarType::Normal,
        "hpoint" => VarType::Hpoint,
        "matrix" => VarType::Matrix,
        _ => VarType::Float,
    }
}

fn parse_array_len(bracket_rest: &str) -> Option<usize> {
    let digits = bracket_rest.split(']').next()?.trim();
    digits.parse::<usize>().ok().filter(|&n| n >= 1)
}

/// Built-in RenderMan parameter names from the standard declaration table and RIB writer.
const BUILTIN_DECLS: &[(&str, StorageClass, VarType, usize)] = &[
    ("P", StorageClass::Vertex, VarType::Point, 1),
    ("Pz", StorageClass::Vertex, VarType::Float, 1),
    ("Pw", StorageClass::Vertex, VarType::Hpoint, 1),
    ("N", StorageClass::Varying, VarType::Normal, 1),
    ("Np", StorageClass::Uniform, VarType::Normal, 1),
    ("Cs", StorageClass::Varying, VarType::Color, 1),
    ("Os", StorageClass::Varying, VarType::Color, 1),
    ("s", StorageClass::Varying, VarType::Float, 1),
    ("t", StorageClass::Varying, VarType::Float, 1),
    ("st", StorageClass::Varying, VarType::Float, 2),
    ("intensity", StorageClass::Uniform, VarType::Float, 1),
    ("lightcolor", StorageClass::Uniform, VarType::Color, 1),
    ("from", StorageClass::Uniform, VarType::Point, 1),
    ("to", StorageClass::Uniform, VarType::Point, 1),
    ("Ka", StorageClass::Uniform, VarType::Float, 1),
    ("Kd", StorageClass::Uniform, VarType::Float, 1),
    ("Ks", StorageClass::Uniform, VarType::Float, 1),
    ("roughness", StorageClass::Uniform, VarType::Float, 1),
    ("specularcolor", StorageClass::Uniform, VarType::Color, 1),
    ("texturename", StorageClass::Uniform, VarType::String, 1),
    ("mapname", StorageClass::Uniform, VarType::String, 1),
    ("filename", StorageClass::Uniform, VarType::String, 1),
    ("coneangle", StorageClass::Uniform, VarType::Float, 1),
    ("conedeltaangle", StorageClass::Uniform, VarType::Float, 1),
    ("beamdistribution", StorageClass::Uniform, VarType::Float, 1),
    ("fov", StorageClass::Uniform, VarType::Float, 1),
    ("background", StorageClass::Uniform, VarType::Color, 1),
    ("mindistance", StorageClass::Uniform, VarType::Float, 1),
    ("maxdistance", StorageClass::Uniform, VarType::Float, 1),
    ("distance", StorageClass::Uniform, VarType::Float, 1),
];

/// Table mapping parameter names to [`DeclSpec`] entries.
#[derive(Debug, Clone)]
pub struct DeclTable {
    entries: HashMap<String, DeclSpec>,
}

impl Default for DeclTable {
    fn default() -> Self {
        Self::with_standard_decls()
    }
}

impl DeclTable {
    /// Create an empty declaration table without built-in declarations.
    pub fn empty() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Create a declaration table pre-populated with standard RenderMan declarations.
    pub fn with_standard_decls() -> Self {
        let mut entries = HashMap::with_capacity(BUILTIN_DECLS.len());
        for &(name, sclass, var_type, array_size) in BUILTIN_DECLS {
            entries.insert(name.to_owned(), DeclSpec::new(sclass, var_type, array_size));
        }
        Self { entries }
    }

    /// Register or update a declaration from a RenderMan declaration string.
    pub fn declare(&mut self, name: &str, declaration: &str) -> DeclSpec {
        let spec = DeclSpec::parse(declaration);
        self.entries.insert(name.to_owned(), spec);
        spec
    }

    /// Look up a declaration by bare parameter name.
    pub fn lookup(&self, name: &str) -> Option<&DeclSpec> {
        self.entries.get(name)
    }

    /// Return `true` if `name` is one of the pre-declared standard RenderMan tokens.
    pub fn is_builtin(name: &str) -> bool {
        BUILTIN_DECLS.iter().any(|&(b, _, _, _)| b == name)
    }
}

/// Split an inline RIB token such as `"uniform float fov"` into `("fov", Some("uniform float"))`.
///
/// Plain tokens without whitespace return `(raw.trim(), None)`.
pub fn split_inline_token(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim();
    match trimmed.rfind(char::is_whitespace) {
        Some(idx) => {
            let bare = trimmed[idx..].trim_start();
            let decl = trimmed[..idx].trim_end();
            if decl.is_empty() {
                (bare, None)
            } else {
                (bare, Some(decl))
            }
        }
        None => (trimmed, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_decl_specs() {
        assert_eq!(
            DeclSpec::parse("float"),
            DeclSpec::new(StorageClass::Uniform, VarType::Float, 1)
        );
        assert_eq!(
            DeclSpec::parse("vertex point"),
            DeclSpec::new(StorageClass::Vertex, VarType::Point, 1)
        );
        assert_eq!(
            DeclSpec::parse("varying float[2]"),
            DeclSpec::new(StorageClass::Varying, VarType::Float, 2)
        );
        assert_eq!(
            DeclSpec::parse("constant integer [4]"),
            DeclSpec::new(StorageClass::Constant, VarType::Integer, 4)
        );
        assert_eq!(
            DeclSpec::parse("uniform color"),
            DeclSpec::new(StorageClass::Uniform, VarType::Color, 1)
        );
    }

    #[test]
    fn splits_inline_tokens() {
        assert_eq!(split_inline_token("fov"), ("fov", None));
        assert_eq!(
            split_inline_token("uniform float fov"),
            ("fov", Some("uniform float"))
        );
        assert_eq!(
            split_inline_token("float sphere"),
            ("sphere", Some("float"))
        );
        assert_eq!(
            split_inline_token("vertex point P"),
            ("P", Some("vertex point"))
        );
    }
}
