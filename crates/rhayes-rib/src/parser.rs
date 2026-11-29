//! RIB parser dispatching RenderMan Interface directives to [`RiCallbacks`].

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use rhayes_core::{Color, Mat4, Vec3};

use crate::callbacks::RiCallbacks;
use crate::declare::{DeclSpec, DeclTable, split_inline_token};
use crate::error::{Result, RibError};
use crate::lexer::{Lexer, Token};
use crate::param::{Param, ParamListExt, ParamValue};

/// Default maximum `ReadArchive` nesting depth (matches C `MAX_READARCHIVE_DEPTH`).
pub const DEFAULT_MAX_ARCHIVE_DEPTH: usize = 16;

/// Streaming RenderMan Interface Bytestream (RIB) parser.
#[derive(Debug, Clone)]
pub struct RibParser {
    expand_archives: bool,
    max_archive_depth: usize,
    search_paths: Vec<PathBuf>,
    decls: DeclTable,
}

impl Default for RibParser {
    fn default() -> Self {
        Self::new()
    }
}

impl RibParser {
    /// Create a new RIB parser with standard RenderMan declarations pre-installed.
    pub fn new() -> Self {
        Self {
            expand_archives: false,
            max_archive_depth: DEFAULT_MAX_ARCHIVE_DEPTH,
            search_paths: Vec::new(),
            decls: DeclTable::with_standard_decls(),
        }
    }

    /// Configure whether `ReadArchive` directives are expanded inline or passed to [`RiCallbacks::read_archive`].
    pub fn set_expand_archives(&mut self, expand: bool) {
        self.expand_archives = expand;
    }

    /// Enable inline expansion of `ReadArchive` directives in builder style.
    pub fn with_expanded_archives(mut self) -> Self {
        self.expand_archives = true;
        self
    }

    /// Set maximum nesting depth for expanded `ReadArchive` directives.
    pub fn set_max_archive_depth(&mut self, depth: usize) {
        self.max_archive_depth = depth;
    }

    /// Add a directory to search when resolving relative `ReadArchive` paths.
    pub fn add_search_path(&mut self, path: impl AsRef<Path>) {
        self.search_paths.push(path.as_ref().to_path_buf());
    }

    /// Parse a RIB file on disk and invoke `callbacks` for each directive.
    pub fn parse_file(
        &mut self,
        path: impl AsRef<Path>,
        callbacks: &mut (impl RiCallbacks + ?Sized),
    ) -> Result<()> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| RibError::io(e, None, Some(path.to_path_buf())))?;
        let current_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));

        self.decls = DeclTable::with_standard_decls();
        self.parse_top_level(file, current_dir, callbacks)
    }

    /// Parse RIB data from an arbitrary [`Read`] stream and invoke `callbacks`.
    pub fn parse_reader<R: Read>(
        &mut self,
        reader: R,
        callbacks: &mut (impl RiCallbacks + ?Sized),
    ) -> Result<()> {
        self.decls = DeclTable::with_standard_decls();
        self.parse_top_level(reader, Path::new("."), callbacks)
    }

    /// Parse an in-memory RIB string and invoke `callbacks`.
    pub fn parse_str(
        &mut self,
        input: &str,
        callbacks: &mut (impl RiCallbacks + ?Sized),
    ) -> Result<()> {
        self.parse_reader(input.as_bytes(), callbacks)
    }

    fn parse_top_level<R: Read>(
        &mut self,
        reader: R,
        current_dir: &Path,
        callbacks: &mut (impl RiCallbacks + ?Sized),
    ) -> Result<()> {
        callbacks.begin(None);
        let mut session = ParseSession {
            parser: self,
            lexer: Lexer::new(reader),
            current: Token::Eof,
            current_dir: current_dir.to_path_buf(),
            depth: 0,
        };
        let res = session.run(callbacks);
        callbacks.end();
        res
    }

    fn resolve_archive_path(&self, current_dir: &Path, filename: &str) -> Option<PathBuf> {
        let candidate = Path::new(filename);
        if candidate.is_absolute() {
            return candidate.exists().then(|| candidate.to_path_buf());
        }
        let rel = current_dir.join(candidate);
        if rel.exists() {
            return Some(rel);
        }
        for dir in &self.search_paths {
            let searched = dir.join(candidate);
            if searched.exists() {
                return Some(searched);
            }
        }
        None
    }
}

struct ParseSession<'a, R: Read> {
    parser: &'a mut RibParser,
    lexer: Lexer<R>,
    current: Token,
    current_dir: PathBuf,
    depth: usize,
}

impl<R: Read> ParseSession<'_, R> {
    fn run(&mut self, callbacks: &mut (impl RiCallbacks + ?Sized)) -> Result<()> {
        self.advance()?;
        while !matches!(self.current, Token::Eof) {
            self.parse_command(callbacks)?;
        }
        Ok(())
    }

    #[inline]
    fn line(&self) -> usize {
        self.lexer.line()
    }

    fn advance(&mut self) -> Result<Token> {
        let next = self.lexer.next_token()?;
        Ok(std::mem::replace(&mut self.current, next))
    }

    fn expect_number(&mut self) -> Result<f64> {
        match &self.current {
            Token::Number(n) => {
                let val = *n;
                self.advance()?;
                Ok(val)
            }
            _ => Err(RibError::syntax(self.line(), "expected number")),
        }
    }

    fn expect_string(&mut self) -> Result<String> {
        match &self.current {
            Token::String(_) => {
                let Token::String(s) = self.advance()? else {
                    unreachable!("checked String variant");
                };
                Ok(s)
            }
            _ => Err(RibError::syntax(self.line(), "expected string")),
        }
    }

    fn expect_string_or_int(&mut self) -> Result<String> {
        match &self.current {
            Token::String(_) => self.expect_string(),
            Token::Number(n) => {
                let val = *n as i32;
                self.advance()?;
                Ok(val.to_string())
            }
            _ => Err(RibError::syntax(self.line(), "expected string or handle")),
        }
    }

    fn read_float_array(&mut self) -> Result<Vec<f32>> {
        if !matches!(self.current, Token::LBracket) {
            return Err(RibError::syntax(self.line(), "expected '['"));
        }
        self.advance()?;

        let mut values = Vec::new();
        while let Token::Number(n) = self.current {
            values.push(n as f32);
            self.advance()?;
        }

        if !matches!(self.current, Token::RBracket) {
            return Err(RibError::syntax(self.line(), "expected ']'"));
        }
        self.advance()?;
        Ok(values)
    }

    fn read_color(&mut self, directive: &str) -> Result<Color> {
        if matches!(self.current, Token::LBracket) {
            let vals = self.read_float_array()?;
            if vals.len() < 3 {
                return Err(RibError::syntax(
                    self.line(),
                    format!("{directive} requires at least 3 values"),
                ));
            }
            Ok(Color::new(vals[0], vals[1], vals[2]))
        } else {
            let r = self.expect_number()? as f32;
            let g = self.expect_number()? as f32;
            let b = self.expect_number()? as f32;
            Ok(Color::new(r, g, b))
        }
    }

    fn read_matrix(&mut self, directive: &str) -> Result<Mat4> {
        let vals = if matches!(self.current, Token::LBracket) {
            let v = self.read_float_array()?;
            if v.len() != 16 {
                return Err(RibError::syntax(
                    self.line(),
                    format!("{directive} requires 16 values"),
                ));
            }
            v
        } else {
            let mut v = Vec::with_capacity(16);
            for _ in 0..16 {
                v.push(self.expect_number()? as f32);
            }
            v
        };
        Ok(Mat4::from_rows([
            [vals[0], vals[1], vals[2], vals[3]],
            [vals[4], vals[5], vals[6], vals[7]],
            [vals[8], vals[9], vals[10], vals[11]],
            [vals[12], vals[13], vals[14], vals[15]],
        ]))
    }

    fn parse_params(&mut self, callbacks: &mut (impl RiCallbacks + ?Sized)) -> Result<Vec<Param>> {
        let mut params = Vec::new();
        while matches!(self.current, Token::String(_)) {
            let raw_token = self.expect_string()?;
            let (bare, inline_decl) = split_inline_token(&raw_token);
            let bare_owned = bare.to_owned();

            if let Some(decl_str) = inline_decl {
                self.parser.decls.declare(&bare_owned, decl_str);
                callbacks.declare(&bare_owned, decl_str);
            }

            let decl = self.parser.decls.lookup(&bare_owned).copied();
            let value = self.parse_param_value(decl)?;
            params.push(Param::new(bare_owned, value));
        }
        Ok(params)
    }

    fn parse_param_value(&mut self, decl: Option<DeclSpec>) -> Result<ParamValue> {
        let is_int = decl.is_some_and(DeclSpec::is_integer);
        let is_str = decl.is_some_and(DeclSpec::is_string);

        match &self.current {
            Token::Number(n) => {
                let v = *n;
                self.advance()?;
                if is_int {
                    Ok(ParamValue::Ints(vec![v as i32]))
                } else {
                    Ok(ParamValue::Floats(vec![v as f32]))
                }
            }
            Token::String(_) => {
                let s = self.expect_string()?;
                Ok(ParamValue::Strings(vec![s]))
            }
            Token::LBracket => {
                self.advance()?;
                match &self.current {
                    Token::String(_) => {
                        let mut strs = Vec::new();
                        while matches!(self.current, Token::String(_)) {
                            strs.push(self.expect_string()?);
                        }
                        if !matches!(self.current, Token::RBracket) {
                            return Err(RibError::syntax(
                                self.line(),
                                "expected ']' in string array",
                            ));
                        }
                        self.advance()?;
                        Ok(ParamValue::Strings(strs))
                    }
                    Token::Number(_) => {
                        let mut nums = Vec::new();
                        while let Token::Number(n) = self.current {
                            nums.push(n);
                            self.advance()?;
                        }
                        if !matches!(self.current, Token::RBracket) {
                            return Err(RibError::syntax(
                                self.line(),
                                "expected ']' in numeric array",
                            ));
                        }
                        self.advance()?;
                        if is_int {
                            Ok(ParamValue::Ints(
                                nums.into_iter().map(|n| n as i32).collect(),
                            ))
                        } else {
                            Ok(ParamValue::Floats(
                                nums.into_iter().map(|n| n as f32).collect(),
                            ))
                        }
                    }
                    Token::RBracket => {
                        self.advance()?;
                        if is_str {
                            Ok(ParamValue::Strings(Vec::new()))
                        } else if is_int {
                            Ok(ParamValue::Ints(Vec::new()))
                        } else {
                            Ok(ParamValue::Floats(Vec::new()))
                        }
                    }
                    _ => Err(RibError::syntax(
                        self.line(),
                        "expected number, string, or ']' in parameter array",
                    )),
                }
            }
            _ => Err(RibError::syntax(
                self.line(),
                "expected parameter value after token",
            )),
        }
    }

    fn parse_command(&mut self, callbacks: &mut (impl RiCallbacks + ?Sized)) -> Result<()> {
        let Token::Command(cmd) = self.advance()? else {
            return Err(RibError::syntax(self.line(), "expected RIB command"));
        };

        if cmd == "version" || cmd.starts_with("##") {
            self.lexer.skip_to_eol()?;
            // Wait: if we already consumed a token after `version` during lookahead, `self.current`
            // was overwritten by `advance()` above, meaning `self.current` is the *next* token or
            // wait: `advance()` replaced `self.current` with `next_token()`!
            // Let's handle `version` carefully: `self.current` IS ALREADY the token after `version`!
            // Look! If `version 3.03\nFormat ...` was lexed:
            // - `self.current` held `Command("version")`.
            // - `advance()` read `Number(3.03)` into `self.current`!
            // So skipping to EOL would skip `Format` if `3.03` was the last token on the line!
            // Instead, if `self.current` is `Number(_)` on `version`, consume it; for `##` skip to EOL.
            if cmd == "version" {
                if matches!(self.current, Token::Number(_)) {
                    self.advance()?;
                }
            } else {
                self.lexer.skip_to_eol()?;
                self.advance()?;
            }
            return Ok(());
        }

        match cmd.as_str() {
            "FrameBegin" => {
                let frame = self.expect_number()? as i32;
                callbacks.frame_begin(frame);
            }
            "FrameEnd" => callbacks.frame_end(),
            "Declare" => {
                let name = self.expect_string()?;
                let declaration = self.expect_string()?;
                self.parser.decls.declare(&name, &declaration);
                callbacks.declare(&name, &declaration);
            }
            "Format" => {
                let xres = self.expect_number()? as i32;
                let yres = self.expect_number()? as i32;
                let aspect = self.expect_number()? as f32;
                callbacks.format(xres, yres, aspect);
            }
            "Display" => {
                let name = self.expect_string()?;
                let display_type = self.expect_string()?;
                let mode = self.expect_string()?;
                callbacks.display(&name, &display_type, &mode);
            }
            "Projection" => {
                let name = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.projection(&name, &params);
            }
            "PixelSamples" => {
                let xs = self.expect_number()? as f32;
                let ys = self.expect_number()? as f32;
                callbacks.pixel_samples(xs, ys);
            }
            "PixelFilter" => {
                let name = self.expect_string()?;
                let xw = self.expect_number()? as f32;
                let yw = self.expect_number()? as f32;
                callbacks.pixel_filter(&name, xw, yw);
            }
            "DepthOfField" => {
                let fstop = self.expect_number()? as f32;
                let focal = self.expect_number()? as f32;
                let dist = self.expect_number()? as f32;
                callbacks.depth_of_field(fstop, focal, dist);
            }
            "Shutter" => {
                let open = self.expect_number()? as f32;
                let close = self.expect_number()? as f32;
                callbacks.shutter(open, close);
            }
            "Clipping" => {
                let near_clip = self.expect_number()? as f32;
                let far_clip = self.expect_number()? as f32;
                callbacks.clipping(near_clip, far_clip);
            }
            "ShadingRate" => {
                let size = self.expect_number()? as f32;
                callbacks.shading_rate(size);
            }
            "Option" => {
                let name = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.option(&name, &params);
            }
            "Hider" => {
                let hider_type = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.hider(&hider_type, &params);
            }
            "AttributeBegin" => callbacks.attribute_begin(),
            "AttributeEnd" => callbacks.attribute_end(),
            "TransformBegin" => callbacks.transform_begin(),
            "TransformEnd" => callbacks.transform_end(),
            "MotionBegin" => {
                let times = self.read_float_array()?;
                if times.len() < 2 {
                    return Err(RibError::syntax(
                        self.line(),
                        "MotionBegin requires at least 2 time values",
                    ));
                }
                callbacks.motion_begin(&times);
            }
            "MotionEnd" => callbacks.motion_end(),
            "Identity" => callbacks.identity(),
            "Transform" => {
                let m = self.read_matrix("Transform")?;
                callbacks.transform(&m);
            }
            "ConcatTransform" => {
                let m = self.read_matrix("ConcatTransform")?;
                callbacks.concat_transform(&m);
            }
            "Translate" => {
                let dx = self.expect_number()? as f32;
                let dy = self.expect_number()? as f32;
                let dz = self.expect_number()? as f32;
                callbacks.translate(dx, dy, dz);
            }
            "Rotate" => {
                let angle = self.expect_number()? as f32;
                let dx = self.expect_number()? as f32;
                let dy = self.expect_number()? as f32;
                let dz = self.expect_number()? as f32;
                callbacks.rotate(angle, dx, dy, dz);
            }
            "Scale" => {
                let sx = self.expect_number()? as f32;
                let sy = self.expect_number()? as f32;
                let sz = self.expect_number()? as f32;
                callbacks.scale(sx, sy, sz);
            }
            "CoordinateSystem" => {
                let name = self.expect_string()?;
                callbacks.coordinate_system(&name);
            }
            "Basis" => {
                let ubasis = self.expect_string()?;
                let ustep = self.expect_number()? as i32;
                let vbasis = self.expect_string()?;
                let vstep = self.expect_number()? as i32;
                callbacks.basis(&ubasis, ustep, &vbasis, vstep);
            }
            "Color" => {
                let c = self.read_color("Color")?;
                callbacks.color(c);
            }
            "Opacity" => {
                let o = self.read_color("Opacity")?;
                callbacks.opacity(o);
            }
            "Surface" => {
                let name = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.surface(&name, &params);
            }
            "Atmosphere" => {
                let name = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.atmosphere(&name, &params);
            }
            "Orientation" => {
                let orientation = self.expect_string()?;
                callbacks.orientation(&orientation);
            }
            "ReverseOrientation" => callbacks.reverse_orientation(),
            "Sides" => {
                let nsides = self.expect_number()? as i32;
                callbacks.sides(nsides);
            }
            "Matte" => {
                let n = self.expect_number()?;
                callbacks.matte(n != 0.0);
            }
            "Attribute" => {
                let name = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.attribute(&name, &params);
            }
            "WorldBegin" => callbacks.world_begin(),
            "WorldEnd" => callbacks.world_end(),
            "Sphere" => {
                let radius = self.expect_number()? as f32;
                let zmin = self.expect_number()? as f32;
                let zmax = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.sphere(radius, zmin, zmax, tmax, &params);
            }
            "Cylinder" => {
                let radius = self.expect_number()? as f32;
                let zmin = self.expect_number()? as f32;
                let zmax = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.cylinder(radius, zmin, zmax, tmax, &params);
            }
            "Cone" => {
                let height = self.expect_number()? as f32;
                let radius = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.cone(height, radius, tmax, &params);
            }
            "Disk" => {
                let height = self.expect_number()? as f32;
                let radius = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.disk(height, radius, tmax, &params);
            }
            "Torus" => {
                let major_rad = self.expect_number()? as f32;
                let minor_rad = self.expect_number()? as f32;
                let phi_min = self.expect_number()? as f32;
                let phi_max = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.torus(major_rad, minor_rad, phi_min, phi_max, tmax, &params);
            }
            "Paraboloid" => {
                let rmax = self.expect_number()? as f32;
                let zmin = self.expect_number()? as f32;
                let zmax = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.paraboloid(rmax, zmin, zmax, tmax, &params);
            }
            "Hyperboloid" => {
                let x1 = self.expect_number()? as f32;
                let y1 = self.expect_number()? as f32;
                let z1 = self.expect_number()? as f32;
                let x2 = self.expect_number()? as f32;
                let y2 = self.expect_number()? as f32;
                let z2 = self.expect_number()? as f32;
                let tmax = self.expect_number()? as f32;
                let params = self.parse_params(callbacks)?;
                callbacks.hyperboloid(Vec3::new(x1, y1, z1), Vec3::new(x2, y2, z2), tmax, &params);
            }
            "Polygon" => {
                let params = self.parse_params(callbacks)?;
                let nvertices = if let Some(p) = params.floats("P") {
                    p.len() / 3
                } else if let Some(pw) = params.floats("Pw") {
                    pw.len() / 4
                } else {
                    0
                };
                callbacks.polygon(nvertices, &params);
            }
            "Patch" => {
                let patch_type = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.patch(&patch_type, &params);
            }
            "Geometry" => {
                let geom_type = self.expect_string()?;
                let params = self.parse_params(callbacks)?;
                callbacks.geometry(&geom_type, &params);
            }
            "LightSource" => {
                let name = self.expect_string()?;
                // Optional integer sequence handle (e.g., `LightSource "pointlight" 1 "from" [...]`).
                if matches!(self.current, Token::Number(_)) {
                    self.advance()?;
                }
                let params = self.parse_params(callbacks)?;
                callbacks.light_source(&name, &params);
            }
            "Illuminate" => {
                let light = self.expect_string_or_int()?;
                let onoff = self.expect_number()?;
                callbacks.illuminate(&light, onoff != 0.0);
            }
            "ObjectBegin" => {
                if matches!(self.current, Token::Number(_) | Token::String(_)) {
                    self.advance()?;
                }
                callbacks.object_begin();
            }
            "ObjectEnd" => callbacks.object_end(),
            "ObjectInstance" => {
                let handle = self.expect_number()? as i32;
                callbacks.object_instance(handle);
            }
            "ReadArchive" => self.handle_read_archive(callbacks)?,
            other => {
                log::warn!(
                    "Unknown RIB command: {other} (skipping) at line {}",
                    self.line()
                );
            }
        }
        Ok(())
    }

    fn handle_read_archive(&mut self, callbacks: &mut (impl RiCallbacks + ?Sized)) -> Result<()> {
        let filename = self.expect_string()?;

        if !self.parser.expand_archives {
            callbacks.read_archive(&filename);
            return Ok(());
        }

        if self.depth >= self.parser.max_archive_depth {
            return Err(RibError::ArchiveDepthExceeded {
                line: self.line(),
                max_depth: self.parser.max_archive_depth,
            });
        }

        let Some(resolved) = self
            .parser
            .resolve_archive_path(&self.current_dir, &filename)
        else {
            log::warn!(
                "ReadArchive cannot open \"{filename}\" from \"{}\" (skipping)",
                self.current_dir.display()
            );
            return Ok(());
        };

        let file = match File::open(&resolved) {
            Ok(f) => f,
            Err(err) => {
                log::warn!(
                    "ReadArchive cannot open \"{}\" ({err}) (skipping)",
                    resolved.display()
                );
                return Ok(());
            }
        };

        let next_dir = resolved
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        let mut nested = ParseSession {
            parser: self.parser,
            lexer: Lexer::new(file),
            current: Token::Eof,
            current_dir: next_dir,
            depth: self.depth + 1,
        };
        nested.run(callbacks)
    }
}
