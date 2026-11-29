//! Formatted ASCII RIB writer implementing [`RiCallbacks`].

use std::collections::HashMap;
use std::io::{self, Write};

use rhayes_core::{Color, Mat4, Vec3};

use crate::callbacks::RiCallbacks;
use crate::declare::DeclTable;
use crate::error::Result;
use crate::param::{Param, ParamValue};
use crate::parser::RibParser;

/// Writes RenderMan Interface calls as indented ASCII RIB text.
///
/// Implements [`RiCallbacks`] so it can be paired directly with [`RibParser`]
/// for `catrib`-style parsing, formatting, and archive expansion.
#[derive(Debug)]
pub struct RibWriter<W: Write> {
    writer: W,
    indent_unit: String,
    indent_level: usize,
    object_counter: i32,
    user_decls: HashMap<String, String>,
    last_error: Option<io::Error>,
}

impl<W: Write> RibWriter<W> {
    /// Create a new RIB writer with 4-space indentation.
    pub fn new(writer: W) -> Self {
        Self::with_indent_unit(writer, "    ")
    }

    /// Create a new RIB writer with a custom indentation unit string.
    pub fn with_indent_unit(writer: W, indent_unit: impl Into<String>) -> Self {
        Self {
            writer,
            indent_unit: indent_unit.into(),
            indent_level: 0,
            object_counter: 0,
            user_decls: HashMap::new(),
            last_error: None,
        }
    }

    /// Borrow the underlying writer.
    pub fn inner(&self) -> &W {
        &self.writer
    }

    /// Mutably borrow the underlying writer.
    pub fn inner_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Flush the underlying writer and return any deferred write error.
    pub fn flush(&mut self) -> io::Result<()> {
        if let Some(err) = self.last_error.take() {
            return Err(err);
        }
        self.writer.flush()
    }

    /// Consume the writer and return the inner `W`, returning any deferred I/O error.
    pub fn finish(mut self) -> io::Result<W> {
        self.flush()?;
        Ok(self.writer)
    }

    /// Return the first recorded write error, if any.
    pub fn error(&self) -> Option<&io::Error> {
        self.last_error.as_ref()
    }

    /// Take and clear the recorded write error, if any.
    pub fn take_error(&mut self) -> Option<io::Error> {
        self.last_error.take()
    }

    fn emit(&mut self, f: impl FnOnce(&mut W) -> io::Result<()>) {
        if self.last_error.is_some() {
            return;
        }
        if let Err(err) = f(&mut self.writer) {
            self.last_error = Some(err);
        }
    }

    fn write_indent(&mut self) {
        let level = self.indent_level;
        let unit = self.indent_unit.clone();
        self.emit(|w| {
            for _ in 0..level {
                w.write_all(unit.as_bytes())?;
            }
            Ok(())
        });
    }

    fn write_params(&mut self, params: &[Param], always_array_tokens: &[&str]) {
        for param in params {
            let token = &param.token;
            let is_builtin = DeclTable::is_builtin(token);
            let user_decl = if is_builtin {
                None
            } else {
                self.user_decls.get(token).cloned()
            };
            let force_array = always_array_tokens.contains(&token.as_str());

            self.emit(|w| {
                if let Some(decl) = &user_decl {
                    write!(w, " \"{decl} ")?;
                    write_escaped_body(w, token)?;
                    w.write_all(b"\" ")?;
                } else {
                    w.write_all(b" \"")?;
                    write_escaped_body(w, token)?;
                    w.write_all(b"\" ")?;
                }
                write_param_value(w, &param.value, force_array)
            });
        }
    }
}

fn fmt_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn write_escaped_body(w: &mut impl Write, s: &str) -> io::Result<()> {
    for b in s.bytes() {
        match b {
            b'"' => w.write_all(b"\\\"")?,
            b'\\' => w.write_all(b"\\\\")?,
            b'\n' => w.write_all(b"\\n")?,
            b'\r' => w.write_all(b"\\r")?,
            b'\t' => w.write_all(b"\\t")?,
            other => w.write_all(&[other])?,
        }
    }
    Ok(())
}

fn write_quoted(w: &mut impl Write, s: &str) -> io::Result<()> {
    w.write_all(b"\"")?;
    write_escaped_body(w, s)?;
    w.write_all(b"\"")
}

fn write_float_array(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    w.write_all(b"[")?;
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b" ")?;
        }
        write!(w, "{}", fmt_f32(v))?;
    }
    w.write_all(b"]")
}

fn write_int_array(w: &mut impl Write, vals: &[i32]) -> io::Result<()> {
    w.write_all(b"[")?;
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b" ")?;
        }
        write!(w, "{v}")?;
    }
    w.write_all(b"]")
}

fn write_string_array(w: &mut impl Write, vals: &[String]) -> io::Result<()> {
    w.write_all(b"[")?;
    for (i, s) in vals.iter().enumerate() {
        if i > 0 {
            w.write_all(b" ")?;
        }
        write_quoted(w, s)?;
    }
    w.write_all(b"]")
}

fn write_param_value(w: &mut impl Write, value: &ParamValue, force_array: bool) -> io::Result<()> {
    match value {
        ParamValue::Floats(vals) => {
            if !force_array && vals.len() == 1 {
                write!(w, "{}", fmt_f32(vals[0]))
            } else {
                write_float_array(w, vals)
            }
        }
        ParamValue::Ints(vals) => {
            if !force_array && vals.len() == 1 {
                write!(w, "{}", vals[0])
            } else {
                write_int_array(w, vals)
            }
        }
        ParamValue::Strings(vals) => {
            if !force_array && vals.len() == 1 {
                write_quoted(w, &vals[0])
            } else {
                write_string_array(w, vals)
            }
        }
    }
}

fn write_matrix(w: &mut impl Write, m: &Mat4) -> io::Result<()> {
    w.write_all(b"[")?;
    for i in 0..4 {
        for j in 0..4 {
            if i > 0 || j > 0 {
                w.write_all(b" ")?;
            }
            write!(w, "{}", fmt_f32(m.m[i][j]))?;
        }
    }
    w.write_all(b"]")
}

impl<W: Write> RiCallbacks for RibWriter<W> {
    fn begin(&mut self, _name: Option<&str>) {
        self.emit(|w| {
            writeln!(w, "##RenderMan RIB-Structure 1.1")?;
            writeln!(w, "version 3.03")
        });
    }

    fn end(&mut self) {
        self.emit(Write::flush);
    }

    fn frame_begin(&mut self, frame: i32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "FrameBegin {frame}"));
        self.indent_level += 1;
    }

    fn frame_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "FrameEnd"));
    }

    fn declare(&mut self, name: &str, declaration: &str) {
        if DeclTable::is_builtin(name) {
            return;
        }
        self.user_decls
            .insert(name.to_owned(), declaration.to_owned());
    }

    fn format(&mut self, xres: i32, yres: i32, aspect: f32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Format {xres} {yres} {}", fmt_f32(aspect)));
    }

    fn display(&mut self, name: &str, display_type: &str, mode: &str) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Display ")?;
            write_quoted(w, name)?;
            w.write_all(b" ")?;
            write_quoted(w, display_type)?;
            w.write_all(b" ")?;
            write_quoted(w, mode)?;
            writeln!(w)
        });
    }

    fn projection(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Projection ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn pixel_samples(&mut self, xsamples: f32, ysamples: f32) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "PixelSamples {} {}",
                fmt_f32(xsamples),
                fmt_f32(ysamples)
            )
        });
    }

    fn pixel_filter(&mut self, filter_name: &str, xwidth: f32, ywidth: f32) {
        self.write_indent();
        let name = if filter_name.is_empty() {
            "box"
        } else {
            filter_name
        };
        self.emit(|w| {
            w.write_all(b"PixelFilter ")?;
            write_quoted(w, name)?;
            writeln!(w, " {} {}", fmt_f32(xwidth), fmt_f32(ywidth))
        });
    }

    fn depth_of_field(&mut self, fstop: f32, focal_length: f32, focal_distance: f32) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "DepthOfField {} {} {}",
                fmt_f32(fstop),
                fmt_f32(focal_length),
                fmt_f32(focal_distance)
            )
        });
    }

    fn shutter(&mut self, open: f32, close: f32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Shutter {} {}", fmt_f32(open), fmt_f32(close)));
    }

    fn clipping(&mut self, near_clip: f32, far_clip: f32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Clipping {} {}", fmt_f32(near_clip), fmt_f32(far_clip)));
    }

    fn shading_rate(&mut self, size: f32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "ShadingRate {}", fmt_f32(size)));
    }

    fn option(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Option ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn hider(&mut self, hider_type: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Hider ")?;
            write_quoted(w, hider_type)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn attribute_begin(&mut self) {
        self.write_indent();
        self.emit(|w| writeln!(w, "AttributeBegin"));
        self.indent_level += 1;
    }

    fn attribute_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "AttributeEnd"));
    }

    fn transform_begin(&mut self) {
        self.write_indent();
        self.emit(|w| writeln!(w, "TransformBegin"));
        self.indent_level += 1;
    }

    fn transform_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "TransformEnd"));
    }

    fn motion_begin(&mut self, times: &[f32]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"MotionBegin ")?;
            write_float_array(w, times)?;
            writeln!(w)
        });
        self.indent_level += 1;
    }

    fn motion_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "MotionEnd"));
    }

    fn identity(&mut self) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Identity"));
    }

    fn transform(&mut self, matrix: &Mat4) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Transform ")?;
            write_matrix(w, matrix)?;
            writeln!(w)
        });
    }

    fn concat_transform(&mut self, matrix: &Mat4) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"ConcatTransform ")?;
            write_matrix(w, matrix)?;
            writeln!(w)
        });
    }

    fn translate(&mut self, dx: f32, dy: f32, dz: f32) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "Translate {} {} {}",
                fmt_f32(dx),
                fmt_f32(dy),
                fmt_f32(dz)
            )
        });
    }

    fn rotate(&mut self, angle: f32, dx: f32, dy: f32, dz: f32) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "Rotate {} {} {} {}",
                fmt_f32(angle),
                fmt_f32(dx),
                fmt_f32(dy),
                fmt_f32(dz)
            )
        });
    }

    fn scale(&mut self, sx: f32, sy: f32, sz: f32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Scale {} {} {}", fmt_f32(sx), fmt_f32(sy), fmt_f32(sz)));
    }

    fn coordinate_system(&mut self, name: &str) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"CoordinateSystem ")?;
            write_quoted(w, name)?;
            writeln!(w)
        });
    }

    fn basis(&mut self, ubasis: &str, ustep: i32, vbasis: &str, vstep: i32) {
        let ub = if ubasis.is_empty() { "bezier" } else { ubasis };
        let vb = if vbasis.is_empty() { "bezier" } else { vbasis };
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Basis ")?;
            write_quoted(w, ub)?;
            write!(w, " {ustep} ")?;
            write_quoted(w, vb)?;
            writeln!(w, " {vstep}")
        });
    }

    fn color(&mut self, color: Color) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "Color [{} {} {}]",
                fmt_f32(color.r),
                fmt_f32(color.g),
                fmt_f32(color.b)
            )
        });
    }

    fn opacity(&mut self, opacity: Color) {
        self.write_indent();
        self.emit(|w| {
            writeln!(
                w,
                "Opacity [{} {} {}]",
                fmt_f32(opacity.r),
                fmt_f32(opacity.g),
                fmt_f32(opacity.b)
            )
        });
    }

    fn surface(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Surface ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn atmosphere(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Atmosphere ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn orientation(&mut self, orientation: &str) {
        let orient = if orientation.is_empty() {
            "rh"
        } else {
            orientation
        };
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Orientation ")?;
            write_quoted(w, orient)?;
            writeln!(w)
        });
    }

    fn reverse_orientation(&mut self) {
        self.write_indent();
        self.emit(|w| writeln!(w, "ReverseOrientation"));
    }

    fn sides(&mut self, nsides: i32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Sides {nsides}"));
    }

    fn matte(&mut self, on: bool) {
        self.write_indent();
        self.emit(|w| writeln!(w, "Matte {}", i32::from(on)));
    }

    fn attribute(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Attribute ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn world_begin(&mut self) {
        self.write_indent();
        self.emit(|w| writeln!(w, "WorldBegin"));
        self.indent_level += 1;
    }

    fn world_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "WorldEnd"));
    }

    fn sphere(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Sphere {} {} {} {}",
                fmt_f32(radius),
                fmt_f32(zmin),
                fmt_f32(zmax),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn cylinder(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Cylinder {} {} {} {}",
                fmt_f32(radius),
                fmt_f32(zmin),
                fmt_f32(zmax),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn cone(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Cone {} {} {}",
                fmt_f32(height),
                fmt_f32(radius),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn disk(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Disk {} {} {}",
                fmt_f32(height),
                fmt_f32(radius),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn torus(
        &mut self,
        major_rad: f32,
        minor_rad: f32,
        phi_min: f32,
        phi_max: f32,
        tmax: f32,
        params: &[Param],
    ) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Torus {} {} {} {} {}",
                fmt_f32(major_rad),
                fmt_f32(minor_rad),
                fmt_f32(phi_min),
                fmt_f32(phi_max),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn paraboloid(&mut self, rmax: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Paraboloid {} {} {} {}",
                fmt_f32(rmax),
                fmt_f32(zmin),
                fmt_f32(zmax),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn hyperboloid(&mut self, point1: Vec3, point2: Vec3, tmax: f32, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            write!(
                w,
                "Hyperboloid {} {} {} {} {} {} {}",
                fmt_f32(point1.x),
                fmt_f32(point1.y),
                fmt_f32(point1.z),
                fmt_f32(point2.x),
                fmt_f32(point2.y),
                fmt_f32(point2.z),
                fmt_f32(tmax)
            )
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn polygon(&mut self, _nvertices: usize, params: &[Param]) {
        self.write_indent();
        self.emit(|w| w.write_all(b"Polygon"));
        self.write_params(params, &["P", "N", "st"]);
        self.emit(|w| writeln!(w));
    }

    fn patch(&mut self, patch_type: &str, params: &[Param]) {
        let ptype = if patch_type.is_empty() {
            "bilinear"
        } else {
            patch_type
        };
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Patch ")?;
            write_quoted(w, ptype)
        });
        self.write_params(params, &["P"]);
        self.emit(|w| writeln!(w));
    }

    fn geometry(&mut self, geom_type: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Geometry ")?;
            write_quoted(w, geom_type)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn light_source(&mut self, name: &str, params: &[Param]) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"LightSource ")?;
            write_quoted(w, name)
        });
        self.write_params(params, &[]);
        self.emit(|w| writeln!(w));
    }

    fn illuminate(&mut self, light: &str, on: bool) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"Illuminate ")?;
            write_quoted(w, light)?;
            writeln!(w, " {}", i32::from(on))
        });
    }

    fn object_begin(&mut self) {
        self.write_indent();
        self.object_counter += 1;
        let handle = self.object_counter;
        self.emit(|w| writeln!(w, "ObjectBegin {handle}"));
        self.indent_level += 1;
    }

    fn object_end(&mut self) {
        self.indent_level = self.indent_level.saturating_sub(1);
        self.write_indent();
        self.emit(|w| writeln!(w, "ObjectEnd"));
    }

    fn object_instance(&mut self, handle: i32) {
        self.write_indent();
        self.emit(|w| writeln!(w, "ObjectInstance {handle}"));
    }

    fn read_archive(&mut self, filename: &str) {
        self.write_indent();
        self.emit(|w| {
            w.write_all(b"ReadArchive ")?;
            write_quoted(w, filename)?;
            writeln!(w)
        });
    }
}

/// Parse a RIB stream and write formatted ASCII RIB back out (`catrib` equivalent).
pub fn catrib<R: std::io::Read, W: Write>(reader: R, writer: W) -> Result<()> {
    let mut parser = RibParser::new();
    let mut rib_writer = RibWriter::new(writer);
    parser.parse_reader(reader, &mut rib_writer)?;
    rib_writer.flush()?;
    Ok(())
}
