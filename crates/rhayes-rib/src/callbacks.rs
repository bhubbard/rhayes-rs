//! RenderMan Interface callback trait implemented by renderers and RIB writers.

use rhayes_core::{Color, Mat4, Vec3};

use crate::param::Param;

/// Callback interface invoked by [`crate::RibParser`] for each RenderMan Interface directive.
///
/// Mirrors `RiCallbacks` from the C RenderMan Interface (`ri_callbacks.h`).
/// All methods provide default no-op implementations so partial visitors only
/// need to override the directives they care about.
pub trait RiCallbacks {
    // --- Relationship to external world ---

    /// Begin a RenderMan session (`RiBegin`).
    fn begin(&mut self, _name: Option<&str>) {}

    /// End the active RenderMan session (`RiEnd`).
    fn end(&mut self) {}

    // --- Frame structure ---

    /// Begin a frame block (`FrameBegin`).
    fn frame_begin(&mut self, _frame: i32) {}

    /// End the current frame block (`FrameEnd`).
    fn frame_end(&mut self) {}

    // --- Variable declarations ---

    /// Declare a shader or primitive variable (`Declare` or inline declaration).
    fn declare(&mut self, _name: &str, _declaration: &str) {}

    // --- Options ---

    /// Set output image resolution and pixel aspect ratio (`Format`).
    fn format(&mut self, _xres: i32, _yres: i32, _aspect: f32) {}

    /// Configure output display device and channels (`Display`).
    fn display(&mut self, _name: &str, _display_type: &str, _mode: &str) {}

    /// Set camera projection and parameters (`Projection`).
    fn projection(&mut self, _name: &str, _params: &[Param]) {}

    /// Set sub-pixel sampling rate (`PixelSamples`).
    fn pixel_samples(&mut self, _xsamples: f32, _ysamples: f32) {}

    /// Set pixel reconstruction filter (`PixelFilter`).
    fn pixel_filter(&mut self, _filter_name: &str, _xwidth: f32, _ywidth: f32) {}

    /// Configure depth of field (`DepthOfField`).
    fn depth_of_field(&mut self, _fstop: f32, _focal_length: f32, _focal_distance: f32) {}

    /// Set shutter open and close times (`Shutter`).
    fn shutter(&mut self, _open: f32, _close: f32) {}

    /// Set near and far clipping planes (`Clipping`).
    fn clipping(&mut self, _near_clip: f32, _far_clip: f32) {}

    /// Set micropolygon shading rate (`ShadingRate`).
    fn shading_rate(&mut self, _size: f32) {}

    /// Set renderer-specific options (`Option`).
    fn option(&mut self, _name: &str, _params: &[Param]) {}

    /// Configure the hidden-surface hider (`Hider`).
    fn hider(&mut self, _hider_type: &str, _params: &[Param]) {}

    // --- Graphics state ---

    /// Push the attribute and transform state stack (`AttributeBegin`).
    fn attribute_begin(&mut self) {}

    /// Pop the attribute and transform state stack (`AttributeEnd`).
    fn attribute_end(&mut self) {}

    /// Push the transform stack (`TransformBegin`).
    fn transform_begin(&mut self) {}

    /// Pop the transform stack (`TransformEnd`).
    fn transform_end(&mut self) {}

    // --- Motion blur ---

    /// Begin a motion blur sample block (`MotionBegin`).
    fn motion_begin(&mut self, _times: &[f32]) {}

    /// End the current motion blur block (`MotionEnd`).
    fn motion_end(&mut self) {}

    // --- Transformations ---

    /// Reset the current transformation to identity (`Identity`).
    fn identity(&mut self) {}

    /// Replace the current transformation matrix (`Transform`).
    fn transform(&mut self, _matrix: &Mat4) {}

    /// Concatenate a matrix onto the current transformation (`ConcatTransform`).
    fn concat_transform(&mut self, _matrix: &Mat4) {}

    /// Concatenate a translation (`Translate`).
    fn translate(&mut self, _dx: f32, _dy: f32, _dz: f32) {}

    /// Concatenate a rotation in degrees around `(dx, dy, dz)` (`Rotate`).
    fn rotate(&mut self, _angle: f32, _dx: f32, _dy: f32, _dz: f32) {}

    /// Concatenate a non-uniform scale (`Scale`).
    fn scale(&mut self, _sx: f32, _sy: f32, _sz: f32) {}

    /// Name the current coordinate system (`CoordinateSystem`).
    fn coordinate_system(&mut self, _name: &str) {}

    // --- Basis ---

    /// Set spline basis matrices and step sizes (`Basis`).
    fn basis(&mut self, _ubasis: &str, _ustep: i32, _vbasis: &str, _vstep: i32) {}

    // --- Attributes ---

    /// Set current surface color (`Color`).
    fn color(&mut self, _color: Color) {}

    /// Set current surface opacity (`Opacity`).
    fn opacity(&mut self, _opacity: Color) {}

    /// Set current surface shader (`Surface`).
    fn surface(&mut self, _name: &str, _params: &[Param]) {}

    /// Set current atmosphere shader (`Atmosphere`).
    fn atmosphere(&mut self, _name: &str, _params: &[Param]) {}

    /// Set surface orientation (`"rh"` or `"lh"`) (`Orientation`).
    fn orientation(&mut self, _orientation: &str) {}

    /// Flip the current surface orientation (`ReverseOrientation`).
    fn reverse_orientation(&mut self) {}

    /// Set number of visible sides (`1` or `2`) (`Sides`).
    fn sides(&mut self, _nsides: i32) {}

    /// Enable or disable hold-out matte mode (`Matte`).
    fn matte(&mut self, _on: bool) {}

    /// Set implementation-specific attributes (`Attribute`).
    fn attribute(&mut self, _name: &str, _params: &[Param]) {}

    // --- Scene structure ---

    /// Begin world definition (`WorldBegin`).
    fn world_begin(&mut self) {}

    /// End world definition and trigger rendering (`WorldEnd`).
    fn world_end(&mut self) {}

    // --- Primitives ---

    /// Emit a sphere quadric (`Sphere`).
    fn sphere(&mut self, _radius: f32, _zmin: f32, _zmax: f32, _tmax: f32, _params: &[Param]) {}

    /// Emit a cylinder quadric (`Cylinder`).
    fn cylinder(&mut self, _radius: f32, _zmin: f32, _zmax: f32, _tmax: f32, _params: &[Param]) {}

    /// Emit a cone quadric (`Cone`).
    fn cone(&mut self, _height: f32, _radius: f32, _tmax: f32, _params: &[Param]) {}

    /// Emit a disk quadric (`Disk`).
    fn disk(&mut self, _height: f32, _radius: f32, _tmax: f32, _params: &[Param]) {}

    /// Emit a torus quadric (`Torus`).
    fn torus(
        &mut self,
        _major_rad: f32,
        _minor_rad: f32,
        _phi_min: f32,
        _phi_max: f32,
        _tmax: f32,
        _params: &[Param],
    ) {
    }

    /// Emit a paraboloid quadric (`Paraboloid`).
    fn paraboloid(&mut self, _rmax: f32, _zmin: f32, _zmax: f32, _tmax: f32, _params: &[Param]) {}

    /// Emit a hyperboloid quadric (`Hyperboloid`).
    fn hyperboloid(&mut self, _point1: Vec3, _point2: Vec3, _tmax: f32, _params: &[Param]) {}

    /// Emit a planar polygon (`Polygon`).
    fn polygon(&mut self, _nvertices: usize, _params: &[Param]) {}

    /// Emit a bilinear or bicubic parametric patch (`Patch`).
    fn patch(&mut self, _patch_type: &str, _params: &[Param]) {}

    /// Emit procedural geometry such as `"teapot"` (`Geometry`).
    fn geometry(&mut self, _geom_type: &str, _params: &[Param]) {}

    // --- Lighting ---

    /// Define a light source (`LightSource`).
    fn light_source(&mut self, _name: &str, _params: &[Param]) {}

    /// Toggle a light source on or off (`Illuminate`).
    fn illuminate(&mut self, _light: &str, _on: bool) {}

    // --- Retained geometry ---

    /// Begin a retained object definition (`ObjectBegin`).
    fn object_begin(&mut self) {}

    /// End a retained object definition (`ObjectEnd`).
    fn object_end(&mut self) {}

    /// Instantiate a previously defined retained object (`ObjectInstance`).
    fn object_instance(&mut self, _handle: i32) {}

    // --- Archive inclusion ---

    /// Reference an external RIB archive (`ReadArchive`).
    fn read_archive(&mut self, _filename: &str) {}
}
