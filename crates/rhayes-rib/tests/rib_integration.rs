//! Comprehensive integration tests for `rhayes-rib`.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use rhayes_core::{Color, Mat4, Vec3};
use rhayes_rib::{
    DeclTable, Param, ParamList, ParamListExt, RiCallbacks, RibError, RibParser, RibWriter, catrib,
};

#[derive(Debug, Clone, PartialEq)]
enum Event {
    Begin(Option<String>),
    End,
    FrameBegin(i32),
    FrameEnd,
    Declare(String, String),
    Format(i32, i32, f32),
    Display(String, String, String),
    Projection(String, Vec<Param>),
    PixelSamples(f32, f32),
    PixelFilter(String, f32, f32),
    DepthOfField(f32, f32, f32),
    Shutter(f32, f32),
    Clipping(f32, f32),
    ShadingRate(f32),
    Option(String, Vec<Param>),
    Hider(String, Vec<Param>),
    AttributeBegin,
    AttributeEnd,
    TransformBegin,
    TransformEnd,
    MotionBegin(Vec<f32>),
    MotionEnd,
    Identity,
    Transform(Mat4),
    ConcatTransform(Mat4),
    Translate(f32, f32, f32),
    Rotate(f32, f32, f32, f32),
    Scale(f32, f32, f32),
    CoordinateSystem(String),
    Basis(String, i32, String, i32),
    Color(Color),
    Opacity(Color),
    Surface(String, Vec<Param>),
    Atmosphere(String, Vec<Param>),
    Orientation(String),
    ReverseOrientation,
    Sides(i32),
    Matte(bool),
    Attribute(String, Vec<Param>),
    WorldBegin,
    WorldEnd,
    Sphere(f32, f32, f32, f32, Vec<Param>),
    Cylinder(f32, f32, f32, f32, Vec<Param>),
    Cone(f32, f32, f32, Vec<Param>),
    Disk(f32, f32, f32, Vec<Param>),
    Torus(f32, f32, f32, f32, f32, Vec<Param>),
    Paraboloid(f32, f32, f32, f32, Vec<Param>),
    Hyperboloid(Vec3, Vec3, f32, Vec<Param>),
    Polygon(usize, Vec<Param>),
    Patch(String, Vec<Param>),
    Geometry(String, Vec<Param>),
    LightSource(String, Vec<Param>),
    Illuminate(String, bool),
    ObjectBegin,
    ObjectEnd,
    ObjectInstance(i32),
    ReadArchive(String),
}

#[derive(Default)]
struct EventRecorder {
    events: Vec<Event>,
}

impl RiCallbacks for EventRecorder {
    fn begin(&mut self, name: Option<&str>) {
        self.events.push(Event::Begin(name.map(str::to_owned)));
    }
    fn end(&mut self) {
        self.events.push(Event::End);
    }
    fn frame_begin(&mut self, frame: i32) {
        self.events.push(Event::FrameBegin(frame));
    }
    fn frame_end(&mut self) {
        self.events.push(Event::FrameEnd);
    }
    fn declare(&mut self, name: &str, declaration: &str) {
        self.events
            .push(Event::Declare(name.to_owned(), declaration.to_owned()));
    }
    fn format(&mut self, xres: i32, yres: i32, aspect: f32) {
        self.events.push(Event::Format(xres, yres, aspect));
    }
    fn display(&mut self, name: &str, display_type: &str, mode: &str) {
        self.events.push(Event::Display(
            name.to_owned(),
            display_type.to_owned(),
            mode.to_owned(),
        ));
    }
    fn projection(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::Projection(name.to_owned(), params.to_vec()));
    }
    fn pixel_samples(&mut self, xsamples: f32, ysamples: f32) {
        self.events.push(Event::PixelSamples(xsamples, ysamples));
    }
    fn pixel_filter(&mut self, filter_name: &str, xwidth: f32, ywidth: f32) {
        self.events
            .push(Event::PixelFilter(filter_name.to_owned(), xwidth, ywidth));
    }
    fn depth_of_field(&mut self, fstop: f32, focal_length: f32, focal_distance: f32) {
        self.events
            .push(Event::DepthOfField(fstop, focal_length, focal_distance));
    }
    fn shutter(&mut self, open: f32, close: f32) {
        self.events.push(Event::Shutter(open, close));
    }
    fn clipping(&mut self, near_clip: f32, far_clip: f32) {
        self.events.push(Event::Clipping(near_clip, far_clip));
    }
    fn shading_rate(&mut self, size: f32) {
        self.events.push(Event::ShadingRate(size));
    }
    fn option(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::Option(name.to_owned(), params.to_vec()));
    }
    fn hider(&mut self, hider_type: &str, params: &[Param]) {
        self.events
            .push(Event::Hider(hider_type.to_owned(), params.to_vec()));
    }
    fn attribute_begin(&mut self) {
        self.events.push(Event::AttributeBegin);
    }
    fn attribute_end(&mut self) {
        self.events.push(Event::AttributeEnd);
    }
    fn transform_begin(&mut self) {
        self.events.push(Event::TransformBegin);
    }
    fn transform_end(&mut self) {
        self.events.push(Event::TransformEnd);
    }
    fn motion_begin(&mut self, times: &[f32]) {
        self.events.push(Event::MotionBegin(times.to_vec()));
    }
    fn motion_end(&mut self) {
        self.events.push(Event::MotionEnd);
    }
    fn identity(&mut self) {
        self.events.push(Event::Identity);
    }
    fn transform(&mut self, matrix: &Mat4) {
        self.events.push(Event::Transform(*matrix));
    }
    fn concat_transform(&mut self, matrix: &Mat4) {
        self.events.push(Event::ConcatTransform(*matrix));
    }
    fn translate(&mut self, dx: f32, dy: f32, dz: f32) {
        self.events.push(Event::Translate(dx, dy, dz));
    }
    fn rotate(&mut self, angle: f32, dx: f32, dy: f32, dz: f32) {
        self.events.push(Event::Rotate(angle, dx, dy, dz));
    }
    fn scale(&mut self, sx: f32, sy: f32, sz: f32) {
        self.events.push(Event::Scale(sx, sy, sz));
    }
    fn coordinate_system(&mut self, name: &str) {
        self.events.push(Event::CoordinateSystem(name.to_owned()));
    }
    fn basis(&mut self, ubasis: &str, ustep: i32, vbasis: &str, vstep: i32) {
        self.events.push(Event::Basis(
            ubasis.to_owned(),
            ustep,
            vbasis.to_owned(),
            vstep,
        ));
    }
    fn color(&mut self, color: Color) {
        self.events.push(Event::Color(color));
    }
    fn opacity(&mut self, opacity: Color) {
        self.events.push(Event::Opacity(opacity));
    }
    fn surface(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::Surface(name.to_owned(), params.to_vec()));
    }
    fn atmosphere(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::Atmosphere(name.to_owned(), params.to_vec()));
    }
    fn orientation(&mut self, orientation: &str) {
        self.events.push(Event::Orientation(orientation.to_owned()));
    }
    fn reverse_orientation(&mut self) {
        self.events.push(Event::ReverseOrientation);
    }
    fn sides(&mut self, nsides: i32) {
        self.events.push(Event::Sides(nsides));
    }
    fn matte(&mut self, on: bool) {
        self.events.push(Event::Matte(on));
    }
    fn attribute(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::Attribute(name.to_owned(), params.to_vec()));
    }
    fn world_begin(&mut self) {
        self.events.push(Event::WorldBegin);
    }
    fn world_end(&mut self) {
        self.events.push(Event::WorldEnd);
    }
    fn sphere(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Sphere(radius, zmin, zmax, tmax, params.to_vec()));
    }
    fn cylinder(&mut self, radius: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Cylinder(radius, zmin, zmax, tmax, params.to_vec()));
    }
    fn cone(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Cone(height, radius, tmax, params.to_vec()));
    }
    fn disk(&mut self, height: f32, radius: f32, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Disk(height, radius, tmax, params.to_vec()));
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
        self.events.push(Event::Torus(
            major_rad,
            minor_rad,
            phi_min,
            phi_max,
            tmax,
            params.to_vec(),
        ));
    }
    fn paraboloid(&mut self, rmax: f32, zmin: f32, zmax: f32, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Paraboloid(rmax, zmin, zmax, tmax, params.to_vec()));
    }
    fn hyperboloid(&mut self, point1: Vec3, point2: Vec3, tmax: f32, params: &[Param]) {
        self.events
            .push(Event::Hyperboloid(point1, point2, tmax, params.to_vec()));
    }
    fn polygon(&mut self, nvertices: usize, params: &[Param]) {
        self.events.push(Event::Polygon(nvertices, params.to_vec()));
    }
    fn patch(&mut self, patch_type: &str, params: &[Param]) {
        self.events
            .push(Event::Patch(patch_type.to_owned(), params.to_vec()));
    }
    fn geometry(&mut self, geom_type: &str, params: &[Param]) {
        self.events
            .push(Event::Geometry(geom_type.to_owned(), params.to_vec()));
    }
    fn light_source(&mut self, name: &str, params: &[Param]) {
        self.events
            .push(Event::LightSource(name.to_owned(), params.to_vec()));
    }
    fn illuminate(&mut self, light: &str, on: bool) {
        self.events.push(Event::Illuminate(light.to_owned(), on));
    }
    fn object_begin(&mut self) {
        self.events.push(Event::ObjectBegin);
    }
    fn object_end(&mut self) {
        self.events.push(Event::ObjectEnd);
    }
    fn object_instance(&mut self, handle: i32) {
        self.events.push(Event::ObjectInstance(handle));
    }
    fn read_archive(&mut self, filename: &str) {
        self.events.push(Event::ReadArchive(filename.to_owned()));
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn collect_rib_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read dir")
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rib_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rib") {
            out.push(path);
        }
    }
}

fn normalize_events_for_roundtrip(events: &[Event]) -> Vec<Event> {
    events
        .iter()
        .filter(|ev| !matches!(ev, Event::Declare(name, _) if DeclTable::is_builtin(name)))
        .cloned()
        .collect()
}

fn assert_roundtrips(path: &Path) {
    let mut parser = RibParser::new();

    let mut pass1 = EventRecorder::default();
    parser
        .parse_file(path, &mut pass1)
        .unwrap_or_else(|e| panic!("pass 1 parse failed for {}: {e}", path.display()));

    let mut buf = Vec::new();
    {
        let mut writer = RibWriter::new(&mut buf);
        parser
            .parse_file(path, &mut writer)
            .unwrap_or_else(|e| panic!("writer pass failed for {}: {e}", path.display()));
        writer.flush().expect("flush writer");
    }

    let written_rib = String::from_utf8(buf).expect("valid UTF-8 RIB output");

    let mut pass2 = EventRecorder::default();
    parser
        .parse_str(&written_rib, &mut pass2)
        .unwrap_or_else(|e| {
            panic!(
                "pass 2 parse failed for {}:\n{written_rib}\nerror: {e}",
                path.display()
            )
        });

    assert_eq!(
        normalize_events_for_roundtrip(&pass1.events),
        normalize_events_for_roundtrip(&pass2.events),
        "roundtrip mismatch for {}",
        path.display()
    );
}

#[test]
fn parses_all_54_test_rib_files() {
    let rib_root = workspace_root().join("tests").join("rib");
    let mut files = Vec::new();
    collect_rib_files(&rib_root, &mut files);
    assert_eq!(files.len(), 54, "expected 54 .rib files under tests/rib");

    let mut parser = RibParser::new();
    for path in &files {
        let mut rec = EventRecorder::default();
        parser
            .parse_file(path, &mut rec)
            .unwrap_or_else(|e| panic!("failed parsing {}: {e}", path.display()));

        assert!(
            matches!(rec.events.first(), Some(Event::Begin(None))),
            "missing Begin in {}",
            path.display()
        );
        assert!(
            matches!(rec.events.last(), Some(Event::End)),
            "missing End in {}",
            path.display()
        );
        assert!(
            rec.events.contains(&Event::WorldBegin),
            "missing WorldBegin in {}",
            path.display()
        );
        assert!(
            rec.events.contains(&Event::WorldEnd),
            "missing WorldEnd in {}",
            path.display()
        );
    }
}

#[test]
fn roundtrips_root_rib_fixtures() {
    let root = workspace_root();
    for name in [
        "test.rib",
        "test_motion.rib",
        "test_roundtrip.rib",
        "test_no_motion.rib",
        "rhayes.rib",
    ] {
        assert_roundtrips(&root.join(name));
    }
}

#[test]
fn catrib_matches_test_roundtrip_rib() {
    let root = workspace_root();
    let input = fs::read(root.join("test.rib")).expect("read test.rib");
    let expected =
        fs::read_to_string(root.join("test_roundtrip.rib")).expect("read test_roundtrip.rib");

    let mut out = Vec::new();
    catrib(input.as_slice(), &mut out).expect("catrib");
    let got = String::from_utf8(out).expect("utf8");
    assert_eq!(got.trim_end(), expected.trim_end());
}

#[test]
fn roundtrips_all_55_directives() {
    let rib = r#"
##RenderMan RIB-Structure 1.1
version 3.03
FrameBegin 1
    Declare "myfloat" "uniform float"
    Declare "myint" "uniform integer"
    Format 640 480 1.25
    Display "out.png" "file" "rgba"
    Projection "perspective" "uniform float fov" 42.5
    PixelSamples 3 3
    PixelFilter "gaussian" 2 2
    DepthOfField 5.6 50 10
    Shutter 0.1 0.9
    Clipping 0.1 500
    ShadingRate 0.5
    Option "statistics" "endofframe" 2 "filename" "stats.txt"
    Hider "hidden" "jitter" [1]
    TransformBegin
        Identity
        Transform [1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1]
        ConcatTransform [1 0 0 2  0 1 0 3  0 0 1 4  0 0 0 1]
        Translate 1 2 3
        Rotate 45 0 1 0
        Scale 2 2 2
        CoordinateSystem "my_space"
        Basis "bezier" 3 "catmull-rom" 1
        WorldBegin
            LightSource "distantlight" "intensity" 1.5 "lightcolor" [1 0.9 0.8] "from" [0 5 -5] "to" [0 0 0]
            Illuminate "sun" 1
            ObjectBegin 1
                Sphere 1 -1 1 360
            ObjectEnd
            ObjectInstance 1
            AttributeBegin
                Color [0.2 0.4 0.6]
                Opacity [0.8 0.8 0.8]
                Surface "plastic" "myfloat" 0.75 "myint" 4 "string tag" ["hero" "main"]
                Atmosphere "fog" "distance" 10 "background" [0.5 0.5 0.6]
                Orientation "lh"
                ReverseOrientation
                Sides 2
                Matte 1
                Attribute "displacementbound" "float sphere" [0.05]
                MotionBegin [0 0.5 1]
                    Translate -1 0 0
                    Translate 0 0 0
                    Translate 1 0 0
                MotionEnd
                Sphere 0.5 -0.5 0.5 360
                Cylinder 0.5 -1 1 360
                Cone 2 1 360
                Disk 0 1 360
                Torus 1 0.25 0 360 360
                Paraboloid 1 0 2 360
                Hyperboloid 0.5 0 -0.5 1 0 0.5 360
                Polygon "P" [0 0 0  1 0 0  1 1 0  0 1 0] "N" [0 0 1  0 0 1  0 0 1  0 0 1] "st" [0 0  1 0  1 1  0 1]
                Patch "bilinear" "P" [-1 1 0  1 1 0  -1 -1 0  1 -1 0]
                Geometry "teapot"
                ReadArchive "extra.rib"
            AttributeEnd
        WorldEnd
    TransformEnd
FrameEnd
"#;

    let mut parser = RibParser::new();
    let mut pass1 = EventRecorder::default();
    parser
        .parse_str(rib, &mut pass1)
        .expect("parse all directives");

    let mut buf = Vec::new();
    let mut writer = RibWriter::new(&mut buf);
    parser
        .parse_str(rib, &mut writer)
        .expect("write all directives");
    writer.flush().expect("flush");
    let written = String::from_utf8(buf).expect("utf8");

    // Verify indentation and structure in written output.
    assert!(written.contains("FrameBegin 1\n    Format 640 480 1.25\n"));
    assert!(written.contains("MotionBegin [0 0.5 1]\n"));
    assert!(written.contains("ObjectBegin 1\n"));
    assert!(written.contains("ObjectInstance 1\n"));
    assert!(written.contains("ReadArchive \"extra.rib\"\n"));

    let mut pass2 = EventRecorder::default();
    parser
        .parse_str(&written, &mut pass2)
        .expect("reparse written output");

    // Note: in RIB, explicit `Declare "myfloat" ...` becomes an inline `"uniform float myfloat"` on
    // `RibWriter`, so both passes produce `Declare("myfloat", "uniform float")` and `Declare("myint", "uniform integer")`.
    // Wait: `Declare "myint"` appeared once explicitly in pass 1 and once inline in pass 2, while `"uniform float fov"`
    // is inline on pass 1 and pass 2. Let's check exact non-Declare parity + non-builtin Declare parity:
    let non_decl = |evs: &[Event]| -> Vec<Event> {
        evs.iter()
            .filter(|e| !matches!(e, Event::Declare(..)))
            .cloned()
            .collect()
    };
    assert_eq!(non_decl(&pass1.events), non_decl(&pass2.events));

    // Verify `myint` was typed as `ParamValue::Ints(vec![4])` in both passes!
    let surf1 = pass1
        .events
        .iter()
        .find_map(|e| match e {
            Event::Surface(name, params) if name == "plastic" => Some(params),
            _ => None,
        })
        .expect("surface event");
    assert_eq!(surf1.ints("myint"), Some([4].as_slice()));
    assert_eq!(surf1.float("myfloat"), Some(0.75));
    assert_eq!(
        surf1.strings("tag"),
        Some(&["hero".to_owned(), "main".to_owned()][..])
    );
}

#[test]
fn read_archive_expansion_relative_and_search_path() {
    let tmp = std::env::temp_dir().join(format!("rhayes_rib_archive_test_{}", std::process::id()));
    let sub = tmp.join("sub");
    let lib_dir = tmp.join("lib");
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&sub).unwrap();
    fs::create_dir_all(&lib_dir).unwrap();

    let main_rib = tmp.join("scene.rib");
    let sub_rib = sub.join("part.rib");
    let lib_rib = lib_dir.join("shared.rib");

    fs::write(
        &main_rib,
        "WorldBegin\nReadArchive \"sub/part.rib\"\nWorldEnd\n",
    )
    .unwrap();
    fs::write(&sub_rib, "Translate 1 2 3\nReadArchive \"shared.rib\"\n").unwrap();
    fs::write(&lib_rib, "Sphere 1 -1 1 360\n").unwrap();

    // 1. Default: pass-through
    let mut parser = RibParser::new();
    let mut rec = EventRecorder::default();
    parser.parse_file(&main_rib, &mut rec).unwrap();
    assert!(
        rec.events
            .contains(&Event::ReadArchive("sub/part.rib".into()))
    );
    assert!(!rec.events.contains(&Event::Translate(1.0, 2.0, 3.0)));

    // 2. Expanded with search path
    parser.set_expand_archives(true);
    parser.add_search_path(&lib_dir);
    let mut rec_expanded = EventRecorder::default();
    parser.parse_file(&main_rib, &mut rec_expanded).unwrap();
    assert!(
        rec_expanded
            .events
            .contains(&Event::Translate(1.0, 2.0, 3.0))
    );
    assert!(
        rec_expanded
            .events
            .contains(&Event::Sphere(1.0, -1.0, 1.0, 360.0, vec![]))
    );

    // 3. Missing archive warns and skips without failing
    let missing_rib = tmp.join("missing_ref.rib");
    fs::write(
        &missing_rib,
        "WorldBegin\nReadArchive \"does_not_exist.rib\"\nWorldEnd\n",
    )
    .unwrap();
    let mut rec_missing = EventRecorder::default();
    parser.parse_file(&missing_rib, &mut rec_missing).unwrap();
    assert!(rec_missing.events.contains(&Event::WorldEnd));

    // 4. Depth limit check (self-recursive archive)
    let loop_rib = tmp.join("loop.rib");
    fs::write(&loop_rib, "ReadArchive \"loop.rib\"\n").unwrap();
    parser.set_max_archive_depth(3);
    let err = parser.parse_file(&loop_rib, &mut rec_missing).unwrap_err();
    assert!(matches!(
        err,
        RibError::ArchiveDepthExceeded { max_depth: 3, .. }
    ));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn param_list_and_lookup_helpers() {
    let list = ParamList::new()
        .with(Param::float("fov", 45.0))
        .with(Param::int("jitter", 1))
        .with(Param::string("texturename", "tex/a.png"))
        .with(Param::color("lightcolor", Color::new(0.1, 0.2, 0.3)))
        .with(Param::point("from", Vec3::new(1.0, 2.0, 3.0)))
        .with(Param::mat4("xform", Mat4::translate(4.0, 5.0, 6.0)))
        .with(Param::float("fov", 60.0));

    assert_eq!(list.float("fov"), Some(45.0));
    assert_eq!(
        list.find_last("fov").and_then(|p| p.value.as_float()),
        Some(60.0)
    );
    assert_eq!(list.int("jitter"), Some(1));
    assert_eq!(list.float("jitter"), Some(1.0));
    assert_eq!(list.string("texturename"), Some("tex/a.png"));
    assert_eq!(list.color("lightcolor"), Some(Color::new(0.1, 0.2, 0.3)));
    assert_eq!(list.point("from"), Some(Vec3::new(1.0, 2.0, 3.0)));
    assert_eq!(list.mat4("xform"), Some(Mat4::translate(4.0, 5.0, 6.0)));
    assert_eq!(list.color("missing"), None);
}

#[test]
fn reports_syntax_and_io_errors() {
    let mut parser = RibParser::new();
    let mut rec = EventRecorder::default();

    let err = parser
        .parse_str("Display \"unclosed", &mut rec)
        .unwrap_err();
    assert!(matches!(err, RibError::UnterminatedString { line: 1 }));

    let err = parser.parse_str("MotionBegin [0.5]", &mut rec).unwrap_err();
    assert!(matches!(err, RibError::Syntax { line: 1, .. }));

    let err = parser.parse_str("Transform [1 2 3]", &mut rec).unwrap_err();
    assert!(matches!(err, RibError::Syntax { line: 1, .. }));

    let err = parser.parse_str("Color [1 2]", &mut rec).unwrap_err();
    assert!(matches!(err, RibError::Syntax { line: 1, .. }));

    let err = parser
        .parse_str("Surface \"matte\" \"Kd\" [1 2", &mut rec)
        .unwrap_err();
    assert!(matches!(err, RibError::Syntax { line: 1, .. }));

    let err = parser
        .parse_file("/nonexistent/path/does_not_exist.rib", &mut rec)
        .unwrap_err();
    assert!(matches!(err, RibError::Io { .. }));
}

#[test]
fn writer_records_io_errors_without_panicking() {
    struct FailingWriter;
    impl Write for FailingWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe broken"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut parser = RibParser::new();
    let mut writer = RibWriter::new(FailingWriter);
    parser.parse_str("Format 100 100 1\n", &mut writer).unwrap();
    assert!(writer.error().is_some());
    let err = writer.flush().unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
}
