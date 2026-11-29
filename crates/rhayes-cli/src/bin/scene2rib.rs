//! `scene2rib` — Generate the built-in teapot + checkerboard demo scene as a RIB file.

use rhayes_core::Color;
use rhayes_rib::{Param, ParamValue, RiCallbacks, RibWriter};
use std::env;
use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

fn draw_floor_quad(cb: &mut impl RiCallbacks, x: f32, z: f32, size: f32, y: f32) {
    let params = [Param {
        token: "P".to_owned(),
        value: ParamValue::Floats(vec![
            x,
            y,
            z,
            x,
            y,
            z + size,
            x + size,
            y,
            z + size,
            x + size,
            y,
            z,
        ]),
    }];
    cb.polygon(4, &params);
}

fn main() -> ExitCode {
    let mut output_file = "scene.rib".to_owned();
    for arg in env::args().skip(1) {
        if !arg.starts_with('-') {
            output_file = arg;
        }
    }

    let file = match File::create(&output_file) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("scene2rib: failed to open '{output_file}' for writing: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut cb = RibWriter::new(BufWriter::new(file));

    cb.begin(None);
    cb.display("output.png", "file", "rgb");
    cb.format(800, 600, 1.0);
    cb.pixel_samples(4.0, 4.0);
    cb.shading_rate(1.0);
    cb.projection("perspective", &[]);

    // Camera looking at teapot from above and front
    cb.transform_begin();
    cb.translate(0.0, 2.0, 8.0);
    cb.rotate(-15.0, 1.0, 0.0, 0.0);

    cb.world_begin();

    // Key light from upper right
    cb.transform_begin();
    cb.light_source(
        "pointlight",
        &[
            Param {
                token: "from".to_owned(),
                value: ParamValue::Floats(vec![8.0, 10.0, 8.0]),
            },
            Param {
                token: "intensity".to_owned(),
                value: ParamValue::Floats(vec![1.2]),
            },
        ],
    );
    cb.transform_end();

    // Fill light from left
    cb.transform_begin();
    cb.light_source(
        "pointlight",
        &[
            Param {
                token: "from".to_owned(),
                value: ParamValue::Floats(vec![-6.0, 5.0, 4.0]),
            },
            Param {
                token: "intensity".to_owned(),
                value: ParamValue::Floats(vec![0.5]),
            },
        ],
    );
    cb.transform_end();

    // Checkerboard floor
    let board_size = 8;
    let square_size = 1.0_f32;
    let floor_y = 0.0_f32;
    let offset = -(board_size as f32 * square_size) / 2.0;

    for i in 0..board_size {
        for j in 0..board_size {
            cb.transform_begin();
            if (i + j) % 2 == 0 {
                cb.color(Color::new(0.1, 0.7, 0.1));
            } else {
                cb.color(Color::new(0.8, 0.1, 0.1));
            }
            let xpos = offset + (i as f32) * square_size;
            let zpos = offset + (j as f32) * square_size;
            draw_floor_quad(&mut cb, xpos, zpos, square_size, floor_y);
            cb.transform_end();
        }
    }

    // Teapot
    cb.transform_begin();
    cb.translate(0.0, 0.0, 0.0);
    cb.rotate(-90.0, 1.0, 0.0, 0.0);
    cb.scale(0.4, 0.4, 0.4);
    cb.color(Color::new(0.9, 0.5, 0.2));
    cb.scale(1.0, 1.0, 4.0 / 3.0);
    cb.geometry("teapot", &[]);
    cb.transform_end();

    // Sphere with paintedplastic shader and texture
    cb.transform_begin();
    cb.translate(-2.5, 1.0, -2.0);
    cb.color(Color::WHITE);
    cb.surface(
        "paintedplastic",
        &[Param {
            token: "texturename".to_owned(),
            value: ParamValue::Strings(vec!["textures/uvgrid.png".to_owned()]),
        }],
    );
    cb.sphere(0.8, -0.8, 0.8, 360.0, &[]);
    cb.transform_end();

    // Sphere with randomgrid diagnostic shader
    cb.transform_begin();
    cb.translate(2.5, 1.0, -2.0);
    cb.surface("randomgrid", &[]);
    cb.sphere(0.8, -0.8, 0.8, 360.0, &[]);
    cb.transform_end();

    cb.world_end();
    cb.transform_end();
    cb.end();

    if let Err(e) = cb.flush() {
        eprintln!("scene2rib: write error: {e}");
        return ExitCode::FAILURE;
    }

    println!("Scene written to {output_file}");
    ExitCode::SUCCESS
}
