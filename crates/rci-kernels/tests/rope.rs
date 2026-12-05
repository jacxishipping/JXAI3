use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request},
    rope::{RopeConfig, RopeLayout, RopePositions},
    scalar,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn config(width: usize, layout: RopeLayout) -> RopeConfig {
    RopeConfig::new(width, 10000., 1., 4096, layout).unwrap()
}
fn close(a: f32, b: f64) {
    assert!(
        (f64::from(a) - b).abs() <= 2e-6 * (1. + b.abs()),
        "{a} != {b}"
    );
}

#[test]
fn both_layouts_match_independent_complex_rotation_across_shapes_and_positions() {
    for layout in [RopeLayout::Interleaved, RopeLayout::SplitHalf] {
        for rotary in [2, 4, 8] {
            for heads in [1, 3] {
                let width = rotary + 3;
                let positions = [0, 1, 37, 4095];
                let dims = [positions.len(), heads, width];
                let data: Vec<f32> = (0..dims.iter().product())
                    .map(|i| (i % 23) as f32 / 7. - 1.5)
                    .collect();
                let input = TensorView::new(&data, meta(&dims)).unwrap();
                let mut output = vec![99.; data.len()];
                let cfg = RopeConfig::new(rotary, 1234., 2.5, 4096, layout).unwrap();
                let report = KernelRegistry::new()
                    .run(Request::Rope {
                        input: &input,
                        positions: RopePositions::Explicit(&positions),
                        config: cfg,
                        out: &mut TensorViewMut::new(&mut output, meta(&dims)).unwrap(),
                    })
                    .unwrap()
                    .report;
                assert_eq!(report.selected.id, "scalar.f32.rope");
                assert_eq!(report.workload.dimensions, dims);
                for (t, &position) in positions.iter().enumerate() {
                    for h in 0..heads {
                        let offset = (t * heads + h) * width;
                        for j in 0..rotary / 2 {
                            let (a, b) = match layout {
                                RopeLayout::Interleaved => (j * 2, j * 2 + 1),
                                RopeLayout::SplitHalf => (j, j + rotary / 2),
                            };
                            let theta = f64::from(position)
                                / 2.5
                                / 1234f64.powf((2 * j) as f64 / rotary as f64);
                            let x = f64::from(data[offset + a]);
                            let y = f64::from(data[offset + b]);
                            close(output[offset + a], x * theta.cos() - y * theta.sin());
                            close(output[offset + b], x * theta.sin() + y * theta.cos());
                            close(
                                output[offset + a] * output[offset + a]
                                    + output[offset + b] * output[offset + b],
                                x * x + y * y,
                            );
                        }
                        assert_eq!(
                            &output[offset + rotary..offset + width],
                            &data[offset + rotary..offset + width]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hand_computed_pairing_and_position_zero_identity() {
    for layout in [RopeLayout::Interleaved, RopeLayout::SplitHalf] {
        let input = TensorView::new(&[1., 2., 3., 4., 5.], meta(&[1, 1, 5])).unwrap();
        let mut output = [99.; 5];
        scalar::rope(
            &input,
            RopePositions::Explicit(&[0]),
            config(4, layout),
            &mut TensorViewMut::new(&mut output, meta(&[1, 1, 5])).unwrap(),
        )
        .unwrap();
        assert_eq!(output, [1., 2., 3., 4., 5.]);
        scalar::rope(
            &input,
            RopePositions::Explicit(&[1]),
            config(4, layout),
            &mut TensorViewMut::new(&mut output, meta(&[1, 1, 5])).unwrap(),
        )
        .unwrap();
        let other = match layout {
            RopeLayout::Interleaved => 2.,
            RopeLayout::SplitHalf => 3.,
        };
        close(output[0], 1f64.cos() - other * 1f64.sin());
        assert_eq!(output[4], 5.);
    }
}

#[test]
fn explicit_and_contiguous_positions_match_including_large_u32_values() {
    let input = TensorView::new(&[1.; 12], meta(&[3, 1, 4])).unwrap();
    let registry = KernelRegistry::new();
    for start in [0, 99, u32::MAX - 3] {
        let positions = [start, start + 1, start + 2];
        let cfg = RopeConfig::new(
            4,
            f32::MAX,
            f32::MIN_POSITIVE,
            u32::MAX,
            RopeLayout::SplitHalf,
        )
        .unwrap();
        let mut a = [0.; 12];
        let mut b = [0.; 12];
        scalar::rope(
            &input,
            RopePositions::Explicit(&positions),
            cfg,
            &mut TensorViewMut::new(&mut a, meta(&[3, 1, 4])).unwrap(),
        )
        .unwrap();
        registry
            .run(Request::Rope {
                input: &input,
                positions: RopePositions::Contiguous { start },
                config: cfg,
                out: &mut TensorViewMut::new(&mut b, meta(&[3, 1, 4])).unwrap(),
            })
            .unwrap();
        assert_eq!(a, b);
        assert!(a.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn strided_broadcast_input_and_padded_output_preserve_unused_storage() {
    let dims = TensorShape::new(&[2, 2, 5]).unwrap();
    let input = TensorView::new(
        &[1., 99., 2., 99., 3., 99., 4., 99., 5.],
        TensorMetadata::strided(DType::F32, dims.clone(), &[0, 0, 2]).unwrap(),
    )
    .unwrap();
    let mut data = [99.; 30];
    scalar::rope(
        &input,
        RopePositions::Explicit(&[0, 1]),
        config(4, RopeLayout::Interleaved),
        &mut TensorViewMut::new(
            &mut data,
            TensorMetadata::strided(DType::F32, dims, &[14, 7, 1]).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(&data[0..5], &[1., 2., 3., 4., 5.]);
    assert_eq!(&data[7..12], &[1., 2., 3., 4., 5.]);
    close(data[14], 1f64.cos() - 2. * 1f64.sin());
    assert_eq!(data[18], 5.);
    for i in [5, 6, 12, 13, 19, 20, 26, 27, 28, 29] {
        assert_eq!(data[i], 99.);
    }
}

#[test]
fn invalid_configuration_positions_and_shapes_fail_without_writes_or_selection() {
    for (width, base, scale, context) in [
        (0, 10000., 1., 8),
        (3, 10000., 1., 8),
        (2, 1., 1., 8),
        (2, 0., 1., 8),
        (2, f32::INFINITY, 1., 8),
        (2, f32::NAN, 1., 8),
        (2, 10000., 0., 8),
        (2, 10000., -1., 8),
        (2, 10000., f32::INFINITY, 8),
        (2, 10000., f32::NAN, 8),
        (2, 10000., 1., 0),
    ] {
        assert!(matches!(
            RopeConfig::new(width, base, scale, context, RopeLayout::Interleaved),
            Err(KernelError::InvalidRopeConfig(_))
        ));
    }
    let input = TensorView::new(&[1.; 8], meta(&[2, 1, 4])).unwrap();
    let registry = KernelRegistry::new();
    for positions in [
        RopePositions::Explicit(&[0]),
        RopePositions::Explicit(&[0, 4096]),
        RopePositions::Contiguous { start: 4095 },
        RopePositions::Contiguous { start: u32::MAX },
    ] {
        let mut data = [99.; 8];
        assert!(
            scalar::rope(
                &input,
                positions,
                config(4, RopeLayout::Interleaved),
                &mut TensorViewMut::new(&mut data, meta(&[2, 1, 4])).unwrap()
            )
            .is_err()
        );
        assert!(
            registry
                .select(&Request::Rope {
                    input: &input,
                    positions,
                    config: config(4, RopeLayout::Interleaved),
                    out: &mut TensorViewMut::new(&mut data, meta(&[2, 1, 4])).unwrap()
                })
                .is_err()
        );
        assert_eq!(data, [99.; 8]);
    }
    let mut data = [99.; 8];
    for dims in [&[2, 4][..], &[2, 2, 2]] {
        assert!(
            scalar::rope(
                &TensorView::new(&[1.; 8], meta(dims)).unwrap(),
                RopePositions::Explicit(&[0, 1]),
                config(4, RopeLayout::SplitHalf),
                &mut TensorViewMut::new(&mut data, meta(&[2, 1, 4])).unwrap()
            )
            .is_err()
        );
    }
    assert!(
        scalar::rope(
            &input,
            RopePositions::Explicit(&[0, 1]),
            config(4, RopeLayout::SplitHalf),
            &mut TensorViewMut::new(&mut data, meta(&[1, 2, 4])).unwrap()
        )
        .is_err()
    );
    assert_eq!(data, [99.; 8]);
}

#[test]
fn empty_axes_still_validate_positions_and_reject_range_overflow_without_iteration() {
    for dims in [[0, usize::MAX, 4], [2, 0, 4]] {
        let input = TensorView::new(&[], meta(&dims)).unwrap();
        let mut data = [];
        scalar::rope(
            &input,
            RopePositions::Contiguous { start: 0 },
            config(4, RopeLayout::Interleaved),
            &mut TensorViewMut::new(&mut data, meta(&dims)).unwrap(),
        )
        .unwrap();
        assert!(
            scalar::rope(
                &input,
                RopePositions::Contiguous { start: 4096 },
                config(4, RopeLayout::Interleaved),
                &mut TensorViewMut::new(&mut data, meta(&dims)).unwrap()
            )
            .is_err()
        );
    }
    let input = TensorView::new(&[], meta(&[3, 0, 4])).unwrap();
    let cfg = RopeConfig::new(4, 10000., 1., u32::MAX, RopeLayout::Interleaved).unwrap();
    assert_eq!(
        scalar::rope(
            &input,
            RopePositions::Contiguous {
                start: u32::MAX - 1
            },
            cfg,
            &mut TensorViewMut::new(&mut [], meta(&[3, 0, 4])).unwrap()
        )
        .unwrap_err(),
        KernelError::RopePositionOverflow
    );
    assert!(
        scalar::rope(
            &input,
            RopePositions::Explicit(&[0, 1, u32::MAX]),
            cfg,
            &mut TensorViewMut::new(&mut [], meta(&[3, 0, 4])).unwrap()
        )
        .is_err()
    );
}

#[test]
fn explicit_frequency_scales_and_amplitude_match_independent_rotation() {
    let width = 4;
    let layout = RopeLayout::SplitHalf;
    let cfg =
        RopeConfig::with_frequency_scales(width, 10000., 1., 64, layout, &[2.0, 0.5], 3.0).unwrap();
    assert_eq!(cfg.frequency_scales(), &[2.0, 0.5]);
    assert_eq!(cfg.amplitude(), 3.0);

    let position = 7u32;
    let data = [1.0f32, 2.0, 3.0, 4.0];
    let input = TensorView::new(&data, meta(&[1, 1, width])).unwrap();
    let mut output = [0f32; 4];
    scalar::rope(
        &input,
        RopePositions::Explicit(&[position]),
        cfg,
        &mut TensorViewMut::new(&mut output, meta(&[1, 1, width])).unwrap(),
    )
    .unwrap();
    for (pair, scale) in [2.0f64, 0.5].into_iter().enumerate() {
        let theta = f64::from(position) * 10000f64.powf(-2.0 * pair as f64 / width as f64) * scale;
        let (sin, cos) = (theta.sin() * 3.0, theta.cos() * 3.0);
        let (a, b) = (pair, pair + width / 2);
        close(
            output[a],
            f64::from(data[a]) * cos - f64::from(data[b]) * sin,
        );
        close(
            output[b],
            f64::from(data[a]) * sin + f64::from(data[b]) * cos,
        );
    }
}

#[test]
fn yarn_and_dynamic_ntk_configurations_are_explicit_and_finite() {
    let yarn = RopeConfig::yarn(8, 10000., 2048, 4096, 32., 1., RopeLayout::SplitHalf).unwrap();
    assert_eq!(yarn.frequency_scales().len(), 4);
    assert_eq!(yarn.frequency_scales()[0], 1.0);
    assert!(yarn.frequency_scales()[3] < 1.0);
    assert!(yarn.amplitude() > 1.0);

    let dynamic = RopeConfig::dynamic_ntk(8, 10000., 2048, 4096, RopeLayout::Interleaved).unwrap();
    let expected = 10000.0 * 2.0f32.powf(8.0 / 6.0);
    close(dynamic.base(), f64::from(expected));
    assert_eq!(dynamic.context_length(), 4096);

    for invalid in [
        RopeConfig::with_frequency_scales(4, 10000., 1., 8, RopeLayout::Interleaved, &[1.0], 1.0),
        RopeConfig::with_frequency_scales(
            4,
            10000.,
            1.,
            8,
            RopeLayout::Interleaved,
            &[1.0, 0.0],
            1.0,
        ),
        RopeConfig::with_frequency_scales(
            4,
            10000.,
            1.,
            8,
            RopeLayout::Interleaved,
            &[1.0, 1.0],
            0.0,
        ),
        RopeConfig::yarn(8, 10000., 0, 4096, 32., 1., RopeLayout::Interleaved),
        RopeConfig::yarn(8, 10000., 2048, 4096, 1., 32., RopeLayout::Interleaved),
        RopeConfig::dynamic_ntk(2, 10000., 2048, 4096, RopeLayout::Interleaved),
    ] {
        assert!(matches!(invalid, Err(KernelError::InvalidRopeConfig(_))));
    }
}
