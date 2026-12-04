use rci_kernels::{
    KernelError,
    registry::{Backend, KernelRegistry, Request},
    scalar,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn metadata(shape: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(shape).unwrap()).unwrap()
}
fn view<'a>(bytes: &'a [f32], shape: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(bytes, metadata(shape)).unwrap()
}
fn output<'a>(bytes: &'a mut [f32], shape: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(bytes, metadata(shape)).unwrap()
}

#[test]
fn original_operations_execute_the_reported_scalar_implementation() {
    let registry = KernelRegistry::new();
    let a = view(&[1., 2., 3.], &[3]);
    let b = view(&[4., 5., 6.], &[3]);
    let mut data = [99.; 3];
    let result = registry
        .run(Request::Add {
            a: &a,
            b: &b,
            out: &mut output(&mut data, &[3]),
        })
        .unwrap();
    assert_eq!(data, [5., 7., 9.]);
    assert_eq!(result.report.selected.id, "scalar.f32.add");
    assert_eq!(result.scalar_value, None);
    let result = registry
        .run(Request::Multiply {
            a: &a,
            b: &b,
            out: &mut output(&mut data, &[3]),
        })
        .unwrap();
    assert_eq!(data, [4., 10., 18.]);
    assert_eq!(result.report.selected.id, "scalar.f32.multiply");
    let result = registry
        .run(Request::Scale {
            input: &a,
            factor: 2.,
            out: &mut output(&mut data, &[3]),
        })
        .unwrap();
    assert_eq!(data, [2., 4., 6.]);
    assert_eq!(result.report.selected.id, "scalar.f32.scale");
    let result = registry.run(Request::Dot { a: &a, b: &b }).unwrap();
    assert_eq!(result.scalar_value, Some(32.));
    assert_eq!(result.report.selected.id, "scalar.f32.dot");
    let matrix = view(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let mut y = [99.; 2];
    let result = registry
        .run(Request::Gemv {
            a: &matrix,
            x: &b,
            out: &mut output(&mut y, &[2]),
        })
        .unwrap();
    assert_eq!(y, [32., 77.]);
    assert_eq!(result.report.selected.id, "scalar.f32.gemv");
    let right = view(&[1., 0., 0., 1., 1., 1.], &[3, 2]);
    let mut c = [99.; 4];
    let result = registry
        .run(Request::Gemm {
            a: &matrix,
            b: &right,
            out: &mut output(&mut c, &[2, 2]),
        })
        .unwrap();
    assert_eq!(c, [4., 5., 10., 11.]);
    assert_eq!(result.report.selected.id, "scalar.f32.gemm");
    let mut expected = [0.; 3];
    scalar::rms_norm(&a, &b, 1e-5, &mut output(&mut expected, &[3])).unwrap();
    let result = registry
        .run(Request::RmsNorm {
            input: &a,
            weight: &b,
            epsilon: 1e-5,
            out: &mut output(&mut data, &[3]),
        })
        .unwrap();
    assert_eq!(data, expected);
    assert_eq!(result.report.selected.id, "scalar.f32.rms_norm");
    assert_eq!(result.report.selected.backend, Backend::Scalar);
    assert_eq!(registry.descriptors().count(), 25);
    assert_eq!(registry.hardware_info().compiled_kernels.len(), 25);
    assert!(registry.descriptors().all(|d| d.backend == Backend::Scalar
        && d.required_features.is_empty()
        && d.workspace_bytes == 0));
}

#[test]
fn selection_preview_is_serializable_and_does_not_write_output() {
    let registry = KernelRegistry::new();
    let a = view(&[1., 2.], &[2]);
    let mut data = [42.; 2];
    let report = registry
        .select(&Request::Scale {
            input: &a,
            factor: 3.,
            out: &mut output(&mut data, &[2]),
        })
        .unwrap();
    assert_eq!(data, [42.; 2]);
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["selected"]["id"], "scalar.f32.scale");
    assert_eq!(json["selected"]["backend"], "scalar");
    assert_eq!(json["selected"]["threading"], "single_threaded");
    assert_eq!(json["workload"]["dimensions"], serde_json::json!([2]));
}

#[test]
fn invalid_requests_fail_before_selection_or_writes() {
    let registry = KernelRegistry::new();
    let a = view(&[1., 2.], &[2]);
    let short = view(&[1.], &[1]);
    let mut data = [42.; 2];
    assert!(matches!(
        registry.run(Request::Add {
            a: &a,
            b: &short,
            out: &mut output(&mut data, &[2])
        }),
        Err(KernelError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        registry.run(Request::RmsNorm {
            input: &a,
            weight: &a,
            epsilon: 0.,
            out: &mut output(&mut data, &[2])
        }),
        Err(KernelError::InvalidEpsilon)
    ));
    assert!(matches!(
        registry.run(Request::Gemm {
            a: &a,
            b: &a,
            out: &mut output(&mut data, &[2])
        }),
        Err(KernelError::InvalidRank { .. })
    ));
    assert_eq!(data, [42.; 2]);
}

#[test]
fn strided_and_empty_requests_use_scalar_fallback() {
    let registry = KernelRegistry::new();
    let a = TensorView::new(
        &[1., 99., 2., 99., 3.],
        TensorMetadata::strided(DType::F32, TensorShape::new(&[3]).unwrap(), &[2]).unwrap(),
    )
    .unwrap();
    let result = registry.run(Request::Dot { a: &a, b: &a }).unwrap();
    assert_eq!(result.scalar_value, Some(14.));
    assert_eq!(result.report.selected.id, "scalar.f32.dot");
    let a = view(&[], &[2, 0]);
    let b = view(&[], &[0, 3]);
    let mut data = [f32::NAN; 6];
    let result = registry
        .run(Request::Gemm {
            a: &a,
            b: &b,
            out: &mut output(&mut data, &[2, 3]),
        })
        .unwrap();
    assert_eq!(data, [0.; 6]);
    assert_eq!(result.report.workload.dimensions, [2, 0, 3]);
}
