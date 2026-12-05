use proptest::prelude::*;
use rci_tensor::{
    Alignment, DType, Layout, QuantizationFormat, TensorError, TensorMetadata, TensorShape,
    TensorView, TensorViewMut,
};
use std::collections::BTreeSet;

fn shape(dimensions: &[usize]) -> TensorShape {
    TensorShape::new(dimensions).unwrap()
}

#[test]
fn scalar_and_empty_shapes_have_defined_storage() {
    let scalar = TensorMetadata::contiguous(DType::F32, shape(&[])).unwrap();
    assert_eq!(scalar.shape().elements(), 1);
    assert_eq!(scalar.storage_byte_len(), 4);
    let values = [42f32];
    let view = TensorView::new(&values, scalar).unwrap();
    assert_eq!(view.get(&[]), Some(&42.0));
    assert_eq!(view.get(&[0]), None);

    for dimensions in [&[0, usize::MAX, usize::MAX][..], &[usize::MAX, 0][..]] {
        let empty = TensorMetadata::contiguous(DType::F32, shape(dimensions)).unwrap();
        assert_eq!(empty.shape().elements(), 0);
        assert_eq!(empty.storage_byte_len(), 0);
        let mut data: [f32; 0] = [];
        let mut view = TensorViewMut::new(&mut data, empty).unwrap();
        assert_eq!(view.get(&vec![0; dimensions.len()]), None);
        assert_eq!(view.as_contiguous_slice_mut(), Some(&mut [][..]));
    }
}

#[test]
fn products_spans_and_byte_lengths_reject_overflow() {
    assert_eq!(
        TensorShape::new(&[usize::MAX, 2]),
        Err(TensorError::ArithmeticOverflow)
    );
    assert!(matches!(
        TensorShape::new(&[1; 33]),
        Err(TensorError::RankTooLarge { .. })
    ));
    assert_eq!(
        TensorMetadata::contiguous(DType::F32, shape(&[usize::MAX])),
        Err(TensorError::ArithmeticOverflow)
    );
    // Span multiplication, span addition, then conversion of span to bytes.
    for (dtype, dimensions, strides) in [
        (DType::U8, vec![3], vec![usize::MAX]),
        (DType::U8, vec![2], vec![usize::MAX]),
        (DType::F32, vec![2], vec![usize::MAX / 2]),
    ] {
        assert_eq!(
            TensorMetadata::strided(dtype, shape(&dimensions), &strides),
            Err(TensorError::ArithmeticOverflow)
        );
    }
}

#[test]
fn view_bounds_cover_padding_and_exclude_trailing_storage() {
    let metadata = TensorMetadata::strided(DType::F32, shape(&[2, 3]), &[5, 1]).unwrap();
    assert_eq!(metadata.logical_byte_len(), 24);
    assert_eq!(metadata.storage_byte_len(), 32);
    assert!(matches!(
        TensorView::new(&[0f32; 6], metadata.clone()),
        Err(TensorError::StorageTooSmall {
            required_bytes: 32,
            actual_bytes: 24
        })
    ));
    let values = [0f32, 1., 2., 99., 99., 3., 4., 5.];
    let view = TensorView::new(&values, metadata).unwrap();
    assert_eq!(view.get(&[1, 2]), Some(&5.));
    for index in [&[2, 0][..], &[0, 3][..], &[0][..], &[][..]] {
        assert_eq!(view.get(index), None);
    }
    assert!(view.as_contiguous_slice().is_none());
    let compact = TensorMetadata::contiguous(DType::F32, shape(&[2])).unwrap();
    assert_eq!(
        TensorView::new(&values, compact)
            .unwrap()
            .as_contiguous_slice(),
        Some(&values[..2])
    );
}

#[test]
fn transpose_and_padded_mutation_use_element_strides() {
    let mut values = [0i32; 8];
    let transposed = TensorMetadata::strided(DType::I32, shape(&[3, 2]), &[1, 3]).unwrap();
    {
        let mut view = TensorViewMut::new(&mut values, transposed).unwrap();
        *view.get_mut(&[2, 1]).unwrap() = 17;
        assert_eq!(view.as_view().get(&[2, 1]), Some(&17));
        assert!(view.as_contiguous_slice_mut().is_none());
        assert!(view.get_mut(&[3, 0]).is_none());
    }
    assert_eq!(values[5], 17);
    let padded = TensorMetadata::strided(DType::I32, shape(&[2, 3]), &[5, 1]).unwrap();
    *TensorViewMut::new(&mut values, padded)
        .unwrap()
        .get_mut(&[1, 2])
        .unwrap() = 23;
    assert_eq!(values[7], 23);
    assert_eq!(values[3..5], [0, 0]);
}

#[test]
fn broadcasts_are_readable_but_not_mutable() {
    let broadcast = TensorMetadata::strided(DType::F32, shape(&[3, 2]), &[0, 1]).unwrap();
    assert_eq!(broadcast.logical_byte_len(), 24);
    assert_eq!(broadcast.storage_byte_len(), 8);
    let mut data = [1f32, 2.];
    let view = TensorView::new(&data, broadcast.clone()).unwrap();
    assert_eq!(view.get(&[2, 1]), Some(&2.));
    assert!(matches!(
        TensorViewMut::new(&mut data, broadcast),
        Err(TensorError::UnsupportedMutableLayout)
    ));
    let overlapping = TensorMetadata::strided(DType::F32, shape(&[2, 2]), &[1, 1]).unwrap();
    assert!(matches!(
        TensorViewMut::new(&mut [0f32; 3], overlapping),
        Err(TensorError::UnsupportedMutableLayout)
    ));
}

#[test]
fn singleton_axes_do_not_prevent_contiguity() {
    let metadata =
        TensorMetadata::strided(DType::U8, shape(&[1, 3, 1]), &[usize::MAX, 1, 0]).unwrap();
    assert_eq!(metadata.layout(), Layout::Contiguous);
    let mut data = [1u8, 2, 3];
    let mut view = TensorViewMut::new(&mut data, metadata).unwrap();
    view.as_contiguous_slice_mut().unwrap()[2] = 4;
    assert_eq!(view.get(&[0, 2, 0]), Some(&4));
}

#[test]
fn wrong_dtype_and_stride_rank_fail_explicitly() {
    let metadata = TensorMetadata::contiguous(DType::F32, shape(&[2])).unwrap();
    assert!(matches!(
        TensorView::new(&[0i32; 2], metadata),
        Err(TensorError::DTypeMismatch {
            expected: DType::F32,
            actual: DType::I32
        })
    ));
    assert!(matches!(
        TensorMetadata::strided(DType::U8, shape(&[2, 3]), &[1]),
        Err(TensorError::RankMismatch { .. })
    ));
}

#[test]
fn packed_formats_expose_blocks_but_never_scalar_slices() {
    for (format, bytes) in [
        (QuantizationFormat::Q4_0, 18),
        (QuantizationFormat::Q4_1, 20),
        (QuantizationFormat::Q5_0, 22),
        (QuantizationFormat::Q5_1, 24),
        (QuantizationFormat::Q8_0, 34),
    ] {
        let dtype = DType::Quantized(format);
        assert_eq!(dtype.element_size(), None);
        assert_eq!(dtype.quantized_layout(), Some((32, bytes)));
        let block = dtype.quantized_block_metadata().unwrap();
        assert_eq!(block.format, format);
        assert_eq!(block.elements_per_block, Some(32));
        assert_eq!(block.encoded_bytes_per_block, Some(bytes));

        let metadata = TensorMetadata::contiguous(dtype, shape(&[32])).unwrap();
        assert_eq!(metadata.logical_byte_len(), bytes);
        assert_eq!(metadata.storage_byte_len(), bytes);
        assert_eq!(metadata.layout(), Layout::Contiguous);
        let long = TensorMetadata::contiguous(dtype, shape(&[2, 32])).unwrap();
        assert_eq!(long.storage_byte_len(), 2 * bytes);

        assert_eq!(
            TensorMetadata::contiguous(dtype, shape(&[3])),
            Err(TensorError::UnalignedQuantizedShape {
                elements: 3,
                block_elements: 32
            })
        );
        assert_eq!(
            TensorMetadata::strided(dtype, shape(&[2, 32]), &[64, 1]),
            Err(TensorError::UnsupportedDType(dtype))
        );
        assert!(matches!(
            TensorView::new(&[0u8; 18], metadata),
            Err(TensorError::DTypeMismatch {
                expected,
                actual: DType::U8
            }) if expected == dtype
        ));
    }
    for dtype in [DType::F16, DType::BF16] {
        let metadata = TensorMetadata::contiguous(dtype, shape(&[2])).unwrap();
        assert_eq!(metadata.storage_byte_len(), 4);
        assert!(matches!(
            TensorView::new(&[0u8; 4], metadata),
            Err(TensorError::DTypeMismatch { .. })
        ));
    }
}

#[test]
fn alignment_comes_from_actual_subslice_address() {
    #[repr(align(64))]
    struct Aligned([u8; 128]);
    let mut data = Aligned([0; 128]);
    let metadata = TensorMetadata::contiguous(DType::U8, shape(&[8])).unwrap();
    let required = Alignment::new(64).unwrap();
    let view = TensorView::with_alignment(&data.0, metadata.clone(), required).unwrap();
    assert!(view.alignment().bytes() >= 64);
    assert!(matches!(
        TensorView::with_alignment(&data.0[1..], metadata.clone(), required),
        Err(TensorError::Misaligned {
            required: 64,
            actual: 1
        })
    ));
    assert!(matches!(
        TensorViewMut::with_alignment(&mut data.0[1..], metadata, required),
        Err(TensorError::Misaligned { .. })
    ));
    for n in [0, 3, 6, usize::MAX] {
        assert_eq!(Alignment::new(n), Err(TensorError::InvalidAlignment(n)));
    }
}

/// Enumerate logical coordinates independently of the metadata implementation.
fn coordinates(dimensions: &[usize]) -> Vec<Vec<usize>> {
    let mut result = vec![Vec::new()];
    for &dimension in dimensions {
        result = result
            .into_iter()
            .flat_map(|prefix| {
                (0..dimension).map(move |i| {
                    let mut next = prefix.clone();
                    next.push(i);
                    next
                })
            })
            .collect();
    }
    result
}

proptest! {
    #[test]
    fn stride_overflow_matches_wide_storage_span(
        rows in 0usize..5, columns in 0usize..5,
        row_stride in any::<usize>(), column_stride in any::<usize>()
    ) {
        let wide_bytes = if rows == 0 || columns == 0 { 0 } else {
            (((rows - 1) as u128 * row_stride as u128)
                + ((columns - 1) as u128 * column_stride as u128) + 1) * 4
        };
        let result = TensorMetadata::strided(
            DType::F32, shape(&[rows, columns]), &[row_stride, column_stride]
        );
        if wide_bytes > usize::MAX as u128 {
            prop_assert_eq!(result, Err(TensorError::ArithmeticOverflow));
        } else {
            prop_assert_eq!(result.unwrap().storage_byte_len() as u128, wide_bytes);
        }
    }

    #[test]
    fn shape_products_match_wide_arithmetic(a in any::<usize>(), b in any::<usize>()) {
        let wide = (a as u128) * (b as u128);
        match TensorShape::new(&[a, b]) {
            Ok(shape) => prop_assert_eq!(shape.elements() as u128, wide),
            Err(error) => {
                prop_assert_eq!(error, TensorError::ArithmeticOverflow);
                prop_assert!(wide > usize::MAX as u128);
            }
        }
    }

    #[test]
    fn contiguous_views_match_logical_iteration(dimensions in prop::collection::vec(0usize..5, 0..5)) {
        let coordinates = coordinates(&dimensions);
        let shape = TensorShape::new(&dimensions).unwrap();
        prop_assert_eq!(shape.elements(), coordinates.len());
        let metadata = TensorMetadata::contiguous(DType::I32, shape).unwrap();
        let values: Vec<i32> = (0..coordinates.len() as i32).collect();
        let view = TensorView::new(&values, metadata).unwrap();
        for (expected, coordinate) in coordinates.iter().enumerate() {
            prop_assert_eq!(view.get(coordinate).copied(), Some(expected as i32));
        }
        prop_assert_eq!(view.as_contiguous_slice(), Some(values.as_slice()));
    }

    #[test]
    fn strided_spans_and_mutable_nonoverlap_match_enumeration(
        axes in prop::collection::vec((0usize..5, 0usize..32), 0..5)
    ) {
        let dimensions: Vec<_> = axes.iter().map(|&(dimension, _)| dimension).collect();
        let strides: Vec<_> = axes.iter().map(|&(_, stride)| stride).collect();
        let coordinates = coordinates(&dimensions);
        let offsets: Vec<usize> = coordinates.iter().map(|coordinate| {
            coordinate.iter().zip(&strides).map(|(i, stride)| i * stride).sum()
        }).collect();
        let expected_span = offsets.iter().max().map_or(0, |n| n + 1);
        let metadata = TensorMetadata::strided(DType::U8, shape(&dimensions), &strides).unwrap();
        prop_assert_eq!(metadata.storage_byte_len(), expected_span);
        prop_assert_eq!(metadata.logical_byte_len(), coordinates.len());
        let mut storage = vec![0u8; expected_span];
        let view = TensorView::new(&storage, metadata.clone()).unwrap();
        for (coordinate, &expected) in coordinates.iter().zip(&offsets) {
            prop_assert_eq!(view.metadata().element_offset(coordinate), Some(expected));
            prop_assert!(view.get(coordinate).is_some());
        }
        if TensorViewMut::new(&mut storage, metadata.clone()).is_ok() {
            prop_assert_eq!(offsets.iter().collect::<BTreeSet<_>>().len(), offsets.len());
        }
        if expected_span > 0 {
            prop_assert!(TensorView::new(&storage[..expected_span - 1], metadata).is_err());
        }
    }
}
