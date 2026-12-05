use rci_attention::{CausalConfig, KvCache, KvCacheConfig, KvCacheError, causal};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}
fn output<'a>(data: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(d)).unwrap()
}
fn config(max: usize, heads: usize, width: usize, layers: usize) -> KvCacheConfig {
    KvCacheConfig::new(max, heads, width, layers).unwrap()
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 2e-6 * (1. + b.abs()), "{a} != {b}");
}

#[test]
fn config_rejects_zero_dimensions_and_overflow() {
    for (context, heads, width, layers) in [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)]
    {
        assert_eq!(
            KvCacheConfig::new(context, heads, width, layers),
            Err(KvCacheError::InvalidConfig)
        );
    }
    assert_eq!(
        KvCacheConfig::new(usize::MAX, 2, 2, 1),
        Err(KvCacheError::ArithmeticOverflow)
    );
}

#[test]
fn allocation_and_append_are_bounded() {
    let c = config(4, 2, 1, 1);
    assert_eq!(
        KvCache::new(c, 63).err(),
        Some(KvCacheError::ByteLimit {
            required: 64,
            limit: 63
        })
    );
    let mut cache = KvCache::new(c, 64).unwrap();
    assert_eq!(cache.retained_bytes(), 64);
    assert_eq!(cache.used_bytes(), 0);

    let key = [1., 2.];
    let value = [3., 4.];
    cache
        .append(&[view(&key, &[1, 2, 1])], &[view(&value, &[1, 2, 1])])
        .unwrap();
    assert_eq!(cache.position(), 1);
    assert_eq!(cache.used_bytes(), 16);
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&key[..])
    );
    assert_eq!(
        cache.layer_values(0).unwrap().as_contiguous_slice(),
        Some(&value[..])
    );

    let more = [0.; 6];
    cache
        .append(&[view(&more, &[3, 2, 1])], &[view(&more, &[3, 2, 1])])
        .unwrap();
    assert_eq!(cache.position(), 4);
    assert_eq!(cache.used_bytes(), 64);

    let overflow = [0.; 2];
    assert_eq!(
        cache
            .append(
                &[view(&overflow, &[1, 2, 1])],
                &[view(&overflow, &[1, 2, 1])]
            )
            .err(),
        Some(KvCacheError::CapacityExceeded {
            requested: 5,
            capacity: 4
        })
    );
    assert_eq!(cache.position(), 4);
}

#[test]
fn append_validates_every_layer_before_writing_or_advancing() {
    let c = config(4, 1, 2, 2);
    let mut cache = KvCache::new(c, 128).unwrap();
    let good = [1., 2.];
    let bad = [3., 4., 5., 6., 7., 8.];
    assert_eq!(
        cache
            .append(&[view(&good, &[1, 1, 2])], &[view(&good, &[1, 1, 2])])
            .err(),
        Some(KvCacheError::LayerCount {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        cache
            .append(
                &[view(&good, &[1, 1, 2]), view(&bad, &[3, 1, 2])],
                &[view(&good, &[1, 1, 2]), view(&bad, &[3, 1, 2])]
            )
            .err(),
        Some(KvCacheError::RowCountMismatch {
            layer: 1,
            expected: 1,
            actual: 3
        })
    );
    assert_eq!(
        cache
            .append(
                &[view(&good, &[1, 1, 2]), view(&good, &[1, 2, 1])],
                &[view(&good, &[1, 1, 2]), view(&good, &[1, 2, 1])]
            )
            .err(),
        Some(KvCacheError::InvalidShape { layer: 1 })
    );
    assert_eq!(cache.position(), 0);
    assert!(cache.is_empty());
    for layer in 0..2 {
        assert_eq!(
            cache.layer_keys(layer).unwrap().as_contiguous_slice(),
            Some(&[][..])
        );
    }

    cache
        .append(
            &[view(&good, &[1, 1, 2]), view(&good, &[1, 1, 2])],
            &[view(&good, &[1, 1, 2]), view(&good, &[1, 1, 2])],
        )
        .unwrap();
    assert_eq!(cache.position(), 1);
    assert_eq!(
        cache.layer_keys(1).unwrap().as_contiguous_slice(),
        Some(&good[..])
    );
    assert_eq!(
        cache.layer_keys(2).err(),
        Some(KvCacheError::InvalidLayer {
            layer: 2,
            layers: 2
        })
    );
}

#[test]
fn zero_row_append_is_a_no_op() {
    let c = config(2, 1, 1, 1);
    let mut cache = KvCache::new(c, 16).unwrap();
    let empty = [0.; 0];
    assert_eq!(
        cache
            .append(&[view(&empty, &[0, 1, 1])], &[view(&empty, &[0, 1, 1])])
            .unwrap(),
        0
    );
    assert!(cache.is_empty());
    cache.reset();
    assert_eq!(cache.position(), 0);
}

#[test]
fn incremental_decode_matches_one_shot_causal_attention() {
    let (tokens, heads, kvheads, width) = (6usize, 4usize, 2usize, 3usize);
    let make = |n: usize, seed: usize| {
        (0..n)
            .map(|i| ((i * 13 + seed) % 31) as f32 / 7. - 2.)
            .collect::<Vec<_>>()
    };
    let q = make(tokens * heads * width, 1);
    let k = make(tokens * kvheads * width, 2);
    let v = make(tokens * kvheads * width, 5);
    let scale = 0.37;
    let mut expected = vec![0.; tokens * heads * width];
    let mut scratch = vec![0.; tokens];
    causal(
        &view(&q, &[tokens, heads, width]),
        &view(&k, &[tokens, kvheads, width]),
        &view(&v, &[tokens, kvheads, width]),
        CausalConfig::new(scale, 0, 0, tokens as u32).unwrap(),
        &mut scratch,
        &mut output(&mut expected, &[tokens, heads, width]),
    )
    .unwrap();

    let c = config(tokens, kvheads, width, 1);
    let mut cache = KvCache::new(c, (tokens * kvheads * width * 2 * 4) as u64).unwrap();
    let prefill = 2;
    cache
        .append(
            &[view(
                &k[..prefill * kvheads * width],
                &[prefill, kvheads, width],
            )],
            &[view(
                &v[..prefill * kvheads * width],
                &[prefill, kvheads, width],
            )],
        )
        .unwrap();
    let mut actual = vec![0.; tokens * heads * width];
    let mut scratch = vec![0.; tokens];
    causal(
        &view(&q[..prefill * heads * width], &[prefill, heads, width]),
        &cache.layer_keys(0).unwrap(),
        &cache.layer_values(0).unwrap(),
        CausalConfig::new(scale, 0, 0, tokens as u32).unwrap(),
        &mut scratch,
        &mut output(
            &mut actual[..prefill * heads * width],
            &[prefill, heads, width],
        ),
    )
    .unwrap();

    for position in prefill..tokens {
        let row = position;
        let next = position + 1;
        cache
            .append(
                &[view(
                    &k[row * kvheads * width..next * kvheads * width],
                    &[1, kvheads, width],
                )],
                &[view(
                    &v[row * kvheads * width..next * kvheads * width],
                    &[1, kvheads, width],
                )],
            )
            .unwrap();
        let mut one = [0.; 16];
        causal(
            &view(
                &q[row * heads * width..next * heads * width],
                &[1, heads, width],
            ),
            &cache.layer_keys(0).unwrap(),
            &cache.layer_values(0).unwrap(),
            CausalConfig::new(scale, position as u32, 0, tokens as u32).unwrap(),
            &mut scratch,
            &mut output(&mut one[..heads * width], &[1, heads, width]),
        )
        .unwrap();
        actual[row * heads * width..next * heads * width].copy_from_slice(&one[..heads * width]);
    }
    for index in 0..actual.len() {
        close(actual[index], expected[index]);
    }
}

#[test]
fn reset_retains_capacity_and_allows_reuse() {
    let c = config(2, 1, 1, 1);
    let mut cache = KvCache::new(c, 32).unwrap();
    let retained = cache.retained_bytes();
    cache
        .append(&[view(&[1.], &[1, 1, 1])], &[view(&[2.], &[1, 1, 1])])
        .unwrap();
    assert_eq!(cache.position(), 1);
    cache.reset();
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.retained_bytes(), retained);
    cache
        .append(&[view(&[3.], &[1, 1, 1])], &[view(&[4.], &[1, 1, 1])])
        .unwrap();
    assert_eq!(cache.layer_keys(0).unwrap().get(&[0, 0, 0]), Some(&3.));
    assert_eq!(cache.layer_values(0).unwrap().get(&[0, 0, 0]), Some(&4.));
}

#[test]
fn rewind_truncates_the_visible_prefix_and_reuses_rows() {
    let c = config(3, 1, 1, 1);
    let mut cache = KvCache::new(c, 24).unwrap();
    cache
        .append(
            &[view(&[1., 2., 3.], &[3, 1, 1])],
            &[view(&[10., 20., 30.], &[3, 1, 1])],
        )
        .unwrap();
    assert_eq!(cache.position(), 3);
    assert_eq!(cache.used_bytes(), 24);

    cache.rewind(2).unwrap();
    assert_eq!(cache.position(), 2);
    assert_eq!(cache.used_bytes(), 16);
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&[1., 2.][..])
    );
    assert_eq!(
        cache.layer_values(0).unwrap().as_contiguous_slice(),
        Some(&[10., 20.][..])
    );

    cache.rewind(2).unwrap();
    assert_eq!(
        cache.rewind(4),
        Err(KvCacheError::RewindBeyondPosition {
            requested: 4,
            position: 2
        })
    );
    assert_eq!(cache.position(), 2);

    cache
        .append(&[view(&[9.], &[1, 1, 1])], &[view(&[90.], &[1, 1, 1])])
        .unwrap();
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&[1., 2., 9.][..])
    );
    assert_eq!(
        cache.layer_values(0).unwrap().as_contiguous_slice(),
        Some(&[10., 20., 90.][..])
    );
    cache.rewind(0).unwrap();
    assert!(cache.is_empty());
}

#[test]
fn rewind_rejects_a_staged_transaction() {
    let c = config(2, 1, 1, 1);
    let mut cache = KvCache::new(c, 16).unwrap();
    cache
        .stage(0, &view(&[1.], &[1, 1, 1]), &view(&[2.], &[1, 1, 1]))
        .unwrap();
    assert_eq!(cache.rewind(0), Err(KvCacheError::StagingInProgress));
    assert!(cache.has_staged());
    assert_eq!(cache.position(), 0);
}

#[test]
fn staged_rows_are_visible_per_layer_and_commit_is_all_or_nothing() {
    let c = config(4, 1, 2, 2);
    let mut cache = KvCache::new(c, 128).unwrap();
    let first = [1., 2.];
    let second = [3., 4.];
    cache
        .stage(0, &view(&first, &[1, 1, 2]), &view(&first, &[1, 1, 2]))
        .unwrap();
    assert!(cache.has_staged());
    assert_eq!(cache.staged_rows(), 1);
    assert_eq!(cache.position(), 0);
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&[][..])
    );
    assert_eq!(
        cache.layer_keys_staged(0).unwrap().as_contiguous_slice(),
        Some(&first[..])
    );
    assert_eq!(
        cache.layer_keys_staged(1).unwrap().as_contiguous_slice(),
        Some(&[][..])
    );
    assert_eq!(
        cache.commit().err(),
        Some(KvCacheError::IncompleteStage {
            expected: 2,
            staged: 1
        })
    );
    assert_eq!(cache.position(), 0);

    cache
        .stage(1, &view(&second, &[1, 1, 2]), &view(&second, &[1, 1, 2]))
        .unwrap();
    assert_eq!(
        cache.layer_keys_staged(1).unwrap().as_contiguous_slice(),
        Some(&second[..])
    );
    assert_eq!(cache.commit().unwrap(), 1);
    assert!(!cache.has_staged());
    assert_eq!(cache.position(), 1);
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&first[..])
    );
    assert_eq!(
        cache.layer_values(1).unwrap().as_contiguous_slice(),
        Some(&second[..])
    );
}

#[test]
fn abort_staged_discards_uncommitted_rows_below_the_cursor() {
    let c = config(3, 1, 1, 1);
    let mut cache = KvCache::new(c, 64).unwrap();
    let prefix = [7.];
    cache
        .append(&[view(&prefix, &[1, 1, 1])], &[view(&prefix, &[1, 1, 1])])
        .unwrap();
    let staged = [9.];
    cache
        .stage(0, &view(&staged, &[1, 1, 1]), &view(&staged, &[1, 1, 1]))
        .unwrap();
    assert_eq!(
        cache.layer_keys_staged(0).unwrap().as_contiguous_slice(),
        Some(&[7., 9.][..])
    );
    cache.abort_staged();
    assert_eq!(cache.position(), 1);
    assert!(!cache.has_staged());
    assert_eq!(
        cache.layer_keys_staged(0).unwrap().as_contiguous_slice(),
        Some(&prefix[..])
    );

    let next = [5.];
    cache
        .stage(0, &view(&next, &[1, 1, 1]), &view(&next, &[1, 1, 1]))
        .unwrap();
    cache.commit().unwrap();
    assert_eq!(
        cache.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&[7., 5.][..])
    );
}

#[test]
fn staged_transactions_reject_duplicates_mixed_append_and_bad_rows() {
    let c = config(2, 1, 1, 1);
    let mut cache = KvCache::new(c, 32).unwrap();
    let one = [1.];
    let two = [1., 2.];
    cache
        .stage(0, &view(&one, &[1, 1, 1]), &view(&one, &[1, 1, 1]))
        .unwrap();
    assert_eq!(
        cache
            .stage(0, &view(&one, &[1, 1, 1]), &view(&one, &[1, 1, 1]))
            .err(),
        Some(KvCacheError::DuplicateStage { layer: 0 })
    );
    assert_eq!(
        cache
            .append(&[view(&one, &[1, 1, 1])], &[view(&one, &[1, 1, 1])])
            .err(),
        Some(KvCacheError::StagingInProgress)
    );
    assert_eq!(cache.staged_rows(), 1);
    cache.abort_staged();

    assert_eq!(
        cache
            .stage(0, &view(&one, &[1, 1, 1]), &view(&two, &[2, 1, 1]))
            .err(),
        Some(KvCacheError::RowCountMismatch {
            layer: 0,
            expected: 1,
            actual: 2
        })
    );
    assert!(!cache.has_staged());
    assert_eq!(cache.position(), 0);
}

#[test]
fn fork_copies_prefix_and_rejects_staged_transactions() {
    let c = config(4, 2, 1, 2);
    let mut cache = KvCache::new(c, 4096).unwrap();
    let k0 = [1., 2.];
    let k1 = [5., 6.];
    let v0 = [3., 4.];
    let v1 = [7., 8.];
    cache
        .append(
            &[view(&k0, &[1, 2, 1]), view(&k1, &[1, 2, 1])],
            &[view(&v0, &[1, 2, 1]), view(&v1, &[1, 2, 1])],
        )
        .unwrap();

    let mut fork = cache.fork_prefix(4096).unwrap();
    assert_eq!(fork.position(), 1);
    assert_eq!(
        fork.layer_keys(0).unwrap().as_contiguous_slice(),
        Some(&k0[..])
    );
    assert_eq!(
        fork.layer_values(1).unwrap().as_contiguous_slice(),
        Some(&v1[..])
    );

    let nk0 = [9., 10.];
    let nk1 = [11., 12.];
    let nv0 = [13., 14.];
    let nv1 = [15., 16.];
    fork.append(
        &[view(&nk0, &[1, 2, 1]), view(&nk1, &[1, 2, 1])],
        &[view(&nv0, &[1, 2, 1]), view(&nv1, &[1, 2, 1])],
    )
    .unwrap();
    assert_eq!(fork.position(), 2);
    assert_eq!(cache.position(), 1);
    assert_eq!(
        fork.layer_keys(1).unwrap().as_contiguous_slice(),
        Some(&[5., 6., 11., 12.][..])
    );
    assert_eq!(
        cache.layer_keys(1).unwrap().as_contiguous_slice(),
        Some(&k1[..])
    );

    cache
        .stage(0, &view(&k0, &[1, 2, 1]), &view(&v0, &[1, 2, 1]))
        .unwrap();
    assert_eq!(
        cache.fork_prefix(4096).err(),
        Some(KvCacheError::StagingInProgress)
    );
}
