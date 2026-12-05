use rci_attention::{KvCacheAccess, KvCacheError, PagedKvCache, PagedKvCacheConfig};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView};

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}
fn config(
    context: usize,
    block: usize,
    heads: usize,
    width: usize,
    layers: usize,
) -> PagedKvCacheConfig {
    PagedKvCacheConfig::new(context, block, heads, width, layers).unwrap()
}

#[test]
fn config_rejects_zero_dimensions_and_overflow() {
    for (context, block, heads, width, layers) in [
        (0, 1, 1, 1, 1),
        (1, 0, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 1, 1, 0),
    ] {
        assert_eq!(
            PagedKvCacheConfig::new(context, block, heads, width, layers),
            Err(KvCacheError::InvalidConfig)
        );
    }
    assert_eq!(
        PagedKvCacheConfig::new(usize::MAX, 3, 2, 2, 1),
        Err(KvCacheError::ArithmeticOverflow)
    );
    let c = config(5, 2, 1, 1, 1);
    assert_eq!(c.max_blocks().unwrap(), 3);
    assert_eq!(c.block_bytes().unwrap(), 16);
}

#[test]
fn blocks_are_allocated_lazily_and_append_copies_across_boundaries() {
    let c = config(6, 2, 1, 2, 2);
    let mut cache = PagedKvCache::new(c, 4096).unwrap();
    assert_eq!(cache.allocated_blocks(), 0);
    assert_eq!(cache.retained_bytes(), 0);

    let first = [1., 2., 3., 4.];
    let first_v = [10., 20., 30., 40.];
    cache
        .append(
            &[view(&first, &[1, 1, 2]), view(&first, &[1, 1, 2])],
            &[view(&first_v, &[1, 1, 2]), view(&first_v, &[1, 1, 2])],
        )
        .unwrap();
    assert_eq!(cache.position(), 1);
    assert_eq!(cache.allocated_blocks(), 1);
    assert_eq!(cache.block_table(), &[0]);
    assert_eq!(cache.retained_bytes(), c.block_bytes().unwrap());

    let second = [5., 6., 7., 8., 9., 10., 11., 12.];
    let second_v = [50., 60., 70., 80., 90., 100., 110., 120.];
    cache
        .append(
            &[view(&second, &[2, 1, 2]), view(&second, &[2, 1, 2])],
            &[view(&second_v, &[2, 1, 2]), view(&second_v, &[2, 1, 2])],
        )
        .unwrap();
    assert_eq!(cache.position(), 3);
    assert_eq!(cache.allocated_blocks(), 2);
    assert_eq!(cache.block_table(), &[0, 1]);
    assert_eq!(cache.used_bytes(), 3 * 2 * 2 * 2 * 4);

    let expected_keys = [1., 2., 5., 6., 7., 8.];
    let expected_values = [10., 20., 50., 60., 70., 80.];
    for layer in 0..2 {
        assert_eq!(cache.materialize_layer_keys(layer).unwrap(), expected_keys);
        assert_eq!(
            cache.materialize_layer_values(layer).unwrap(),
            expected_values
        );
    }
}

#[test]
fn rejected_append_leaves_state_untouched() {
    let c = config(4, 2, 1, 1, 1);
    let mut cache = PagedKvCache::new(c, 4096).unwrap();
    let data = [1., 2., 3., 4.];
    assert_eq!(
        cache.append(&[], &[]),
        Err(KvCacheError::LayerCount {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        cache.append(&[view(&data, &[2, 1, 1])], &[view(&data, &[3, 1, 1])]),
        Err(KvCacheError::RowCountMismatch {
            layer: 0,
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(
        cache.append(&[view(&data, &[2, 2, 1])], &[view(&data, &[2, 2, 1])]),
        Err(KvCacheError::InvalidShape { layer: 0 })
    );
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.allocated_blocks(), 0);
    assert_eq!(cache.retained_bytes(), 0);

    let five = [0.; 5];
    assert_eq!(
        cache.append(&[view(&five, &[5, 1, 1])], &[view(&five, &[5, 1, 1])]),
        Err(KvCacheError::CapacityExceeded {
            requested: 5,
            capacity: 4
        })
    );
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.allocated_blocks(), 0);
}

#[test]
fn byte_limit_is_enforced_before_allocation() {
    let c = config(4, 2, 1, 1, 1);
    assert_eq!(
        PagedKvCache::new(c, 15).err(),
        Some(KvCacheError::ByteLimit {
            required: 16,
            limit: 15
        })
    );
    let mut cache = PagedKvCache::new(c, 16).unwrap();
    let two = [1., 2.];
    cache
        .append(&[view(&two, &[2, 1, 1])], &[view(&two, &[2, 1, 1])])
        .unwrap();
    assert_eq!(cache.position(), 2);
    assert_eq!(cache.retained_bytes(), 16);
    let one = [3.];
    assert_eq!(
        cache.append(&[view(&one, &[1, 1, 1])], &[view(&one, &[1, 1, 1])]),
        Err(KvCacheError::ByteLimit {
            required: 32,
            limit: 16
        })
    );
    let three = [3., 4., 5.];
    assert_eq!(cache.position(), 2);
    assert_eq!(cache.allocated_blocks(), 1);

    let mut roomy = PagedKvCache::new(c, 4096).unwrap();
    roomy
        .append(&[view(&two, &[2, 1, 1])], &[view(&two, &[2, 1, 1])])
        .unwrap();
    assert_eq!(
        roomy.append(&[view(&three, &[3, 1, 1])], &[view(&three, &[3, 1, 1])]),
        Err(KvCacheError::CapacityExceeded {
            requested: 5,
            capacity: 4
        })
    );
}

#[test]
fn rewind_releases_trailing_blocks_and_reuses_them() {
    let c = config(6, 2, 1, 1, 1);
    let mut cache = PagedKvCache::new(c, 4096).unwrap();
    let four = [1., 2., 3., 4.];
    cache
        .append(&[view(&four, &[4, 1, 1])], &[view(&four, &[4, 1, 1])])
        .unwrap();
    assert_eq!(cache.allocated_blocks(), 2);
    assert_eq!(cache.block_table(), &[0, 1]);

    cache.rewind(1).unwrap();
    assert_eq!(cache.position(), 1);
    assert_eq!(cache.allocated_blocks(), 1);
    assert_eq!(cache.block_table(), &[0]);
    assert_eq!(cache.materialize_layer_keys(0).unwrap(), vec![1.]);

    assert_eq!(
        cache.rewind(2),
        Err(KvCacheError::RewindBeyondPosition {
            requested: 2,
            position: 1
        })
    );

    let five = [5., 6., 7., 8.];
    cache
        .append(&[view(&five, &[4, 1, 1])], &[view(&five, &[4, 1, 1])])
        .unwrap();
    assert_eq!(cache.position(), 5);
    assert_eq!(cache.allocated_blocks(), 3);
    assert_eq!(
        cache.materialize_layer_keys(0).unwrap(),
        vec![1., 5., 6., 7., 8.]
    );

    cache.reset();
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.allocated_blocks(), 0);
    assert_eq!(cache.retained_bytes(), 0);
    assert!(cache.block_table().is_empty());
    assert_eq!(
        cache.materialize_layer_keys(1),
        Err(KvCacheError::InvalidLayer {
            layer: 1,
            layers: 1
        })
    );
}

#[test]
fn empty_append_does_not_allocate() {
    let c = config(4, 2, 1, 1, 1);
    let mut cache = PagedKvCache::new(c, 64).unwrap();
    let empty = [];
    assert_eq!(
        cache.append(&[view(&empty, &[0, 1, 1])], &[view(&empty, &[0, 1, 1])]),
        Ok(0)
    );
    assert_eq!(cache.allocated_blocks(), 0);
    assert_eq!(cache.retained_bytes(), 0);
}

#[test]
fn staged_transactions_validate_and_publish_visible_rows() {
    let c = config(4, 2, 1, 1, 1);
    let mut cache = PagedKvCache::new(c, 4096).unwrap();
    let keys = [1., 2.];
    let values = [10., 20.];
    cache
        .stage(0, &view(&keys, &[2, 1, 1]), &view(&values, &[2, 1, 1]))
        .unwrap();
    assert!(cache.has_staged());
    assert_eq!(cache.position(), 0);
    assert_eq!(cache.staged_rows(), 2);
    let visible = cache.keys_staged(0).unwrap();
    assert_eq!(
        visible.as_view().unwrap().as_contiguous_slice().unwrap(),
        &keys
    );
    assert_eq!(
        cache
            .values_staged(0)
            .unwrap()
            .as_view()
            .unwrap()
            .as_contiguous_slice()
            .unwrap(),
        &values
    );
    assert_eq!(
        cache.stage(0, &view(&keys, &[2, 1, 1]), &view(&values, &[2, 1, 1])),
        Err(KvCacheError::DuplicateStage { layer: 0 })
    );
    cache.commit().unwrap();
    assert_eq!(cache.position(), 2);
    assert!(!cache.has_staged());
    assert_eq!(cache.materialize_layer_keys(0).unwrap(), keys);

    let one = [3.];
    cache
        .stage(0, &view(&one, &[1, 1, 1]), &view(&one, &[1, 1, 1]))
        .unwrap();
    cache.abort_staged();
    assert_eq!(cache.position(), 2);

    cache
        .stage(0, &view(&one, &[1, 1, 1]), &view(&one, &[1, 1, 1]))
        .unwrap();
    assert_eq!(
        cache.stage(0, &view(&one, &[1, 1, 1]), &view(&one, &[1, 1, 1])),
        Err(KvCacheError::DuplicateStage { layer: 0 })
    );
    assert_eq!(cache.rewind(0), Err(KvCacheError::StagingInProgress));
    cache.reset();
    assert_eq!(cache.position(), 0);
    assert!(!cache.has_staged());
    assert_eq!(cache.allocated_blocks(), 0);
}

#[test]
fn fork_shares_prefix_and_copies_partial_block_on_write() {
    let c = config(6, 2, 1, 1, 1);
    let mut original = PagedKvCache::new(c, 4096).unwrap();
    let prefix = [1., 2., 3.];
    let prefix_v = [10., 20., 30.];
    original
        .append(&[view(&prefix, &[3, 1, 1])], &[view(&prefix_v, &[3, 1, 1])])
        .unwrap();
    assert_eq!(original.allocated_blocks(), 2);
    assert_eq!(original.shared_blocks(), 0);
    assert_eq!(original.retained_bytes(), 2 * c.block_bytes().unwrap());

    let mut fork = original.fork_prefix(4096).unwrap();
    assert_eq!(fork.position(), 3);
    assert_eq!(fork.block_table(), original.block_table());
    assert_eq!(fork.allocated_blocks(), 2);
    assert_eq!(fork.shared_blocks(), 2);
    assert_eq!(original.shared_blocks(), 2);
    assert_eq!(fork.retained_bytes(), original.retained_bytes());
    assert_eq!(fork.materialize_layer_keys(0).unwrap(), prefix);
    assert_eq!(fork.materialize_layer_values(0).unwrap(), prefix_v);

    let fork_row = [4.];
    let fork_row_v = [40.];
    fork.append(
        &[view(&fork_row, &[1, 1, 1])],
        &[view(&fork_row_v, &[1, 1, 1])],
    )
    .unwrap();
    assert_eq!(fork.position(), 4);
    assert_eq!(fork.allocated_blocks(), 2);
    assert_eq!(fork.shared_blocks(), 1);
    assert_eq!(original.shared_blocks(), 1);
    assert_eq!(
        fork.materialize_layer_keys(0).unwrap(),
        vec![1., 2., 3., 4.]
    );
    assert_eq!(
        fork.materialize_layer_values(0).unwrap(),
        vec![10., 20., 30., 40.]
    );
    assert_eq!(original.materialize_layer_keys(0).unwrap(), prefix);
    assert_eq!(original.materialize_layer_values(0).unwrap(), prefix_v);

    let original_row = [5.];
    let original_row_v = [50.];
    original
        .append(
            &[view(&original_row, &[1, 1, 1])],
            &[view(&original_row_v, &[1, 1, 1])],
        )
        .unwrap();
    assert_eq!(
        original.materialize_layer_keys(0).unwrap(),
        vec![1., 2., 3., 5.]
    );
    assert_eq!(
        original.materialize_layer_values(0).unwrap(),
        vec![10., 20., 30., 50.]
    );
    assert_eq!(
        fork.materialize_layer_keys(0).unwrap(),
        vec![1., 2., 3., 4.]
    );
    assert_eq!(fork.shared_blocks(), 1);

    fork.rewind(2).unwrap();
    assert_eq!(fork.position(), 2);
    assert_eq!(fork.allocated_blocks(), 1);
    assert_eq!(original.position(), 4);
    fork.reset();
    assert_eq!(fork.shared_blocks(), 0);
    assert_eq!(original.shared_blocks(), 0);
    assert_eq!(
        original.materialize_layer_keys(0).unwrap(),
        vec![1., 2., 3., 5.]
    );
}

#[test]
fn failed_copy_on_write_leaves_fork_unchanged() {
    let c = config(4, 2, 1, 1, 1);
    let mut original = PagedKvCache::new(c, 4096).unwrap();
    let prefix = [1.];
    original
        .append(&[view(&prefix, &[1, 1, 1])], &[view(&prefix, &[1, 1, 1])])
        .unwrap();
    let retained = original.retained_bytes();
    let mut fork = original.fork_prefix(retained).unwrap();
    let next = [2.];
    assert_eq!(
        fork.append(&[view(&next, &[1, 1, 1])], &[view(&next, &[1, 1, 1])]),
        Err(KvCacheError::ByteLimit {
            required: retained + c.block_bytes().unwrap(),
            limit: retained
        })
    );
    assert_eq!(fork.position(), 1);
    assert_eq!(fork.retained_bytes(), retained);
    assert_eq!(fork.block_table(), &[0]);
    assert_eq!(fork.materialize_layer_keys(0).unwrap(), prefix);
    assert_eq!(original.materialize_layer_keys(0).unwrap(), prefix);
    assert_eq!(original.shared_blocks(), 1);
}

#[test]
fn fork_rejects_staged_transactions() {
    let c = config(4, 2, 1, 1, 1);
    let mut cache = PagedKvCache::new(c, 4096).unwrap();
    let row = [1.];
    cache
        .stage(0, &view(&row, &[1, 1, 1]), &view(&row, &[1, 1, 1]))
        .unwrap();
    assert_eq!(
        cache.fork_prefix(4096).err(),
        Some(KvCacheError::StagingInProgress)
    );
}

#[test]
fn fork_stages_into_shared_partial_block() {
    let c = config(4, 2, 1, 1, 1);
    let mut original = PagedKvCache::new(c, 4096).unwrap();
    let prefix = [1.];
    let prefix_v = [10.];
    original
        .append(&[view(&prefix, &[1, 1, 1])], &[view(&prefix_v, &[1, 1, 1])])
        .unwrap();
    let mut fork = original.fork_prefix(4096).unwrap();
    let next = [2.];
    let next_v = [20.];
    fork.stage(0, &view(&next, &[1, 1, 1]), &view(&next_v, &[1, 1, 1]))
        .unwrap();
    assert_eq!(
        fork.keys_staged(0)
            .unwrap()
            .as_view()
            .unwrap()
            .as_contiguous_slice()
            .unwrap(),
        &[1., 2.]
    );
    assert_eq!(fork.position(), 1);
    assert_eq!(original.materialize_layer_keys(0).unwrap(), prefix);
    fork.commit().unwrap();
    assert_eq!(fork.position(), 2);
    assert_eq!(fork.materialize_layer_keys(0).unwrap(), vec![1., 2.]);
    assert_eq!(fork.materialize_layer_values(0).unwrap(), vec![10., 20.]);
    assert_eq!(original.materialize_layer_keys(0).unwrap(), prefix);
    assert_eq!(original.materialize_layer_values(0).unwrap(), vec![10.]);
}
