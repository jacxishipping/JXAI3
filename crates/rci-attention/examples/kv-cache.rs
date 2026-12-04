use rci_attention::{CausalConfig, KvCache, KvCacheConfig, causal};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn meta(dims: &[usize]) -> Result<TensorMetadata, rci_tensor::TensorError> {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(dims)?)
}
fn view<'a>(
    data: &'a [f32],
    dims: &[usize],
) -> Result<TensorView<'a, f32>, rci_tensor::TensorError> {
    TensorView::new(data, meta(dims)?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = KvCacheConfig::new(4, 1, 2, 1)?;
    let mut cache = KvCache::new(config, 4096)?;
    let keys = [1., 0., 0., 1.];
    let values = [10., 20., 30., 40.];
    cache.append(&[view(&keys, &[2, 1, 2])?], &[view(&values, &[2, 1, 2])?])?;
    println!(
        "position={} used_bytes={} retained_bytes={}",
        cache.position(),
        cache.used_bytes(),
        cache.retained_bytes()
    );

    let query = [1., 1.];
    let mut output = [0.; 2];
    let mut scratch = [0.; 4];
    let attention = CausalConfig::new(0.5, 2, 0, 4)?;
    causal(
        &view(&query, &[1, 1, 2])?,
        &cache.layer_keys(0)?,
        &cache.layer_values(0)?,
        attention,
        &mut scratch,
        &mut TensorViewMut::new(&mut output, meta(&[1, 1, 2])?)?,
    )?;
    println!("incremental attention output: {output:?}");
    cache.reset();
    println!("after reset: position={}", cache.position());
    Ok(())
}
