//! Greedy or sampled single-token decode and token-by-token prefill over a
//! full-model plan.
//!
//! This is not a tokenizer or batched prompt prefill. Callers provide token IDs
//! whose positions match the cache cursor, then receive one token per executed
//! step. Text tokenizers are adapted separately in [`crate::text`].

use crate::{LlamaBatchPlan, LlamaLayerError, LlamaModelPlan, LlamaSpec, PackedLlamaWeights};
use rci_kernels::registry::KernelRegistry;
use rci_quant::QuantizedMatrix;
use rci_runtime::{KvCacheAccess, PlanLimits, RopeConfig, RuntimeError, TokenInput};
use rci_tensor::OwnedTensor;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

/// Failure while preparing or executing decode steps.
#[derive(Debug)]
pub enum GenerationError {
    Runtime(RuntimeError),
    MissingLogits,
    NoFiniteLogit,
    EmptyPrompt,
    BatchLength { expected: usize, actual: usize },
    InvalidSampling(&'static str),
    InvalidSchedule(&'static str),
}
impl std::fmt::Display for GenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runtime(e) => write!(f, "generation: {e}"),
            Self::MissingLogits => write!(f, "model plan produced no logits tensor"),
            Self::NoFiniteLogit => write!(f, "logits contain no finite value"),
            Self::EmptyPrompt => write!(f, "prompt must contain at least one token"),
            Self::BatchLength { expected, actual } => {
                write!(
                    f,
                    "batch plan expects {expected} tokens but received {actual}"
                )
            }
            Self::InvalidSampling(reason) => write!(f, "invalid sampling options: {reason}"),
            Self::InvalidSchedule(reason) => write!(f, "invalid sequence schedule: {reason}"),
        }
    }
}
impl std::error::Error for GenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(e) => Some(e),
            _ => None,
        }
    }
}
impl From<RuntimeError> for GenerationError {
    fn from(e: RuntimeError) -> Self {
        Self::Runtime(e)
    }
}

/// Step, stop and resource bounds for token generation.
///
/// `stop` checks one token ID. `stop_sequences` checks suffixes of the generated
/// sequence only; empty sequences are ignored. The final stopping token or
/// sequence is included in the returned tokens and is not executed as a new
/// input. With `max_steps == 0`, a prompt is still prefilled but no token is
/// selected, so the sampler's RNG and history advance only by the prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyOptions<'a> {
    pub max_steps: usize,
    pub stop: Option<u32>,
    pub stop_sequences: &'a [&'a [u32]],
    pub max_bytes: u64,
}

fn is_stop(generated: &[u32], options: GreedyOptions<'_>) -> bool {
    if options
        .stop
        .is_some_and(|stop| generated.last() == Some(&stop))
    {
        return true;
    }
    options
        .stop_sequences
        .iter()
        .filter(|sequence| !sequence.is_empty())
        .any(|sequence| generated.ends_with(sequence))
}

/// Prefill a prompt with one batched execution, then decode greedily.
///
/// `model` must have been built for exactly `prompt.len()` tokens; the final
/// prompt logits select the first generated token without re-executing it.
/// Bounds and stop handling match [`greedy_generate`]. The cache advances by
/// the prompt length before decoding.
pub fn greedy_generate_batched(
    model: &LlamaBatchPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    prompt: &[u32],
    options: GreedyOptions<'_>,
) -> Result<Vec<u32>, GenerationError> {
    let rows = prefill_batch(model, weights, cache, registry, prompt, options.max_bytes)?
        .ok_or(GenerationError::EmptyPrompt)?;
    let width = rows.len() / prompt.len();
    let logits = &rows[(prompt.len() - 1) * width..];
    let mut decoder =
        LlamaDecoder::new(model.decoder(), weights, cache, registry, options.max_bytes)?;
    decoder.generate_from_logits(logits, options, &mut |logits| {
        argmax(logits).ok_or(GenerationError::NoFiniteLogit)
    })
}

/// Prefill a prompt with one batched execution, then sample tokens.
///
/// The sampler observes the prompt before selecting the first generated token.
/// Bounds and stop handling match [`sample_generate`].
pub fn sample_generate_batched(
    model: &LlamaBatchPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    prompt: &[u32],
    options: GreedyOptions<'_>,
    sampler: &mut Sampler,
) -> Result<Vec<u32>, GenerationError> {
    let rows = prefill_batch(model, weights, cache, registry, prompt, options.max_bytes)?
        .ok_or(GenerationError::EmptyPrompt)?;
    let width = rows.len() / prompt.len();
    let logits = &rows[(prompt.len() - 1) * width..];
    sampler.observe_all(prompt);
    let mut decoder =
        LlamaDecoder::new(model.decoder(), weights, cache, registry, options.max_bytes)?;
    decoder.generate_from_logits(logits, options, &mut |logits| {
        let token = sampler.sample(logits)?;
        sampler.observe(token);
        Ok(token)
    })
}

/// Select the lowest-ID argmax over finite logits.
pub fn greedy_token(logits: &[f32]) -> Result<u32, GenerationError> {
    argmax(logits).ok_or(GenerationError::NoFiniteLogit)
}

/// True when the generated suffix satisfies the configured stop token or
/// sequence. Empty stop sequences are ignored.
pub fn stop_reached(generated: &[u32], options: GreedyOptions<'_>) -> bool {
    is_stop(generated, options)
}

fn argmax(values: &[f32]) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, current)| value > current) {
            best = Some((index, value));
        }
    }
    best.and_then(|(index, _)| u32::try_from(index).ok())
}

/// Temperature, top-k and nucleus (top-p) controls plus a deterministic seed.
///
/// `temperature` must be finite and positive; `top_k`, when present, must be
/// positive; `top_p`, when present, must lie in `(0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingOptions {
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub seed: u64,
}

/// Repetition, frequency and presence penalties applied to recent history.
///
/// `repetition` must be finite and positive; frequency and presence must be
/// finite and nonnegative. Neutral values are `1.0`, `0.0` and `0.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PenaltyOptions {
    pub repetition: f32,
    pub frequency: f32,
    pub presence: f32,
}
impl Default for PenaltyOptions {
    fn default() -> Self {
        Self {
            repetition: 1.,
            frequency: 0.,
            presence: 0.,
        }
    }
}
impl PenaltyOptions {
    fn is_neutral(self) -> bool {
        self.repetition == 1. && self.frequency == 0. && self.presence == 0.
    }
    fn validate(self) -> Result<(), GenerationError> {
        if !self.repetition.is_finite() || self.repetition <= 0. {
            return Err(GenerationError::InvalidSampling(
                "repetition penalty must be finite and positive",
            ));
        }
        if !self.frequency.is_finite() || self.frequency < 0. {
            return Err(GenerationError::InvalidSampling(
                "frequency penalty must be finite and nonnegative",
            ));
        }
        if !self.presence.is_finite() || self.presence < 0. {
            return Err(GenerationError::InvalidSampling(
                "presence penalty must be finite and nonnegative",
            ));
        }
        Ok(())
    }
}

/// Stateful sampler; identical seeds, logits and history reproduce output.
#[derive(Debug, Clone)]
pub struct Sampler {
    options: SamplingOptions,
    penalties: PenaltyOptions,
    history: Vec<u32>,
    state: u64,
}
impl Sampler {
    pub fn new(options: SamplingOptions) -> Result<Self, GenerationError> {
        if !options.temperature.is_finite() || options.temperature <= 0. {
            return Err(GenerationError::InvalidSampling(
                "temperature must be finite and positive",
            ));
        }
        if options.top_k == Some(0) {
            return Err(GenerationError::InvalidSampling("top_k must be positive"));
        }
        if let Some(p) = options.top_p {
            if !p.is_finite() || p <= 0. || p > 1. {
                return Err(GenerationError::InvalidSampling("top_p must lie in (0, 1]"));
            }
        }
        let state = if options.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            options.seed
        };
        Ok(Self {
            options,
            penalties: PenaltyOptions::default(),
            history: Vec::new(),
            state,
        })
    }
    pub fn options(&self) -> SamplingOptions {
        self.options
    }
    /// Replace penalty settings after validating them.
    pub fn set_penalties(&mut self, penalties: PenaltyOptions) -> Result<(), GenerationError> {
        penalties.validate()?;
        self.penalties = penalties;
        Ok(())
    }
    pub fn penalties(&self) -> PenaltyOptions {
        self.penalties
    }
    pub fn history(&self) -> &[u32] {
        &self.history
    }
    pub fn observe(&mut self, token: u32) {
        self.history.push(token);
    }
    pub fn observe_all(&mut self, tokens: &[u32]) {
        self.history.extend_from_slice(tokens);
    }
    pub fn clear_history(&mut self) {
        self.history.clear();
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
    /// Draw one token from finite logits after penalties, temperature, top-k
    /// and top-p. The sampler's recorded history supplies penalty counts.
    pub fn sample(&mut self, logits: &[f32]) -> Result<u32, GenerationError> {
        let inverse_temperature = 1.0 / f64::from(self.options.temperature);
        let counts: BTreeMap<u32, usize> = if self.penalties.is_neutral() {
            BTreeMap::new()
        } else {
            let mut counts = BTreeMap::new();
            for &token in &self.history {
                *counts.entry(token).or_insert(0) += 1;
            }
            counts
        };
        let mut candidates: Vec<(u32, f64)> = Vec::new();
        for (index, &value) in logits.iter().enumerate() {
            if value.is_finite() {
                let Ok(token) = u32::try_from(index) else {
                    continue;
                };
                let mut value = f64::from(value);
                if let Some(&count) = counts.get(&token) {
                    if self.penalties.repetition != 1. {
                        value = if value > 0. {
                            value / f64::from(self.penalties.repetition)
                        } else {
                            value * f64::from(self.penalties.repetition)
                        };
                    }
                    value -= f64::from(self.penalties.frequency) * count as f64;
                    value -= f64::from(self.penalties.presence);
                }
                candidates.push((token, value * inverse_temperature));
            }
        }
        if candidates.is_empty() {
            return Err(GenerationError::NoFiniteLogit);
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if let Some(k) = self.options.top_k {
            candidates.truncate(k);
        }
        let maximum = candidates[0].1;
        let mut weights: Vec<(u32, f64)> = candidates
            .into_iter()
            .map(|(token, value)| (token, (value - maximum).exp()))
            .collect();
        if let Some(p) = self.options.top_p {
            let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
            let threshold = total * f64::from(p);
            let mut cumulative = 0.;
            let mut keep = 0;
            for &(_, weight) in &weights {
                cumulative += weight;
                keep += 1;
                if cumulative >= threshold {
                    break;
                }
            }
            weights.truncate(keep);
        }
        let total: f64 = weights.iter().map(|(_, weight)| weight).sum();
        let mut draw = self.next_unit() * total;
        for &(token, weight) in &weights {
            if draw < weight {
                return Ok(token);
            }
            draw -= weight;
        }
        weights
            .last()
            .map(|&(token, _)| token)
            .ok_or(GenerationError::NoFiniteLogit)
    }
}

/// Reusable one-token decoder state over a persistent KV cache.
///
/// Construction copies normalization inputs and borrows packed projection
/// matrices once. [`Self::prefill`] and [`Self::step`] can then be called
/// repeatedly without rebuilding that state. The decoder borrows the cache for
/// its lifetime, so only one decoder may be active per cache.
pub struct LlamaDecoder<'a, 'w> {
    model: &'a LlamaModelPlan,
    inputs: Vec<OwnedTensor<f32>>,
    packed: Vec<QuantizedMatrix<'w>>,
    cache: &'a mut dyn KvCacheAccess,
    registry: &'a KernelRegistry,
    max_bytes: u64,
}
impl<'a, 'w> LlamaDecoder<'a, 'w> {
    /// Create a decoder for `model`, copying normalization inputs under
    /// `max_bytes` and borrowing the plan's packed weights.
    pub fn new(
        model: &'a LlamaModelPlan,
        weights: &PackedLlamaWeights<'w>,
        cache: &'a mut dyn KvCacheAccess,
        registry: &'a KernelRegistry,
        max_bytes: u64,
    ) -> Result<Self, GenerationError> {
        Ok(Self {
            model,
            inputs: model.norm_inputs(weights, max_bytes)?,
            packed: model.packed_weights(weights),
            cache,
            registry,
            max_bytes,
        })
    }
    /// Execute one token at the current cache position and return logits.
    ///
    /// The cache advances by one position on success. The token must be valid
    /// for the model vocabulary, though this layer does not re-check that bound.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, GenerationError> {
        let tokens = [TokenInput::from_vec(vec![token], self.max_bytes)?];
        let execution = self.model.plan().execute_with_cache(
            &self.inputs,
            &tokens,
            &self.packed,
            self.cache,
            self.registry,
        )?;
        let logits = execution.output(0).ok_or(GenerationError::MissingLogits)?;
        Ok(logits.as_slice().to_vec())
    }
    /// Current committed cache position seen by this decoder.
    pub fn position(&self) -> usize {
        self.cache.position()
    }
    /// Append prompt tokens one at a time and return the final logits.
    ///
    /// `None` means the prompt was empty and the cache is untouched. Positions
    /// must follow the cache cursor.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Option<Vec<f32>>, GenerationError> {
        let mut last = None;
        for &token in tokens {
            last = Some(self.step(token)?);
        }
        Ok(last)
    }
    /// Continue from `first_token` at the current cache position and select up
    /// to `options.max_steps` tokens greedily.
    ///
    /// The first token is executed at the current position; its logits select
    /// the first returned token. Stop handling matches [`greedy_decode`].
    pub fn greedy_decode(
        &mut self,
        first_token: u32,
        options: GreedyOptions<'_>,
    ) -> Result<Vec<u32>, GenerationError> {
        self.decode(first_token, options, &mut |logits| {
            argmax(logits).ok_or(GenerationError::NoFiniteLogit)
        })
    }
    /// Prefill a nonempty prompt, then select greedy tokens from its final
    /// logits without executing the final prompt token twice.
    pub fn greedy_generate(
        &mut self,
        prompt: &[u32],
        options: GreedyOptions<'_>,
    ) -> Result<Vec<u32>, GenerationError> {
        self.generate(prompt, options, &mut |logits| {
            argmax(logits).ok_or(GenerationError::NoFiniteLogit)
        })
    }
    /// Sample from `first_token` at the current cache position.
    ///
    /// `first_token` is recorded in the sampler history before decoding, then
    /// every selected token is recorded.
    pub fn sample_decode(
        &mut self,
        first_token: u32,
        options: GreedyOptions<'_>,
        sampler: &mut Sampler,
    ) -> Result<Vec<u32>, GenerationError> {
        sampler.observe(first_token);
        self.decode(first_token, options, &mut |logits| {
            let token = sampler.sample(logits)?;
            sampler.observe(token);
            Ok(token)
        })
    }
    /// Prefill a nonempty prompt, record it in the sampler history, then sample
    /// tokens from the final prompt logits.
    pub fn sample_generate(
        &mut self,
        prompt: &[u32],
        options: GreedyOptions<'_>,
        sampler: &mut Sampler,
    ) -> Result<Vec<u32>, GenerationError> {
        sampler.observe_all(prompt);
        self.generate(prompt, options, &mut |logits| {
            let token = sampler.sample(logits)?;
            sampler.observe(token);
            Ok(token)
        })
    }
    fn decode<F>(
        &mut self,
        first_token: u32,
        options: GreedyOptions<'_>,
        select: &mut F,
    ) -> Result<Vec<u32>, GenerationError>
    where
        F: FnMut(&[f32]) -> Result<u32, GenerationError>,
    {
        let mut token = first_token;
        let mut generated = Vec::with_capacity(options.max_steps.min(1024));
        for _ in 0..options.max_steps {
            let logits = self.step(token)?;
            let next = select(&logits)?;
            generated.push(next);
            if is_stop(&generated, options) {
                break;
            }
            token = next;
        }
        Ok(generated)
    }
    fn generate<F>(
        &mut self,
        prompt: &[u32],
        options: GreedyOptions<'_>,
        select: &mut F,
    ) -> Result<Vec<u32>, GenerationError>
    where
        F: FnMut(&[f32]) -> Result<u32, GenerationError>,
    {
        if prompt.is_empty() {
            return Err(GenerationError::EmptyPrompt);
        }
        let logits = self.prefill(prompt)?.ok_or(GenerationError::EmptyPrompt)?;
        self.generate_from_logits(&logits, options, select)
    }
    fn generate_from_logits<F>(
        &mut self,
        logits: &[f32],
        options: GreedyOptions<'_>,
        select: &mut F,
    ) -> Result<Vec<u32>, GenerationError>
    where
        F: FnMut(&[f32]) -> Result<u32, GenerationError>,
    {
        if options.max_steps == 0 {
            return Ok(Vec::new());
        }
        let mut next = select(logits)?;
        let mut generated = Vec::with_capacity(options.max_steps.min(1024));
        for step in 0..options.max_steps {
            generated.push(next);
            if is_stop(&generated, options) {
                break;
            }
            let logits = self.step(next)?;
            if step + 1 < options.max_steps {
                next = select(&logits)?;
            }
        }
        Ok(generated)
    }
}

/// Append `tokens` one at a time to the cache and return the last logits.
///
/// This is incremental prefill, not a batched multi-token graph: each token is
/// executed separately and advances the shared cache by one position. `None`
/// means the prompt was empty. The caller is responsible for supplying tokens
/// whose positions follow the cache cursor.
pub fn prefill(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    tokens: &[u32],
    max_bytes: u64,
) -> Result<Option<Vec<f32>>, GenerationError> {
    LlamaDecoder::new(model, weights, cache, registry, max_bytes)?.prefill(tokens)
}

/// Settings for [`LlamaSpec::prefill_batch_for`].
///
/// A new fixed-size batch plan is built for each call, so the prompt length is
/// checked against the model context at that point. This is not in-graph
/// dynamic shape support and makes no performance claim.
#[derive(Debug, Clone, Copy)]
pub struct BatchPrefillOptions {
    pub rope: RopeConfig,
    pub attention_scale: f32,
    pub limits: PlanLimits,
    pub max_bytes: u64,
}

/// Failure while building or executing a variable-length batched prefill.
#[derive(Debug)]
pub enum BatchPrefillError {
    Plan(LlamaLayerError),
    Generation(GenerationError),
}
impl std::fmt::Display for BatchPrefillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(e) => write!(f, "batch prefill plan: {e}"),
            Self::Generation(e) => write!(f, "batch prefill execution: {e}"),
        }
    }
}
impl std::error::Error for BatchPrefillError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Plan(e) => Some(e),
            Self::Generation(e) => Some(e),
        }
    }
}
impl From<LlamaLayerError> for BatchPrefillError {
    fn from(e: LlamaLayerError) -> Self {
        Self::Plan(e)
    }
}
impl From<GenerationError> for BatchPrefillError {
    fn from(e: GenerationError) -> Self {
        Self::Generation(e)
    }
}

/// Bounded cache of fixed-size batch plans keyed by token count.
///
/// Building a [`LlamaBatchPlan`] validates and allocates the whole batch graph.
/// Reusing a plan for prompts of the same length avoids that work. Entries are
/// kept in least-recently-used order and the oldest is dropped when
/// `max_entries` is reached. The cache owns a cloned [`LlamaSpec`], so it must
/// not be used with weights from a different model specification.
#[derive(Debug)]
pub struct LlamaBatchPlanCache {
    spec: LlamaSpec,
    rope: RopeConfig,
    attention_scale: f32,
    limits: PlanLimits,
    max_entries: NonZeroUsize,
    plans: Vec<(usize, LlamaBatchPlan)>,
}
impl LlamaBatchPlanCache {
    /// Create an empty cache. Plans are built lazily for the requested token
    /// counts; `max_entries` bounds how many are retained.
    pub fn new(
        spec: LlamaSpec,
        rope: RopeConfig,
        attention_scale: f32,
        limits: PlanLimits,
        max_entries: NonZeroUsize,
    ) -> Self {
        Self {
            spec,
            rope,
            attention_scale,
            limits,
            max_entries,
            plans: Vec::new(),
        }
    }
    /// Token counts currently retained, most recently used first.
    pub fn cached_lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.plans.iter().map(|(tokens, _)| *tokens)
    }
    pub fn len(&self) -> usize {
        self.plans.len()
    }
    pub fn is_empty(&self) -> bool {
        self.plans.is_empty()
    }
    /// Return a plan for `tokens` rows, building it on a cache miss.
    ///
    /// A hit moves the plan to the front of the retention order. A miss builds
    /// and validates the plan before evicting the least-recently-used entry, so
    /// a failed build leaves the existing cache unchanged.
    pub fn plan(&mut self, tokens: usize) -> Result<&LlamaBatchPlan, LlamaLayerError> {
        if let Some(index) = self.plans.iter().position(|(count, _)| *count == tokens) {
            if index != 0 {
                let entry = self.plans.remove(index);
                self.plans.insert(0, entry);
            }
            return Ok(&self.plans[0].1);
        }
        let plan = self
            .spec
            .batch_plan(self.rope, self.attention_scale, tokens, self.limits)?;
        if self.plans.len() == self.max_entries.get() {
            self.plans.pop();
        }
        self.plans.insert(0, (tokens, plan));
        Ok(&self.plans[0].1)
    }
    /// Run a batched prefill using a cached plan for `tokens.len()`.
    ///
    /// Empty prompts return `None` without building a plan or touching the
    /// cache. Failure semantics match [`LlamaSpec::prefill_batch_for`].
    pub fn prefill(
        &mut self,
        weights: &PackedLlamaWeights<'_>,
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
        tokens: &[u32],
        max_bytes: u64,
    ) -> Result<Option<Vec<f32>>, BatchPrefillError> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let plan = self.plan(tokens.len())?;
        prefill_batch(plan, weights, cache, registry, tokens, max_bytes).map_err(Into::into)
    }
    /// Prefill `prompt` with the cached plan, then decode greedily.
    ///
    /// The final prompt row selects the first generated token. Empty prompts
    /// are rejected before a plan is built or the cache changes.
    pub fn greedy_generate(
        &mut self,
        weights: &PackedLlamaWeights<'_>,
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
        prompt: &[u32],
        options: GreedyOptions<'_>,
    ) -> Result<Vec<u32>, BatchPrefillError> {
        self.generate_with(weights, cache, registry, prompt, options, &mut |logits| {
            argmax(logits).ok_or(GenerationError::NoFiniteLogit)
        })
    }
    /// Prefill `prompt` with the cached plan, record it in the sampler history,
    /// then sample tokens from the final prompt row.
    pub fn sample_generate(
        &mut self,
        weights: &PackedLlamaWeights<'_>,
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
        prompt: &[u32],
        options: GreedyOptions<'_>,
        sampler: &mut Sampler,
    ) -> Result<Vec<u32>, BatchPrefillError> {
        sampler.observe_all(prompt);
        self.generate_with(weights, cache, registry, prompt, options, &mut |logits| {
            let token = sampler.sample(logits)?;
            sampler.observe(token);
            Ok(token)
        })
    }
    fn generate_with<F>(
        &mut self,
        weights: &PackedLlamaWeights<'_>,
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
        prompt: &[u32],
        options: GreedyOptions<'_>,
        select: &mut F,
    ) -> Result<Vec<u32>, BatchPrefillError>
    where
        F: FnMut(&[f32]) -> Result<u32, GenerationError>,
    {
        if prompt.is_empty() {
            return Err(GenerationError::EmptyPrompt.into());
        }
        let plan = self.plan(prompt.len())?;
        let rows = prefill_batch(plan, weights, cache, registry, prompt, options.max_bytes)?
            .ok_or(GenerationError::EmptyPrompt)?;
        let width = rows.len() / prompt.len();
        let logits = &rows[(prompt.len() - 1) * width..];
        let mut decoder =
            LlamaDecoder::new(plan.decoder(), weights, cache, registry, options.max_bytes)?;
        decoder
            .generate_from_logits(logits, options, select)
            .map_err(Into::into)
    }
}

impl LlamaSpec {
    /// Run a batched prefill for a prompt of any nonempty length.
    ///
    /// The plan is constructed for exactly `tokens.len()` rows, so a new plan is
    /// built on every call. `None` means the prompt was empty and the cache is
    /// untouched. The cache advances by `tokens.len()` on success.
    pub fn prefill_batch_for(
        &self,
        weights: &PackedLlamaWeights<'_>,
        cache: &mut dyn KvCacheAccess,
        registry: &KernelRegistry,
        tokens: &[u32],
        options: BatchPrefillOptions,
    ) -> Result<Option<Vec<f32>>, BatchPrefillError> {
        if tokens.is_empty() {
            return Ok(None);
        }
        let plan = self.batch_plan(
            options.rope,
            options.attention_scale,
            tokens.len(),
            options.limits,
        )?;
        prefill_batch(&plan, weights, cache, registry, tokens, options.max_bytes)
            .map_err(BatchPrefillError::from)
    }
}

/// Execute one batched prefill over `tokens` and return row-major
/// `[tokens, vocabulary]` logits.
///
/// The whole prompt is one graph execution instead of token-by-token prefill.
/// `None` means the prompt was empty and the cache is untouched. The shared
/// cache advances by `tokens.len()`; positions begin at its committed cursor.
pub fn prefill_batch(
    model: &LlamaBatchPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    tokens: &[u32],
    max_bytes: u64,
) -> Result<Option<Vec<f32>>, GenerationError> {
    if tokens.is_empty() {
        return Ok(None);
    }
    if tokens.len() != model.token_count() {
        return Err(GenerationError::BatchLength {
            expected: model.token_count(),
            actual: tokens.len(),
        });
    }
    let inputs = model.norm_inputs(weights, max_bytes)?;
    let packed = model.packed_weights(weights);
    let token_inputs = [TokenInput::from_vec(tokens.to_vec(), max_bytes)?];
    let execution =
        model
            .plan()
            .execute_with_cache(&inputs, &token_inputs, &packed, cache, registry)?;
    let logits = execution.output(0).ok_or(GenerationError::MissingLogits)?;
    Ok(Some(logits.as_slice().to_vec()))
}

/// Decode up to `options.max_steps` tokens by taking the first argmax.
///
/// No prompt prefill occurs: `first_token` must correspond to the current cache
/// position. The stop token, when present, is included in the returned sequence.
/// Ties choose the lowest token ID and non-finite logits are ignored.
pub fn greedy_decode(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    first_token: u32,
    options: GreedyOptions<'_>,
) -> Result<Vec<u32>, GenerationError> {
    LlamaDecoder::new(model, weights, cache, registry, options.max_bytes)?
        .greedy_decode(first_token, options)
}

/// Prefill a nonempty prompt incrementally, then decode greedily.
///
/// The logits after the final prompt token select the first generated token, so
/// that token is not executed twice. The stop token, when supplied, is included
/// in the result. `options.max_bytes` bounds copied normalization inputs and
/// each per-step token input.
pub fn greedy_generate(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    prompt: &[u32],
    options: GreedyOptions<'_>,
) -> Result<Vec<u32>, GenerationError> {
    LlamaDecoder::new(model, weights, cache, registry, options.max_bytes)?
        .greedy_generate(prompt, options)
}

/// Decode up to `options.max_steps` tokens by sampling.
///
/// No prompt prefill occurs: `first_token` must correspond to the current cache
/// position. The stop token, when present, is included in the returned sequence.
pub fn sample_decode(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    first_token: u32,
    options: GreedyOptions<'_>,
    sampler: &mut Sampler,
) -> Result<Vec<u32>, GenerationError> {
    LlamaDecoder::new(model, weights, cache, registry, options.max_bytes)?.sample_decode(
        first_token,
        options,
        sampler,
    )
}

/// Prefill a nonempty prompt incrementally, then sample tokens.
///
/// Bounds and stop handling match [`greedy_generate`]; the sampler controls
/// token selection.
pub fn sample_generate(
    model: &LlamaModelPlan,
    weights: &PackedLlamaWeights<'_>,
    cache: &mut dyn KvCacheAccess,
    registry: &KernelRegistry,
    prompt: &[u32],
    options: GreedyOptions<'_>,
    sampler: &mut Sampler,
) -> Result<Vec<u32>, GenerationError> {
    LlamaDecoder::new(model, weights, cache, registry, options.max_bytes)?
        .sample_generate(prompt, options, sampler)
}
