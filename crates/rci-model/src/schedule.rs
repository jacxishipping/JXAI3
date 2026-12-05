//! Round-robin multi-sequence decoding with independent KV caches.
//!
//! Each sequence owns its cache and prompt index and selects tokens greedily or
//! with the existing sampler. One scheduler step executes at most `row_budget`
//! sequence rows, so prompt and decode rows from different sequences can be
//! interleaved without sharing attention state. This is dynamic scheduling of
//! independent rows, not a fused multi-sequence graph.

use crate::{
    GenerationError, LlamaModelPlan, PackedLlamaWeights, PenaltyOptions, Sampler, SamplingOptions,
};
use rci_kernels::registry::KernelRegistry;
use rci_quant::QuantizedMatrix;
use rci_runtime::{
    ExecutionPlan, KvCache, KvCacheAccess, PagedKvCache, PagedKvCacheConfig, RuntimeError,
    TokenInput,
};
use rci_tensor::OwnedTensor;

/// Cache backend used by every sequence in one scheduler.
///
/// `Paged` allocates blocks lazily, so short prompts do not reserve the full
/// context. The flat backend keeps direct borrowed layer views.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceCacheKind {
    Flat,
    Paged { block_size: usize },
}

/// Per-sequence token selection: greedy by default or the existing sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SequenceSelection {
    Greedy,
    Sampled {
        sampling: SamplingOptions,
        penalties: PenaltyOptions,
    },
}

/// Per-sequence step limits. Stop sequences are owned by the scheduler.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SequenceOptions {
    pub max_steps: usize,
    pub stop: Option<u32>,
    pub stop_sequences: Vec<Vec<u32>>,
}

enum Selector {
    Greedy,
    Sampled(Sampler),
}
impl Selector {
    fn new(selection: SequenceSelection) -> Result<Self, GenerationError> {
        match selection {
            SequenceSelection::Greedy => Ok(Self::Greedy),
            SequenceSelection::Sampled {
                sampling,
                penalties,
            } => {
                let mut sampler = Sampler::new(sampling)?;
                sampler.set_penalties(penalties)?;
                Ok(Self::Sampled(sampler))
            }
        }
    }
    fn observe_prompt(&mut self, prompt: &[u32]) {
        if let Self::Sampled(sampler) = self {
            sampler.observe_all(prompt);
        }
    }
    fn select(&mut self, logits: &[f32]) -> Result<u32, GenerationError> {
        match self {
            Self::Greedy => argmax(logits).ok_or(GenerationError::NoFiniteLogit),
            Self::Sampled(sampler) => {
                let token = sampler.sample(logits)?;
                sampler.observe(token);
                Ok(token)
            }
        }
    }
}

struct SequenceState {
    cache: Box<dyn KvCacheAccess>,
    prompt: Vec<u32>,
    prompt_index: usize,
    generated: Vec<u32>,
    pending: Option<u32>,
    done: bool,
    options: SequenceOptions,
    selector: Selector,
}
impl SequenceState {
    fn is_done(&self) -> bool {
        self.done
    }
}

/// Owns multiple independent sequences that share model, weights and registry.
///
/// The scheduler precomputes normalization inputs and packed projections once.
/// Every sequence allocates its own cache; the default flat backend reserves the
/// full context while the paged backend allocates blocks lazily. `step` advances
/// active sequences in round-robin order, including prompt rows, up to the
/// current row budget.
pub struct MultiSequenceScheduler<'a, 'w> {
    model: &'a LlamaModelPlan,
    inputs: Vec<OwnedTensor<f32>>,
    packed: Vec<QuantizedMatrix<'w>>,
    registry: &'a KernelRegistry,
    max_bytes: u64,
    cache_kind: SequenceCacheKind,
    sequences: Vec<SequenceState>,
    row_budget: usize,
    cursor: usize,
}

impl<'a, 'w> MultiSequenceScheduler<'a, 'w> {
    /// Precompute shared decoder state and allocate an empty sequence list.
    /// `row_budget` must be positive; `max_bytes` bounds shared inputs, each
    /// sequence cache, and each per-token input.
    pub fn new(
        model: &'a LlamaModelPlan,
        weights: &PackedLlamaWeights<'w>,
        registry: &'a KernelRegistry,
        max_bytes: u64,
        row_budget: usize,
    ) -> Result<Self, GenerationError> {
        Self::new_with_cache_kind(
            model,
            weights,
            registry,
            max_bytes,
            row_budget,
            SequenceCacheKind::Flat,
        )
    }
    /// Construct with a paged cache per sequence. `block_size` must be positive.
    pub fn new_paged(
        model: &'a LlamaModelPlan,
        weights: &PackedLlamaWeights<'w>,
        registry: &'a KernelRegistry,
        max_bytes: u64,
        row_budget: usize,
        block_size: usize,
    ) -> Result<Self, GenerationError> {
        Self::new_with_cache_kind(
            model,
            weights,
            registry,
            max_bytes,
            row_budget,
            SequenceCacheKind::Paged { block_size },
        )
    }
    /// Construct with an explicit cache backend shared by all added sequences.
    pub fn new_with_cache_kind(
        model: &'a LlamaModelPlan,
        weights: &PackedLlamaWeights<'w>,
        registry: &'a KernelRegistry,
        max_bytes: u64,
        row_budget: usize,
        cache_kind: SequenceCacheKind,
    ) -> Result<Self, GenerationError> {
        if row_budget == 0 {
            return Err(GenerationError::InvalidSchedule(
                "row budget must be positive",
            ));
        }
        if let SequenceCacheKind::Paged { block_size } = cache_kind {
            if block_size == 0 {
                return Err(GenerationError::InvalidSchedule(
                    "paged block size must be positive",
                ));
            }
        }
        Ok(Self {
            model,
            inputs: model.norm_inputs(weights, max_bytes)?,
            packed: model.packed_weights(weights),
            registry,
            max_bytes,
            cache_kind,
            sequences: Vec::new(),
            row_budget,
            cursor: 0,
        })
    }
    /// Append a nonempty greedy sequence and return its sequence ID. No
    /// execution occurs until [`Self::step`] or [`Self::run`].
    pub fn add_sequence(
        &mut self,
        prompt: &[u32],
        options: SequenceOptions,
    ) -> Result<usize, GenerationError> {
        self.add_sequence_with(prompt, options, SequenceSelection::Greedy)
    }
    /// Append a sequence with an explicit greedy or sampled selector.
    ///
    /// Invalid sampling options are rejected before a cache is allocated.
    /// Sampled history starts with this sequence's prompt and then each selected
    /// token.
    pub fn add_sequence_with(
        &mut self,
        prompt: &[u32],
        options: SequenceOptions,
        selection: SequenceSelection,
    ) -> Result<usize, GenerationError> {
        if prompt.is_empty() {
            return Err(GenerationError::EmptyPrompt);
        }
        let selector = Selector::new(selection)?;
        let config = self.model.cache_config().map_err(RuntimeError::Cache)?;
        let cache: Box<dyn KvCacheAccess> = match self.cache_kind {
            SequenceCacheKind::Flat => {
                Box::new(KvCache::new(config, self.max_bytes).map_err(RuntimeError::Cache)?)
            }
            SequenceCacheKind::Paged { block_size } => {
                let paged = PagedKvCacheConfig::new(
                    config.max_context(),
                    block_size,
                    config.kv_heads(),
                    config.head_dim(),
                    config.layers(),
                )
                .map_err(RuntimeError::Cache)?;
                Box::new(PagedKvCache::new(paged, self.max_bytes).map_err(RuntimeError::Cache)?)
            }
        };
        let id = self.sequences.len();
        self.sequences.push(SequenceState {
            cache,
            prompt: prompt.to_vec(),
            prompt_index: 0,
            generated: Vec::new(),
            pending: None,
            done: false,
            options,
            selector,
        });
        Ok(id)
    }
    /// Fork one sequence's committed cache prefix and prefill only `prompt` as
    /// the suffix. The source stays independent. Generated tokens and limits
    /// apply to the suffix, while the cache starts at the source position.
    ///
    /// The paged backend shares committed blocks with the source until either
    /// cache writes into a shared partial block. The flat backend copies the
    /// prefix. `prompt` must be nonempty and `source` must exist.
    pub fn fork_sequence(
        &mut self,
        source: usize,
        prompt: &[u32],
        options: SequenceOptions,
    ) -> Result<usize, GenerationError> {
        self.fork_sequence_with(source, prompt, options, SequenceSelection::Greedy)
    }
    /// Fork a prefix with an explicit greedy or sampled selector.
    ///
    /// Sampled history starts with the suffix prompt, not the forked prefix.
    pub fn fork_sequence_with(
        &mut self,
        source: usize,
        prompt: &[u32],
        options: SequenceOptions,
        selection: SequenceSelection,
    ) -> Result<usize, GenerationError> {
        if prompt.is_empty() {
            return Err(GenerationError::EmptyPrompt);
        }
        let selector = Selector::new(selection)?;
        let source_state = self
            .sequences
            .get(source)
            .ok_or(GenerationError::InvalidSchedule(
                "source sequence is out of range",
            ))?;
        let cache = source_state
            .cache
            .fork_prefix(self.max_bytes)
            .map_err(RuntimeError::Cache)?;
        let id = self.sequences.len();
        self.sequences.push(SequenceState {
            cache,
            prompt: prompt.to_vec(),
            prompt_index: 0,
            generated: Vec::new(),
            pending: None,
            done: false,
            options,
            selector,
        });
        Ok(id)
    }
    pub fn len(&self) -> usize {
        self.sequences.len()
    }
    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty()
    }
    pub fn row_budget(&self) -> usize {
        self.row_budget
    }
    pub fn cache_kind(&self) -> SequenceCacheKind {
        self.cache_kind
    }
    /// Change the maximum rows executed per step. A zero budget is rejected.
    pub fn set_row_budget(&mut self, row_budget: usize) -> Result<(), GenerationError> {
        if row_budget == 0 {
            return Err(GenerationError::InvalidSchedule(
                "row budget must be positive",
            ));
        }
        self.row_budget = row_budget;
        Ok(())
    }
    pub fn active_sequences(&self) -> usize {
        self.sequences
            .iter()
            .filter(|sequence| !sequence.is_done())
            .count()
    }
    pub fn is_finished(&self) -> bool {
        self.active_sequences() == 0
    }
    /// Generated tokens for one sequence, in selection order.
    pub fn generated(&self, sequence: usize) -> Option<&[u32]> {
        self.sequences
            .get(sequence)
            .map(|state| state.generated.as_slice())
    }
    /// Current committed cache position for one sequence.
    pub fn position(&self, sequence: usize) -> Option<usize> {
        self.sequences
            .get(sequence)
            .map(|state| state.cache.position())
    }
    pub fn sequence_done(&self, sequence: usize) -> Option<bool> {
        self.sequences.get(sequence).map(SequenceState::is_done)
    }
    /// Execute up to `row_budget` active sequence rows and return the count.
    ///
    /// Done sequences are skipped. A row is one prompt token or one decode
    /// token. Errors leave the failing sequence retryable where possible.
    pub fn step(&mut self) -> Result<usize, GenerationError> {
        let total = self.sequences.len();
        if total == 0 {
            return Ok(0);
        }
        let mut executed = 0;
        let mut inspected = 0;
        while inspected < total && executed < self.row_budget {
            let index = self.cursor % total;
            self.cursor = (self.cursor + 1) % total;
            inspected += 1;
            if self.sequences[index].is_done() {
                continue;
            }
            self.advance(index)?;
            executed += 1;
        }
        Ok(executed)
    }
    /// Run scheduled rows until every sequence is done and return the row count.
    pub fn run(&mut self) -> Result<usize, GenerationError> {
        let mut rows = 0;
        loop {
            let step = self.step()?;
            if step == 0 {
                return Ok(rows);
            }
            rows += step;
        }
    }
    fn advance(&mut self, index: usize) -> Result<(), GenerationError> {
        let plan = self.model.plan();
        let inputs = &self.inputs;
        let packed = &self.packed;
        let registry = self.registry;
        let max_bytes = self.max_bytes;
        let state = &mut self.sequences[index];
        if state.done {
            return Ok(());
        }
        if state.prompt_index < state.prompt.len() {
            let token = state.prompt[state.prompt_index];
            let logits = execute_token(
                plan,
                inputs,
                packed,
                registry,
                max_bytes,
                state.cache.as_mut(),
                token,
            )?;
            state.prompt_index += 1;
            if state.prompt_index == state.prompt.len() {
                state.selector.observe_prompt(&state.prompt);
                let next = match state.selector.select(&logits) {
                    Ok(token) => token,
                    Err(error) => {
                        state.done = true;
                        return Err(error);
                    }
                };
                if state.options.max_steps == 0 {
                    state.done = true;
                } else {
                    state.pending = Some(next);
                }
            }
            return Ok(());
        }
        let next = state.pending.ok_or(GenerationError::MissingLogits)?;
        state.generated.push(next);
        if is_stop_owned(
            &state.generated,
            state.options.stop,
            &state.options.stop_sequences,
        ) {
            state.done = true;
            state.pending = None;
            return Ok(());
        }
        let logits = match execute_token(
            plan,
            inputs,
            packed,
            registry,
            max_bytes,
            state.cache.as_mut(),
            next,
        ) {
            Ok(logits) => logits,
            Err(error) => {
                state.generated.pop();
                return Err(error);
            }
        };
        if state.generated.len() >= state.options.max_steps {
            state.done = true;
            state.pending = None;
            return Ok(());
        }
        match state.selector.select(&logits) {
            Ok(token) => {
                state.pending = Some(token);
                Ok(())
            }
            Err(error) => {
                state.done = true;
                state.pending = None;
                Err(error)
            }
        }
    }
}

fn execute_token(
    plan: &ExecutionPlan,
    inputs: &[OwnedTensor<f32>],
    packed: &[QuantizedMatrix<'_>],
    registry: &KernelRegistry,
    max_bytes: u64,
    cache: &mut dyn KvCacheAccess,
    token: u32,
) -> Result<Vec<f32>, GenerationError> {
    let tokens = [TokenInput::from_vec(vec![token], max_bytes)?];
    let execution = plan.execute_with_cache(inputs, &tokens, packed, cache, registry)?;
    let logits = execution.output(0).ok_or(GenerationError::MissingLogits)?;
    Ok(logits.as_slice().to_vec())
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

fn is_stop_owned(generated: &[u32], stop: Option<u32>, sequences: &[Vec<u32>]) -> bool {
    if stop.is_some_and(|stop| generated.last() == Some(&stop)) {
        return true;
    }
    sequences
        .iter()
        .filter(|sequence| !sequence.is_empty())
        .any(|sequence| generated.ends_with(sequence))
}
