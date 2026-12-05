//! Explicit rotary-position parameters for FP32 reference kernels.
use crate::KernelError;
use rci_tensor::TensorShape;
use serde::Serialize;

/// Pairing within the first rotary-width channels; trailing channels are copied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RopeLayout {
    /// Pair channels (0,1), (2,3), ... .
    Interleaved,
    /// Pair channels (0,R/2), (1,R/2+1), ... within rotary width R.
    SplitHalf,
}

/// Maximum number of per-pair frequency multipliers retained inline.
pub const MAX_ROPE_FREQUENCIES: usize = 128;

/// Validated fixed parameters. Angles are position/position_scale times
/// `base^(-2*pair/rotary_width)`, optionally multiplied by a per-pair frequency
/// scale and a global amplitude. The default constructor applies neither.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RopeConfig {
    rotary_width: usize,
    base: f32,
    position_scale: f32,
    context_length: u32,
    layout: RopeLayout,
    #[serde(skip)]
    frequency_scale: [f32; MAX_ROPE_FREQUENCIES],
    #[serde(skip)]
    frequency_scale_len: u8,
    amplitude: f32,
}
impl RopeConfig {
    pub fn new(
        rotary_width: usize,
        base: f32,
        position_scale: f32,
        context_length: u32,
        layout: RopeLayout,
    ) -> Result<Self, KernelError> {
        if rotary_width == 0 || rotary_width % 2 != 0 {
            return Err(KernelError::InvalidRopeConfig(
                "rotary width must be positive and even",
            ));
        }
        if !base.is_finite() || base <= 1.0 {
            return Err(KernelError::InvalidRopeConfig(
                "base must be finite and greater than one",
            ));
        }
        if !position_scale.is_finite() || position_scale <= 0.0 {
            return Err(KernelError::InvalidRopeConfig(
                "position scale must be finite and positive",
            ));
        }
        if context_length == 0 {
            return Err(KernelError::InvalidRopeConfig(
                "context length must be positive",
            ));
        }
        Ok(Self {
            rotary_width,
            base,
            position_scale,
            context_length,
            layout,
            frequency_scale: [1.0; MAX_ROPE_FREQUENCIES],
            frequency_scale_len: 0,
            amplitude: 1.0,
        })
    }
    /// Build a configuration with per-pair frequency multipliers and an
    /// amplitude applied to both sine and cosine coefficients.
    ///
    /// `frequency_scale` must contain exactly `rotary_width / 2` finite,
    /// positive multipliers. At most [`MAX_ROPE_FREQUENCIES`] pairs are
    /// supported.
    pub fn with_frequency_scales(
        rotary_width: usize,
        base: f32,
        position_scale: f32,
        context_length: u32,
        layout: RopeLayout,
        frequency_scale: &[f32],
        amplitude: f32,
    ) -> Result<Self, KernelError> {
        let mut config = Self::new(rotary_width, base, position_scale, context_length, layout)?;
        if frequency_scale.len() != rotary_width / 2 {
            return Err(KernelError::InvalidRopeConfig(
                "frequency scale count must equal half the rotary width",
            ));
        }
        if frequency_scale.len() > MAX_ROPE_FREQUENCIES {
            return Err(KernelError::InvalidRopeConfig(
                "frequency scale count exceeds the inline limit",
            ));
        }
        if frequency_scale
            .iter()
            .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return Err(KernelError::InvalidRopeConfig(
                "frequency scales must be finite and positive",
            ));
        }
        if !amplitude.is_finite() || amplitude <= 0.0 {
            return Err(KernelError::InvalidRopeConfig(
                "rope amplitude must be finite and positive",
            ));
        }
        config.frequency_scale[..frequency_scale.len()].copy_from_slice(frequency_scale);
        config.frequency_scale_len = u8::try_from(frequency_scale.len())
            .map_err(|_| KernelError::InvalidRopeConfig("frequency scale count overflow"))?;
        config.amplitude = amplitude;
        Ok(config)
    }
    /// Conventional YaRN frequency interpolation for a longer target context.
    ///
    /// `original_context` is the checkpoint training context. `beta_fast` and
    /// `beta_slow` default to 32 and 1 in callers. High-frequency pairs stay
    /// unchanged, low-frequency pairs scale by `original/target`, and the
    /// middle interpolates. The default amplitude is `0.1*ln(scale)+1`.
    pub fn yarn(
        rotary_width: usize,
        base: f32,
        original_context: u32,
        target_context: u32,
        beta_fast: f32,
        beta_slow: f32,
        layout: RopeLayout,
    ) -> Result<Self, KernelError> {
        if original_context == 0 || target_context == 0 {
            return Err(KernelError::InvalidRopeConfig(
                "YaRN contexts must be positive",
            ));
        }
        if !beta_fast.is_finite()
            || !beta_slow.is_finite()
            || beta_fast <= 0.0
            || beta_slow <= 0.0
            || beta_fast <= beta_slow
        {
            return Err(KernelError::InvalidRopeConfig(
                "YaRN beta values must be finite and beta_fast > beta_slow > 0",
            ));
        }
        if rotary_width % 2 != 0 || rotary_width == 0 {
            return Err(KernelError::InvalidRopeConfig(
                "rotary width must be positive and even",
            ));
        }
        let pairs = rotary_width / 2;
        if pairs > MAX_ROPE_FREQUENCIES {
            return Err(KernelError::InvalidRopeConfig(
                "frequency scale count exceeds the inline limit",
            ));
        }
        let factor = f64::from(target_context) / f64::from(original_context);
        let dimension = f64::from(
            u32::try_from(rotary_width)
                .map_err(|_| KernelError::InvalidRopeConfig("rotary width does not fit in u32"))?,
        );
        let log_base = f64::from(base).ln();
        let correction = |rotations: f64| {
            (dimension
                * (f64::from(original_context) / (rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * log_base)
        };
        let low = correction(f64::from(beta_fast))
            .floor()
            .clamp(0.0, (pairs - 1) as f64);
        let high = correction(f64::from(beta_slow))
            .ceil()
            .clamp(low + 1.0, (pairs - 1) as f64);
        let mut scales = [1.0f32; MAX_ROPE_FREQUENCIES];
        for (pair, scale) in scales[..pairs].iter_mut().enumerate() {
            let index = pair as f64;
            *scale = if index <= low {
                1.0
            } else if index >= high {
                (1.0 / factor) as f32
            } else {
                let ramp = (index - low) / (high - low);
                ((1.0 - ramp) + ramp / factor) as f32
            };
        }
        let amplitude = if factor > 1.0 {
            (0.1 * factor.ln() + 1.0) as f32
        } else {
            1.0
        };
        Self::with_frequency_scales(
            rotary_width,
            base,
            1.0,
            target_context,
            layout,
            &scales[..pairs],
            amplitude,
        )
    }
    /// Dynamic-NTK base adjustment for a target context.
    ///
    /// The effective base becomes `base * scale^(rotary_width/(rotary_width-2))`
    /// where `scale = target_context/original_context`. This is a fixed
    /// configuration; callers rebuilding at each context change should create a
    /// new config.
    pub fn dynamic_ntk(
        rotary_width: usize,
        base: f32,
        original_context: u32,
        target_context: u32,
        layout: RopeLayout,
    ) -> Result<Self, KernelError> {
        if original_context == 0 || target_context == 0 {
            return Err(KernelError::InvalidRopeConfig(
                "dynamic-NTK contexts must be positive",
            ));
        }
        if rotary_width < 4 || rotary_width % 2 != 0 {
            return Err(KernelError::InvalidRopeConfig(
                "dynamic-NTK requires an even rotary width of at least four",
            ));
        }
        let scale = f64::from(target_context) / f64::from(original_context);
        let exponent = rotary_width as f64 / (rotary_width - 2) as f64;
        let adjusted = f64::from(base) * scale.powf(exponent);
        if !adjusted.is_finite() || adjusted > f64::from(f32::MAX) {
            return Err(KernelError::InvalidRopeConfig("dynamic-NTK base overflow"));
        }
        let adjusted = adjusted as f32;
        Self::new(rotary_width, adjusted, 1.0, target_context, layout)
    }
    pub fn rotary_width(&self) -> usize {
        self.rotary_width
    }
    pub fn base(&self) -> f32 {
        self.base
    }
    pub fn position_scale(&self) -> f32 {
        self.position_scale
    }
    pub fn context_length(&self) -> u32 {
        self.context_length
    }
    pub fn layout(&self) -> RopeLayout {
        self.layout
    }
    /// Per-pair frequency multipliers, or an empty slice when unset.
    pub fn frequency_scales(&self) -> &[f32] {
        &self.frequency_scale[..usize::from(self.frequency_scale_len)]
    }
    /// Global sine/cosine amplitude.
    pub fn amplitude(&self) -> f32 {
        self.amplitude
    }
    pub(crate) fn frequency_scale(&self, pair: usize) -> f32 {
        if self.frequency_scale_len == 0 {
            1.0
        } else {
            self.frequency_scale[pair]
        }
    }

    /// Validate rank, rotary width and every position, including for empty heads.
    /// Returns [tokens, heads, head_width] without allocating or reading payloads.
    pub fn validate(
        &self,
        shape: &TensorShape,
        positions: RopePositions<'_>,
    ) -> Result<[usize; 3], KernelError> {
        let dims = shape.dimensions();
        if dims.len() != 3 {
            return Err(KernelError::InvalidRank {
                operand: "input",
                expected: 3,
                actual: dims.len(),
            });
        }
        if self.rotary_width > dims[2] {
            return Err(KernelError::InvalidRopeConfig(
                "rotary width exceeds head width",
            ));
        }
        positions.validate(dims[0], self.context_length)?;
        Ok([dims[0], dims[1], dims[2]])
    }
}

/// Integer positions, independent of token IDs. Explicit positions may repeat or
/// be nonmonotonic. Contiguous positions advance by one from start, without allocation.
#[derive(Debug, Clone, Copy)]
pub enum RopePositions<'a> {
    Explicit(&'a [u32]),
    Contiguous { start: u32 },
}
impl RopePositions<'_> {
    fn validate(self, tokens: usize, context: u32) -> Result<(), KernelError> {
        match self {
            Self::Explicit(values) => {
                if values.len() != tokens {
                    return Err(KernelError::ShapeMismatch {
                        operation: "rope positions",
                    });
                }
                for (index, &position) in values.iter().enumerate() {
                    if position >= context {
                        return Err(KernelError::InvalidRopePosition {
                            index,
                            position,
                            context,
                        });
                    }
                }
            }
            Self::Contiguous { start } => {
                // Even an empty range must have a valid starting position.
                if start >= context {
                    return Err(KernelError::InvalidRopePosition {
                        index: 0,
                        position: start,
                        context,
                    });
                }
                if tokens > 0 {
                    let offset =
                        u32::try_from(tokens - 1).map_err(|_| KernelError::RopePositionOverflow)?;
                    let last = start
                        .checked_add(offset)
                        .ok_or(KernelError::RopePositionOverflow)?;
                    if last >= context {
                        return Err(KernelError::InvalidRopePosition {
                            index: tokens - 1,
                            position: last,
                            context,
                        });
                    }
                }
            }
        }
        Ok(())
    }
    pub(crate) fn at(self, index: usize) -> u32 {
        match self {
            Self::Explicit(values) => values[index],
            Self::Contiguous { start } => {
                start + u32::try_from(index).expect("validated position offset")
            }
        }
    }
}
