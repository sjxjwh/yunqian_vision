use std::sync::{Mutex, OnceLock};

use crate::config::VehicleConfig;

pub const W_MIN: f32 = 3.0;
pub const W_MAX: f32 = 7.5;
pub const A_MAX: f32 = 16.0;
pub const J_MAX: f32 = 120.0;

pub const LOW_BAND_MIN: f32 = 3.0;
pub const LOW_BAND_MAX: f32 = 4.6;
pub const HIGH_BAND_MIN: f32 = 5.8;
pub const HIGH_BAND_MAX: f32 = 7.5;

pub const SEG_DUR_MIN: f32 = 0.28;
pub const SEG_DUR_MAX: f32 = 0.62;
pub const HOLD_PROB: f32 = 0.20;
pub const HOLD_DUR_MIN: f32 = 0.05;
pub const HOLD_DUR_MAX: f32 = 0.12;

pub const INERTIA_J: f32 = 0.25;
pub const DAMPING_B: f32 = 0.80;
pub const K_OMEGA: f32 = 0.40;
pub const K_TAU: f32 = 0.08;
pub const TAU_F: f32 = 0.40;
pub const P_IDLE: f32 = 8.0;

pub const E_MAX: f32 = 60.0;
pub const E_INIT: f32 = 60.0;
pub const E_RES: f32 = 15.0;
pub const P_HW_MAX: f32 = 220.0;
pub const DEFAULT_POWER_LIM: f32 = 80.0;
pub const DEFAULT_SEED: u64 = 42;

// s_curve_v2: zero-hold high-duty jerk-limited trapezoidal acceleration S-curve.
pub const V2_W_MIN: f32 = 3.0;
pub const V2_W_MAX: f32 = 8.2;
pub const V2_ALPHA_MIN: f32 = 14.0;
pub const V2_ALPHA_MAX: f32 = 19.0;
pub const V2_J_MAX: f32 = 180.0;

pub const V2_LOW_BAND_MIN: f32 = 3.0;
pub const V2_LOW_BAND_MAX: f32 = 4.2;
pub const V2_HIGH_BAND_MIN: f32 = 6.8;
pub const V2_HIGH_BAND_MAX: f32 = 8.2;

const ADMISSION_SAMPLES: usize = 16;

/// 16-point midpoint integration pre-segment admission check.
fn check_admission_eval<F>(duration: f32, e_start: f32, power_lim: f32, eval: F) -> bool
where
    F: Fn(f32) -> (f32, f32, f32),
{
    if duration <= 1e-6 {
        return true;
    }
    let h = duration / (ADMISSION_SAMPLES as f32);
    let mut e = e_start;
    for i in 0..ADMISSION_SAMPLES {
        let tau_mid = ((i as f32) + 0.5) * h;
        let (w, a, _j) = eval(tau_mid);
        let p = elec_power(w, a);
        if p > P_HW_MAX {
            return false;
        }
        e = (e + h * (power_lim - p)).min(E_MAX);
        if e < E_RES {
            return false;
        }
    }
    true
}

/// Deterministic xorshift64* PRNG for reproducible spin curves.
#[derive(Clone, Debug)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        if hi <= lo {
            lo
        } else {
            lo + (hi - lo) * self.next_f32()
        }
    }
}

/// Quintic S-curve basis polynomials on normalized phase `s in [0, 1]`.
/// Returns `(q(s), q'(s), q''(s))`.
pub fn quintic_basis(s: f32) -> (f32, f32, f32) {
    let s = s.clamp(0.0, 1.0);
    let oms = 1.0 - s;
    let s2 = s * s;
    let q = s2 * s * (10.0 + s * (-15.0 + 6.0 * s));
    let dq = 30.0 * s2 * oms * oms;
    let ddq = 60.0 * s * oms * (1.0 - 2.0 * s);
    (q, dq, ddq)
}

/// Minimum duration for a quintic S-curve connecting `w_a` to `w_b`
/// subject to `|alpha| <= A_MAX` and `|jerk| <= J_MAX`.
pub fn min_scurve_duration(w_a: f32, w_b: f32) -> f32 {
    let dw = (w_b - w_a).abs();
    if dw <= 1e-6 {
        return 0.0;
    }
    let d_acc = 15.0 * dw / (8.0 * A_MAX);
    let d_jerk = (10.0 * dw / (3.0_f32.sqrt() * J_MAX)).sqrt();
    d_acc.max(d_jerk)
}

/// Evaluates `(omega, alpha, jerk)` along a quintic S-curve segment.
pub fn eval_quintic(w_a: f32, w_b: f32, duration: f32, tau: f32) -> (f32, f32, f32) {
    let dw = w_b - w_a;
    if duration <= 1e-6 || dw.abs() <= 1e-6 {
        return (w_b, 0.0, 0.0);
    }
    let s = (tau / duration).clamp(0.0, 1.0);
    let (q, dq, ddq) = quintic_basis(s);
    let w = w_a + dw * q;
    let a = (dw / duration) * dq;
    let j = (dw / (duration * duration)) * ddq;
    (w, a, j)
}

/// Electrical power model calibrated to steady 80 W @ ~7.42 rad/s.
pub fn elec_power(omega: f32, alpha: f32) -> f32 {
    let tau = INERTIA_J * alpha + DAMPING_B * omega + TAU_F;
    let mech_and_loss =
        INERTIA_J * omega * alpha + (DAMPING_B + K_OMEGA) * omega * omega + K_TAU * tau * tau;
    P_IDLE + mech_and_loss.max(0.0)
}

#[derive(Clone, Copy, Debug)]
pub struct SpinSample {
    pub omega: f32,
    pub alpha: f32,
    pub jerk: f32,
    pub power: f32,
    pub energy: f32,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    w_a: f32,
    w_b: f32,
    duration: f32,
    is_hold: bool,
}

impl Segment {
    fn eval(&self, tau: f32) -> (f32, f32, f32) {
        if self.is_hold {
            (self.w_a, 0.0, 0.0)
        } else {
            eval_quintic(self.w_a, self.w_b, self.duration, tau)
        }
    }
}

/// Semi-Markov C2 quintic S-curve spin generator with 80 W / 60 J buffer admission.
#[derive(Clone, Debug)]
pub struct SemiMarkovSCurveGenerator {
    rng: XorShift64Star,
    power_lim: f32,
    energy: f32,
    want_high: bool,
    seg: Segment,
    tau: f32,
    elapsed: f32,
}

impl SemiMarkovSCurveGenerator {
    pub fn new(seed: u64, power_lim: f32) -> Self {
        let mut generator = Self {
            rng: XorShift64Star::new(seed),
            power_lim: power_lim.max(P_IDLE + 1.0),
            energy: E_INIT,
            want_high: true,
            seg: Segment {
                w_a: 4.0,
                w_b: 4.0,
                duration: 0.0,
                is_hold: true,
            },
            tau: 0.0,
            elapsed: 0.0,
        };
        generator.seg = generator.plan_next_segment(4.0, false);
        generator
    }

    pub fn energy(&self) -> f32 {
        self.energy
    }

    pub fn power_lim(&self) -> f32 {
        self.power_lim
    }

    pub fn elapsed(&self) -> f32 {
        self.elapsed
    }

    pub fn current_sample(&self) -> SpinSample {
        let (omega, alpha, jerk) = self.seg.eval(self.tau);
        let power = elec_power(omega, alpha);
        SpinSample {
            omega,
            alpha,
            jerk,
            power,
            energy: self.energy,
        }
    }

    /// 16-point midpoint integration pre-segment admission check.
    fn check_admission(&self, seg: Segment, e_start: f32) -> bool {
        check_admission_eval(seg.duration, e_start, self.power_lim, |tau| seg.eval(tau))
    }

    fn plan_next_segment(&mut self, w_a: f32, allow_hold: bool) -> Segment {
        let w_a = w_a.clamp(W_MIN, W_MAX);

        // 20% probability to insert a short constant-speed hold to further break periodicity.
        if allow_hold && self.rng.next_f32() < HOLD_PROB {
            let hold_dur = self.rng.range_f32(HOLD_DUR_MIN, HOLD_DUR_MAX);
            let hold_seg = Segment {
                w_a,
                w_b: w_a,
                duration: hold_dur,
                is_hold: true,
            };
            if self.check_admission(hold_seg, self.energy) {
                return hold_seg;
            }
        }

        // Alternate between low band [3.0, 4.6] and high band [5.8, 7.5].
        let target_high = self.want_high;
        self.want_high = !self.want_high;

        let w_b_init = if target_high {
            self.rng.range_f32(HIGH_BAND_MIN, HIGH_BAND_MAX)
        } else {
            self.rng.range_f32(LOW_BAND_MIN, LOW_BAND_MAX)
        }
        .clamp(W_MIN, W_MAX);

        let d_lo = min_scurve_duration(w_a, w_b_init).max(SEG_DUR_MIN);
        let d_hi = SEG_DUR_MAX.max(d_lo);
        let d_init = self.rng.range_f32(d_lo, d_hi);

        // Try sampled duration, then progressively lengthen D.
        for &mult in &[1.0_f32, 1.25, 1.5, 1.85, 2.2] {
            let cand = Segment {
                w_a,
                w_b: w_b_init,
                duration: (d_init * mult).max(min_scurve_duration(w_a, w_b_init)),
                is_hold: false,
            };
            if self.check_admission(cand, self.energy) {
                return cand;
            }
        }

        // Still rejected: try lowering target speed w_b toward W_MIN.
        for &frac in &[0.8_f32, 0.6, 0.4, 0.2] {
            let w_b_try = (W_MIN + (w_b_init - W_MIN) * frac).clamp(W_MIN, W_MAX);
            let d_min = min_scurve_duration(w_a, w_b_try).max(SEG_DUR_MIN);
            let d_try = self.rng.range_f32(d_min, SEG_DUR_MAX.max(d_min));
            for &mult in &[1.0_f32, 1.4] {
                let cand = Segment {
                    w_a,
                    w_b: w_b_try,
                    duration: (d_try * mult).max(d_min),
                    is_hold: false,
                };
                if self.check_admission(cand, self.energy) {
                    return cand;
                }
            }
        }

        // Final fallback: recharge segment toward low speed [3.0, min(w_a, 4.2)].
        let recharge_hi = w_a.min(4.2).max(W_MIN);
        let w_b_rec = self.rng.range_f32(W_MIN, recharge_hi).clamp(W_MIN, W_MAX);
        self.want_high = true;
        if (w_b_rec - w_a).abs() <= 1e-3 {
            Segment {
                w_a,
                w_b: w_a,
                duration: self.rng.range_f32(0.20, 0.40),
                is_hold: true,
            }
        } else {
            let d_min = min_scurve_duration(w_a, w_b_rec).max(SEG_DUR_MIN);
            let d_rec = self.rng.range_f32(d_min, SEG_DUR_MAX.max(d_min));
            let cand = Segment {
                w_a,
                w_b: w_b_rec,
                duration: d_rec,
                is_hold: false,
            };
            if self.check_admission(cand, self.energy) {
                cand
            } else {
                // Absolute safe fallback: decelerate straight to W_MIN as quickly as allowed.
                let d_safe = min_scurve_duration(w_a, W_MIN).max(SEG_DUR_MIN);
                Segment {
                    w_a,
                    w_b: W_MIN,
                    duration: d_safe,
                    is_hold: false,
                }
            }
        }
    }

    fn finish_segment(&mut self) {
        let w_end = self.seg.w_b;
        let allow_hold = !self.seg.is_hold;
        self.tau = 0.0;
        self.seg = self.plan_next_segment(w_end, allow_hold);
    }

    /// Advances the generator by `dt` seconds and returns the updated sample.
    pub fn step(&mut self, dt: f32) -> SpinSample {
        let mut remaining = dt.max(0.0);
        if remaining <= 0.0 {
            return self.current_sample();
        }
        let mut last = self.current_sample();
        while remaining > 1e-6 {
            let time_left = (self.seg.duration - self.tau).max(0.0);
            if time_left <= 1e-6 {
                self.finish_segment();
                continue;
            }
            let h = remaining.min(time_left);
            let tau_mid = self.tau + 0.5 * h;
            let (w_mid, a_mid, _) = self.seg.eval(tau_mid);
            let p_mid = elec_power(w_mid, a_mid);
            self.energy = (self.energy + h * (self.power_lim - p_mid)).min(E_MAX);

            self.tau += h;
            remaining -= h;
            self.elapsed += h;

            let (omega, alpha, jerk) = self.seg.eval(self.tau);
            let power = elec_power(omega, alpha);
            last = SpinSample {
                omega,
                alpha,
                jerk,
                power,
                energy: self.energy,
            };

            if self.tau >= self.seg.duration - 1e-6 {
                self.finish_segment();
            }
        }
        last
    }

    /// Returns only the angular velocity (rad/s) after advancing by `dt`.
    pub fn step_speed(&mut self, dt: f32) -> f32 {
        self.step(dt).omega
    }
}

/// Three-phase jerk-limited trapezoidal (or triangular) acceleration S-curve segment.
#[derive(Clone, Copy, Debug)]
pub struct TrapAccelSegment {
    pub w_a: f32,
    pub w_b: f32,
    pub t_j: f32,
    pub t_c: f32,
    pub duration: f32,
    pub a_p: f32,
    pub j_p: f32,
}

impl TrapAccelSegment {
    /// Builds a jerk-limited trapezoidal/triangular acceleration segment from `w_a` to `w_b`
    /// with peak acceleration magnitude `alpha_p` and jerk limit `j_max`.
    pub fn new(w_a: f32, w_b: f32, alpha_p: f32, j_max: f32) -> Self {
        let dw = w_b - w_a;
        let delta = dw.abs();
        if delta <= 1e-6 || alpha_p <= 1e-6 || j_max <= 1e-6 {
            return Self {
                w_a,
                w_b,
                t_j: 0.0,
                t_c: 0.0,
                duration: 0.0,
                a_p: 0.0,
                j_p: 0.0,
            };
        }
        let s_d = if dw >= 0.0 { 1.0 } else { -1.0 };
        let j_p = s_d * j_max;
        if delta >= (alpha_p * alpha_p) / j_max {
            let t_j = alpha_p / j_max;
            let t_c = delta / alpha_p - t_j;
            let duration = 2.0 * t_j + t_c;
            let a_p = s_d * alpha_p;
            Self {
                w_a,
                w_b,
                t_j,
                t_c,
                duration,
                a_p,
                j_p,
            }
        } else {
            let t_j = (delta / j_max).sqrt();
            let t_c = 0.0;
            let duration = 2.0 * t_j;
            let a_p = s_d * j_max * t_j;
            Self {
                w_a,
                w_b,
                t_j,
                t_c,
                duration,
                a_p,
                j_p,
            }
        }
    }

    /// Evaluates `(omega, alpha, jerk)` at `t in [0, duration]`.
    pub fn eval(&self, t: f32) -> (f32, f32, f32) {
        if self.duration <= 1e-6 {
            return (self.w_b, 0.0, 0.0);
        }
        let t = t.clamp(0.0, self.duration);
        if t <= self.t_j {
            let a = self.j_p * t;
            let w = self.w_a + 0.5 * self.j_p * t * t;
            (w, a, self.j_p)
        } else if t <= self.t_j + self.t_c {
            let u = t - self.t_j;
            let a = self.a_p;
            let w = (self.w_a + 0.5 * self.a_p * self.t_j) + self.a_p * u;
            (w, a, 0.0)
        } else {
            let v = (self.duration - t).max(0.0);
            let a = self.j_p * v;
            let w = self.w_b - 0.5 * self.j_p * v * v;
            (w, a, -self.j_p)
        }
    }
}

/// Zero-hold, high-duty semi-Markov jerk-limited trapezoidal acceleration S-curve generator
/// with 80 W / 60 J pre-segment energy buffer admission.
#[derive(Clone, Debug)]
pub struct SemiMarkovSCurveV2Generator {
    rng: XorShift64Star,
    power_lim: f32,
    energy: f32,
    want_high: bool,
    seg: TrapAccelSegment,
    tau: f32,
    elapsed: f32,
}

impl SemiMarkovSCurveV2Generator {
    pub fn new(seed: u64, power_lim: f32) -> Self {
        let mut generator = Self {
            rng: XorShift64Star::new(seed),
            power_lim: power_lim.max(P_IDLE + 1.0),
            energy: E_INIT,
            want_high: true,
            seg: TrapAccelSegment::new(4.0, 4.0, V2_ALPHA_MIN, V2_J_MAX),
            tau: 0.0,
            elapsed: 0.0,
        };
        generator.seg = generator.plan_next_segment(4.0);
        generator
    }

    pub fn energy(&self) -> f32 {
        self.energy
    }

    pub fn power_lim(&self) -> f32 {
        self.power_lim
    }

    pub fn elapsed(&self) -> f32 {
        self.elapsed
    }

    pub fn current_sample(&self) -> SpinSample {
        let (omega, alpha, jerk) = self.seg.eval(self.tau);
        let power = elec_power(omega, alpha);
        SpinSample {
            omega,
            alpha,
            jerk,
            power,
            energy: self.energy,
        }
    }

    fn check_admission(&self, seg: TrapAccelSegment, e_start: f32) -> bool {
        check_admission_eval(seg.duration, e_start, self.power_lim, |tau| seg.eval(tau))
    }

    fn plan_next_segment(&mut self, w_a: f32) -> TrapAccelSegment {
        let w_a = w_a.clamp(V2_W_MIN, V2_W_MAX);

        // Zero constant-speed hold: strictly alternate low [3.0, 4.2] and high [6.8, 8.2].
        let target_high = self.want_high;
        self.want_high = !self.want_high;

        let w_b_init = if target_high {
            self.rng.range_f32(V2_HIGH_BAND_MIN, V2_HIGH_BAND_MAX)
        } else {
            self.rng.range_f32(V2_LOW_BAND_MIN, V2_LOW_BAND_MAX)
        }
        .clamp(V2_W_MIN, V2_W_MAX);

        let alpha_p_init = self.rng.range_f32(V2_ALPHA_MIN, V2_ALPHA_MAX);

        // 1. Try sampled peak accel, then progressively reduce alpha_p.
        for &mult in &[1.0_f32, 0.85, 0.70, 0.55, 0.40] {
            let alpha_try = (alpha_p_init * mult).max(4.0);
            let cand = TrapAccelSegment::new(w_a, w_b_init, alpha_try, V2_J_MAX);
            if self.check_admission(cand, self.energy) {
                return cand;
            }
        }

        // 2. Try lowering target speed w_b toward V2_W_MIN.
        for &frac in &[0.85_f32, 0.70, 0.55, 0.40, 0.25] {
            let w_b_try = (V2_W_MIN + (w_b_init - V2_W_MIN) * frac).clamp(V2_W_MIN, V2_W_MAX);
            if (w_b_try - w_a).abs() <= 0.15 {
                continue;
            }
            for &mult in &[1.0_f32, 0.65] {
                let alpha_try = (alpha_p_init * mult).max(4.0);
                let cand = TrapAccelSegment::new(w_a, w_b_try, alpha_try, V2_J_MAX);
                if self.check_admission(cand, self.energy) {
                    return cand;
                }
            }
        }

        // 3. Final fallback: recharge segment toward low speed [3.0, min(w_a, 3.8)].
        let recharge_hi = w_a.min(3.8).max(V2_W_MIN);
        let mut w_b_rec = self
            .rng
            .range_f32(V2_W_MIN, recharge_hi)
            .clamp(V2_W_MIN, V2_W_MAX);
        self.want_high = true;
        if (w_b_rec - w_a).abs() <= 0.1 {
            w_b_rec = if w_a < 3.6 {
                V2_LOW_BAND_MAX
            } else {
                V2_W_MIN
            };
        }
        let cand = TrapAccelSegment::new(w_a, w_b_rec, alpha_p_init.min(V2_ALPHA_MIN), V2_J_MAX);
        if self.check_admission(cand, self.energy) {
            return cand;
        }

        // Absolute safe fallback: decelerate straight to V2_W_MIN (or step to low band max).
        let w_safe = if w_a > V2_W_MIN + 0.1 {
            V2_W_MIN
        } else {
            V2_LOW_BAND_MAX
        };
        TrapAccelSegment::new(w_a, w_safe, 8.0, V2_J_MAX)
    }

    fn finish_segment(&mut self) {
        let w_end = self.seg.w_b;
        self.tau = 0.0;
        self.seg = self.plan_next_segment(w_end);
    }

    /// Advances the generator by `dt` seconds and returns the updated sample.
    pub fn step(&mut self, dt: f32) -> SpinSample {
        let mut remaining = dt.max(0.0);
        if remaining <= 0.0 {
            return self.current_sample();
        }
        let mut last = self.current_sample();
        while remaining > 1e-6 {
            let time_left = (self.seg.duration - self.tau).max(0.0);
            if time_left <= 1e-6 {
                self.finish_segment();
                continue;
            }
            let h = remaining.min(time_left);
            let tau_mid = self.tau + 0.5 * h;
            let (w_mid, a_mid, _) = self.seg.eval(tau_mid);
            let p_mid = elec_power(w_mid, a_mid);
            self.energy = (self.energy + h * (self.power_lim - p_mid)).min(E_MAX);

            self.tau += h;
            remaining -= h;
            self.elapsed += h;

            let (omega, alpha, jerk) = self.seg.eval(self.tau);
            let power = elec_power(omega, alpha);
            last = SpinSample {
                omega,
                alpha,
                jerk,
                power,
                energy: self.energy,
            };

            if self.tau >= self.seg.duration - 1e-6 {
                self.finish_segment();
            }
        }
        last
    }

    /// Returns only the angular velocity (rad/s) after advancing by `dt`.
    pub fn step_speed(&mut self, dt: f32) -> f32 {
        self.step(dt).omega
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinMode {
    Harmonic,
    Const,
    SCurve,
    SCurveV2,
}

impl SpinMode {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "harmonic" | "" => Some(Self::Harmonic),
            "const" | "constant" => Some(Self::Const),
            "s_curve" | "scurve" => Some(Self::SCurve),
            "s_curve_v2" | "scurve_v2" | "scurvev2" => Some(Self::SCurveV2),
            _ => None,
        }
    }
}

pub struct SpinRuntime {
    mode: SpinMode,
    scurve: Option<Mutex<SemiMarkovSCurveGenerator>>,
    scurve_v2: Option<Mutex<SemiMarkovSCurveV2Generator>>,
}

impl SpinRuntime {
    fn from_env(is_enemy: bool) -> Self {
        let raw_mode = if is_enemy {
            std::env::var("DAEDALUS_ENEMY_SPIN_MODE")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| std::env::var("DAEDALUS_SPIN_MODE").ok())
        } else {
            std::env::var("DAEDALUS_SPIN_MODE").ok()
        };

        let mode = match raw_mode.as_deref() {
            Some(s) => SpinMode::parse(s).unwrap_or_else(|| {
                eprintln!("[spin_profile] unknown spin mode '{s}', falling back to harmonic");
                SpinMode::Harmonic
            }),
            None => SpinMode::Harmonic,
        };

        let read_seed_and_power = || {
            let seed = std::env::var("DAEDALUS_SPIN_SEED")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(DEFAULT_SEED);
            let power_lim = std::env::var("DAEDALUS_SPIN_POWER_LIM")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > P_IDLE + 1.0)
                .unwrap_or(DEFAULT_POWER_LIM);
            (seed, power_lim)
        };

        let mut scurve = None;
        let mut scurve_v2 = None;

        match mode {
            SpinMode::SCurve => {
                let (seed, power_lim) = read_seed_and_power();
                eprintln!(
                    "[spin_profile] {} mode=s_curve seed={} power_lim={:.1}W",
                    if is_enemy { "enemy" } else { "self" },
                    seed,
                    power_lim
                );
                scurve = Some(Mutex::new(SemiMarkovSCurveGenerator::new(seed, power_lim)));
            }
            SpinMode::SCurveV2 => {
                let (seed, power_lim) = read_seed_and_power();
                eprintln!(
                    "[spin_profile] {} mode=s_curve_v2 seed={} power_lim={:.1}W",
                    if is_enemy { "enemy" } else { "self" },
                    seed,
                    power_lim
                );
                scurve_v2 = Some(Mutex::new(SemiMarkovSCurveV2Generator::new(
                    seed, power_lim,
                )));
            }
            _ => {
                if raw_mode.is_some() {
                    eprintln!(
                        "[spin_profile] {} mode={:?}",
                        if is_enemy { "enemy" } else { "self" },
                        mode
                    );
                }
            }
        }

        Self {
            mode,
            scurve,
            scurve_v2,
        }
    }

    pub fn speed_at(&self, vehicle: &VehicleConfig, t_secs: f32, dt: f32) -> f32 {
        match self.mode {
            SpinMode::Harmonic => vehicle.spin_speed_at(t_secs),
            SpinMode::Const => vehicle.rotation_speed,
            SpinMode::SCurve => {
                if let Some(ref mtx) = self.scurve {
                    let mut generator = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    generator.step_speed(dt.clamp(0.0, 0.05))
                } else {
                    vehicle.spin_speed_at(t_secs)
                }
            }
            SpinMode::SCurveV2 => {
                if let Some(ref mtx) = self.scurve_v2 {
                    let mut generator = mtx.lock().unwrap_or_else(|e| e.into_inner());
                    generator.step_speed(dt.clamp(0.0, 0.05))
                } else {
                    vehicle.spin_speed_at(t_secs)
                }
            }
        }
    }
}

pub fn enemy_spin_speed(vehicle: &VehicleConfig, t_secs: f32, dt: f32) -> f32 {
    static ENEMY_SPIN: OnceLock<SpinRuntime> = OnceLock::new();
    ENEMY_SPIN
        .get_or_init(|| SpinRuntime::from_env(true))
        .speed_at(vehicle, t_secs, dt)
}

pub fn self_spin_speed(vehicle: &VehicleConfig, t_secs: f32, dt: f32) -> f32 {
    static SELF_SPIN_RT: OnceLock<SpinRuntime> = OnceLock::new();
    SELF_SPIN_RT
        .get_or_init(|| SpinRuntime::from_env(false))
        .speed_at(vehicle, t_secs, dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quintic_basis_c2_endpoints_and_monotonicity() {
        let (q0, dq0, ddq0) = quintic_basis(0.0);
        let (q1, dq1, ddq1) = quintic_basis(1.0);
        assert!((q0 - 0.0).abs() < 1e-6);
        assert!((q1 - 1.0).abs() < 1e-6);
        assert!(dq0.abs() < 1e-6 && dq1.abs() < 1e-6);
        assert!(ddq0.abs() < 1e-6 && ddq1.abs() < 1e-6);

        let mut prev_q = q0;
        for i in 1..=100 {
            let s = i as f32 / 100.0;
            let (q, dq, ddq) = quintic_basis(s);
            assert!(q >= prev_q - 1e-6);
            assert!(dq >= -1e-6 && dq <= 1.875 + 1e-4);
            assert!(ddq.abs() <= 10.0 / 3.0_f32.sqrt() + 1e-3);
            prev_q = q;
        }
    }

    #[test]
    fn segment_endpoints_are_c2_continuous() {
        let mut generator = SemiMarkovSCurveGenerator::new(DEFAULT_SEED, DEFAULT_POWER_LIM);
        let dt = 1.0 / 240.0;
        let mut prev_w = generator.current_sample().omega;
        let mut prev_a = generator.current_sample().alpha;
        let mut prev_j = generator.current_sample().jerk;

        // Track continuity across ~20 seconds of segment transitions.
        for _ in 0..(20 * 240) {
            let sample = generator.step(dt);
            let dw_max = A_MAX * dt + 0.05;
            let da_max = J_MAX * dt + 0.5;
            assert!(
                (sample.omega - prev_w).abs() <= dw_max,
                "omega jump: {prev_w} -> {}",
                sample.omega
            );
            assert!(
                (sample.alpha - prev_a).abs() <= da_max,
                "alpha jump: {prev_a} -> {}",
                sample.alpha
            );
            assert!(sample.jerk.is_finite() && prev_j.is_finite());
            prev_w = sample.omega;
            prev_a = sample.alpha;
            prev_j = sample.jerk;
        }
    }

    #[test]
    fn scurve_60s_bounds_energy_and_power_stats() {
        let dt = 1.0 / 240.0;
        let steps = 60 * 240;
        let mut generator = SemiMarkovSCurveGenerator::new(DEFAULT_SEED, DEFAULT_POWER_LIM);

        let mut p_sum = 0.0_f64;
        let mut p_peak = 0.0_f32;
        let mut e_min = E_INIT;
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        let mut a_max = 0.0_f32;
        let mut a_sq_sum = 0.0_f64;
        let mut j_max = 0.0_f32;

        for _ in 0..steps {
            let s = generator.step(dt);
            assert!(
                s.omega >= W_MIN - 1e-4 && s.omega <= W_MAX + 1e-4,
                "omega out of bounds: {}",
                s.omega
            );
            assert!(
                s.alpha.abs() <= A_MAX + 1e-2,
                "alpha out of bounds: {}",
                s.alpha
            );
            assert!(
                s.jerk.abs() <= J_MAX + 1e-1,
                "jerk out of bounds: {}",
                s.jerk
            );
            assert!(
                s.energy >= E_RES - 1e-2,
                "energy below reserve: {}",
                s.energy
            );
            assert!(
                s.power <= P_HW_MAX + 1e-2,
                "power above hw max: {}",
                s.power
            );

            p_sum += s.power as f64;
            p_peak = p_peak.max(s.power);
            e_min = e_min.min(s.energy);
            w_min = w_min.min(s.omega);
            w_max = w_max.max(s.omega);
            a_max = a_max.max(s.alpha.abs());
            a_sq_sum += (s.alpha as f64) * (s.alpha as f64);
            j_max = j_max.max(s.jerk.abs());
        }

        let p_avg = (p_sum / steps as f64) as f32;
        let a_rms = (a_sq_sum / steps as f64).sqrt() as f32;
        println!(
            "[s_curve 60s stats] P_avg={:.2}W P_peak={:.2}W E_min={:.2}J w_min/max={:.2}/{:.2} rad/s a_max={:.2} rad/s^2 a_rms={:.2} rad/s^2 j_max={:.2} rad/s^3",
            p_avg, p_peak, e_min, w_min, w_max, a_max, a_rms, j_max
        );

        assert!(
            p_avg <= DEFAULT_POWER_LIM + 1.0,
            "average power too high: {p_avg}"
        );
        assert!(e_min >= E_RES, "E_min below reserve: {e_min}");
    }

    #[test]
    fn harmonic_60s_stats_with_a_rms() {
        let dt = 1.0 / 240.0;
        let steps = 60 * 240;
        // Matches .sim/run/config.toml harmonic parameters.
        let w0 = 4.92_f32;
        let f0 = 0.57_f32;
        let b1 = 0.00_f32;
        let a2 = 1.91_f32;
        let b2 = -0.85_f32;
        let om = std::f32::consts::TAU * f0;

        let mut energy = E_INIT;
        let mut p_sum = 0.0_f64;
        let mut p_peak = 0.0_f32;
        let mut e_min = E_INIT;
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        let mut a_max = 0.0_f32;
        let mut a_sq_sum = 0.0_f64;
        let mut j_max = 0.0_f32;

        for i in 0..steps {
            let t = (i as f32 + 0.5) * dt;
            let ph = om * t;
            let w = w0 + b1 * ph.sin() + a2 * (2.0 * ph).cos() + b2 * (2.0 * ph).sin();
            let a = om
                * (b1 * ph.cos() - 2.0 * a2 * (2.0 * ph).sin() + 2.0 * b2 * (2.0 * ph).cos());
            let j = om
                * om
                * (-b1 * ph.sin() - 4.0 * a2 * (2.0 * ph).cos() - 4.0 * b2 * (2.0 * ph).sin());
            let p = elec_power(w, a);
            energy = (energy + dt * (DEFAULT_POWER_LIM - p)).min(E_MAX);

            p_sum += p as f64;
            p_peak = p_peak.max(p);
            e_min = e_min.min(energy);
            w_min = w_min.min(w);
            w_max = w_max.max(w);
            a_max = a_max.max(a.abs());
            a_sq_sum += (a as f64) * (a as f64);
            j_max = j_max.max(j.abs());
        }

        let p_avg = (p_sum / steps as f64) as f32;
        let a_rms = (a_sq_sum / steps as f64).sqrt() as f32;
        println!(
            "[harmonic 60s stats] P_avg={:.2}W P_peak={:.2}W E_min={:.2}J w_min/max={:.2}/{:.2} rad/s a_max={:.2} rad/s^2 a_rms={:.2} rad/s^2 j_max={:.2} rad/s^3",
            p_avg, p_peak, e_min, w_min, w_max, a_max, a_rms, j_max
        );
    }

    #[test]
    fn trap_scurve_segment_trapezoidal_and_triangular() {
        // Trapezoidal case: delta = 4.0 >= 16^2 / 180 = 1.422
        let trap = TrapAccelSegment::new(3.5, 7.5, 16.0, V2_J_MAX);
        assert!(trap.t_c > 0.0);
        let (w0, a0, _) = trap.eval(0.0);
        let (w1, a1, _) = trap.eval(trap.duration);
        assert!((w0 - 3.5).abs() < 1e-5);
        assert!((w1 - 7.5).abs() < 1e-5);
        assert!(a0.abs() < 1e-5 && a1.abs() < 1e-5);

        let mut prev_w = w0;
        for i in 1..=200 {
            let t = trap.duration * (i as f32 / 200.0);
            let (w, a, j) = trap.eval(t);
            assert!(w >= prev_w - 1e-5);
            assert!(a >= -1e-5 && a <= 16.0 + 1e-4);
            assert!(j.abs() <= V2_J_MAX + 1e-3);
            prev_w = w;
        }

        // Check continuity across phase boundaries t_j and t_j + t_c.
        let eps = 1e-5;
        let (wl1, al1, _) = trap.eval(trap.t_j - eps);
        let (wr1, ar1, _) = trap.eval(trap.t_j + eps);
        assert!((wl1 - wr1).abs() < 1e-3 && (al1 - ar1).abs() < 1e-2);
        let (wl2, al2, _) = trap.eval(trap.t_j + trap.t_c - eps);
        let (wr2, ar2, _) = trap.eval(trap.t_j + trap.t_c + eps);
        assert!((wl2 - wr2).abs() < 1e-3 && (al2 - ar2).abs() < 1e-2);

        // Triangular case (deceleration): delta = 0.8 < 18^2 / 180 = 1.8
        let tri = TrapAccelSegment::new(4.0, 3.2, 18.0, V2_J_MAX);
        assert_eq!(tri.t_c, 0.0);
        let (tw0, ta0, _) = tri.eval(0.0);
        let (tw1, ta1, _) = tri.eval(tri.duration);
        assert!((tw0 - 4.0).abs() < 1e-5);
        assert!((tw1 - 3.2).abs() < 1e-5);
        assert!(ta0.abs() < 1e-5 && ta1.abs() < 1e-5);
        let mut prev_tw = tw0;
        for i in 1..=200 {
            let t = tri.duration * (i as f32 / 200.0);
            let (w, a, j) = tri.eval(t);
            assert!(w <= prev_tw + 1e-5);
            assert!(a <= 1e-5 && a.abs() < 18.0);
            assert!(j.abs() <= V2_J_MAX + 1e-3);
            prev_tw = w;
        }
    }

    #[test]
    fn scurve_v2_endpoints_are_c1_continuous_and_zero_hold() {
        let mut generator = SemiMarkovSCurveV2Generator::new(DEFAULT_SEED, DEFAULT_POWER_LIM);
        let dt = 1.0 / 240.0;
        let mut prev_w = generator.current_sample().omega;
        let mut prev_a = generator.current_sample().alpha;
        let mut near_zero_alpha_streak = 0usize;
        let mut max_zero_streak = 0usize;

        for _ in 0..(20 * 240) {
            let s = generator.step(dt);
            let dw_max = V2_ALPHA_MAX * dt + 0.05;
            let da_max = V2_J_MAX * dt + 1.0;
            assert!(
                (s.omega - prev_w).abs() <= dw_max,
                "omega jump: {prev_w} -> {}",
                s.omega
            );
            assert!(
                (s.alpha - prev_a).abs() <= da_max,
                "alpha jump: {prev_a} -> {}",
                s.alpha
            );
            assert!(s.jerk.is_finite());

            if s.alpha.abs() < 1e-3 {
                near_zero_alpha_streak += 1;
                max_zero_streak = max_zero_streak.max(near_zero_alpha_streak);
            } else {
                near_zero_alpha_streak = 0;
            }
            prev_w = s.omega;
            prev_a = s.alpha;
        }
        // Zero hold: alpha should never stay near zero for more than a couple samples at segment boundaries.
        assert!(
            max_zero_streak <= 2,
            "unexpected zero-alpha hold streak: {max_zero_streak} ticks"
        );
    }

    #[test]
    fn scurve_v2_60s_bounds_energy_and_power_stats() {
        let dt = 1.0 / 240.0;
        let steps = 60 * 240;
        let mut generator = SemiMarkovSCurveV2Generator::new(DEFAULT_SEED, DEFAULT_POWER_LIM);

        let mut p_sum = 0.0_f64;
        let mut p_peak = 0.0_f32;
        let mut e_min = E_INIT;
        let mut w_min = f32::INFINITY;
        let mut w_max = f32::NEG_INFINITY;
        let mut a_max = 0.0_f32;
        let mut a_sq_sum = 0.0_f64;
        let mut j_max = 0.0_f32;
        let mut d_min = generator.seg.duration;
        let mut d_max = generator.seg.duration;

        for _ in 0..steps {
            let s = generator.step(dt);
            d_min = d_min.min(generator.seg.duration);
            d_max = d_max.max(generator.seg.duration);
            assert!(
                s.omega >= V2_W_MIN - 1e-4 && s.omega <= V2_W_MAX + 1e-4,
                "omega out of bounds: {}",
                s.omega
            );
            assert!(
                s.alpha.abs() <= V2_ALPHA_MAX + 1e-2,
                "alpha out of bounds: {}",
                s.alpha
            );
            assert!(
                s.jerk.abs() <= V2_J_MAX + 1e-1,
                "jerk out of bounds: {}",
                s.jerk
            );
            assert!(
                s.energy >= E_RES - 1e-2,
                "energy below reserve: {}",
                s.energy
            );
            assert!(
                s.power <= P_HW_MAX + 1e-2,
                "power above hw max: {}",
                s.power
            );

            p_sum += s.power as f64;
            p_peak = p_peak.max(s.power);
            e_min = e_min.min(s.energy);
            w_min = w_min.min(s.omega);
            w_max = w_max.max(s.omega);
            a_max = a_max.max(s.alpha.abs());
            a_sq_sum += (s.alpha as f64) * (s.alpha as f64);
            j_max = j_max.max(s.jerk.abs());
        }

        let p_avg = (p_sum / steps as f64) as f32;
        let a_rms = (a_sq_sum / steps as f64).sqrt() as f32;
        println!(
            "[s_curve_v2 60s stats] P_avg={:.2}W P_peak={:.2}W E_min={:.2}J w_min/max={:.2}/{:.2} rad/s a_max={:.2} rad/s^2 a_rms={:.2} rad/s^2 j_max={:.2} rad/s^3 D_min/max={:.3}/{:.3}s",
            p_avg, p_peak, e_min, w_min, w_max, a_max, a_rms, j_max, d_min, d_max
        );

        assert!(
            p_avg <= DEFAULT_POWER_LIM + 1.0,
            "average power too high: {p_avg}"
        );
        assert!(e_min >= E_RES, "E_min below reserve: {e_min}");
    }

    #[test]
    fn scurve_v2_is_deterministic_for_same_seed() {
        let mut g1 = SemiMarkovSCurveV2Generator::new(123, DEFAULT_POWER_LIM);
        let mut g2 = SemiMarkovSCurveV2Generator::new(123, DEFAULT_POWER_LIM);
        let mut g3 = SemiMarkovSCurveV2Generator::new(456, DEFAULT_POWER_LIM);
        let mut differs = false;
        for _ in 0..1000 {
            let w1 = g1.step_speed(1.0 / 240.0);
            let w2 = g2.step_speed(1.0 / 240.0);
            let w3 = g3.step_speed(1.0 / 240.0);
            assert_eq!(w1.to_bits(), w2.to_bits());
            if (w1 - w3).abs() > 1e-4 {
                differs = true;
            }
        }
        assert!(differs);
    }

    #[test]
    fn spin_mode_parses_s_curve_v2() {
        assert_eq!(SpinMode::parse("s_curve_v2"), Some(SpinMode::SCurveV2));
        assert_eq!(SpinMode::parse("S_CURVE_V2"), Some(SpinMode::SCurveV2));
        assert_eq!(SpinMode::parse("scurve_v2"), Some(SpinMode::SCurveV2));
        assert_eq!(SpinMode::parse("s_curve"), Some(SpinMode::SCurve));
        assert_eq!(SpinMode::parse("harmonic"), Some(SpinMode::Harmonic));
        assert_eq!(SpinMode::parse("const"), Some(SpinMode::Const));
    }

    #[test]
    fn scurve_is_deterministic_for_same_seed() {
        let mut g1 = SemiMarkovSCurveGenerator::new(123, DEFAULT_POWER_LIM);
        let mut g2 = SemiMarkovSCurveGenerator::new(123, DEFAULT_POWER_LIM);
        let mut g3 = SemiMarkovSCurveGenerator::new(456, DEFAULT_POWER_LIM);
        let mut differs = false;
        for _ in 0..1000 {
            let w1 = g1.step_speed(1.0 / 240.0);
            let w2 = g2.step_speed(1.0 / 240.0);
            let w3 = g3.step_speed(1.0 / 240.0);
            assert_eq!(w1.to_bits(), w2.to_bits());
            if (w1 - w3).abs() > 1e-4 {
                differs = true;
            }
        }
        assert!(differs);
    }

    #[test]
    fn steady_7_42_power_matches_80w_calibration() {
        let p = elec_power(7.42, 0.0);
        assert!(p > 75.0 && p < 80.0, "unexpected power @ 7.42 rad/s: {p}");
    }
}
