/// Rng: owns the xoshiro256** state, hides SplitMix64 seeding, exposes reproducible uniform draws.
#[derive(Debug)]
pub struct Rng {
    state: [u64; 4],
}

impl Rng {
    /// Seed the four state words with consecutive SplitMix64 outputs of `seed`.
    pub fn new(seed: u64) -> Rng {
        let mut split_mix_state = seed;
        let mut split_mix = || {
            split_mix_state = split_mix_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut mixed = split_mix_state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            mixed ^ (mixed >> 31)
        };
        let state = [split_mix(), split_mix(), split_mix(), split_mix()];
        Rng { state }
    }

    /// Advance the state and return the xoshiro256** output `rotl(s[1] * 5, 7) * 9`.
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.state;
        let output = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let s1_shifted = s[1] << 17;

        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= s1_shifted;
        s[3] = s[3].rotate_left(45);

        output
    }

    /// Draw a uniform f64 in `[0, 1)` as `(next_u64 >> 11) * 2^-53`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        bits as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_values_stay_in_range() {
        let mut rng = Rng::new(7);
        let mut sum = 0.0;
        const N_DRAWS: usize = 100_000;
        for _draw_index in 0..N_DRAWS {
            let x = rng.next_f64();
            let is_in_unit_range = (0.0..1.0).contains(&x);
            assert!(is_in_unit_range, "next_f64 must stay in [0, 1), got {x}");
            sum += x;
        }
        let mean = sum / N_DRAWS as f64;
        let is_mean_centered = (mean - 0.5).abs() < 0.01;
        assert!(
            is_mean_centered,
            "next_f64 must be uniform on [0, 1), but its mean is {mean}"
        );
    }

    #[test]
    fn different_seeds_diverge() {
        let mut rng_a = Rng::new(1);
        let mut rng_b = Rng::new(2);
        let is_diff_stream = (0..8).any(|_draw_index| {
            let a = rng_a.next_u64();
            let b = rng_b.next_u64();
            a != b
        });
        assert!(is_diff_stream, "the seed must determine the stream");
    }
}
