//! Keyframes: numbers pinned to frames, blended in between the way Blender does it by default.

use serde::{Deserialize, Serialize};

/// A point in time. Frame 1 is the first, as in Blender.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub time: f32,
    pub fps: f32,
}

impl Moment {
    pub fn frame(frame: u32, fps: f32) -> Self {
        Self { time: frame.saturating_sub(1) as f32 / fps, fps }
    }

    pub fn number(self) -> f32 {
        self.time * self.fps + 1.0
    }
}

/// How a key travels to the next one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ease {
    #[default]
    Bezier,
    Linear,
    Constant,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Key {
    pub frame: i32,
    pub value: f32,
    #[serde(default)]
    pub ease: Ease,
}

/// Adds a key, or changes the one already on that frame.
pub fn insert(keys: &mut Vec<Key>, frame: i32, value: f32) {
    match keys.binary_search_by_key(&frame, |k| k.frame) {
        Ok(i) => keys[i].value = value,
        Err(i) => {
            let ease = keys.get(i.saturating_sub(1)).map_or(Ease::default(), |k| k.ease);
            keys.insert(i, Key { frame, value, ease });
        }
    }
}

/// Sorts keys and keeps the last of any that share a frame.
pub fn tidy(keys: &mut Vec<Key>) {
    keys.retain(|k| k.value.is_finite());
    keys.reverse();
    keys.sort_by_key(|k| k.frame);
    keys.dedup_by_key(|k| k.frame);
}

/// Slope through key `i`: level at the ends and at peaks, so motion never overshoots a key.
fn slope(keys: &[Key], i: usize) -> f32 {
    let step = |i: usize| {
        let (a, b) = (keys[i], keys[i + 1]);
        ((b.value - a.value) / (b.frame - a.frame) as f32, (b.frame - a.frame) as f32)
    };
    if i == 0 || i + 1 >= keys.len() {
        return 0.0;
    }
    let ((d0, h0), (d1, h1)) = (step(i - 1), step(i));
    if d0 * d1 <= 0.0 {
        return 0.0;
    }
    let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
    (w0 + w1) / (w0 / d0 + w1 / d1)
}

pub fn sample(keys: &[Key], frame: f32) -> f32 {
    let next = keys.partition_point(|k| k.frame as f32 <= frame);
    let (Some(i), Some(b)) = (next.checked_sub(1), keys.get(next)) else {
        return if next == 0 { keys[0].value } else { keys[next - 1].value };
    };
    let a = keys[i];
    let h = (b.frame - a.frame) as f32;
    let t = (frame - a.frame as f32) / h;
    match a.ease {
        Ease::Constant => a.value,
        Ease::Linear => a.value + (b.value - a.value) * t,
        Ease::Bezier => {
            let (t2, t3) = (t * t, t * t * t);
            let blend = 3.0 * t2 - 2.0 * t3;
            a.value + (b.value - a.value) * blend
                + h * ((t3 - 2.0 * t2 + t) * slope(keys, i) + (t3 - t2) * slope(keys, next))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_blend_and_hold() {
        let mut k = vec![];
        for (f, v) in [(20, 3.0), (1, 0.0), (11, 1.0), (11, 2.0)] {
            insert(&mut k, f, v);
        }
        assert_eq!(k.iter().map(|k| k.frame).collect::<Vec<_>>(), [1, 11, 20]);
        assert_eq!((sample(&k, -5.0), sample(&k, 1.0), sample(&k, 11.0), sample(&k, 99.0)), (0.0, 0.0, 2.0, 3.0));
        // Starts and stops gently, and never leaves the range of its keys.
        assert!(sample(&k, 2.0) < 0.1 && (0..200).all(|i| (0.0..=3.0).contains(&sample(&k, i as f32 * 0.1))));
        k.iter_mut().for_each(|k| k.ease = Ease::Linear);
        assert!((sample(&k, 6.0) - 1.0).abs() < 1e-6);
        k[0].ease = Ease::Constant;
        assert_eq!(sample(&k, 10.9), 0.0);
    }
}
