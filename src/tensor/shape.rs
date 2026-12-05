use std::fmt;

/// The shape of a 2D, row-major tensor: `rows` vectors each of `cols`
/// elements. Both are non-zero by construction, so every `Shape` is a real
/// rectangle and no consumer handles a degenerate one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    rows: usize,
    cols: usize,
}

// `len` can never be 0, so there is no `is_empty` to pair it with
#[allow(clippy::len_without_is_empty)]
impl Shape {
    pub const fn new(rows: usize, cols: usize) -> Shape {
        assert!(
            rows > 0 && cols > 0,
            "shape: rows and cols must be non-zero"
        );
        Shape { rows, cols }
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn cols(self) -> usize {
        self.cols
    }

    /// Total number of elements; the length the backing `Vec<f32>` must have.
    pub const fn len(self) -> usize {
        self.rows * self.cols
    }

    /// Length of the shortest subslice holding the matrix with `self.rows` rows
    /// and `self.cols` columns such that moving from one row to the next one of
    /// requires jumping `row_stride` elements of the subslice
    pub const fn strided_len(self, row_stride: usize) -> usize {
        (self.rows - 1) * row_stride + self.cols
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", self.rows, self.cols)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_shapes_are_rejected() {
        for (rows, cols) in [(0, 5), (3, 0)] {
            let construction = std::panic::catch_unwind(|| Shape::new(rows, cols));
            assert!(
                construction.is_err(),
                "Shape::new({rows}, {cols}) must panic: every shape is a non-empty rectangle"
            );
        }
    }
}
