use std::fmt;

/// Describes the non-empty `rows x cols` shape of a 2D row-major tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    rows: usize,
    cols: usize,
}

#[allow(clippy::len_without_is_empty)]
impl Shape {
    pub const fn new(rows: usize, cols: usize) -> Shape {
        let is_non_degenerate = rows > 0 && cols > 0;
        assert!(is_non_degenerate, "shape: rows and cols must be non-zero");
        Shape { rows, cols }
    }

    /// Returns the `len` of a contiguous buffer holding the shape: `rows * cols`.
    pub const fn len(self) -> usize {
        self.rows * self.cols
    }

    /// Returns the strided buffer len spanning every row: `(rows - 1) * row_stride + cols`.
    pub const fn strided_len(self, row_stride: usize) -> usize {
        (self.rows - 1) * row_stride + self.cols
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn cols(self) -> usize {
        self.cols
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
