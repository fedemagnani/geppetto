//! Borrowed 2D views over f32 data: the operand and output types the op
//! drivers consume. A view is `(data, shape, row_stride)` -- `rows` rows of
//! `cols` elements whose starts sit `row_stride` apart. `row_stride == cols`
//! is the contiguous common case; a larger stride mounts a column block of a
//! wider buffer (one attention head of a fused QKV activation) without
//! copying. Views never own or allocate: the data lives in the arena or the
//! mmap'd weights, and a view is mounted just in time for each call.

use crate::tensor::Shape;

/// Shared borrowed view; `Copy`, passed by value.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    data: &'a [f32],
    shape: Shape,
    row_stride: usize,
}

/// Exclusive borrowed view, for op outputs and in-place ops. Passed by value
/// and consumed; use [`TensorViewMut::reborrow`] to keep the original usable.
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    data: &'a mut [f32],
    shape: Shape,
    row_stride: usize,
}

/// The strided-view invariant, checked once at mount time: every row is
/// `cols` long, row starts are `row_stride` apart, and the last row has no
/// trailing gap (so `data` is exactly spanned).
fn check(len: usize, shape: Shape, row_stride: usize) {
    assert!(
        row_stride >= shape.cols(),
        "view: row_stride {row_stride} shorter than a row of {shape}"
    );
    assert_eq!(
        len,
        shape.strided_len(row_stride),
        "view: data length {len} does not fit {shape} with row_stride {row_stride}"
    );
}

impl<'a> TensorView<'a> {
    /// Contiguous view: rows packed back to back.
    pub fn contiguous(data: &'a [f32], shape: Shape) -> TensorView<'a> {
        TensorView::strided(data, shape, shape.cols())
    }

    /// Strided view over a column block of a wider buffer.
    pub fn strided(data: &'a [f32], shape: Shape, row_stride: usize) -> TensorView<'a> {
        check(data.len(), shape, row_stride);
        TensorView {
            data,
            shape,
            row_stride,
        }
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn rows(&self) -> usize {
        self.shape.rows()
    }

    pub fn cols(&self) -> usize {
        self.shape.cols()
    }

    /// Row `r` as a contiguous slice of `cols` elements.
    pub fn row(&self, r: usize) -> &'a [f32] {
        let start = r * self.row_stride;
        &self.data[start..start + self.shape.cols()]
    }
}

impl<'a> TensorViewMut<'a> {
    /// Contiguous view: rows packed back to back.
    pub fn contiguous(data: &'a mut [f32], shape: Shape) -> TensorViewMut<'a> {
        TensorViewMut::strided(data, shape, shape.cols())
    }

    /// Strided view over a column block of a wider buffer.
    pub fn strided(data: &'a mut [f32], shape: Shape, row_stride: usize) -> TensorViewMut<'a> {
        check(data.len(), shape, row_stride);
        TensorViewMut {
            data,
            shape,
            row_stride,
        }
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn rows(&self) -> usize {
        self.shape.rows()
    }

    pub fn cols(&self) -> usize {
        self.shape.cols()
    }

    /// Row `r` as a contiguous slice of `cols` elements.
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.row_stride;
        &self.data[start..start + self.shape.cols()]
    }

    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.row_stride;
        &mut self.data[start..start + self.shape.cols()]
    }

    /// A shorter-lived exclusive view of the same data, so the original
    /// survives being passed by value to an op.
    pub fn reborrow(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: self.data,
            shape: self.shape,
            row_stride: self.row_stride,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_views_mount_a_column_block_of_a_fused_buffer() {
        let mut fused: Vec<f32> = vec![0.0; 2 * 6];
        let block_shape = Shape::new(2, 2);
        let fused_row_stride = 6;

        let mut block_writer =
            TensorViewMut::strided(&mut fused[2..10], block_shape, fused_row_stride);
        block_writer.row_mut(0).fill(1.0);
        block_writer.row_mut(1).fill(2.0);
        let expected_fused = [
            0.0, 0.0, 1.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 2.0, 2.0, 0.0, 0.0,
        ];
        assert_eq!(
            fused, expected_fused,
            "writes through a strided view must land only in its column block"
        );

        let block_reader = TensorView::strided(&fused[2..10], block_shape, fused_row_stride);
        assert_eq!(
            block_reader.row(1),
            &[2.0, 2.0],
            "row 1 of the block must start one stride after row 0"
        );
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn trailing_gap_after_last_row_panics() {
        let two_rows_of_two_at_stride_four_span_six = [0.0; 8];
        let _ = TensorView::strided(
            &two_rows_of_two_at_stride_four_span_six,
            Shape::new(2, 2),
            4,
        );
    }

    #[test]
    #[should_panic(expected = "shorter than a row")]
    fn stride_shorter_than_a_row_panics() {
        let data = [0.0; 6];
        let _ = TensorView::strided(&data, Shape::new(2, 3), 2);
    }
}
