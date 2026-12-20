//! Mounts borrowed strided 2D views over f32 data.

use crate::tensor::Shape;

/// Borrows a read-only strided view over f32 tensor data.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    data: &'a [f32],
    shape: Shape,
    row_stride: usize,
}

/// Borrows an exclusive strided view over f32 tensor data, for op outputs.
#[derive(Debug)]
pub struct TensorViewMut<'a> {
    data: &'a mut [f32],
    shape: Shape,
    row_stride: usize,
}

impl<'a> TensorView<'a> {
    /// Mounts a contiguous view: rows packed back to back.
    #[inline]
    pub fn contiguous(data: &'a [f32], shape: Shape) -> TensorView<'a> {
        let row_stride = shape.cols();
        TensorView::strided(data, shape, row_stride)
    }

    /// Mounts a strided view over a column block of a wider buffer.
    #[inline]
    pub fn strided(data: &'a [f32], shape: Shape, row_stride: usize) -> TensorView<'a> {
        let len = data.len();
        assert_strided_view_fits(len, shape, row_stride);
        TensorView {
            data,
            shape,
            row_stride,
        }
    }

    /// Mounts the `cols`-wide column block starting at column `start`, sharing this view's stride.
    #[inline]
    pub fn column_block(&self, start: usize, cols: usize) -> TensorView<'a> {
        let shape = Shape::new(self.rows(), cols);
        let block_range = column_block_range(self.shape, self.row_stride, start, shape);
        let block = &self.data[block_range];
        TensorView::strided(block, shape, self.row_stride)
    }

    /// Mounts the `rows`-tall row block starting at row `start`, sharing this view's stride.
    #[inline]
    pub fn row_block(&self, start: usize, rows: usize) -> TensorView<'a> {
        let block_end_row = start + rows;
        assert!(
            block_end_row <= self.rows(),
            "view: row block {start}..{block_end_row} outside {}",
            self.shape
        );
        let shape = Shape::new(rows, self.cols());
        let offset = start * self.row_stride;
        let block_len = shape.strided_len(self.row_stride);
        let block = &self.data[offset..offset + block_len];
        TensorView::strided(block, shape, self.row_stride)
    }

    /// Returns row `r` as a contiguous slice of `cols` elements.
    #[inline]
    pub fn row(&self, r: usize) -> &'a [f32] {
        let start = r * self.row_stride;
        let end = start + self.shape.cols();
        &self.data[start..end]
    }

    #[inline]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.shape.rows()
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.shape.cols()
    }
}

impl<'a> TensorViewMut<'a> {
    /// Mounts a contiguous view: rows packed back to back.
    #[inline]
    pub fn contiguous(data: &'a mut [f32], shape: Shape) -> TensorViewMut<'a> {
        let row_stride = shape.cols();
        TensorViewMut::strided(data, shape, row_stride)
    }

    /// Mounts a strided view over a column block of a wider buffer.
    #[inline]
    pub fn strided(data: &'a mut [f32], shape: Shape, row_stride: usize) -> TensorViewMut<'a> {
        let len = data.len();
        assert_strided_view_fits(len, shape, row_stride);
        TensorViewMut {
            data,
            shape,
            row_stride,
        }
    }

    /// Returns row `r` as a contiguous slice of `cols` elements.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let start = r * self.row_stride;
        let end = start + self.shape.cols();
        &self.data[start..end]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let start = r * self.row_stride;
        let end = start + self.shape.cols();
        &mut self.data[start..end]
    }

    /// Mounts the `cols`-wide column block starting at column `start` for writing, sharing this view's stride.
    #[inline]
    pub fn column_block(&mut self, start: usize, cols: usize) -> TensorViewMut<'_> {
        let shape = Shape::new(self.rows(), cols);
        let block_range = column_block_range(self.shape, self.row_stride, start, shape);
        let block = &mut self.data[block_range];
        TensorViewMut::strided(block, shape, self.row_stride)
    }

    /// Reborrows a shorter-lived exclusive view, so the original survives being passed by value.
    #[inline]
    pub fn reborrow(&mut self) -> TensorViewMut<'_> {
        TensorViewMut {
            data: self.data,
            shape: self.shape,
            row_stride: self.row_stride,
        }
    }

    #[inline]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.shape.rows()
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.shape.cols()
    }
}

/// Returns the data range a `block` shape spans from column `start`, asserting it stays inside each row.
fn column_block_range(
    shape: Shape,
    row_stride: usize,
    start: usize,
    block: Shape,
) -> std::ops::Range<usize> {
    let block_end_col = start + block.cols();
    assert!(
        block_end_col <= shape.cols(),
        "view: column block {start}..{block_end_col} outside {shape}"
    );
    let block_len = block.strided_len(row_stride);
    start..start + block_len
}

/// Asserts a strided view fits: rows `row_stride >= cols` apart, `len` spanned exactly.
fn assert_strided_view_fits(len: usize, shape: Shape, row_stride: usize) {
    let cols = shape.cols();
    assert!(
        row_stride >= cols,
        "view: row_stride {row_stride} shorter than a row of {shape}"
    );
    let strided_len = shape.strided_len(row_stride);
    assert_eq!(
        len, strided_len,
        "view: data length {len} does not fit {shape} with row_stride {row_stride}"
    );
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
        let shape = Shape::new(2, 2);
        let _view = TensorView::strided(&two_rows_of_two_at_stride_four_span_six, shape, 4);
    }

    #[test]
    #[should_panic(expected = "shorter than a row")]
    fn stride_shorter_than_a_row_panics() {
        let data = [0.0; 6];
        let shape = Shape::new(2, 3);
        let _view = TensorView::strided(&data, shape, 2);
    }
}
