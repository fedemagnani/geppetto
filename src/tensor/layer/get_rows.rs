use crate::tensor::{TensorView, TensorViewMut};

/// Gathers the `table` rows listed in `ids` into `out`, as `ggml_get_rows` does for embedding lookup.
#[hotpath::measure]
pub fn get_rows(table: TensorView, ids: &[u32], mut out: TensorViewMut) {
    let n_rows = table.rows();
    assert_eq!(out.rows(), ids.len(), "get_rows: out row count mismatch");
    assert_eq!(out.cols(), table.cols(), "get_rows: out width mismatch");
    for (r, &id) in ids.iter().enumerate() {
        let id = id as usize;
        assert!(
            id < n_rows,
            "get_rows: id {id} out of range for {n_rows} rows"
        );
        let table_row = table.row(id);
        out.row_mut(r).copy_from_slice(table_row);
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::layer::get_rows;
    use crate::tensor::{Shape, TensorView, TensorViewMut};

    #[test]
    fn selects_and_reorders_rows() {
        let table = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let out = gather(&table, 3, 2, &[2, 0, 2]);
        assert_eq!(
            out,
            &[4.0, 5.0, 0.0, 1.0, 4.0, 5.0],
            "out row i must be table row ids[i]"
        );
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn out_of_range_id_panics() {
        let table = [1.0, 2.0, 3.0, 4.0];
        let _out = gather(&table, 2, 2, &[2]);
    }

    fn gather(table: &[f32], rows: usize, cols: usize, ids: &[u32]) -> Vec<f32> {
        let mut out = vec![0.0f32; ids.len() * cols];
        let table_shape = Shape::new(rows, cols);
        let out_shape = Shape::new(ids.len(), cols);
        let table_view = TensorView::contiguous(table, table_shape);
        let out_view = TensorViewMut::contiguous(&mut out, out_shape);
        get_rows(table_view, ids, out_view);
        out
    }
}
