//! Large span projections use independent tiles, including partial edge tiles.
use turbo::cpu::{Matrix, MatrixWorkers, Mode};

#[test]
fn retained_workers_preserve_every_output_of_the_serial_projection() {
    let (k, n) = (257, 263);
    let data = |len| (0..len).map(|i| ((i % 73) as f32 - 35.0) / 71.0).collect::<Vec<_>>();
    let matrix = Matrix::from_rows(&[&data(n * k)], k).unwrap();
    let bias = data(n);
    let mut workers = MatrixWorkers::default();
    for rows in [1, 127, 141] {
        let x = data(rows * k);
        let mut serial = vec![0.0; rows * n];
        let mut parallel = vec![f32::NAN; serial.len()];
        matrix.apply(&x, k, rows, Some(&bias), &mut serial, n, Mode::Plain);
        workers.apply(&matrix, &x, k, rows, &bias, &mut parallel, n);
        assert_eq!(parallel, serial);
    }
}
