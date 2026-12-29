use super::*;

#[test]
fn partial_tiles_match_scalar_products_in_reused_output() {
    let mut state = 9u64;
    let mut next = || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    let (mut output, mut workers) = (Vec::new(), MatrixWorkers::default());
    for (inp, out_dim, n) in [(48, 64, 19), (40, 96, 8), (33, 32, 3), (16, 40, 11), (24, 48, 7), (8, 8, 0)] {
        let weights: Vec<_> = (0..inp * out_dim).map(|_| next()).collect();
        let bias: Vec<_> = (0..out_dim).map(|_| next()).collect();
        let linear = Linear::new(inp, out_dim, weights, bias).unwrap();
        let projection = Projection::new(&linear).unwrap();
        let input: Vec<_> = (0..n * inp).map(|_| next()).collect();
        projection.rows_into(&input, n, &mut workers, &mut output);
        assert_eq!(output.len(), n * out_dim);
        for (row, x) in input.chunks_exact(inp).enumerate() {
            for (col, w) in linear.weight().chunks_exact(inp).enumerate() {
                let expected = w.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
                    + f64::from(linear.bias()[col]);
                assert!((f64::from(output[row * out_dim + col]) - expected).abs() < 1e-4);
            }
        }
        // Reapplying overwrites old contents rather than accumulating them.
        let expected = output.clone();
        output.fill(999.0);
        projection.rows_into(&input, n, &mut workers, &mut output);
        assert_eq!(output, expected);
    }
}

/// 14 rows of a 768 by 1024 layer are over what one thread keeps for itself.
#[test]
fn a_product_split_over_the_workers_has_the_bits_of_one_thread() {
    let (inp, out_dim, n) = (768usize, 1024usize, 14usize);
    let value = |i: usize| ((i.wrapping_mul(2_654_435_761) >> 7) % 2003) as f32 / 1001.0 - 1.0;
    let weights: Vec<f32> = (0..inp * out_dim).map(value).collect();
    let bias: Vec<f32> = (0..out_dim).map(|i| value(i + 5)).collect();
    let projection = Projection::new(&Linear::new(inp, out_dim, weights, bias).unwrap()).unwrap();
    let input: Vec<f32> = (0..n * inp).map(|i| value(i + 11)).collect();
    let (mut split, mut workers) = (Vec::new(), MatrixWorkers::default());
    projection.rows_into(&input, n, &mut workers, &mut split);
    let mut alone = vec![0.0; n * out_dim];
    projection.matrix.apply(&input, inp, n, Some(&projection.bias), &mut alone, out_dim, turbo::cpu::Mode::Plain);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&split), bits(&alone));
}
