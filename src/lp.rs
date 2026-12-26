//! A small dense simplex method for the nucleolus.

/// Minimise `e` over `y >= 0` and free `e`, with `y(S) = value` for the fixed
/// coalitions and `y(S) + e >= value` for the open ones. Returns `y`, `e` and
/// the dual value of each open constraint.
pub(crate) fn least_excess(
    n: usize,
    fixed: &[(u64, f64)],
    open: &[(u64, f64)],
) -> Option<(Vec<f64>, f64, Vec<f64>)> {
    let rows = fixed.len() + open.len();
    // Columns: y, e+, e-, one surplus per open row, one artificial per row.
    let real = n + 2 + open.len();
    let width = real + rows;
    let mut t = vec![vec![0.0; width + 1]; rows];
    for (r, &(mask, value)) in fixed.iter().chain(open).enumerate() {
        for (i, cell) in t[r].iter_mut().take(n).enumerate() {
            *cell = ((mask >> i) & 1) as f64;
        }
        if r >= fixed.len() {
            t[r][n] = 1.0;
            t[r][n + 1] = -1.0;
            t[r][n + 2 + r - fixed.len()] = -1.0;
        }
        t[r][width] = value;
        if value < 0.0 {
            t[r].iter_mut().for_each(|x| *x = -*x);
        }
        t[r][real + r] = 1.0;
    }
    let mut basis: Vec<usize> = (real..width).collect();
    let mut cost = vec![0.0; width];
    cost[real..].fill(1.0);
    simplex(&mut t, &mut basis, &cost, real)?;
    let infeasible: f64 = (0..rows)
        .filter(|&r| basis[r] >= real)
        .map(|r| t[r][width])
        .sum();
    if infeasible > 1e-7 {
        return None;
    }
    cost.fill(0.0);
    cost[n] = 1.0;
    cost[n + 1] = -1.0;
    let reduced = simplex(&mut t, &mut basis, &cost, real)?;
    let mut z = vec![0.0; width];
    for (r, &b) in basis.iter().enumerate() {
        z[b] = t[r][width];
    }
    Some((
        z[..n].to_vec(),
        z[n] - z[n + 1],
        reduced[n + 2..real].to_vec(),
    ))
}

/// Pivots to an optimum with Bland's rule, so it cannot cycle. Only the first
/// `real` columns may enter. Returns the reduced costs.
fn simplex(t: &mut [Vec<f64>], basis: &mut [usize], cost: &[f64], real: usize) -> Option<Vec<f64>> {
    let width = cost.len();
    for _ in 0..50_000 {
        let mut reduced = cost.to_vec();
        for (row, &b) in t.iter().zip(basis.iter()) {
            if cost[b] != 0.0 {
                reduced
                    .iter_mut()
                    .zip(row)
                    .for_each(|(d, a)| *d -= cost[b] * a);
            }
        }
        let Some(enter) = (0..real).find(|&j| reduced[j] < -1e-9) else {
            return Some(reduced);
        };
        let leave = (0..t.len())
            .filter_map(|r| {
                let a = t[r][enter];
                // An artificial left in the basis must stay at zero.
                if basis[r] >= real && cost[basis[r]] == 0.0 && a.abs() > 1e-9 {
                    Some((r, 0.0))
                } else {
                    (a > 1e-9).then(|| (r, (t[r][width] / a).max(0.0)))
                }
            })
            .min_by(|x, y| x.1.total_cmp(&y.1).then(basis[x.0].cmp(&basis[y.0])))?
            .0;
        let pivot = t[leave][enter];
        t[leave].iter_mut().for_each(|x| *x /= pivot);
        let source = t[leave].clone();
        for (r, row) in t.iter_mut().enumerate() {
            let factor = row[enter];
            if r != leave && factor != 0.0 {
                row.iter_mut()
                    .zip(&source)
                    .for_each(|(x, s)| *x -= factor * s);
            }
        }
        basis[leave] = enter;
    }
    None
}
