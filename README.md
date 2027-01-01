# QR Decomposition

This project implements QR decomposition in Java using two-pass modified Gram-Schmidt.

QR decomposition splits a matrix `A` into two matrices:

```text
A = Q * R
```

where `Q` contains orthonormal columns and `R` is upper triangular.

## Files

```text
QRDecomposition.java
QRDecompositionTest.java
```

## Least-squares solving

The same implementation can solve square systems and full-column-rank
overdetermined systems without forming the less stable normal equations:

```java
double[][] design = {
    {1, 0},
    {1, 1},
    {1, 2}
};
double[] observations = {1, 2, 2};

double[] coefficients =
        QRDecomposition.solveLeastSquares(design, observations);
// coefficients: intercept = 7/6, slope = 1/2
```

The solver calculates `Q^T b` and then uses back substitution on `R`.
For overdetermined inputs it minimizes the Euclidean residual `||Ax-b||`.
For a wide, full-row-rank matrix it instead solves through the QR decomposition
of `A^T`, returning the exact solution with minimum Euclidean norm:

```java
double[][] underdetermined = {
    {1, 0, 1},
    {0, 1, 1}
};
double[] target = {1, 2};

double[] minimumNorm =
        QRDecomposition.solveLeastSquares(underdetermined, target);
// [0, 1, 1]
```

This avoids forming normal equations or explicitly constructing the
pseudoinverse. The multi-output overload supports wide matrices as well and
shares one QR decomposition across all target columns.

Multiple output vectors can be solved together without recomputing the QR
decomposition. Each column of `observations` is an independent right-hand
side, and each result column contains its coefficients:

```java
double[][] observations = {
    {1, 2},
    {4, 1},
    {7, 0}
};

double[][] coefficients =
        QRDecomposition.solveLeastSquares(design, observations);
// columns: [1, 3] and [2, -1]
```

## Weighted least-squares fitting

Use relative row weights when some observations should contribute more than
others to the fit:

```java
double[][] design = {{1, 0}, {1, 1}, {1, 2}};
double[] observations = {1, 2, 2};
double[] weights = {1, 1, 4};
double[] coefficients = QRDecomposition.solveWeightedLeastSquares(
        design, observations, weights);
// intercept = 25/21, slope = 3/7
```

The method minimizes `sum(weights[i] * residual[i]^2)`. The overload accepting
a target matrix applies the same row weights to every output column and shares
one QR factorization. Equal weights reproduce ordinary least squares; zero
weights remove observations before factorization. Weights must be finite,
nonnegative, have one entry per row, and include at least one positive value.
The remaining scaled rows must have full rank under the solver's relative
tolerance. If dropping rows leaves a wide, full-row-rank system, the solver
returns its minimum-norm solution. All input values must still be finite.

Both the design and targets are copied and scaled by square-root weights before
using the existing QR solver, so normal equations are not formed and input arrays
remain unchanged. A common weight magnitude is normalized away, since it does not
change the minimizer. Square roots are taken before division to avoid premature
underflow of a weight ratio. Extreme data/weight combinations remain subject to
`double` precision and the existing rank cutoff.

## Ridge-regularized least squares

Use `solveRidgeLeastSquares` to minimize `||Ax-b||^2 + lambda * ||x||^2`:

```java
double[][] dependent = {{1, 1}, {2, 2}, {3, 3}};
double[] target = {1, 2, 3};
double[] fit = QRDecomposition.solveRidgeLeastSquares(dependent, target, 2.0);
// [7/15, 7/15]; ordinary least squares rejects these dependent columns.
```

Both vector and multiple-output overloads are available. The matrix overload
shares one QR factorization across target columns. Positive `lambda` adds
`sqrt(lambda) * I` below the design and zero rows below the targets, then calls
the existing solver. This supports tall, wide and rank-deficient designs without
forming normal equations. Inputs remain unchanged. Every coefficient is
penalized, including any intercept column; features are not automatically scaled.

`lambda` must be finite and nonnegative. Zero delegates to ordinary least squares,
including its full-rank requirements and wide minimum-norm behavior. Positive
penalties remain subject to the existing numerical rank cutoff and finite-range
checks: a penalty too small relative to the design can still be rejected.
Augmentation adds one row per coefficient and uses additional memory quadratic
in the number of coefficients. Tests check analytical shrinkage, the ridge
optimality condition, dependent/zero/wide designs, multiple targets, input
preservation, zero-penalty equivalence and invalid inputs.

## Moore-Penrose pseudoinverse

Any rectangular full-rank matrix can also be converted into its Moore-Penrose
pseudoinverse. Tall matrices require full column rank; wide matrices require
full row rank:

```java
double[][] pseudoInverse = QRDecomposition.pseudoInverse(design);
// shape: number of columns in design x number of rows in design
```

For a tall `A = QR`, the implementation solves `R A+ = Q^T` directly with back
substitution. For a wide matrix it decomposes `A^T = QR` and computes
`A+ = Q R^-T` with forward substitution. Neither path forms normal equations.
For underdetermined wide systems, multiplying `A+` by a target vector returns
the exact solution with minimum Euclidean norm.

## Run the Demo

```bash
javac --release 8 QRDecomposition.java
java QRDecomposition
```

## Run the Tests

```bash
javac --release 8 QRDecomposition.java QRDecompositionTest.java
java QRDecompositionTest
```

Expected output:

```text
All QR regression tests passed.
```

## Input validation

Input must be a nonempty rectangular matrix. QR decomposition itself requires
at least as many rows as columns. Least-squares solving and pseudoinverse accept
both tall full-column-rank and wide full-row-rank matrices. Every entry must be finite: `NaN` and
positive/negative infinity are rejected with an `IllegalArgumentException`
identifying the zero-based row and column. Rank detection compares each residual norm with its original column
norm using a relative `1e-12` tolerance, so uniformly scaling a matrix does not
change whether its columns are considered dependent.

The tests cover reconstruction, orthogonality on ill-conditioned matrices,
weighted analytical fits, zero-weight outliers, multiple weighted outputs,
weight-scale invariance, wide weighted solutions, input preservation and invalid weights,
nearly dependent least-squares coefficients and pseudoinverse columns across
scales from `1e-200` to `1e200`,
all three non-finite values in every position of a 3-by-2 matrix, invalid
shapes, dependent columns, extreme finite scales, vector and multi-output
least-squares solutions, pseudoinverse identities, tall least-squares
equivalence, vector and multi-output wide minimum-norm solves, wide
pseudoinverse solutions, normal-equation residuals,
invalid right-hand sides, and rejection of non-finite test results. GitHub Actions compiles and runs them on Java 8 and 17.

This is an educational two-pass modified Gram-Schmidt implementation. Each
projection uses the progressively reduced residual vector. A second pass removes
roundoff components left in earlier Q directions, and adds those corrections to
R so reconstruction is preserved. This prevents a single pass from returning
poor least-squares coefficients for accepted, nearly dependent columns.
For example, columns with a shared first entry of 1 and separate `1e-8` entries
below it should fit `[1, 0, 0, 0]` with coefficients near `[1/3, 1/3, 1/3]`;
the old single pass returned `[1, 0, 0]`.

Projection sums use Neumaier compensated summation to retain small contributions
when large positive and negative products cancel. This is shared by vector dot
products and the multi-output `Q^T B` projection. For example, fitting a constant
to `[1e16, 1, -1e16]` now gives `1/3` instead of about `0.57735`; regressions cover
all six row orders, both signs, multiple targets and equal weights across scales.
Compensation improves accumulation but does not recover rounding already lost in
individual products, prevent overflow, or provide arbitrary precision.

The second pass roughly doubles projection work without changing asymptotic
complexity. This remains a floating-point educational solver with a relative
rank cutoff, not a rank-revealing SVD implementation. The norm uses `Math.hypot` to avoid
overflow and underflow from squaring finite values; a column whose true norm
exceeds the finite `double` range is rejected with a clear error.


Triangular forward and back substitution also use compensated accumulation for
`b_i - sum(R_ij * x_j)`, including vector/multiple-target solves and both
pseudoinverse paths. This preserves a unit contribution between cancelling
`1e16` terms: an exactly represented triangular system that previously returned
`0` for that coefficient now returns `-1`. Regression cases use analytical
triangular solutions and check tall and wide paths. The same floating-point
product-rounding and overflow limitations described above still apply.

Row-permutation regression checks cover tall, square and wide systems with
ordinary, weighted and ridge fits, for vectors and multiple targets. A fixed seed
and reversal plus 23 shuffles per shape keep the checks reproducible. Zero-weight
observations move with their targets, including fits that become underdetermined.
