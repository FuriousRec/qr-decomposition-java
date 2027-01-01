public class QRDecompositionTest {
    private static final double TOLERANCE = 1e-9;

    public static void main(String[] args) {
        testRowPermutationInvariance();
        testQrRebuildsOriginalMatrix();
        testIllConditionedMatrixKeepsOrthonormalColumns();
        testNearlyDependentColumnsAreReorthogonalized();
        testNearlyDependentLeastSquaresAndPseudoInverse();
        testScaleExtremesRemainStable();
        testSolvesExactSquareSystem();
        testTriangularCancellationInSolves();
        testTriangularCancellationInPseudoInverses();
        testWeightedAnalyticalFit();
        testZeroWeightsAndMultipleTargets();
        testWeightScaleInvariance();
        testWeightedWideMinimumNorm();
        testZeroWeightsCanLeaveAnUnderdeterminedFit();
        testWeightedInputsUnchanged();
        testInvalidWeightsAndWeightedRank();
        testRidgeAnalyticalShrinkage();
        testRidgeRankDeficientAndWideFits();
        testRidgeMultipleTargetsAndInputPreservation();
        testRidgeZeroPenaltyAndInvalidInputs();
        testFitsOverdeterminedData();
        testCancellationInConstantFits();
        testCancellationInMultipleAndWeightedTargets();
        testLeastSquaresResidualIsOrthogonal();
        testLeastSquaresScaleExtremes();
        testWideLeastSquaresReturnsMinimumNormSolution();
        testWideLeastSquaresScaleExtremes();
        testWideLeastSquaresRejectsDependentRows();
        testSolvesMultipleRightHandSides();
        testMultipleRightHandSidesAtScaleExtremes();
        testSolvesWideMultipleRightHandSides();
        testPseudoInverseSatisfiesMoorePenroseIdentities();
        testPseudoInverseMatchesLeastSquares();
        testPseudoInverseAtScaleExtremes();
        testWidePseudoInverseSatisfiesMoorePenroseIdentities();
        testWidePseudoInverseReturnsMinimumNormSolution();
        testWidePseudoInverseAtScaleExtremes();
        testPseudoInverseRejectsDependentColumns();
        testWidePseudoInverseRejectsDependentRows();
        testWidePseudoInverseValidatesInput();
        testInvalidRightHandSideMatricesAreRejected();
        testInvalidRightHandSidesAreRejected();
        testNonFiniteEntriesAreRejected();
        testInvalidShapesAreRejected();
        testDependentColumnsAreRejected();
        testFiniteAssertionRejectsNaN();
        System.out.println("All QR regression tests passed.");
    }

    private static void testRowPermutationInvariance() {
        java.util.Random random = new java.util.Random(20270101L);
        for (int[] shape : new int[][] {{6, 3}, {3, 3}, {3, 6}}) {
            int rows = shape[0];
            int columns = shape[1];
            double[][] matrix = new double[rows][columns];
            double[][] targets = new double[rows][2];
            double[] target = new double[rows];
            double[] weights = new double[rows];
            for (int row = 0; row < rows; row++) {
                for (int column = 0; column < columns; column++) {
                    matrix[row][column] = random.nextDouble() * 2 - 1;
                    if (row == column) matrix[row][column] += 4;
                }
                targets[row][0] = target[row] = random.nextDouble() * 4 - 2;
                targets[row][1] = random.nextDouble() * 4 - 2;
                weights[row] = row == 0 ? 0 : row + 1;
            }
            double[] ordinary = QRDecomposition.solveLeastSquares(matrix, target);
            double[][] ordinaryMultiple = QRDecomposition.solveLeastSquares(matrix, targets);
            double[] weighted = QRDecomposition.solveWeightedLeastSquares(matrix, target, weights);
            double[][] weightedMultiple = QRDecomposition.solveWeightedLeastSquares(matrix, targets, weights);
            double[] ridge = QRDecomposition.solveRidgeLeastSquares(matrix, target, 2);
            double[][] ridgeMultiple = QRDecomposition.solveRidgeLeastSquares(matrix, targets, 2);
            for (int trial = 0; trial < 24; trial++) {
                int[] order = new int[rows];
                for (int row = 0; row < rows; row++) order[row] = rows - row - 1;
                // Always include reversal, then deterministic Fisher-Yates shuffles.
                if (trial > 0) {
                    for (int row = rows - 1; row > 0; row--) {
                        int other = random.nextInt(row + 1);
                        int saved = order[row];
                        order[row] = order[other];
                        order[other] = saved;
                    }
                }
                double[][] reorderedMatrix = permuteRows(matrix, order);
                double[][] reorderedTargets = permuteRows(targets, order);
                double[] reorderedTarget = permuteRows(target, order);
                double[] reorderedWeights = permuteRows(weights, order);
                try {
                    assertVectorClose(ordinary, QRDecomposition.solveLeastSquares(
                            reorderedMatrix, reorderedTarget), TOLERANCE);
                    assertMatrixClose(ordinaryMultiple, QRDecomposition.solveLeastSquares(
                            reorderedMatrix, reorderedTargets));
                    assertVectorClose(weighted, QRDecomposition.solveWeightedLeastSquares(
                            reorderedMatrix, reorderedTarget, reorderedWeights), TOLERANCE);
                    assertMatrixClose(weightedMultiple, QRDecomposition.solveWeightedLeastSquares(
                            reorderedMatrix, reorderedTargets, reorderedWeights));
                    assertVectorClose(ridge, QRDecomposition.solveRidgeLeastSquares(
                            reorderedMatrix, reorderedTarget, 2), TOLERANCE);
                    assertMatrixClose(ridgeMultiple, QRDecomposition.solveRidgeLeastSquares(
                            reorderedMatrix, reorderedTargets, 2));
                } catch (AssertionError failure) {
                    throw new AssertionError("Row permutation changed fit for " + rows + "x"
                            + columns + ", trial " + trial, failure);
                }
            }
        }
    }

    private static double[][] permuteRows(double[][] matrix, int[] order) {
        double[][] result = new double[order.length][];
        for (int row = 0; row < order.length; row++) result[row] = matrix[order[row]].clone();
        return result;
    }

    private static double[] permuteRows(double[] vector, int[] order) {
        double[] result = new double[order.length];
        for (int row = 0; row < order.length; row++) result[row] = vector[order[row]];
        return result;
    }

    private static void testTriangularCancellationInSolves() {
        double[][] upper = {
                {1, 1, 1, 1}, {0, 1, 0, 0},
                {0, 0, 1, 0}, {0, 0, 0, 1}
        };
        // QR has exactly Q=I here. Only substitution can lose the unit term.
        for (double sign : new double[] {-1, 1}) {
            double large = sign * 1e16;
            assertVectorClose(new double[] {-sign, large, sign, -large},
                    QRDecomposition.solveLeastSquares(upper,
                            new double[] {0, large, sign, -large}), 0);
            double[][] targets = {{0, 0}, {large, -large},
                    {sign, -sign}, {-large, large}};
            assertMatrixClose(new double[][] {{-sign, sign}, {large, -large},
                    {sign, -sign}, {-large, large}},
                    QRDecomposition.solveLeastSquares(upper, targets));

            // Use a lower-triangular system so forward substitution cancels last.
            double[][] wide = {
                    {1, 0, 0, 0, 0}, {0, 1, 0, 0, 0},
                    {0, 0, 1, 0, 0}, {1, 1, 1, 1, 0}
            };
            double[] target = {large, sign, -large, 0};
            assertVectorClose(new double[] {large, sign, -large, -sign, 0},
                    QRDecomposition.solveLeastSquares(wide, target), 0);
            double[][] multi = {{large, -large}, {sign, -sign},
                    {-large, large}, {0, 0}};
            assertMatrixClose(new double[][] {{large, -large}, {sign, -sign},
                    {-large, large}, {-sign, sign}, {0, 0}},
                    QRDecomposition.solveLeastSquares(wide, multi));
        }
    }

    private static void testTriangularCancellationInPseudoInverses() {
        double[][] upper = {
                {1, 1, 1, 1, 0, 0}, {0, 1, 0, 0, -1e8, 0},
                {0, 0, 1, 0, 0, -1}, {0, 0, 0, 1, 1e8, 0},
                {0, 0, 0, 0, 1, -1e8}, {0, 0, 0, 0, 0, 1}
        };
        double[][] inverse = QRDecomposition.pseudoInverse(upper);
        // Two 1e8 factors generate cancelling 1e16 terms without crossing
        // the relative rank cutoff of any individual matrix column.
        assertVectorClose(new double[] {-1, 1e16, 1, -1e16, 1e8, 1},
                new double[] {inverse[0][5], inverse[1][5], inverse[2][5],
                        inverse[3][5], inverse[4][5], inverse[5][5]}, 0);
        double[][] wide = new double[6][7];
        for (int row = 0; row < 6; row++) {
            for (int column = 0; column < 6; column++) {
                wide[row][column] = upper[column][row];
            }
        }
        double[][] wideInverse = QRDecomposition.pseudoInverse(wide);
        // (U^T)+ is U^-T with a zero row for the unused coordinate.
        for (int row = 0; row < 6; row++) {
            for (int column = 0; column < 6; column++) {
                assertVectorClose(new double[] {inverse[column][row]},
                        new double[] {wideInverse[row][column]}, 0);
            }
        }
        assertVectorClose(new double[6], wideInverse[6], 0);
    }

    private static void testRidgeAnalyticalShrinkage() {
        double[][] diagonal = {{2, 0}, {0, 3}, {0, 0}};
        double[] target = {4, 9, 10};
        // Independent diagonal coordinates: x_j = a_j b_j / (a_j^2 + lambda).
        for (double lambda : new double[] {0.25, 1, 10, 1e6}) {
            assertVectorClose(new double[] {8 / (4 + lambda), 27 / (9 + lambda)},
                    QRDecomposition.solveRidgeLeastSquares(diagonal, target, lambda), 1e-12);
        }
        double[][] correlated = {{1, 2}, {3, -1}, {2, 4}, {0, 1}};
        double[] observations = {4, -2, 5, 1};
        double lambda = 0.7;
        double[] fit = QRDecomposition.solveRidgeLeastSquares(correlated, observations, lambda);
        double[] gradient = {lambda * fit[0], lambda * fit[1]};
        // Independently check the optimality condition A^T(Ax-b) + lambda*x = 0.
        for (int row = 0; row < correlated.length; row++) {
            double residual = correlated[row][0] * fit[0]
                    + correlated[row][1] * fit[1] - observations[row];
            for (int column = 0; column < 2; column++) {
                gradient[column] += correlated[row][column] * residual;
            }
        }
        assertVectorClose(new double[] {0, 0}, gradient, 1e-12);
    }

    private static void testRidgeRankDeficientAndWideFits() {
        double[][] dependent = {{1, 1}, {2, 2}, {3, 3}};
        // By symmetry x1=x2=c, with c=14/(28+lambda).
        assertVectorClose(new double[] {14.0 / 30, 14.0 / 30},
                QRDecomposition.solveRidgeLeastSquares(dependent, new double[] {1, 2, 3}, 2), 1e-12);
        assertVectorClose(new double[] {1.0 / 3, 1.0 / 3, 0},
                QRDecomposition.solveRidgeLeastSquares(new double[][] {{1, 1, 0}},
                        new double[] {1}, 1), 1e-12);
        assertVectorClose(new double[] {0, 0},
                QRDecomposition.solveRidgeLeastSquares(new double[][] {{0, 0}},
                        new double[] {5}, 1), 1e-12);
    }

    private static void testRidgeMultipleTargetsAndInputPreservation() {
        double[][] matrix = {{1, 1}, {2, 2}, {3, 3}};
        double[][] targets = {{1, -2}, {2, -4}, {3, -6}};
        double[][] expected = {{14.0 / 30, -28.0 / 30}, {14.0 / 30, -28.0 / 30}};
        assertMatrixClose(expected, QRDecomposition.solveRidgeLeastSquares(matrix, targets, 2));
        assertMatrixClose(new double[][] {{1, 1}, {2, 2}, {3, 3}}, matrix);
        assertMatrixClose(new double[][] {{1, -2}, {2, -4}, {3, -6}}, targets);
        double[] vector = {1, 2, 3};
        QRDecomposition.solveRidgeLeastSquares(matrix, vector, 2);
        assertVectorClose(new double[] {1, 2, 3}, vector, 0);
    }

    private static void testRidgeZeroPenaltyAndInvalidInputs() {
        for (double[][] matrix : new double[][][] {
                {{1, 0}, {1, 1}, {1, 2}}, {{1, 0, 1}, {0, 1, 1}}}) {
            double[] vector = matrix.length == 3 ? new double[] {1, 2, 2} : new double[] {1, 2};
            double[][] targets = new double[vector.length][1];
            for (int row = 0; row < vector.length; row++) targets[row][0] = vector[row];
            assertVectorClose(QRDecomposition.solveLeastSquares(matrix, vector),
                    QRDecomposition.solveRidgeLeastSquares(matrix, vector, 0), 0);
            assertMatrixClose(QRDecomposition.solveLeastSquares(matrix, targets),
                    QRDecomposition.solveRidgeLeastSquares(matrix, targets, 0));
        }
        for (double lambda : new double[] {-1, Double.NaN, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY}) {
            expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                    new double[][] {{1}}, new double[] {1}, lambda));
            expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                    new double[][] {{1}}, new double[][] {{1}}, lambda));
        }
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{1, 1}, {2, 2}}, new double[] {1, 2}, 0));
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{1}, {2, 3}}, new double[] {1, 2}, 1));
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{1}}, new double[] {Double.NaN}, 1));
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{1}}, new double[][] {{1}, {2}}, 1));
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{Double.POSITIVE_INFINITY}}, new double[] {1}, 1));
        expectRidgeRejected(() -> QRDecomposition.solveRidgeLeastSquares(
                new double[][] {{1}, {2}}, new double[][] {{1}, {2, 3}}, 1));
    }

    private static void expectRidgeRejected(Runnable action) {
        try {
            action.run();
        } catch (IllegalArgumentException expected) {
            return;
        }
        throw new AssertionError("Invalid ridge input was accepted");
    }

    private static void testCancellationInConstantFits() {
        double[][] constant = {{1}, {1}, {1}};
        // Analytically the constant fit is the mean, exactly 1/3 here.
        // A naive Q^T b sum can return 0, 0.57735 or another rounded answer
        // depending on the row order, despite the same well-conditioned A.
        double[][] permutations = {
                {1e16, 1, -1e16}, {1e16, -1e16, 1},
                {1, 1e16, -1e16}, {1, -1e16, 1e16},
                {-1e16, 1e16, 1}, {-1e16, 1, 1e16}
        };
        for (double[] observations : permutations) {
            for (double sign : new double[] {-1, 1}) {
                double[] signed = new double[3];
                for (int row = 0; row < signed.length; row++) {
                    signed[row] = sign * observations[row];
                }
                assertVectorClose(new double[] {sign / 3},
                        QRDecomposition.solveLeastSquares(constant, signed), 1e-14);
            }
        }
    }

    private static void testCancellationInMultipleAndWeightedTargets() {
        double[][] constant = {{1}, {1}, {1}};
        double[][] targets = {{1e16, -1e16}, {1, -2}, {-1e16, 1e16}};
        double[][] expected = {{1.0 / 3, -2.0 / 3}};
        assertMatrixClose(expected,
                QRDecomposition.solveLeastSquares(constant, targets));
        // Equal weights must preserve the compensated ordinary fit for both APIs.
        for (double weight : new double[] {1e-200, 1, 1e200}) {
            double[] weights = {weight, weight, weight};
            assertMatrixClose(expected, QRDecomposition.solveWeightedLeastSquares(
                    constant, targets, weights));
            assertVectorClose(new double[] {1.0 / 3},
                    QRDecomposition.solveWeightedLeastSquares(constant,
                            new double[] {1e16, 1, -1e16}, weights), 1e-14);
        }
    }

    private static void testQrRebuildsOriginalMatrix() {
        double[][] originalMatrix = {
                {1, 1},
                {1, 0},
                {0, 1}
        };

        QRDecomposition.QRResult result = QRDecomposition.qrDecomposition(originalMatrix);
        double[][] rebuiltMatrix = multiply(result.Q, result.R);

        assertMatrixClose(originalMatrix, rebuiltMatrix);
    }

    private static void testIllConditionedMatrixKeepsOrthonormalColumns() {
        double epsilon = 1e-6;
        double[][] illConditionedMatrix = {
                {1, 1, 1},
                {epsilon, 0, 0},
                {0, epsilon, 0},
                {0, 0, epsilon}
        };

        QRDecomposition.QRResult result =
                QRDecomposition.qrDecomposition(illConditionedMatrix);

        // A classical Gram-Schmidt projection loses about 5e-5 orthogonality
        // on this matrix. Modified Gram-Schmidt keeps the error below 1e-8.
        for (int firstColumn = 0; firstColumn < result.Q[0].length; firstColumn++) {
            for (int secondColumn = 0;
                    secondColumn < result.Q[0].length;
                    secondColumn++) {

                double expected = firstColumn == secondColumn ? 1.0 : 0.0;
                double actual = columnDotProduct(
                        result.Q, firstColumn, secondColumn);
                if (!Double.isFinite(actual)
                        || Math.abs(expected - actual) > 1e-8) {
                    throw new AssertionError(
                            "Q columns are not orthonormal: expected "
                                    + expected + " but got " + actual);
                }
            }
        }

        assertMatrixClose(
                illConditionedMatrix,
                multiply(result.Q, result.R));
    }

    private static void testNearlyDependentColumnsAreReorthogonalized() {
        for (double epsilon : new double[] {1e-8, 1e-10}) {
            for (double scale : new double[] {1e-200, 1.0, 1e200}) {
                double[][] matrix = nearlyDependentMatrix(epsilon, scale);
                QRDecomposition.QRResult result = QRDecomposition.qrDecomposition(matrix);

                assertOrthonormal(result.Q, 1e-12);
                assertMatrixRelativeClose(matrix, multiply(result.Q, result.R), 1e-12);
            }
        }
    }

    private static void testNearlyDependentLeastSquaresAndPseudoInverse() {
        for (double epsilon : new double[] {1e-8, 1e-10}) {
            for (double scale : new double[] {1e-200, 1.0, 1e200}) {
                double[][] matrix = nearlyDependentMatrix(epsilon, scale);
                double[] target = {scale, 0, 0, 0};
                // Symmetry gives equal coefficients c, and minimizing
                // (3c - 1)^2 + 3 * epsilon^2 * c^2 gives c = 1/(3+epsilon^2).
                double coefficient = 1.0 / (3.0 + epsilon * epsilon);
                double[] expected = {coefficient, coefficient, coefficient};
                assertVectorClose(expected,
                        QRDecomposition.solveLeastSquares(matrix, target), 1e-9);

                double[][] targets = {{scale, 2 * scale}, {0, 0}, {0, 0}, {0, 0}};
                double[][] solutions = QRDecomposition.solveLeastSquares(matrix, targets);
                double[][] inverse = QRDecomposition.pseudoInverse(matrix);
                for (int row = 0; row < 3; row++) {
                    assertVectorClose(new double[] {coefficient, 2 * coefficient},
                            solutions[row], 1e-9);
                    assertVectorClose(new double[] {coefficient},
                            new double[] {inverse[row][0] * scale}, 1e-9);
                }
            }
        }
    }

    private static double[][] nearlyDependentMatrix(double epsilon, double scale) {
        return new double[][] {
                {scale, scale, scale},
                {epsilon * scale, 0, 0},
                {0, epsilon * scale, 0},
                {0, 0, epsilon * scale}
        };
    }

    private static void testScaleExtremesRemainStable() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, scale},
                    {scale, -scale},
                    {0, scale}
            };

            QRDecomposition.QRResult result =
                    QRDecomposition.qrDecomposition(matrix);

            assertOrthonormal(result.Q, 1e-12);
            assertMatrixRelativeClose(matrix, multiply(result.Q, result.R), 1e-12);
        }
    }

    private static void testSolvesExactSquareSystem() {
        double[][] matrix = {
                {2, 1},
                {1, 3}
        };
        double[] rightHandSide = {1, 2};

        assertVectorClose(
                new double[] {0.2, 0.6},
                QRDecomposition.solveLeastSquares(matrix, rightHandSide),
                1e-12);
    }

    private static void testWeightedAnalyticalFit() {
        double[][] matrix = {{1, 0}, {1, 1}, {1, 2}};
        double[] target = {1, 2, 2};
        double[] weights = {1, 1, 4};
        double[] result = QRDecomposition.solveWeightedLeastSquares(matrix, target, weights);
        assertVectorClose(new double[] {25.0 / 21, 3.0 / 7}, result, 1e-12);
        // At the optimum, A^T W (Ax-b) = 0.
        double[] weightedResidual = new double[2];
        for (int row = 0; row < 3; row++) {
            double residual = result[0] + row * result[1] - target[row];
            weightedResidual[0] += weights[row] * residual;
            weightedResidual[1] += row * weights[row] * residual;
        }
        assertVectorClose(new double[] {0, 0}, weightedResidual, 1e-12);
    }

    private static void testZeroWeightsAndMultipleTargets() {
        double[][] matrix = {{1}, {1}, {1}};
        double[] weights = {1, 1, 0};
        assertVectorClose(new double[] {1.5}, QRDecomposition.solveWeightedLeastSquares(
                matrix, new double[] {1, 2, 100}, weights), 1e-12);
        assertMatrixClose(new double[][] {{1.5, 3}}, QRDecomposition.solveWeightedLeastSquares(
                matrix, new double[][] {{1, 2}, {2, 4}, {100, 200}}, weights));
    }

    private static void testWeightScaleInvariance() {
        double[][] matrix = {{1, 0}, {1, 1}, {1, 2}};
        for (double scale : new double[] {1e-200, 1, 1e200}) {
            double[] weights = {scale, scale, 4 * scale};
            assertVectorClose(new double[] {25.0 / 21, 3.0 / 7},
                    QRDecomposition.solveWeightedLeastSquares(matrix, new double[] {1, 2, 2}, weights),
                    1e-12);
            assertMatrixClose(new double[][] {{25.0 / 21, 50.0 / 21}, {3.0 / 7, 6.0 / 7}},
                    QRDecomposition.solveWeightedLeastSquares(matrix,
                            new double[][] {{1, 2}, {2, 4}, {2, 4}}, weights));
        }
        assertVectorClose(new double[] {2}, QRDecomposition.solveWeightedLeastSquares(
                new double[][] {{1}, {1}}, new double[] {2, 99},
                new double[] {Double.MAX_VALUE, Double.MIN_VALUE}), 1e-12);
        // Balance the tiny weight with a large design entry. Computing the raw
        // weight ratio first would underflow and incorrectly discard this row.
        double smallRow = Math.sqrt(Double.MIN_VALUE) / Math.sqrt(Double.MAX_VALUE) * 1e300;
        assertVectorClose(new double[] {1.5}, QRDecomposition.solveWeightedLeastSquares(
                new double[][] {{smallRow}, {1e300}}, new double[] {smallRow, 2e300},
                new double[] {Double.MAX_VALUE, Double.MIN_VALUE}), 1e-12);
    }

    private static void testWeightedWideMinimumNorm() {
        double[][] matrix = {{1, 0, 1}, {0, 1, 1}};
        assertVectorClose(new double[] {0, 1, 1}, QRDecomposition.solveWeightedLeastSquares(
                matrix, new double[] {1, 2}, new double[] {0.1, 5}), 1e-12);
    }

    private static void testZeroWeightsCanLeaveAnUnderdeterminedFit() {
        // The two active equations are x+z=1 and y+z=2. Their minimum-norm
        // solution is [0, 1, 1], regardless of the discarded observations.
        double[][] design = {{1, 0, 1}, {1, 1, 1}, {0, 1, 1}, {9, 8, 7}};
        double[] target = {1, 999, 2, -999};
        double[][] targets = {{1, -2}, {999, 999}, {2, -4}, {-999, 999}};
        double[] weights = {0.5, 0, 2, -0.0};
        for (int rows : new int[] {3, 4}) {
            assertVectorClose(new double[] {0, 1, 1},
                    QRDecomposition.solveWeightedLeastSquares(java.util.Arrays.copyOf(design, rows),
                            java.util.Arrays.copyOf(target, rows), java.util.Arrays.copyOf(weights, rows)),
                    1e-12);
            assertMatrixClose(new double[][] {{0, 0}, {1, -2}, {1, -2}},
                    QRDecomposition.solveWeightedLeastSquares(java.util.Arrays.copyOf(design, rows),
                            java.util.Arrays.copyOf(targets, rows), java.util.Arrays.copyOf(weights, rows)));
        }
        assertVectorClose(new double[] {1, 1, 0}, QRDecomposition.solveWeightedLeastSquares(
                new double[][] {{1, 1, 0}, {0, 0, 1}}, new double[] {2, 999},
                new double[] {1, 0}), 1e-12);
    }

    private static void testWeightedInputsUnchanged() {
        double[][] matrix = {{1, 0}, {1, 1}, {1, 2}};
        double[] target = {1, 2, 2};
        double[][] targets = {{1, 2}, {2, 4}, {2, 4}};
        double[] weights = {7, 7, 7};
        assertVectorClose(QRDecomposition.solveLeastSquares(matrix, target),
                QRDecomposition.solveWeightedLeastSquares(matrix, target, weights), 1e-12);
        assertMatrixClose(QRDecomposition.solveLeastSquares(matrix, targets),
                QRDecomposition.solveWeightedLeastSquares(matrix, targets, weights));
        assertMatrixClose(new double[][] {{1, 0}, {1, 1}, {1, 2}}, matrix);
        assertVectorClose(new double[] {1, 2, 2}, target, 0);
        assertMatrixClose(new double[][] {{1, 2}, {2, 4}, {2, 4}}, targets);
        assertVectorClose(new double[] {7, 7, 7}, weights, 0);
    }

    private static void testInvalidWeightsAndWeightedRank() {
        double[][] matrix = {{1}, {1}};
        for (double[] invalid : new double[][] {null, {}, {1}, {0, 0}, {-1, 1},
                {Double.NaN, 1}, {Double.POSITIVE_INFINITY, 1}, {Double.NEGATIVE_INFINITY, 1}}) {
            expectWeightedRejection(() -> QRDecomposition.solveWeightedLeastSquares(
                    matrix, new double[] {1, 2}, invalid));
            expectWeightedRejection(() -> QRDecomposition.solveWeightedLeastSquares(
                    matrix, new double[][] {{1}, {2}}, invalid));
        }
        expectWeightedRejection(() -> QRDecomposition.solveWeightedLeastSquares(
                new double[][] {{1, 0, 0}, {0, 1, 0}, {2, 0, 0}}, new double[] {1, 2, 3},
                new double[] {1, 0, 1}));
        // Zero weight does not excuse malformed/non-finite input data.
        expectWeightedRejection(() -> QRDecomposition.solveWeightedLeastSquares(
                new double[][] {{1}, {Double.NaN}}, new double[] {1, 2}, new double[] {1, 0}));
        expectWeightedRejection(() -> QRDecomposition.solveWeightedLeastSquares(
                matrix, new double[] {1, Double.NaN}, new double[] {1, 0}));
    }

    private static void expectWeightedRejection(Runnable operation) {
        try {
            operation.run();
        } catch (IllegalArgumentException expected) {
            return;
        }
        throw new AssertionError("Expected invalid weighted system to be rejected");
    }

    private static void testFitsOverdeterminedData() {
        // Best-fit line through (0,1), (1,2), (2,2):
        // intercept = 7/6 and slope = 1/2.
        double[][] designMatrix = {
                {1, 0},
                {1, 1},
                {1, 2}
        };
        double[] observations = {1, 2, 2};

        assertVectorClose(
                new double[] {7.0 / 6.0, 0.5},
                QRDecomposition.solveLeastSquares(
                        designMatrix, observations),
                1e-12);
    }

    private static void testLeastSquaresResidualIsOrthogonal() {
        double[][] matrix = {
                {1, 0},
                {1, 1},
                {1, 2},
                {1, 3}
        };
        double[] rightHandSide = {1, 2, 2, 5};
        double[] solution =
                QRDecomposition.solveLeastSquares(matrix, rightHandSide);

        for (int column = 0; column < matrix[0].length; column++) {
            double normalEquationResidual = 0.0;
            for (int row = 0; row < matrix.length; row++) {
                double fitted = 0.0;
                for (int inner = 0; inner < solution.length; inner++) {
                    fitted += matrix[row][inner] * solution[inner];
                }
                normalEquationResidual +=
                        matrix[row][column]
                                * (fitted - rightHandSide[row]);
            }

            if (Math.abs(normalEquationResidual) > 1e-12) {
                throw new AssertionError(
                        "Residual is not orthogonal to column "
                                + column + ": " + normalEquationResidual);
            }
        }
    }

    private static void testLeastSquaresScaleExtremes() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, 0},
                    {0, scale},
                    {scale, scale}
            };
            double[] rightHandSide = {
                    2 * scale,
                    -3 * scale,
                    -scale
            };

            assertVectorClose(
                    new double[] {2, -3},
                    QRDecomposition.solveLeastSquares(
                            matrix, rightHandSide),
                    1e-12);
        }
    }

    private static void testWideLeastSquaresReturnsMinimumNormSolution() {
        double[][] matrix = {
                {1, 0, 1},
                {0, 1, 1}
        };
        double[] solution =
                QRDecomposition.solveLeastSquares(
                        matrix, new double[] {1, 2});

        assertVectorClose(new double[] {0, 1, 1}, solution, 1e-12);
        assertVectorClose(
                new double[] {1, 2},
                multiply(matrix, solution),
                1e-12);

        // [-1, -1, 1] spans A's null space. A solution orthogonal to it
        // is the unique solution with minimum Euclidean norm.
        double nullSpaceDot = -solution[0] - solution[1] + solution[2];
        if (Math.abs(nullSpaceDot) > 1e-12) {
            throw new AssertionError(
                    "Wide least-squares solution is not minimum norm: "
                            + nullSpaceDot);
        }
    }

    private static void testWideLeastSquaresScaleExtremes() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, 0, scale},
                    {0, scale, scale}
            };
            double[] rightHandSide = {scale, 2 * scale};

            assertVectorClose(
                    new double[] {0, 1, 1},
                    QRDecomposition.solveLeastSquares(
                            matrix, rightHandSide),
                    1e-12);
        }
    }

    private static void testWideLeastSquaresRejectsDependentRows() {
        assertLeastSquaresRejected(
                new double[][] {
                        {1, 2, 3},
                        {2, 4, 6}
                },
                new double[] {1, 2},
                "Matrix columns are linearly dependent.");
    }

    private static void testSolvesMultipleRightHandSides() {
        double[][] matrix = {
                {1, 0},
                {1, 1},
                {1, 2}
        };
        // Two exact systems: [1, 3] and [2, -1].
        double[][] rightHandSides = {
                {1, 2},
                {4, 1},
                {7, 0}
        };

        assertMatrixClose(
                new double[][] {
                        {1, 2},
                        {3, -1}
                },
                QRDecomposition.solveLeastSquares(
                        matrix, rightHandSides));
    }

    private static void testMultipleRightHandSidesAtScaleExtremes() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, 0},
                    {0, scale},
                    {scale, scale}
            };
            double[][] rightHandSides = {
                    {2 * scale, -scale},
                    {-3 * scale, 4 * scale},
                    {-scale, 3 * scale}
            };

            assertMatrixRelativeClose(
                    new double[][] {
                            {2, -1},
                            {-3, 4}
                    },
                    QRDecomposition.solveLeastSquares(
                            matrix, rightHandSides),
                    1e-12);
        }
    }

    private static void testSolvesWideMultipleRightHandSides() {
        double[][] matrix = {
                {1, 0, 1},
                {0, 1, 1}
        };
        double[][] rightHandSides = {
                {1, 2},
                {2, 1}
        };

        double[][] solution =
                QRDecomposition.solveLeastSquares(
                        matrix, rightHandSides);

        assertMatrixClose(
                new double[][] {
                        {0, 1},
                        {1, 0},
                        {1, 1}
                },
                solution);
        assertMatrixClose(rightHandSides, multiply(matrix, solution));

        for (int rightHandSide = 0; rightHandSide < 2; rightHandSide++) {
            double nullSpaceDot = -solution[0][rightHandSide]
                    - solution[1][rightHandSide]
                    + solution[2][rightHandSide];
            if (Math.abs(nullSpaceDot) > 1e-12) {
                throw new AssertionError(
                        "Wide multi-output solution is not minimum norm: "
                                + nullSpaceDot);
            }
        }
    }

    private static void testPseudoInverseSatisfiesMoorePenroseIdentities() {
        double[][] matrix = {
                {1, 0},
                {1, 1},
                {1, 2}
        };
        double[][] pseudoInverse = QRDecomposition.pseudoInverse(matrix);

        assertMatrixClose(
                new double[][] {
                        {5.0 / 6.0, 1.0 / 3.0, -1.0 / 6.0},
                        {-0.5, 0.0, 0.5}
                },
                pseudoInverse);
        assertMatrixClose(
                new double[][] {{1, 0}, {0, 1}},
                multiply(pseudoInverse, matrix));
        assertMatrixClose(
                matrix,
                multiply(multiply(matrix, pseudoInverse), matrix));
    }

    private static void testPseudoInverseMatchesLeastSquares() {
        double[][] matrix = {
                {1, 0},
                {1, 1},
                {1, 2}
        };
        double[] observations = {1, 2, 2};
        double[][] observationColumn = {{1}, {2}, {2}};
        double[][] coefficients =
                multiply(QRDecomposition.pseudoInverse(matrix),
                        observationColumn);

        assertVectorClose(
                QRDecomposition.solveLeastSquares(matrix, observations),
                new double[] {coefficients[0][0], coefficients[1][0]},
                1e-12);
    }

    private static void testPseudoInverseAtScaleExtremes() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, 0},
                    {scale, scale},
                    {scale, 2 * scale}
            };
            double inverseScale = 1.0 / scale;

            assertMatrixRelativeClose(
                    new double[][] {
                            {5.0 / 6.0 * inverseScale,
                                    1.0 / 3.0 * inverseScale,
                                    -1.0 / 6.0 * inverseScale},
                            {-0.5 * inverseScale, 0.0,
                                    0.5 * inverseScale}
                    },
                    QRDecomposition.pseudoInverse(matrix),
                    1e-12);
        }
    }

    private static void testPseudoInverseRejectsDependentColumns() {
        try {
            QRDecomposition.pseudoInverse(
                    new double[][] {{1, 2}, {2, 4}});
        } catch (IllegalArgumentException expected) {
            if (!"Matrix columns are linearly dependent."
                    .equals(expected.getMessage())) {
                throw new AssertionError(
                        "Unexpected validation message: "
                                + expected.getMessage());
            }
            return;
        }
        throw new AssertionError(
                "Pseudoinverse accepted dependent columns.");
    }

    private static void testWidePseudoInverseSatisfiesMoorePenroseIdentities() {
        double[][] matrix = {
                {1, 0, 1},
                {0, 1, 1}
        };
        double[][] pseudoInverse = QRDecomposition.pseudoInverse(matrix);

        assertMatrixClose(
                new double[][] {
                        {2.0 / 3.0, -1.0 / 3.0},
                        {-1.0 / 3.0, 2.0 / 3.0},
                        {1.0 / 3.0, 1.0 / 3.0}
                },
                pseudoInverse);
        assertMatrixClose(
                new double[][] {{1, 0}, {0, 1}},
                multiply(matrix, pseudoInverse));
        assertMatrixClose(
                matrix,
                multiply(multiply(matrix, pseudoInverse), matrix));
        assertMatrixClose(
                pseudoInverse,
                multiply(multiply(pseudoInverse, matrix), pseudoInverse));
    }

    private static void testWidePseudoInverseReturnsMinimumNormSolution() {
        double[][] matrix = {
                {1, 0, 1},
                {0, 1, 1}
        };
        double[][] solution = multiply(
                QRDecomposition.pseudoInverse(matrix),
                new double[][] {{1}, {2}});

        assertMatrixClose(new double[][] {{0}, {1}, {1}}, solution);
        assertMatrixClose(
                new double[][] {{1}, {2}},
                multiply(matrix, solution));

        // [-1, -1, 1] spans A's null space. The minimum-norm solution
        // is orthogonal to it.
        double nullSpaceDot = -solution[0][0]
                - solution[1][0]
                + solution[2][0];
        if (Math.abs(nullSpaceDot) > 1e-12) {
            throw new AssertionError(
                    "Wide solution is not orthogonal to the null space: "
                            + nullSpaceDot);
        }
    }

    private static void testWidePseudoInverseAtScaleExtremes() {
        for (double scale : new double[] {1e-200, 1e200}) {
            double[][] matrix = {
                    {scale, 0, scale},
                    {0, scale, scale}
            };
            double inverseScale = 1.0 / scale;

            assertMatrixRelativeClose(
                    new double[][] {
                            {2.0 / 3.0 * inverseScale,
                                    -1.0 / 3.0 * inverseScale},
                            {-1.0 / 3.0 * inverseScale,
                                    2.0 / 3.0 * inverseScale},
                            {1.0 / 3.0 * inverseScale,
                                    1.0 / 3.0 * inverseScale}
                    },
                    QRDecomposition.pseudoInverse(matrix),
                    1e-12);
        }
    }

    private static void testWidePseudoInverseRejectsDependentRows() {
        try {
            QRDecomposition.pseudoInverse(
                    new double[][] {{1, 2, 3}, {2, 4, 6}});
        } catch (IllegalArgumentException expected) {
            if (!"Matrix columns are linearly dependent."
                    .equals(expected.getMessage())) {
                throw new AssertionError(
                        "Unexpected validation message: "
                                + expected.getMessage());
            }
            return;
        }
        throw new AssertionError(
                "Pseudoinverse accepted dependent rows.");
    }

    private static void testWidePseudoInverseValidatesInput() {
        assertPseudoInverseRejected(
                new double[][] {{1, 0, Double.NaN}, {0, 1, 1}},
                "Matrix entries must be finite (row 0, column 2).");
        assertPseudoInverseRejected(
                new double[][] {{1, 0, 1}, {0, 1}},
                "Matrix must be rectangular.");
    }

    private static void assertPseudoInverseRejected(
            double[][] matrix,
            String expectedMessage) {

        try {
            QRDecomposition.pseudoInverse(matrix);
        } catch (IllegalArgumentException expected) {
            if (!expectedMessage.equals(expected.getMessage())) {
                throw new AssertionError(
                        "Unexpected validation message: "
                                + expected.getMessage());
            }
            return;
        }
        throw new AssertionError(
                "Pseudoinverse accepted an invalid wide matrix.");
    }

    private static void testInvalidRightHandSideMatricesAreRejected() {
        double[][] matrix = {
                {1, 0},
                {0, 1},
                {1, 1}
        };

        assertLeastSquaresMatrixRejected(
                matrix,
                null,
                "Right-hand side matrix must not be empty.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[0][],
                "Right-hand side matrix must not be empty.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {null},
                "Right-hand side matrix must not be empty.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {{}, {}, {}},
                "Right-hand side matrix must not be empty.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {{1}, {2}},
                "Right-hand side matrix row count must equal "
                        + "the matrix row count.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {{1, 2}, {3}, {4, 5}},
                "Right-hand side matrix must be rectangular.");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {
                        {1, 2},
                        {3, Double.NaN},
                        {4, 5}
                },
                "Right-hand side matrix entries must be finite "
                        + "(row 1, column 1).");
        assertLeastSquaresMatrixRejected(
                matrix,
                new double[][] {
                        {1, 2},
                        {3, Double.NEGATIVE_INFINITY},
                        {4, 5}
                },
                "Right-hand side matrix entries must be finite "
                        + "(row 1, column 1).");
    }

    private static void assertLeastSquaresMatrixRejected(
            double[][] matrix,
            double[][] rightHandSides,
            String expectedMessage) {

        try {
            QRDecomposition.solveLeastSquares(
                    matrix, rightHandSides);
        } catch (IllegalArgumentException expected) {
            if (!expectedMessage.equals(expected.getMessage())) {
                throw new AssertionError(
                        "Unexpected validation message: "
                                + expected.getMessage());
            }
            return;
        }
        throw new AssertionError(
                "Expected invalid right-hand side matrix to be rejected.");
    }

    private static void testInvalidRightHandSidesAreRejected() {
        double[][] matrix = {
                {1, 0},
                {0, 1},
                {1, 1}
        };

        assertLeastSquaresRejected(
                matrix,
                null,
                "Right-hand side must not be null.");
        assertLeastSquaresRejected(
                matrix,
                new double[] {1, 2},
                "Right-hand side length must equal the matrix row count.");
        assertLeastSquaresRejected(
                matrix,
                new double[] {1, Double.NaN, 3},
                "Right-hand side entries must be finite (index 1).");
        assertLeastSquaresRejected(
                matrix,
                new double[] {1, Double.POSITIVE_INFINITY, 3},
                "Right-hand side entries must be finite (index 1).");
    }

    private static void assertLeastSquaresRejected(
            double[][] matrix,
            double[] rightHandSide,
            String expectedMessage) {

        try {
            QRDecomposition.solveLeastSquares(matrix, rightHandSide);
        } catch (IllegalArgumentException expected) {
            if (!expectedMessage.equals(expected.getMessage())) {
                throw new AssertionError(
                        "Unexpected validation message: "
                                + expected.getMessage());
            }
            return;
        }
        throw new AssertionError(
                "Expected invalid right-hand side to be rejected.");
    }

    private static void testNonFiniteEntriesAreRejected() {
        double[] invalidValues = {Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY};
        for (double invalid : invalidValues) {
            // Exercise every position, including entries beyond the first row/column.
            for (int row = 0; row < 3; row++) {
                for (int column = 0; column < 2; column++) {
                    double[][] matrix = {{1, 1}, {1, 0}, {0, 1}};
                    matrix[row][column] = invalid;
                    assertRejected(matrix, "Matrix entries must be finite (row "
                            + row + ", column " + column + ").");
                }
            }
        }
    }

    private static void testInvalidShapesAreRejected() {
        assertRejected(null, "Matrix must not be empty.");
        assertRejected(new double[0][], "Matrix must not be empty.");
        assertRejected(new double[][] {null}, "Matrix must not be empty.");
        assertRejected(new double[][] {{}}, "Matrix must not be empty.");
        assertRejected(new double[][] {{1, 2}}, 
                "QR decomposition requires at least as many rows as columns.");
        assertRejected(new double[][] {{1}, null}, "Matrix must be rectangular.");
        assertRejected(new double[][] {{1}, {2, 3}}, "Matrix must be rectangular.");
    }

    private static void testDependentColumnsAreRejected() {
        assertRejected(new double[][] {{1, 2}, {2, 4}},
                "Matrix columns are linearly dependent.");
    }

    private static void assertRejected(double[][] matrix, String expectedMessage) {
        try {
            QRDecomposition.qrDecomposition(matrix);
        } catch (IllegalArgumentException expected) {
            if (!expectedMessage.equals(expected.getMessage())) {
                throw new AssertionError("Unexpected validation message: " + expected.getMessage());
            }
            return;
        }
        throw new AssertionError("Expected invalid matrix to be rejected.");
    }

    private static void testFiniteAssertionRejectsNaN() {
        for (double invalid : new double[] {Double.NaN, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY}) {
            try {
                assertMatrixClose(new double[][] {{1}}, new double[][] {{invalid}});
            } catch (AssertionError expected) {
                continue;
            }
            throw new AssertionError("Comparison accepted a non-finite result.");
        }
    }

    private static double columnDotProduct(
            double[][] matrix, int firstColumn, int secondColumn) {

        double result = 0.0;
        for (double[] row : matrix) {
            result += row[firstColumn] * row[secondColumn];
        }
        return result;
    }

    private static void assertOrthonormal(double[][] matrix, double tolerance) {
        for (int firstColumn = 0; firstColumn < matrix[0].length; firstColumn++) {
            for (int secondColumn = 0;
                    secondColumn < matrix[0].length;
                    secondColumn++) {

                double expected = firstColumn == secondColumn ? 1.0 : 0.0;
                double actual = columnDotProduct(matrix, firstColumn, secondColumn);
                if (!Double.isFinite(actual)
                        || Math.abs(expected - actual) > tolerance) {
                    throw new AssertionError(
                            "Q columns are not orthonormal: expected "
                                    + expected + " but got " + actual);
                }
            }
        }
    }

    private static double[][] multiply(double[][] left, double[][] right) {
        double[][] result = new double[left.length][right[0].length];

        for (int row = 0; row < left.length; row++) {
            for (int column = 0; column < right[0].length; column++) {
                for (int sharedIndex = 0; sharedIndex < right.length; sharedIndex++) {
                    result[row][column] += left[row][sharedIndex] * right[sharedIndex][column];
                }
            }
        }

        return result;
    }

    private static double[] multiply(double[][] matrix, double[] vector) {
        double[] result = new double[matrix.length];
        for (int row = 0; row < matrix.length; row++) {
            for (int column = 0; column < vector.length; column++) {
                result[row] += matrix[row][column] * vector[column];
            }
        }
        return result;
    }

    private static void assertVectorClose(
            double[] expected,
            double[] actual,
            double tolerance) {

        if (expected.length != actual.length) {
            throw new AssertionError(
                    "Vector lengths differ: expected "
                            + expected.length + " but got " + actual.length);
        }

        for (int index = 0; index < expected.length; index++) {
            if (!Double.isFinite(actual[index])
                    || Math.abs(expected[index] - actual[index]) > tolerance) {
                throw new AssertionError(
                        "Expected " + expected[index]
                                + " but got " + actual[index]
                                + " at index " + index);
            }
        }
    }

    private static void assertMatrixClose(double[][] expected, double[][] actual) {
        for (int row = 0; row < expected.length; row++) {
            for (int column = 0; column < expected[row].length; column++) {
                if (!Double.isFinite(actual[row][column])
                        || Math.abs(expected[row][column] - actual[row][column]) > TOLERANCE) {
                    throw new AssertionError("Expected " + expected[row][column]
                            + " but got " + actual[row][column]);
                }
            }
        }
    }

    private static void assertMatrixRelativeClose(
            double[][] expected, double[][] actual, double relativeTolerance) {

        double scale = 0.0;
        for (double[] row : expected) {
            for (double value : row) {
                scale = Math.max(scale, Math.abs(value));
            }
        }
        double tolerance = Math.max(Double.MIN_NORMAL, scale * relativeTolerance);

        for (int row = 0; row < expected.length; row++) {
            for (int column = 0; column < expected[row].length; column++) {
                if (!Double.isFinite(actual[row][column])
                        || Math.abs(expected[row][column] - actual[row][column]) > tolerance) {
                    throw new AssertionError("Expected " + expected[row][column]
                            + " but got " + actual[row][column]
                            + " with tolerance " + tolerance);
                }
            }
        }
    }
}

