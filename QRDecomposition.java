public class QRDecomposition {
    private static final double RANK_TOLERANCE = 1e-12;

    /**
     * Helper class to store the two resulting matrices.
     * This is static so it can be used without creating an instance of the outer class.
     */
    static class QRResult {
        double[][] Q;
        double[][] R;

        QRResult(double[][] Q, double[][] R) {
            this.Q = Q;
            this.R = R;
        }
    }

    /**
     * Performs QR decomposition using two-pass modified Gram-Schmidt.
     */
    public static QRResult qrDecomposition(double[][] inputMatrix) {
        validateInput(inputMatrix);

        int rowCount = inputMatrix.length;
        int columnCount = inputMatrix[0].length;

        // Creating new matrices for us to store after we decompose our main matrix.
        double[][] Q = new double[rowCount][columnCount];  // Q stores the orthonormal vectors.
        double[][] R = new double[columnCount][columnCount];  // R stores values used to rebuild the original matrix.

        // Go through every column of the input matrix.
        for (int currentColumn = 0; currentColumn < columnCount; currentColumn++) {
            double[] remainingVector = getColumn(inputMatrix, currentColumn);
            double originalColumnNorm = norm(remainingVector);

            if (!Double.isFinite(originalColumnNorm)) {
                throw new IllegalArgumentException(
                        "Matrix column norm exceeds the finite range (column "
                                + currentColumn + ").");
            }

            // A second modified Gram-Schmidt pass removes roundoff left along
            // earlier Q columns when the input columns are nearly dependent.
            for (int pass = 0; pass < 2; pass++) {
                for (int previousColumn = 0; previousColumn < currentColumn; previousColumn++) {

                    // Project the already-reduced vector. This is modified Gram-Schmidt:
                    // using the residual improves orthogonality for nearly dependent columns.
                    double projection = dotColumn(Q, previousColumn, remainingVector);
                    // Accumulate both passes so Q * R still reconstructs the input.
                    R[previousColumn][currentColumn] += projection;

                    // Subtract that part from the remaining vector.
                    for (int row = 0; row < rowCount; row++) {
                        remainingVector[row] =
                                remainingVector[row] - projection * Q[row][previousColumn];
                    }
                }
            }

            // Store the length of the remaining vector in R.
            double residualNorm = norm(remainingVector);
            R[currentColumn][currentColumn] = residualNorm;

            // Compare relative to this column's original scale. An absolute cutoff
            // incorrectly rejects small but independent matrices.
            if (residualNorm <= RANK_TOLERANCE * originalColumnNorm) {
                throw new IllegalArgumentException("Matrix columns are linearly dependent.");
            }

            // Normalize the remaining vector and store it as the current column of Q.
            for (int row = 0; row < rowCount; row++) {
                Q[row][currentColumn] = remainingVector[row] / residualNorm;
            }
        }

        return new QRResult(Q, R);
    }

    /**
     * Solves the full-rank least-squares problem min ||Ax - b||_2.
     *
     * <p>For square matrices this is an ordinary linear solve. For tall
     * matrices it returns the vector whose residual is orthogonal to every
     * column of A. For a wide, full-row-rank matrix, the system is
     * underdetermined and this method returns the exact solution with minimum
     * Euclidean norm.</p>
     */
    public static double[] solveLeastSquares(
            double[][] inputMatrix,
            double[] rightHandSide) {

        int columnCount = validateMatrix(inputMatrix);
        validateRightHandSide(rightHandSide, inputMatrix.length);

        if (inputMatrix.length < columnCount) {
            return solveMinimumNormWide(inputMatrix, rightHandSide);
        }

        QRResult decomposition = qrDecomposition(inputMatrix);
        double[] projected = new double[columnCount];

        // y = Q^T b
        for (int column = 0; column < columnCount; column++) {
            projected[column] =
                    dotColumn(decomposition.Q, column, rightHandSide);
            requireFiniteLeastSquaresValue(projected[column]);
        }

        // Solve the upper-triangular system Rx = y by back substitution.
        double[] solution = new double[columnCount];
        for (int row = columnCount - 1; row >= 0; row--) {
            CompensatedSum remaining = new CompensatedSum();
            remaining.add(projected[row]);

            for (int column = row + 1; column < columnCount; column++) {
                remaining.add(-(decomposition.R[row][column] * solution[column]));
            }

            solution[row] = remaining.value() / decomposition.R[row][row];
            requireFiniteLeastSquaresValue(solution[row]);
        }

        return solution;
    }

    /**
     * Solves several full-rank least-squares problems with one QR
     * decomposition.
     *
     * <p>Each column of {@code rightHandSides} is an independent right-hand
     * side. If A is m-by-n and B is m-by-k, the returned solution is n-by-k
     * and minimizes ||AX-B|| for every column of B. For a wide matrix, each
     * result column is the exact minimum-norm solution.</p>
     */
    public static double[][] solveLeastSquares(
            double[][] inputMatrix,
            double[][] rightHandSides) {

        int columnCount = validateMatrix(inputMatrix);
        validateRightHandSides(rightHandSides, inputMatrix.length);

        if (inputMatrix.length < columnCount) {
            return solveMinimumNormWide(inputMatrix, rightHandSides);
        }

        QRResult decomposition = qrDecomposition(inputMatrix);
        int rowCount = inputMatrix.length;
        int rightHandSideCount = rightHandSides[0].length;
        double[][] projected =
                new double[columnCount][rightHandSideCount];

        // Y = Q^T B. The QR decomposition is shared by every right-hand side.
        for (int column = 0; column < columnCount; column++) {
            for (int rightHandSide = 0;
                    rightHandSide < rightHandSideCount;
                    rightHandSide++) {

                CompensatedSum sum = new CompensatedSum();
                for (int row = 0; row < rowCount; row++) {
                    sum.add(decomposition.Q[row][column]
                            * rightHandSides[row][rightHandSide]);
                }
                double value = sum.value();
                requireFiniteLeastSquaresValue(value);
                projected[column][rightHandSide] = value;
            }
        }

        double[][] solution =
                new double[columnCount][rightHandSideCount];

        // Solve RX = Y by back substitution, one result column at a time.
        for (int rightHandSide = 0;
                rightHandSide < rightHandSideCount;
                rightHandSide++) {

            for (int row = columnCount - 1; row >= 0; row--) {
                CompensatedSum remaining = new CompensatedSum();
                remaining.add(projected[row][rightHandSide]);

                for (int column = row + 1;
                        column < columnCount;
                        column++) {

                    remaining.add(-(decomposition.R[row][column]
                            * solution[column][rightHandSide]));
                }

                solution[row][rightHandSide] =
                        remaining.value() / decomposition.R[row][row];
                requireFiniteLeastSquaresValue(
                        solution[row][rightHandSide]);
            }
        }

        return solution;
    }

    /**
     * Minimizes sum_i weights[i] * (A_i x - b_i)^2 using QR.
     * Weights must be finite and nonnegative, with at least one positive value.
     * Zero weights remove observations before testing the active matrix for full rank.
     * Inputs are not modified. Wide full-row-rank systems return minimum-norm solutions.
     */
    public static double[] solveWeightedLeastSquares(
            double[][] inputMatrix, double[] rightHandSide, double[] weights) {
        validateMatrix(inputMatrix);
        validateRightHandSide(rightHandSide, inputMatrix.length);
        double[] scales = weightScales(weights, inputMatrix.length);
        int activeRows = countActiveRows(scales);
        double[] weightedTarget = new double[activeRows];
        int destination = 0;
        for (int row = 0; row < scales.length; row++) {
            if (scales[row] > 0.0) {
                weightedTarget[destination++] = rightHandSide[row] * scales[row];
            }
        }
        return solveLeastSquares(scaleRows(inputMatrix, scales, activeRows), weightedTarget);
    }

    /** Solves multiple weighted targets with the same row weights and one QR factorization. */
    public static double[][] solveWeightedLeastSquares(
            double[][] inputMatrix, double[][] rightHandSides, double[] weights) {
        validateMatrix(inputMatrix);
        validateRightHandSides(rightHandSides, inputMatrix.length);
        double[] scales = weightScales(weights, inputMatrix.length);
        int activeRows = countActiveRows(scales);
        return solveLeastSquares(scaleRows(inputMatrix, scales, activeRows),
                scaleRows(rightHandSides, scales, activeRows));
    }

    /**
     * Minimizes ||Ax-b||^2 + lambda * ||x||^2. Every coefficient is penalized,
     * including an intercept column if supplied. Zero lambda uses ordinary
     * least squares with its existing rank requirements.
     */
    public static double[] solveRidgeLeastSquares(
            double[][] inputMatrix, double[] rightHandSide, double lambda) {
        validateLambda(lambda);
        if (lambda == 0.0) {
            return solveLeastSquares(inputMatrix, rightHandSide);
        }
        validateMatrix(inputMatrix);
        validateRightHandSide(rightHandSide, inputMatrix.length);
        double[][] targets = new double[rightHandSide.length][1];
        for (int row = 0; row < rightHandSide.length; row++) {
            targets[row][0] = rightHandSide[row];
        }
        double[][] coefficients = solveRidgeLeastSquares(inputMatrix, targets, lambda);
        double[] result = new double[coefficients.length];
        for (int row = 0; row < result.length; row++) {
            result[row] = coefficients[row][0];
        }
        return result;
    }

    /** Solves multiple ridge targets with one augmented QR factorization. */
    public static double[][] solveRidgeLeastSquares(
            double[][] inputMatrix, double[][] rightHandSides, double lambda) {
        validateLambda(lambda);
        if (lambda == 0.0) {
            return solveLeastSquares(inputMatrix, rightHandSides);
        }
        int columns = validateMatrix(inputMatrix);
        validateRightHandSides(rightHandSides, inputMatrix.length);
        int rows = inputMatrix.length;
        int outputs = rightHandSides[0].length;
        double[][] augmentedMatrix = new double[rows + columns][columns];
        double[][] augmentedTargets = new double[rows + columns][outputs];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(inputMatrix[row], 0, augmentedMatrix[row], 0, columns);
            System.arraycopy(rightHandSides[row], 0, augmentedTargets[row], 0, outputs);
        }
        // [A; sqrt(lambda) I] x approximates [B; 0]. This encodes the
        // penalty without forming A^T A, which squares the condition number.
        double penalty = Math.sqrt(lambda);
        for (int column = 0; column < columns; column++) {
            augmentedMatrix[rows + column][column] = penalty;
        }
        return solveLeastSquares(augmentedMatrix, augmentedTargets);
    }

    private static void validateLambda(double lambda) {
        if (!Double.isFinite(lambda) || lambda < 0.0) {
            throw new IllegalArgumentException("lambda must be finite and nonnegative.");
        }
    }

    private static double[] weightScales(double[] weights, int rows) {
        if (weights == null || weights.length != rows) {
            throw new IllegalArgumentException("Provide one weight per matrix row.");
        }
        double maximum = 0.0;
        for (double weight : weights) {
            if (!Double.isFinite(weight) || weight < 0.0) {
                throw new IllegalArgumentException("Weights must be finite and nonnegative.");
            }
            maximum = Math.max(maximum, weight);
        }
        if (maximum == 0.0) {
            throw new IllegalArgumentException("At least one weight must be positive.");
        }
        double[] scales = new double[rows];
        double largestRoot = Math.sqrt(maximum);
        for (int row = 0; row < rows; row++) {
            // A common weight factor does not change the minimizer. Taking roots
            // before dividing avoids underflow in weights[row] / maximum.
            scales[row] = Math.sqrt(weights[row]) / largestRoot;
        }
        return scales;
    }

    private static int countActiveRows(double[] scales) {
        int count = 0;
        for (double scale : scales) {
            if (scale > 0.0) count++;
        }
        return count;
    }

    private static double[][] scaleRows(double[][] matrix, double[] scales, int activeRows) {
        double[][] result = new double[activeRows][matrix[0].length];
        int destination = 0;
        for (int row = 0; row < matrix.length; row++) {
            if (scales[row] == 0.0) continue;
            for (int column = 0; column < matrix[row].length; column++) {
                result[destination][column] = matrix[row][column] * scales[row];
            }
            destination++;
        }
        return result;
    }

    /**
     * Solves Ax = b for a wide full-row-rank matrix from A^T = QR.
     * Solving R^T z = b and then x = Qz produces the unique solution in the
     * row space of A, which is orthogonal to A's null space and therefore has
     * minimum Euclidean norm.
     */
    private static double[] solveMinimumNormWide(
            double[][] inputMatrix,
            double[] rightHandSide) {

        QRResult transposeDecomposition =
                qrDecomposition(transpose(inputMatrix));
        int rowCount = inputMatrix.length;
        int columnCount = inputMatrix[0].length;
        double[] triangularSolution = new double[rowCount];

        // Solve R^T z = b by forward substitution.
        for (int row = 0; row < rowCount; row++) {
            CompensatedSum remaining = new CompensatedSum();
            remaining.add(rightHandSide[row]);
            for (int column = 0; column < row; column++) {
                remaining.add(-(transposeDecomposition.R[column][row]
                        * triangularSolution[column]));
            }
            triangularSolution[row] = remaining.value()
                    / transposeDecomposition.R[row][row];
            requireFiniteLeastSquaresValue(triangularSolution[row]);
        }

        // x = Qz lies in the row space of A.
        double[] solution = new double[columnCount];
        for (int row = 0; row < columnCount; row++) {
            solution[row] = dotProduct(
                    transposeDecomposition.Q[row], triangularSolution);
            requireFiniteLeastSquaresValue(solution[row]);
        }
        return solution;
    }

    /** Solves several wide systems while sharing one QR decomposition. */
    private static double[][] solveMinimumNormWide(
            double[][] inputMatrix,
            double[][] rightHandSides) {

        QRResult transposeDecomposition =
                qrDecomposition(transpose(inputMatrix));
        int rowCount = inputMatrix.length;
        int columnCount = inputMatrix[0].length;
        int rightHandSideCount = rightHandSides[0].length;
        double[][] solution =
                new double[columnCount][rightHandSideCount];

        for (int rightHandSide = 0;
                rightHandSide < rightHandSideCount;
                rightHandSide++) {

            double[] triangularSolution = new double[rowCount];
            for (int row = 0; row < rowCount; row++) {
                CompensatedSum remaining = new CompensatedSum();
                remaining.add(rightHandSides[row][rightHandSide]);
                for (int column = 0; column < row; column++) {
                    remaining.add(-(transposeDecomposition.R[column][row]
                            * triangularSolution[column]));
                }
                triangularSolution[row] = remaining.value()
                        / transposeDecomposition.R[row][row];
                requireFiniteLeastSquaresValue(triangularSolution[row]);
            }

            for (int row = 0; row < columnCount; row++) {
                solution[row][rightHandSide] = dotProduct(
                        transposeDecomposition.Q[row], triangularSolution);
                requireFiniteLeastSquaresValue(
                        solution[row][rightHandSide]);
            }
        }
        return solution;
    }

    /**
     * Computes the Moore-Penrose pseudoinverse of a full-rank matrix.
     *
     * <p>For tall A = QR, A+ = R^-1 Q^T. For wide A^T = QR,
     * A+ = Q R^-T. Both paths use triangular substitution and avoid
     * forming normal equations.</p>
     */
    public static double[][] pseudoInverse(double[][] inputMatrix) {
        int columnCount = validateMatrix(inputMatrix);
        if (inputMatrix.length < columnCount) {
            return pseudoInverseWide(inputMatrix);
        }

        QRResult decomposition = qrDecomposition(inputMatrix);
        int rowCount = inputMatrix.length;
        double[][] result = new double[columnCount][rowCount];

        // Each column of Q^T is the projection of one identity basis vector.
        // Solve R * A+ = Q^T by back substitution, one output column at a time.
        for (int outputColumn = 0; outputColumn < rowCount; outputColumn++) {
            for (int row = columnCount - 1; row >= 0; row--) {
                CompensatedSum remaining = new CompensatedSum();
                remaining.add(decomposition.Q[outputColumn][row]);

                for (int column = row + 1; column < columnCount; column++) {
                    remaining.add(-(decomposition.R[row][column]
                            * result[column][outputColumn]));
                }

                result[row][outputColumn] =
                        remaining.value() / decomposition.R[row][row];
                requireFiniteLeastSquaresValue(result[row][outputColumn]);
            }
        }

        return result;
    }

    /**
     * Computes A+ for a wide full-row-rank matrix from A^T = QR.
     * In that case A+ = Q R^-T.
     */
    private static double[][] pseudoInverseWide(double[][] inputMatrix) {
        int rowCount = inputMatrix.length;
        int columnCount = inputMatrix[0].length;
        QRResult transposeDecomposition =
                qrDecomposition(transpose(inputMatrix));
        double[][] result = new double[columnCount][rowCount];

        // Solve R^T z = e_j by forward substitution, then form Qz.
        for (int outputColumn = 0;
                outputColumn < rowCount;
                outputColumn++) {

            double[] triangularSolution = new double[rowCount];
            for (int row = 0; row < rowCount; row++) {
                CompensatedSum remaining = new CompensatedSum();
                remaining.add(row == outputColumn ? 1.0 : 0.0);

                for (int column = 0; column < row; column++) {
                    remaining.add(-(transposeDecomposition.R[column][row]
                            * triangularSolution[column]));
                }

                triangularSolution[row] = remaining.value()
                        / transposeDecomposition.R[row][row];
                requireFiniteLeastSquaresValue(triangularSolution[row]);
            }

            for (int outputRow = 0;
                    outputRow < columnCount;
                    outputRow++) {

                double value = dotProduct(
                        transposeDecomposition.Q[outputRow], triangularSolution);
                requireFiniteLeastSquaresValue(value);
                result[outputRow][outputColumn] = value;
            }
        }

        return result;
    }

    private static void validateRightHandSides(
            double[][] rightHandSides,
            int expectedRows) {

        if (rightHandSides == null
                || rightHandSides.length == 0
                || rightHandSides[0] == null
                || rightHandSides[0].length == 0) {

            throw new IllegalArgumentException(
                    "Right-hand side matrix must not be empty.");
        }
        if (rightHandSides.length != expectedRows) {
            throw new IllegalArgumentException(
                    "Right-hand side matrix row count must equal "
                            + "the matrix row count.");
        }

        int columns = rightHandSides[0].length;
        for (int row = 0; row < rightHandSides.length; row++) {
            if (rightHandSides[row] == null
                    || rightHandSides[row].length != columns) {

                throw new IllegalArgumentException(
                        "Right-hand side matrix must be rectangular.");
            }
            for (int column = 0; column < columns; column++) {
                if (!Double.isFinite(rightHandSides[row][column])) {
                    throw new IllegalArgumentException(
                            "Right-hand side matrix entries must be finite "
                                    + "(row " + row
                                    + ", column " + column + ").");
                }
            }
        }
    }

    private static void validateRightHandSide(
            double[] rightHandSide,
            int expectedLength) {

        if (rightHandSide == null) {
            throw new IllegalArgumentException(
                    "Right-hand side must not be null.");
        }
        if (rightHandSide.length != expectedLength) {
            throw new IllegalArgumentException(
                    "Right-hand side length must equal the matrix row count.");
        }
        for (int index = 0; index < rightHandSide.length; index++) {
            if (!Double.isFinite(rightHandSide[index])) {
                throw new IllegalArgumentException(
                        "Right-hand side entries must be finite (index "
                                + index + ").");
            }
        }
    }

    private static void requireFiniteLeastSquaresValue(double value) {
        if (!Double.isFinite(value)) {
            throw new ArithmeticException(
                    "Least-squares computation produced a non-finite result.");
        }
    }

    private static void validateInput(double[][] matrix) {
        int columns = validateMatrix(matrix);

        if (matrix.length < columns) {
            throw new IllegalArgumentException("QR decomposition requires at least as many rows as columns.");
        }
    }

    private static int validateMatrix(double[][] matrix) {
        if (matrix == null || matrix.length == 0 || matrix[0] == null || matrix[0].length == 0) {
            throw new IllegalArgumentException("Matrix must not be empty.");
        }

        int columns = matrix[0].length;

        for (int row = 0; row < matrix.length; row++) {
            if (matrix[row] == null || matrix[row].length != columns) {
                throw new IllegalArgumentException("Matrix must be rectangular.");
            }
            for (int column = 0; column < columns; column++) {
                if (!Double.isFinite(matrix[row][column])) {
                    throw new IllegalArgumentException(
                            "Matrix entries must be finite (row " + row + ", column " + column + ").");
                }
            }
        }

        return columns;
    }

    // --- Helper Methods ---
    private static double[] getColumn(double[][] matrix, int columnIndex) {
        double[] column = new double[matrix.length];

        for (int row = 0; row < matrix.length; row++) {
            column[row] = matrix[row][columnIndex];
        }

        return column;
    }

    private static double[][] transpose(double[][] matrix) {
        double[][] result = new double[matrix[0].length][matrix.length];
        for (int row = 0; row < matrix.length; row++) {
            for (int column = 0; column < matrix[row].length; column++) {
                result[column][row] = matrix[row][column];
            }
        }
        return result;
    }

    private static double dotColumn(double[][] matrix, int column, double[] vector) {
        CompensatedSum sum = new CompensatedSum();
        for (int row = 0; row < vector.length; row++) {
            sum.add(matrix[row][column] * vector[row]);
        }
        return sum.value();
    }

    private static double dotProduct(double[] firstVector, double[] secondVector) {
        CompensatedSum sum = new CompensatedSum();

        for (int index = 0; index < firstVector.length; index++) {
            sum.add(firstVector[index] * secondVector[index]);
        }

        return sum.value();
    }

    // Neumaier summation retains low-order terms when large products cancel.
    // Unlike a simple running sum, it also handles the next term being larger
    // than the accumulated value. Product rounding and overflow still apply.
    private static final class CompensatedSum {
        private double sum;
        private double correction;

        void add(double value) {
            double next = sum + value;
            if (Math.abs(sum) >= Math.abs(value)) {
                correction += (sum - next) + value;
            } else {
                correction += (value - next) + sum;
            }
            sum = next;
        }

        double value() {
            return sum + correction;
        }
    }

    // Calculates length without squaring first, avoiding needless overflow/underflow.
    private static double norm(double[] vector) {
        double result = 0.0;
        for (double value : vector) {
            result = Math.hypot(result, value);
        }
        return result;
    }

    // Prints a matrix nicely.
    private static void printMatrix(String name, double[][] matrix) {
        System.out.println(name + ":");

        for (int row = 0; row < matrix.length; row++) {
            for (int column = 0; column < matrix[row].length; column++) {
                System.out.printf("%10.5f ", matrix[row][column]);
            }
            System.out.println();
        }

        System.out.println();
    }

    public static void main(String[] args) {
        double[][] exampleMatrix = {
                {1, 1},
                {1, 0},
                {0, 1}
        };

        QRResult result = qrDecomposition(exampleMatrix);

        printMatrix("Q", result.Q);
        printMatrix("R", result.R);
    }
}

