//! Eigendecomposition for symmetric 2x2 matrices.
//!
//! Adapted from <https://github.com/Jondolf/barry/tree/main/src/math/eigen>

use glam::Vec2Swizzles;

#[cfg(not(feature = "std"))]
use simba::scalar::ComplexField;

/// Macro to generate SymmetricEigen2 for a specific scalar type.
macro_rules! impl_symmetric_eigen2 {
    ($SymmetricEigen2:ident, $Mat2:ty, $Vec2:ty, $Real:ty $(, #[$attr:meta])*) => {
        #[doc = concat!("The eigen decomposition of a symmetric 2x2 matrix (", stringify!($Real), " precision).")]
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        $(#[$attr])*
        pub struct $SymmetricEigen2 {
            /// The eigenvalues of the symmetric 2x2 matrix.
            pub eigenvalues: $Vec2,
            /// The two eigenvectors of the symmetric 2x2 matrix (as columns).
            pub eigenvectors: $Mat2,
        }

        impl $SymmetricEigen2 {
            /// Computes the eigen decomposition of the given symmetric 2x2 matrix.
            ///
            /// The eigenvalues are returned in descending order `eigen1 > eigen2`.
            /// This can be reversed with the [`reverse`](Self::reverse) method.
            #[inline]
            pub fn new(mat: $Mat2) -> Self {
                let (gap, eigenvector1) = Self::solve(mat);
                // The other eigenvector is orthogonal to the first one, also if the eigenvalues are
                // equal. Its first component is positive too.
                let y = if eigenvector1.y > 0.0 { -eigenvector1.x } else { eigenvector1.x };
                let eigenvector2 = <$Vec2>::new(eigenvector1.y.abs(), y);

                Self {
                    eigenvalues: Self::eigenvalues_from_gap(mat, gap),
                    eigenvectors: <$Mat2>::from_cols(eigenvector1, eigenvector2),
                }
            }

            /// Reverses the order of the eigenvalues and their corresponding eigenvectors.
            pub fn reverse(&self) -> Self {
                Self {
                    eigenvalues: self.eigenvalues.yx(),
                    eigenvectors: <$Mat2>::from_cols(self.eigenvectors.y_axis, self.eigenvectors.x_axis),
                }
            }

            /// Computes the eigenvalues of a symmetric 2x2 matrix.
            ///
            /// Reference: <https://croninprojects.org/Vince/Geodesy/FindingEigenvectors.pdf>
            #[inline]
            pub fn eigenvalues(mat: $Mat2) -> $Vec2 {
                Self::eigenvalues_from_gap(mat, Self::solve(mat).0)
            }

            /// Computes the unit-length eigenvector corresponding to the given `eigenvalue`
            /// of the symmetric 2x2 `mat`.
            ///
            /// Its first component is positive or zero. If `mat` is a multiple of the identity, every
            /// vector is an eigenvector, and this returns the X axis.
            ///
            /// If the two eigenvalues are close to each other, [`new`](Self::new) is more accurate,
            /// because it doesn't start from a rounded eigenvalue.
            ///
            /// Reference: <https://croninprojects.org/Vince/Geodesy/FindingEigenvectors.pdf>
            #[inline]
            pub fn eigenvector(mat: $Mat2, eigenvalue: $Real) -> $Vec2 {
                // Both rows of `mat - eigenvalue * identity` are orthogonal to the eigenvector. Use
                // the one with the largest diagonal entry: it is zero only if both rows are.
                let dx = eigenvalue - mat.x_axis.x;
                let dy = eigenvalue - mat.y_axis.y;

                if dx.abs() > dy.abs() {
                    let x = mat.y_axis.x / dx;
                    <$Vec2>::new(x.abs(), if x < 0.0 { -1.0 } else { 1.0 }).normalize()
                } else if dy != 0.0 {
                    <$Vec2>::new(1.0, mat.x_axis.y / dy).normalize()
                } else {
                    <$Vec2>::X
                }
            }

            /// The roots of `x^2 - (m11 + m22) x + (m11 m22 - m12^2) = 0`, given the difference
            /// between them.
            #[inline]
            fn eigenvalues_from_gap(mat: $Mat2, gap: $Real) -> $Vec2 {
                let trace = mat.x_axis.x + mat.y_axis.y;
                <$Vec2>::new((trace + gap) / 2.0, (trace - gap) / 2.0)
            }

            /// Computes the difference between the two eigenvalues, and the first eigenvector.
            #[inline]
            fn solve(mat: $Mat2) -> ($Real, $Vec2) {
                // Both depend only on these two numbers.
                let diff = mat.x_axis.x - mat.y_axis.y;
                let off_diagonal = mat.y_axis.x;

                // The discriminant as a sum of squares: rounding can't make it negative.
                let discriminant = diff * diff + 4.0 * off_diagonal * off_diagonal;

                // The squares get too small or too large if the numbers are small or large.
                if discriminant < <$Real>::MIN_POSITIVE / <$Real>::EPSILON
                    || discriminant == <$Real>::INFINITY
                {
                    Self::solve_scaled(diff, off_diagonal)
                } else {
                    Self::solve_discriminant(diff, off_diagonal, discriminant)
                }
            }

            /// The same as `solve`, with the largest of the two numbers scaled to 1.
            #[cold]
            fn solve_scaled(diff: $Real, off_diagonal: $Real) -> ($Real, $Vec2) {
                let scale = diff.abs().max(off_diagonal.abs());
                if scale == 0.0 {
                    // A multiple of the identity: every vector is an eigenvector.
                    return (0.0, <$Vec2>::X);
                }

                let (x, y) = (diff / scale, off_diagonal / scale);
                let (gap, eigenvector1) = Self::solve_discriminant(x, y, x * x + 4.0 * y * y);
                (gap * scale, eigenvector1)
            }

            #[inline]
            fn solve_discriminant(
                diff: $Real,
                off_diagonal: $Real,
                discriminant: $Real,
            ) -> ($Real, $Vec2) {
                let gap = discriminant.sqrt();

                // The first eigenvalue minus the smallest diagonal entry. Computed like this it is
                // also accurate if the eigenvalues are close to each other.
                let long = (gap + diff.abs()) / 2.0;

                // The eigenvector is `(long, off_diagonal)`, or the other way around if the second
                // diagonal entry is the largest. The square of its length is `long * gap`. Dividing by
                // the length gives exactly 1 for a diagonal matrix, multiplying by its inverse doesn't.
                let length = (long * gap).sqrt();
                let long = long / length;
                let short = off_diagonal / length;

                let eigenvector1 = if diff >= 0.0 {
                    <$Vec2>::new(long, short)
                } else {
                    <$Vec2>::new(short.abs(), if short < 0.0 { -long } else { long })
                };
                (gap, eigenvector1)
            }
        }
    };
}

impl_symmetric_eigen2!(SymmetricEigen2, glam::Mat2, glam::Vec2, f32);
#[cfg(feature = "f64")]
impl_symmetric_eigen2!(DSymmetricEigen2, glam::DMat2, glam::DVec2, f64);

// f32 <-> f64 conversions
#[cfg(feature = "f64")]
impl From<SymmetricEigen2> for DSymmetricEigen2 {
    #[inline]
    fn from(e: SymmetricEigen2) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_dvec2(),
            eigenvectors: e.eigenvectors.as_dmat2(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<DSymmetricEigen2> for SymmetricEigen2 {
    #[inline]
    fn from(e: DSymmetricEigen2) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_vec2(),
            eigenvectors: e.eigenvectors.as_mat2(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eigen_2x2() {
        let mat = glam::Mat2::from_cols_array_2d(&[[6.0, 3.0], [3.0, 4.0]]);
        let eigen = SymmetricEigen2::new(mat);

        assert_relative_eq!(
            eigen.eigenvalues,
            glam::Vec2::new(8.16228, 1.83772),
            epsilon = 0.001
        );
        assert_relative_eq!(
            glam::Mat2::from_cols(eigen.eigenvectors.x_axis, eigen.eigenvectors.y_axis,),
            glam::Mat2::from_cols(
                glam::Vec2::new(0.811242, 0.58471),
                glam::Vec2::new(0.58471, -0.811242),
            ),
            epsilon = 0.001
        );
    }

    #[test]
    fn eigen_2x2_diagonal() {
        let entries = [
            (2.0, 1.0),
            (1.0, 2.0),
            (1.0, -3.0),
            (0.1, 0.1),
            (0.7, 0.7),
            (0.0, 0.0),
        ];
        // Numbers that don't have a short binary form, so that every rounding shows.
        let more = (1..200).map(|i| (0.137 * i as f32, 9.1 - 0.0731 * i as f32));

        for (x, y) in entries.into_iter().chain(more) {
            let mat = glam::Mat2::from_diagonal(glam::Vec2::new(x, y));
            let eigen = SymmetricEigen2::new(mat);
            let (first, second) = if x >= y {
                (glam::Vec2::X, glam::Vec2::Y)
            } else {
                (glam::Vec2::Y, glam::Vec2::X)
            };

            assert_relative_eq!(
                eigen.eigenvalues,
                glam::Vec2::new(x.max(y), x.min(y)),
                epsilon = 1.0e-5
            );
            assert_eq!(eigen.eigenvectors, glam::Mat2::from_cols(first, second));
        }
    }

    #[test]
    fn eigen_2x2_almost_diagonal() {
        for (x, y) in [(2.0, 1.0), (1.0, 2.0), (1.0, 1.0), (-1.0, 3.0)] {
            for off_diagonal in [1.0e-3, -1.0e-5, 1.0e-7, -1.0e-10, 1.0e-20, 1.0e-40] {
                let mat = glam::Mat2::from_cols_array_2d(&[[x, off_diagonal], [off_diagonal, y]]);
                let eigen = SymmetricEigen2::new(mat);
                let [v1, v2] = [eigen.eigenvectors.x_axis, eigen.eigenvectors.y_axis];

                assert_relative_eq!(mat * v1, eigen.eigenvalues.x * v1, epsilon = 1.0e-6);
                assert_relative_eq!(mat * v2, eigen.eigenvalues.y * v2, epsilon = 1.0e-6);
                assert_relative_eq!(v1.length(), 1.0, epsilon = 1.0e-6);
                assert_relative_eq!(v1.dot(v2), 0.0, epsilon = 1.0e-6);
            }
        }
    }

    #[test]
    fn eigen_2x2_any_scale() {
        // The same matrix every time, up to the scale: the eigenvectors must not change.
        let mat = glam::Mat2::from_cols_array_2d(&[[2.0, 1.0], [1.0, -1.0]]);
        let expected = SymmetricEigen2::new(mat);

        for exponent in -36..=37 {
            let scale = 10.0_f32.powi(exponent);
            let eigen = SymmetricEigen2::new(mat * scale);

            assert_relative_eq!(eigen.eigenvectors, expected.eigenvectors, epsilon = 1.0e-6);
            assert_relative_eq!(
                eigen.eigenvalues / scale,
                expected.eigenvalues,
                epsilon = 1.0e-5
            );
        }

        // Only the off-diagonal entry is small here.
        let mat = glam::Mat2::from_cols_array_2d(&[[1.0, 1.0e-23], [1.0e-23, 1.0]]);
        let diagonal = core::f32::consts::FRAC_1_SQRT_2;
        assert_relative_eq!(
            SymmetricEigen2::new(mat).eigenvectors,
            glam::Mat2::from_cols_array_2d(&[[diagonal, diagonal], [diagonal, -diagonal]]),
            epsilon = 1.0e-6
        );
    }

    #[test]
    fn eigen_2x2_close_eigenvalues() {
        for (x, y, off_diagonal) in [
            (1.000001_f32, 1.0, 1.0e-7),
            (1.0, 1.000001, -1.0e-7),
            (1.0, 1.0000001, 1.0e-7),
            (-3.0, -3.0001, 2.0e-5),
            (0.7, 0.7, -1.0e-9),
        ] {
            let mat = glam::Mat2::from_cols_array_2d(&[[x, off_diagonal], [off_diagonal, y]]);
            let [v1, v2] = {
                let eigen = SymmetricEigen2::new(mat);
                [eigen.eigenvectors.x_axis, eigen.eigenvectors.y_axis]
            };
            // The angle of the first eigenvector, in double precision.
            let angle = f64::atan2(2.0 * off_diagonal as f64, x as f64 - y as f64) / 2.0;
            let expected = glam::Vec2::new(angle.cos() as f32, angle.sin() as f32);

            assert_relative_eq!(v1, expected, epsilon = 1.0e-6);
            assert_relative_eq!(v1.dot(v2), 0.0, epsilon = 1.0e-6);
        }
    }

    #[cfg(feature = "f64")]
    #[test]
    fn eigen_2x2_f64() {
        let mat = glam::DMat2::from_cols_array_2d(&[[6.0, 3.0], [3.0, 4.0]]);
        let eigen = DSymmetricEigen2::new(mat);

        assert_relative_eq!(
            eigen.eigenvalues,
            glam::DVec2::new(8.16227766016838, 1.8377223398316202),
            epsilon = 1e-10
        );
    }
}
