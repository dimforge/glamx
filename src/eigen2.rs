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
            /// The eigenvalues are returned in descending order `eigen1 >= eigen2`,
            /// with a right-handed orthonormal eigenvector basis (`det == +1`).
            /// This can be reversed with the [`reverse`](Self::reverse) method.
            pub fn new(mat: $Mat2) -> Self {
                let raw_a = mat.x_axis.x;
                let raw_d = mat.y_axis.y;
                if mat.x_axis.y == 0.0 && mat.y_axis.x == 0.0 {
                    return if raw_a >= raw_d {
                        Self {
                            eigenvalues: <$Vec2>::new(raw_a, raw_d),
                            eigenvectors: <$Mat2>::IDENTITY,
                        }
                    } else {
                        Self {
                            eigenvalues: <$Vec2>::new(raw_d, raw_a),
                            eigenvectors: <$Mat2>::from_cols(<$Vec2>::Y, -<$Vec2>::X),
                        }
                    };
                }

                let scale = mat
                    .x_axis
                    .abs()
                    .max_element()
                    .max(mat.y_axis.abs().max_element());
                if scale == 0.0 || !scale.is_finite() {
                    return Self {
                        eigenvalues: <$Vec2>::new(raw_a, raw_d),
                        eigenvectors: <$Mat2>::IDENTITY,
                    };
                }

                // Scale raw entries first (via direct division so subnormal scales never overflow
                // 1/scale, and before 0.5*(xy + yx) so odd subnormals never drop their lowest bit).
                let a = raw_a / scale;
                let bn = 0.5 * ((mat.x_axis.y / scale) + (mat.y_axis.x / scale));
                let d = raw_d / scale;

                if bn == 0.0 {
                    return if raw_a >= raw_d {
                        Self {
                            eigenvalues: <$Vec2>::new(raw_a, raw_d),
                            eigenvectors: <$Mat2>::IDENTITY,
                        }
                    } else {
                        Self {
                            eigenvalues: <$Vec2>::new(raw_d, raw_a),
                            eigenvectors: <$Mat2>::from_cols(<$Vec2>::Y, -<$Vec2>::X),
                        }
                    };
                }

                let tau = (d - a) / (2.0 * bn);
                let t = if tau.abs() > 1.0 / <$Real>::EPSILON {
                    0.5 / tau
                } else if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let l0 = (a - t * bn) * scale;
                let l1 = (d + t * bn) * scale;
                let v0 = <$Vec2>::new(c, -s);
                let v1 = <$Vec2>::new(s, c);

                if l0 >= l1 {
                    Self {
                        eigenvalues: <$Vec2>::new(l0, l1),
                        eigenvectors: <$Mat2>::from_cols(v0, v1),
                    }
                } else {
                    Self {
                        eigenvalues: <$Vec2>::new(l1, l0),
                        eigenvectors: <$Mat2>::from_cols(v1, -v0),
                    }
                }
            }

            /// Reverses the order of the eigenvalues and their corresponding eigenvectors.
            pub fn reverse(&self) -> Self {
                Self {
                    eigenvalues: self.eigenvalues.yx(),
                    eigenvectors: <$Mat2>::from_cols(
                        self.eigenvectors.y_axis,
                        self.eigenvectors.x_axis,
                    ),
                }
            }

            /// Computes the eigenvalues of a symmetric 2x2 matrix in descending order.
            pub fn eigenvalues(mat: $Mat2) -> $Vec2 {
                Self::new(mat).eigenvalues
            }

            /// Computes the unit-length eigenvector corresponding to the given `eigenvalue`
            /// of the symmetric 2x2 `mat`.
            pub fn eigenvector(mat: $Mat2, eigenvalue: $Real) -> $Vec2 {
                let scale = mat
                    .x_axis
                    .abs()
                    .max_element()
                    .max(mat.y_axis.abs().max_element())
                    .max(eigenvalue.abs());
                if scale == 0.0 || !scale.is_finite() {
                    return <$Vec2>::X;
                }
                let a = mat.x_axis.x / scale;
                let b = 0.5 * ((mat.x_axis.y / scale) + (mat.y_axis.x / scale));
                let d = mat.y_axis.y / scale;
                let eig = eigenvalue / scale;

                let r0 = <$Vec2>::new(a - eig, b);
                let r1 = <$Vec2>::new(b, d - eig);
                let max_c = r0.abs().max_element().max(r1.abs().max_element());
                if max_c == 0.0 || !max_c.is_finite() {
                    return <$Vec2>::X;
                }
                let r0 = r0 / max_c;
                let r1 = r1 / max_c;
                let n0 = r0.length_squared();
                let n1 = r1.length_squared();
                if n0 >= n1 {
                    <$Vec2>::new(-r0.y, r0.x) / n0.sqrt()
                } else {
                    <$Vec2>::new(-r1.y, r1.x) / n1.sqrt()
                }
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
            epsilon = 1e-5
        );
        assert_relative_eq!(
            glam::Mat2::from_cols(eigen.eigenvectors.x_axis, eigen.eigenvectors.y_axis),
            glam::Mat2::from_cols(
                glam::Vec2::new(0.811242, 0.58471),
                glam::Vec2::new(-0.58471, 0.811242),
            ),
            epsilon = 1e-5
        );
        assert_relative_eq!(eigen.eigenvectors.determinant(), 1.0, epsilon = 1e-6);
    }

    #[test]
    fn eigen_2x2_diagonal_and_identity() {
        let diag = glam::Mat2::from_diagonal(glam::Vec2::new(2.0, 5.0));
        let ed = SymmetricEigen2::new(diag);
        assert_eq!(ed.eigenvalues, glam::Vec2::new(5.0, 2.0));
        assert_relative_eq!(ed.eigenvectors.determinant(), 1.0, epsilon = 1e-6);
        assert_relative_eq!(
            ed.eigenvectors
                * glam::Mat2::from_diagonal(ed.eigenvalues)
                * ed.eigenvectors.transpose(),
            diag,
            epsilon = 1e-6
        );

        let id = SymmetricEigen2::new(glam::Mat2::IDENTITY);
        assert_eq!(id.eigenvalues, glam::Vec2::ONE);
        assert_eq!(id.eigenvectors, glam::Mat2::IDENTITY);
        assert!(!SymmetricEigen2::eigenvector(glam::Mat2::IDENTITY, 1.0).is_nan());
    }

    #[test]
    fn eigen_2x2_extreme_scales_subnormal_and_sweep() {
        for scale in [1.0e-40_f32, f32::MIN_POSITIVE, 1.0e-20, 1.0, 1.0e20, 1.0e30] {
            let m = glam::Mat2::from_cols_array_2d(&[
                [3.0 * scale, 1.5 * scale],
                [1.5 * scale, 7.0 * scale],
            ]);
            let e = SymmetricEigen2::new(m);
            assert!(e.eigenvalues.is_finite(), "scale={scale}");
            assert!(e.eigenvalues.x >= e.eigenvalues.y, "scale={scale}");
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-5);
            let m_n = glam::Mat2::from_cols(m.x_axis / scale, m.y_axis / scale);
            let l_n = e.eigenvalues / scale;
            let rec = e.eigenvectors * glam::Mat2::from_diagonal(l_n) * e.eigenvectors.transpose();
            assert_relative_eq!(rec, m_n, epsilon = 1e-5);
            for i in 0..2 {
                let v = SymmetricEigen2::eigenvector(m, e.eigenvalues[i]);
                assert!(v.is_finite(), "eigenvector scale={scale} i={i}");
                assert_relative_eq!(v.length(), 1.0, epsilon = 1e-5);
                assert_relative_eq!(m_n * v, l_n[i] * v, epsilon = 1e-5);
            }
        }

        // Deterministic PRNG sweep of 500 symmetric 2x2 matrices.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for _ in 0..500 {
            let a = next() * 10.0;
            let b = next() * 10.0;
            let d = next() * 10.0;
            let m = glam::Mat2::from_cols_array_2d(&[[a, b], [b, d]]);
            let e = SymmetricEigen2::new(m);
            let scale = a.abs().max(b.abs()).max(d.abs()).max(1e-6);
            assert!(e.eigenvalues.x >= e.eigenvalues.y);
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-5);
            assert_relative_eq!(
                e.eigenvectors * e.eigenvectors.transpose(),
                glam::Mat2::IDENTITY,
                epsilon = 1e-5
            );
            let rec = e.eigenvectors
                * glam::Mat2::from_diagonal(e.eigenvalues)
                * e.eigenvectors.transpose();
            assert_relative_eq!(rec, m, epsilon = 1e-5 * scale);
        }
    }

    #[cfg(feature = "f64")]
    #[test]
    fn eigen_2x2_f64_and_sweep() {
        let mat = glam::DMat2::from_cols_array_2d(&[[6.0, 3.0], [3.0, 4.0]]);
        let eigen = DSymmetricEigen2::new(mat);

        assert_relative_eq!(
            eigen.eigenvalues,
            glam::DVec2::new(8.16227766016838, 1.8377223398316202),
            epsilon = 1e-13
        );
        assert_relative_eq!(eigen.eigenvectors.determinant(), 1.0, epsilon = 1e-14);

        let mut state: u64 = 0x517C_C1B7_2722_0A95;
        let mut next = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for _ in 0..500 {
            let a = next() * 100.0;
            let b = next() * 100.0;
            let d = next() * 100.0;
            let m = glam::DMat2::from_cols_array_2d(&[[a, b], [b, d]]);
            let e = DSymmetricEigen2::new(m);
            assert!(e.eigenvalues.x >= e.eigenvalues.y);
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-13);
            let rec = e.eigenvectors
                * glam::DMat2::from_diagonal(e.eigenvalues)
                * e.eigenvectors.transpose();
            assert_relative_eq!(rec, m, epsilon = 1e-12);
        }
    }
}
