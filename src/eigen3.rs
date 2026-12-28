//! Eigendecomposition for symmetric 3x3 matrices.
//!
//! Cyclic Jacobi eigendecomposition with diagonal fast-path, direct pre-scaling for full
//! IEEE-754 normal/subnormal range stability, and right-handed `SO(3)` basis ordering.
//! Standalone [`SymmetricEigen3::eigenvector1`], [`SymmetricEigen3::eigenvector2`], and
//! [`SymmetricEigen3::eigenvector3`] helpers preserve Eberly's interface.

#![allow(clippy::manual_swap)] // Needed for spirv compatibility.

use glam::Vec3Swizzles;

#[cfg(not(feature = "std"))]
use simba::scalar::ComplexField;

/// Macro to generate SymmetricEigen3 for a specific scalar type.
macro_rules! impl_symmetric_eigen3 {
    ($SymmetricEigen3:ident, $Mat3:ty, $Vec3:ty, $Real:ty $(, #[$attr:meta])*) => {
        #[doc = concat!("The eigen decomposition of a symmetric 3x3 matrix (", stringify!($Real), " precision).")]
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        $(#[$attr])*
        pub struct $SymmetricEigen3 {
            /// The eigenvalues of the symmetric 3x3 matrix.
            pub eigenvalues: $Vec3,
            /// The three eigenvectors of the symmetric 3x3 matrix (as columns).
            pub eigenvectors: $Mat3,
        }

        impl $SymmetricEigen3 {
            /// Computes the eigen decomposition of the given symmetric 3x3 matrix.
            ///
            /// The eigenvalues are returned in ascending order `eigen1 <= eigen2 <= eigen3`,
            /// with a right-handed orthonormal eigenvector basis (`det == +1`).
            /// This can be reversed with the [`reverse`](Self::reverse) method.
            pub fn new(mat: $Mat3) -> Self {
                let raw_off = mat
                    .x_axis
                    .y
                    .abs()
                    .max(mat.y_axis.x.abs())
                    .max(mat.x_axis.z.abs())
                    .max(mat.z_axis.x.abs())
                    .max(mat.y_axis.z.abs())
                    .max(mat.z_axis.y.abs());

                let (mut e0, mut e1, mut e2);
                let (mut c0, mut c1, mut c2);

                if raw_off == 0.0 {
                    e0 = mat.x_axis.x;
                    e1 = mat.y_axis.y;
                    e2 = mat.z_axis.z;
                    c0 = <$Vec3>::X;
                    c1 = <$Vec3>::Y;
                    c2 = <$Vec3>::Z;
                } else {
                    let scale = mat
                        .x_axis
                        .abs()
                        .max_element()
                        .max(mat.y_axis.abs().max_element())
                        .max(mat.z_axis.abs().max_element());

                    if scale == 0.0 || !scale.is_finite() {
                        return Self {
                            eigenvalues: <$Vec3>::new(mat.x_axis.x, mat.y_axis.y, mat.z_axis.z),
                            eigenvectors: <$Mat3>::IDENTITY,
                        };
                    }

                    // Divide raw entries by scale BEFORE symmetrizing 0.5*(m_ij + m_ji),
                    // preventing 1/scale overflow on subnormals and 1-ULP bit loss on odd subnormals.
                    let mut a00 = mat.x_axis.x / scale;
                    let mut a11 = mat.y_axis.y / scale;
                    let mut a22 = mat.z_axis.z / scale;
                    let mut a01 = 0.5 * ((mat.x_axis.y / scale) + (mat.y_axis.x / scale));
                    let mut a02 = 0.5 * ((mat.x_axis.z / scale) + (mat.z_axis.x / scale));
                    let mut a12 = 0.5 * ((mat.y_axis.z / scale) + (mat.z_axis.y / scale));

                    let (mut v00, mut v01, mut v02) = (1.0 as $Real, 0.0 as $Real, 0.0 as $Real);
                    let (mut v10, mut v11, mut v12) = (0.0 as $Real, 1.0 as $Real, 0.0 as $Real);
                    let (mut v20, mut v21, mut v22) = (0.0 as $Real, 0.0 as $Real, 1.0 as $Real);

                    let tol = <$Real>::EPSILON;
                    let tau_limit = 1.0 / <$Real>::EPSILON;
                    let mut sweep = 0;
                    while sweep < 15 {
                        if a01.abs() + a02.abs() + a12.abs() <= tol {
                            break;
                        }
                        if a01.abs() > tol * 0.1 {
                            let tau = (a11 - a00) / (2.0 * a01);
                            let t = if tau.abs() > tau_limit {
                                0.5 / tau
                            } else if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };
                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;
                            a00 -= t * a01;
                            a11 += t * a01;
                            a01 = 0.0;
                            let n02 = c * a02 - s * a12;
                            let n12 = s * a02 + c * a12;
                            a02 = n02;
                            a12 = n12;
                            let r0 = c * v00 - s * v01;
                            let r1 = s * v00 + c * v01;
                            v00 = r0;
                            v01 = r1;
                            let r0 = c * v10 - s * v11;
                            let r1 = s * v10 + c * v11;
                            v10 = r0;
                            v11 = r1;
                            let r0 = c * v20 - s * v21;
                            let r1 = s * v20 + c * v21;
                            v20 = r0;
                            v21 = r1;
                        }
                        if a02.abs() > tol * 0.1 {
                            let tau = (a22 - a00) / (2.0 * a02);
                            let t = if tau.abs() > tau_limit {
                                0.5 / tau
                            } else if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };
                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;
                            a00 -= t * a02;
                            a22 += t * a02;
                            a02 = 0.0;
                            let n01 = c * a01 - s * a12;
                            let n12 = s * a01 + c * a12;
                            a01 = n01;
                            a12 = n12;
                            let r0 = c * v00 - s * v02;
                            let r2 = s * v00 + c * v02;
                            v00 = r0;
                            v02 = r2;
                            let r0 = c * v10 - s * v12;
                            let r2 = s * v10 + c * v12;
                            v10 = r0;
                            v12 = r2;
                            let r0 = c * v20 - s * v22;
                            let r2 = s * v20 + c * v22;
                            v20 = r0;
                            v22 = r2;
                        }
                        if a12.abs() > tol * 0.1 {
                            let tau = (a22 - a11) / (2.0 * a12);
                            let t = if tau.abs() > tau_limit {
                                0.5 / tau
                            } else if tau >= 0.0 {
                                1.0 / (tau + (1.0 + tau * tau).sqrt())
                            } else {
                                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                            };
                            let c = 1.0 / (1.0 + t * t).sqrt();
                            let s = t * c;
                            a11 -= t * a12;
                            a22 += t * a12;
                            a12 = 0.0;
                            let n01 = c * a01 - s * a02;
                            let n02 = s * a01 + c * a02;
                            a01 = n01;
                            a02 = n02;
                            let r1 = c * v01 - s * v02;
                            let r2 = s * v01 + c * v02;
                            v01 = r1;
                            v02 = r2;
                            let r1 = c * v11 - s * v12;
                            let r2 = s * v11 + c * v12;
                            v11 = r1;
                            v12 = r2;
                            let r1 = c * v21 - s * v22;
                            let r2 = s * v21 + c * v22;
                            v21 = r1;
                            v22 = r2;
                        }
                        sweep += 1;
                    }

                    e0 = a00 * scale;
                    e1 = a11 * scale;
                    e2 = a22 * scale;
                    c0 = <$Vec3>::new(v00, v10, v20);
                    c1 = <$Vec3>::new(v01, v11, v21);
                    c2 = <$Vec3>::new(v02, v12, v22);
                }

                // Simple 3-element sorting network (no alloc / no ptr::swap for SPIR-V).
                let mut swaps = 0usize;
                if e0 > e1 {
                    let t = e0; e0 = e1; e1 = t;
                    let tv = c0; c0 = c1; c1 = tv;
                    swaps += 1;
                }
                if e1 > e2 {
                    let t = e1; e1 = e2; e2 = t;
                    let tv = c1; c1 = c2; c2 = tv;
                    swaps += 1;
                }
                if e0 > e1 {
                    let t = e0; e0 = e1; e1 = t;
                    let tv = c0; c0 = c1; c1 = tv;
                    swaps += 1;
                }
                if swaps == 1 || swaps == 3 {
                    c2 = -c2;
                }

                Self {
                    eigenvalues: <$Vec3>::new(e0, e1, e2),
                    eigenvectors: <$Mat3>::from_cols(c0, c1, c2),
                }
            }

            /// Reverses the order of the eigenvalues and their corresponding eigenvectors.
            pub fn reverse(&self) -> Self {
                Self {
                    eigenvalues: self.eigenvalues.zyx(),
                    eigenvectors: <$Mat3>::from_cols(
                        self.eigenvectors.z_axis,
                        self.eigenvectors.y_axis,
                        self.eigenvectors.x_axis,
                    ),
                }
            }

            /// Computes the eigenvalues of a symmetric 3x3 matrix in ascending order.
            pub fn eigenvalues(mat: $Mat3) -> $Vec3 {
                Self::new(mat).eigenvalues
            }

            /// Computes the unit-length eigenvector corresponding to the `eigenvalue1` of `mat` that was
            /// computed from the root of a cubic polynomial with a multiplicity of 1.
            pub fn eigenvector1(mat: $Mat3, eigenvalue1: $Real) -> $Vec3 {
                let mat_scale = mat
                    .x_axis
                    .abs()
                    .max_element()
                    .max(mat.y_axis.abs().max_element())
                    .max(mat.z_axis.abs().max_element())
                    .max(eigenvalue1.abs());
                if mat_scale == 0.0 || !mat_scale.is_finite() {
                    return <$Vec3>::X;
                }
                let eig_s = eigenvalue1 / mat_scale;
                let a00 = (mat.x_axis.x / mat_scale) - eig_s;
                let a11 = (mat.y_axis.y / mat_scale) - eig_s;
                let a22 = (mat.z_axis.z / mat_scale) - eig_s;
                let a01 = 0.5 * ((mat.x_axis.y / mat_scale) + (mat.y_axis.x / mat_scale));
                let a02 = 0.5 * ((mat.x_axis.z / mat_scale) + (mat.z_axis.x / mat_scale));
                let a12 = 0.5 * ((mat.y_axis.z / mat_scale) + (mat.z_axis.y / mat_scale));

                let raw_c0 = <$Vec3>::new(a00, a01, a02);
                let raw_c1 = <$Vec3>::new(a01, a11, a12);
                let raw_c2 = <$Vec3>::new(a02, a12, a22);
                let col_scale = raw_c0
                    .abs()
                    .max_element()
                    .max(raw_c1.abs().max_element())
                    .max(raw_c2.abs().max_element());
                if col_scale == 0.0 || !col_scale.is_finite() {
                    return <$Vec3>::X;
                }
                let c0 = raw_c0 / col_scale;
                let c1 = raw_c1 / col_scale;
                let c2 = raw_c2 / col_scale;

                let c0xc1 = c0.cross(c1);
                let c0xc2 = c0.cross(c2);
                let c1xc2 = c1.cross(c2);
                let d0 = c0xc1.length_squared();
                let d1 = c0xc2.length_squared();
                let d2 = c1xc2.length_squared();

                let mut d_max = d0;
                let mut i_max = 0;

                if d1 > d_max {
                    d_max = d1;
                    i_max = 1;
                }
                if d2 > d_max {
                    d_max = d2;
                    i_max = 2;
                }

                let tol = 16.0 * <$Real>::EPSILON;
                if d_max <= tol * tol {
                    return <$Vec3>::X;
                }

                if i_max == 0 {
                    c0xc1 / d0.sqrt()
                } else if i_max == 1 {
                    c0xc2 / d1.sqrt()
                } else {
                    c1xc2 / d2.sqrt()
                }
            }

            /// Computes the unit-length eigenvector corresponding to the `eigenvalue2` of `mat` that was
            /// computed from the root of a cubic polynomial with a potential multiplicity of 2.
            pub fn eigenvector2(mat: $Mat3, eigenvector1: $Vec3, eigenvalue2: $Real) -> $Vec3 {
                let (u, v) = Self::any_orthonormal_pair(eigenvector1);

                let mat_scale = mat
                    .x_axis
                    .abs()
                    .max_element()
                    .max(mat.y_axis.abs().max_element())
                    .max(mat.z_axis.abs().max_element())
                    .max(eigenvalue2.abs());
                if mat_scale == 0.0 || !mat_scale.is_finite() {
                    return u;
                }
                let s00 = mat.x_axis.x / mat_scale;
                let s11 = mat.y_axis.y / mat_scale;
                let s22 = mat.z_axis.z / mat_scale;
                let s01 = 0.5 * ((mat.x_axis.y / mat_scale) + (mat.y_axis.x / mat_scale));
                let s02 = 0.5 * ((mat.x_axis.z / mat_scale) + (mat.z_axis.x / mat_scale));
                let s12 = 0.5 * ((mat.y_axis.z / mat_scale) + (mat.z_axis.y / mat_scale));
                let mat_s = <$Mat3>::from_cols(
                    <$Vec3>::new(s00, s01, s02),
                    <$Vec3>::new(s01, s11, s12),
                    <$Vec3>::new(s02, s12, s22),
                );
                let eig_s = eigenvalue2 / mat_scale;
                let au = mat_s * u;
                let av = mat_s * v;

                let mut m00 = u.dot(au) - eig_s;
                let mut m01 = u.dot(av);
                let mut m11 = v.dot(av) - eig_s;
                let (abs_m00, abs_m01, abs_m11) = (m00.abs(), m01.abs(), m11.abs());

                if abs_m00 >= abs_m11 {
                    let max_abs_component = abs_m00.max(abs_m01);
                    if max_abs_component > 0.0 {
                        if abs_m00 >= abs_m01 {
                            m01 /= m00;
                            m00 = 1.0 / (1.0 + m01 * m01).sqrt();
                            m01 *= m00;
                        } else {
                            m00 /= m01;
                            m01 = 1.0 / (1.0 + m00 * m00).sqrt();
                            m00 *= m01;
                        }
                        return m01 * u - m00 * v;
                    }
                } else {
                    let max_abs_component = abs_m11.max(abs_m01);
                    if max_abs_component > 0.0 {
                        if abs_m11 >= abs_m01 {
                            m01 /= m11;
                            m11 = 1.0 / (1.0 + m01 * m01).sqrt();
                            m01 *= m11;
                        } else {
                            m11 /= m01;
                            m01 = 1.0 / (1.0 + m11 * m11).sqrt();
                            m11 *= m01;
                        }
                        return m11 * u - m01 * v;
                    }
                }

                u
            }

            /// Computes the third eigenvector as the cross product of the first two.
            pub fn eigenvector3(eigenvector1: $Vec3, eigenvector2: $Vec3) -> $Vec3 {
                eigenvector1.cross(eigenvector2)
            }

            /// Compute any orthonormal pair of vectors perpendicular to `v`.
            fn any_orthonormal_pair(v: $Vec3) -> ($Vec3, $Vec3) {
                let sign = if v.z >= 0.0 { 1.0 } else { -1.0 };
                let a = -1.0 / (sign + v.z);
                let b = v.x * v.y * a;
                let u = <$Vec3>::new(1.0 + sign * v.x * v.x * a, sign * b, -sign * v.x);
                let w = <$Vec3>::new(b, sign + v.y * v.y * a, -v.y);
                (u, w)
            }
        }
    };
}

impl_symmetric_eigen3!(SymmetricEigen3, glam::Mat3, glam::Vec3, f32);
impl_symmetric_eigen3!(SymmetricEigen3A, glam::Mat3A, glam::Vec3A, f32);
#[cfg(feature = "f64")]
impl_symmetric_eigen3!(DSymmetricEigen3, glam::DMat3, glam::DVec3, f64);

// f32 <-> f64 conversions
#[cfg(feature = "f64")]
impl From<SymmetricEigen3> for DSymmetricEigen3 {
    #[inline]
    fn from(e: SymmetricEigen3) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_dvec3(),
            eigenvectors: e.eigenvectors.as_dmat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<DSymmetricEigen3> for SymmetricEigen3 {
    #[inline]
    fn from(e: DSymmetricEigen3) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_vec3(),
            eigenvectors: e.eigenvectors.as_mat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<SymmetricEigen3A> for DSymmetricEigen3 {
    #[inline]
    fn from(e: SymmetricEigen3A) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_dvec3(),
            eigenvectors: e.eigenvectors.as_dmat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<DSymmetricEigen3> for SymmetricEigen3A {
    #[inline]
    fn from(e: DSymmetricEigen3) -> Self {
        Self {
            eigenvalues: e.eigenvalues.as_vec3a(),
            eigenvectors: e.eigenvectors.as_mat3().into(),
        }
    }
}

// SymmetricEigen3 <-> SymmetricEigen3A conversions
impl From<SymmetricEigen3> for SymmetricEigen3A {
    #[inline]
    fn from(e: SymmetricEigen3) -> Self {
        Self {
            eigenvalues: e.eigenvalues.into(),
            eigenvectors: glam::Mat3A::from(e.eigenvectors),
        }
    }
}

impl From<SymmetricEigen3A> for SymmetricEigen3 {
    #[inline]
    fn from(e: SymmetricEigen3A) -> Self {
        Self {
            eigenvalues: e.eigenvalues.into(),
            eigenvectors: glam::Mat3::from(e.eigenvectors),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eigen_3x3() {
        let mat =
            glam::Mat3::from_cols_array_2d(&[[2.0, 7.0, 8.0], [7.0, 6.0, 3.0], [8.0, 3.0, 0.0]]);
        let eigen = SymmetricEigen3::new(mat);

        assert_relative_eq!(
            eigen.eigenvalues,
            glam::Vec3::new(-7.6051016780, 0.5774961930, 15.0276054850),
            epsilon = 1.0e-5
        );
        let expected = glam::Mat3::from_cols(
            glam::Vec3::new(1.0754474819, -0.3328260589, -1.0).normalize(),
            glam::Vec3::new(-0.5420669703, 1.2530131898, -1.0).normalize(),
            glam::Vec3::new(1.3587443369, 1.3858835966, 1.0).normalize(),
        );
        for i in 0..3 {
            let v = eigen.eigenvectors.col(i);
            let e = expected.col(i);
            assert_relative_eq!(v.dot(e).abs(), 1.0, epsilon = 1.0e-6);
        }
        assert_relative_eq!(eigen.eigenvectors.determinant(), 1.0, epsilon = 1.0e-6);
    }

    #[test]
    fn eigen_3x3_diagonal() {
        let mat =
            glam::Mat3::from_cols_array_2d(&[[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 3.0]]);
        let eigen = SymmetricEigen3::new(mat);

        assert_eq!(eigen.eigenvalues, glam::Vec3::new(2.0, 3.0, 5.0));
        assert_eq!(
            glam::Mat3::from_cols(
                eigen.eigenvectors.x_axis.normalize().abs(),
                eigen.eigenvectors.y_axis.normalize().abs(),
                eigen.eigenvectors.z_axis.normalize().abs()
            ),
            glam::Mat3::from_cols_array_2d(&[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        );
        assert_eq!(eigen.eigenvectors.determinant(), 1.0);

        // Already-sorted diagonal returns exact IDENTITY eigenvectors.
        let sorted_diag = glam::Mat3::from_diagonal(glam::Vec3::new(1.0, 2.0, 3.0));
        let es = SymmetricEigen3::new(sorted_diag);
        assert_eq!(es.eigenvectors, glam::Mat3::IDENTITY);
    }

    #[cfg(feature = "f64")]
    #[test]
    fn eigen_3x3_f64_and_sweep() {
        let mat =
            glam::DMat3::from_cols_array_2d(&[[2.0, 7.0, 8.0], [7.0, 6.0, 3.0], [8.0, 3.0, 0.0]]);
        let eigen = DSymmetricEigen3::new(mat);

        assert_relative_eq!(
            eigen.eigenvalues,
            glam::DVec3::new(-7.6051016780, 0.5774961930, 15.0276054850),
            epsilon = 1.0e-8
        );

        let mut state: u64 = 0x7F4A_7C15_9E37_79B9;
        let mut next = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for _ in 0..500 {
            let (a00, a01, a02, a11, a12, a22) = (
                next() * 50.0,
                next() * 50.0,
                next() * 50.0,
                next() * 50.0,
                next() * 50.0,
                next() * 50.0,
            );
            let m = glam::DMat3::from_cols(
                glam::DVec3::new(a00, a01, a02),
                glam::DVec3::new(a01, a11, a12),
                glam::DVec3::new(a02, a12, a22),
            );
            let e = DSymmetricEigen3::new(m);
            assert!(e.eigenvalues.x <= e.eigenvalues.y && e.eigenvalues.y <= e.eigenvalues.z);
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-13);
            let rec = e.eigenvectors
                * glam::DMat3::from_diagonal(e.eigenvalues)
                * e.eigenvectors.transpose();
            assert_relative_eq!(rec, m, epsilon = 1e-11);
        }
    }

    #[test]
    fn eigen_3x3_identity() {
        let mat = glam::Mat3::IDENTITY;
        let eigen = SymmetricEigen3::new(mat);

        assert_eq!(eigen.eigenvalues, glam::Vec3::ONE);
        assert_eq!(eigen.eigenvectors, glam::Mat3::IDENTITY);
    }

    #[test]
    fn eigen_3x3_uniform_scaling() {
        let mat = glam::Mat3::from_diagonal(glam::Vec3::splat(5.0));
        let eigen = SymmetricEigen3::new(mat);

        assert_eq!(eigen.eigenvalues, glam::Vec3::splat(5.0));
        assert_eq!(eigen.eigenvectors, glam::Mat3::IDENTITY);
    }

    #[test]
    fn eigen_3x3_oblate_and_prolate_rotated_and_aligned() {
        let rot = glam::Quat::from_axis_angle(glam::Vec3::new(1.0, 2.0, 3.0).normalize(), 0.9);
        let r = glam::Mat3::from_quat(rot);
        let oblate = r * glam::Mat3::from_diagonal(glam::Vec3::new(5.0, 5.0, 9.0)) * r.transpose();
        let e = SymmetricEigen3::new(oblate);
        assert_relative_eq!(
            e.eigenvalues,
            glam::Vec3::new(5.0, 5.0, 9.0),
            epsilon = 1e-5
        );
        assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-6);
        assert_relative_eq!(
            e.eigenvectors * e.eigenvectors.transpose(),
            glam::Mat3::IDENTITY,
            epsilon = 1e-5
        );
        let reconstructed =
            e.eigenvectors * glam::Mat3::from_diagonal(e.eigenvalues) * e.eigenvectors.transpose();
        assert_relative_eq!(reconstructed, oblate, epsilon = 1e-5);

        // Verify SymmetricEigen3A (SIMD-aligned Mat3A/Vec3A) as well.
        let oblate_a = glam::Mat3A::from(oblate);
        let ea = SymmetricEigen3A::new(oblate_a);
        assert_relative_eq!(
            glam::Vec3::from(ea.eigenvalues),
            glam::Vec3::new(5.0, 5.0, 9.0),
            epsilon = 1e-5
        );
        assert_relative_eq!(ea.eigenvectors.determinant(), 1.0, epsilon = 1e-6);
        let rec_a = ea.eigenvectors
            * glam::Mat3A::from_diagonal(ea.eigenvalues.into())
            * ea.eigenvectors.transpose();
        assert_relative_eq!(glam::Mat3::from(rec_a), oblate, epsilon = 1e-5);

        let prolate = glam::Mat3::from_cols(
            glam::Vec3::new(1.0 / 3.0, 1.0e-8, -1.0e-8),
            glam::Vec3::new(1.0e-8, 7.0 / 3.0, 2.0e-8),
            glam::Vec3::new(-1.0e-8, 2.0e-8, 7.0 / 3.0),
        );
        let ep = SymmetricEigen3::new(prolate);
        assert_relative_eq!(
            ep.eigenvalues,
            glam::Vec3::new(1.0 / 3.0, 7.0 / 3.0, 7.0 / 3.0),
            epsilon = 1e-6
        );
        assert_relative_eq!(ep.eigenvectors.determinant(), 1.0, epsilon = 1e-6);
    }

    #[test]
    fn eigen_3x3_extreme_scales() {
        let r = glam::Mat3::from_rotation_x(0.4) * glam::Mat3::from_rotation_y(-0.7);
        let m_unit = r * glam::Mat3::from_diagonal(glam::Vec3::new(2.0, 5.0, 9.0)) * r.transpose();
        for scale in [1.0e-40_f32, f32::MIN_POSITIVE, 1.0e-20, 1.0, 1.0e20, 1.0e30] {
            let m = glam::Mat3::from_cols(
                m_unit.x_axis * scale,
                m_unit.y_axis * scale,
                m_unit.z_axis * scale,
            );
            let m_n = glam::Mat3::from_cols(m.x_axis / scale, m.y_axis / scale, m.z_axis / scale);
            let m_n_sym = 0.5 * (m_n + m_n.transpose());

            let e = SymmetricEigen3::new(m);
            assert!(e.eigenvalues.is_finite(), "scale={scale}");
            let l_n = e.eigenvalues / scale;
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-5);
            let rec_n =
                e.eigenvectors * glam::Mat3::from_diagonal(l_n) * e.eigenvectors.transpose();
            assert_relative_eq!(rec_n, m_n_sym, epsilon = 1e-5);

            let v0 = SymmetricEigen3::eigenvector1(m, e.eigenvalues.x);
            let v1 = SymmetricEigen3::eigenvector2(m, v0, e.eigenvalues.y);
            let v2 = SymmetricEigen3::eigenvector3(v0, v1);
            assert!(
                v0.is_finite() && v1.is_finite() && v2.is_finite(),
                "scale={scale}"
            );
            assert_relative_eq!(v0.length(), 1.0, epsilon = 1e-5);
            assert_relative_eq!(v1.length(), 1.0, epsilon = 1e-5);
            assert_relative_eq!(v0.dot(v1), 0.0, epsilon = 1e-5);
            assert_relative_eq!(m_n_sym * v0, l_n.x * v0, epsilon = 1e-5);
            assert_relative_eq!(m_n_sym * v1, l_n.y * v1, epsilon = 1e-5);
            assert_relative_eq!(m_n_sym * v2, l_n.z * v2, epsilon = 1e-5);
        }
    }

    #[test]
    fn eigen_3x3_randomized_sweep() {
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for _ in 0..500 {
            let m = glam::Mat3::from_cols_array_2d(&[
                [next() * 10.0, next() * 10.0, next() * 10.0],
                [0.0, next() * 10.0, next() * 10.0],
                [0.0, 0.0, next() * 10.0],
            ]);
            let m = glam::Mat3::from_cols(
                glam::Vec3::new(m.x_axis.x, m.x_axis.y, m.x_axis.z),
                glam::Vec3::new(m.x_axis.y, m.y_axis.y, m.y_axis.z),
                glam::Vec3::new(m.x_axis.z, m.y_axis.z, m.z_axis.z),
            );
            let scale = m
                .x_axis
                .abs()
                .max_element()
                .max(m.y_axis.abs().max_element())
                .max(m.z_axis.abs().max_element())
                .max(1e-6);
            let e = SymmetricEigen3::new(m);
            assert!(e.eigenvalues.x <= e.eigenvalues.y && e.eigenvalues.y <= e.eigenvalues.z);
            assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-5);
            assert_relative_eq!(
                e.eigenvectors * e.eigenvectors.transpose(),
                glam::Mat3::IDENTITY,
                epsilon = 1e-5
            );
            let rec = e.eigenvectors
                * glam::Mat3::from_diagonal(e.eigenvalues)
                * e.eigenvectors.transpose();
            assert_relative_eq!(rec, m, epsilon = 1e-5 * scale);
        }
    }

    #[cfg(feature = "f64")]
    #[test]
    fn eigen_3x3_oblate_f64() {
        let rot = glam::DQuat::from_axis_angle(glam::DVec3::new(1.0, 2.0, 3.0).normalize(), 0.9);
        let r = glam::DMat3::from_quat(rot);
        let oblate =
            r * glam::DMat3::from_diagonal(glam::DVec3::new(5.0, 5.0, 9.0)) * r.transpose();
        let e = DSymmetricEigen3::new(oblate);
        assert_relative_eq!(
            e.eigenvalues,
            glam::DVec3::new(5.0, 5.0, 9.0),
            epsilon = 1e-12
        );
        assert_relative_eq!(e.eigenvectors.determinant(), 1.0, epsilon = 1e-12);
        let reconstructed =
            e.eigenvectors * glam::DMat3::from_diagonal(e.eigenvalues) * e.eigenvectors.transpose();
        assert_relative_eq!(reconstructed, oblate, epsilon = 1e-12);
    }
}
