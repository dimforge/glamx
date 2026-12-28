//! SVD decomposition for 3x3 matrices.
//!
//! Pre-scales the input matrix across the full IEEE-754 normal/subnormal range, warm-starts `V`
//! from `SymmetricEigen3(A^T A)`, and refines `(W = A V, V)` with 1-sided Hestenes Jacobi
//! orthogonalization directly in `A` space so small singular values never lose half their
//! mantissa from `A^T A` squaring.

#![allow(clippy::manual_swap)] // Needed for spirv compatibility.

#[cfg(not(feature = "std"))]
use simba::scalar::ComplexField;

#[cfg(feature = "f64")]
use crate::eigen3::DSymmetricEigen3;
use crate::eigen3::SymmetricEigen3;
use crate::SymmetricEigen3A;

/// Macro to generate Svd3 for a specific scalar type.
macro_rules! impl_svd3 {
    ($Svd3:ident, $Mat3:ty, $Vec3:ty, $SymmetricEigen3:ty, $Real:ty $(, #[$attr:meta])*) => {
        #[doc = concat!("The SVD of a 3x3 matrix (", stringify!($Real), " precision).")]
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        $(#[$attr])*
        pub struct $Svd3 {
            /// The left orthogonal matrix U.
            pub u: $Mat3,
            /// The singular values (diagonal entries of S), sorted in descending order.
            pub s: $Vec3,
            /// The transposed right orthogonal matrix V^T.
            pub vt: $Mat3,
        }

        impl $Svd3 {
            /// Creates a new SVD from components.
            #[inline]
            pub fn new(u: $Mat3, s: $Vec3, vt: $Mat3) -> Self {
                Self { u, s, vt }
            }

            /// Computes the SVD of a 3x3 matrix.
            ///
            /// Returns the decomposition `M = U * S * V^T` where:
            /// - `U` is an orthogonal matrix (left singular vectors as columns)
            /// - `S` is a diagonal matrix (stored as a vector of singular values)
            /// - `V^T` is the transpose of an orthogonal matrix
            ///
            /// The singular values are sorted in descending order (`s.x >= s.y >= s.z >= 0`).
            #[inline]
            pub fn from_matrix(a: $Mat3) -> Self {
                let scale = a
                    .x_axis
                    .abs()
                    .max_element()
                    .max(a.y_axis.abs().max_element())
                    .max(a.z_axis.abs().max_element());

                if scale == 0.0 || !scale.is_finite() {
                    return Self {
                        u: <$Mat3>::IDENTITY,
                        s: <$Vec3>::ZERO,
                        vt: <$Mat3>::IDENTITY,
                    };
                }

                // Direct division avoids 1/scale overflow on subnormal inputs.
                let a_scaled =
                    <$Mat3>::from_cols(a.x_axis / scale, a.y_axis / scale, a.z_axis / scale);

                // Warm-start V from A^T * A, then refine W = A_scaled * V via 1-sided Hestenes
                // Jacobi sweeps directly on W's columns so singular values retain full precision
                // without squaring the condition number.
                let ata = a_scaled.transpose() * a_scaled;
                let v_init = <$SymmetricEigen3>::new(ata).reverse().eigenvectors;

                let mut v0 = v_init.x_axis;
                let mut v1 = v_init.y_axis;
                let mut v2 = v_init.z_axis;

                let mut w0 = a_scaled * v0;
                let mut w1 = a_scaled * v1;
                let mut w2 = a_scaled * v2;

                let eps = <$Real>::EPSILON;
                let tau_limit = 1.0 / eps;

                #[inline]
                fn hestenes_step(
                    wp: &mut $Vec3,
                    wq: &mut $Vec3,
                    vp: &mut $Vec3,
                    vq: &mut $Vec3,
                    eps: $Real,
                    tau_limit: $Real,
                ) {
                    let mut alpha = wp.length_squared();
                    let mut beta = wq.length_squared();
                    if alpha < beta {
                        let tw = *wp; *wp = *wq; *wq = -tw;
                        let tv = *vp; *vp = *vq; *vq = -tv;
                        let tn = alpha; alpha = beta; beta = tn;
                    }
                    let gamma = wp.dot(*wq);
                    if gamma.abs() <= eps * (alpha * beta).sqrt() {
                        return;
                    }
                    let tau = (alpha - beta) / (2.0 * gamma);
                    let t = if tau.abs() > tau_limit {
                        0.5 / tau
                    } else if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    let nwp = *wp * c + *wq * s;
                    let nwq = *wq * c - *wp * s;
                    *wp = nwp;
                    *wq = nwq;

                    let nvp = *vp * c + *vq * s;
                    let nvq = *vq * c - *vp * s;
                    *vp = nvp;
                    *vq = nvq;
                }

                let mut sweep = 0;
                while sweep < 4 {
                    hestenes_step(&mut w0, &mut w1, &mut v0, &mut v1, eps, tau_limit);
                    hestenes_step(&mut w0, &mut w2, &mut v0, &mut v2, eps, tau_limit);
                    hestenes_step(&mut w1, &mut w2, &mut v1, &mut v2, eps, tau_limit);
                    sweep += 1;
                }

                let mut s0 = w0.length();
                let mut s1 = w1.length();
                let mut s2 = w2.length();

                // Ensure strict descending singular value order (SPIR-V safe manual swaps).
                if s0 < s1 {
                    let ts = s0; s0 = s1; s1 = ts;
                    let tw = w0; w0 = w1; w1 = -tw;
                    let tv = v0; v0 = v1; v1 = -tv;
                }
                if s1 < s2 {
                    let ts = s1; s1 = s2; s2 = ts;
                    let tw = w1; w1 = w2; w2 = -tw;
                    let tv = v1; v1 = v2; v2 = -tv;
                }
                if s0 < s1 {
                    let ts = s0; s0 = s1; s1 = ts;
                    let tw = w0; w0 = w1; w1 = -tw;
                    let tv = v0; v0 = v1; v1 = -tv;
                }

                let rank_tol = s0 * (16.0 * eps);

                let u0 = if s0 > 0.0 {
                    (w0 / s0).normalize_or(<$Vec3>::X)
                } else {
                    <$Vec3>::X
                };

                let u1 = if s1 > rank_tol {
                    let u1_raw = w1 / s1;
                    (u1_raw - u0 * u1_raw.dot(u0))
                        .try_normalize()
                        .unwrap_or_else(|| Self::any_orthogonal(u0))
                } else {
                    Self::any_orthogonal(u0)
                };

                let cross01 = u0.cross(u1);
                let u2 = if s2 > 0.0 && w2.dot(cross01) < 0.0 {
                    -cross01
                } else {
                    cross01
                };

                let u = <$Mat3>::from_cols(u0, u1, u2);
                let v = <$Mat3>::from_cols(v0, v1, v2);
                let s = <$Vec3>::new(s0 * scale, s1 * scale, s2 * scale);

                Self {
                    u,
                    s,
                    vt: v.transpose(),
                }
            }

            /// Find any unit vector orthogonal to the given vector.
            #[inline]
            fn any_orthogonal(v: $Vec3) -> $Vec3 {
                let abs_v = <$Vec3>::new(v.x.abs(), v.y.abs(), v.z.abs());
                let other = if abs_v.x <= abs_v.y && abs_v.x <= abs_v.z {
                    <$Vec3>::X
                } else if abs_v.y <= abs_v.z {
                    <$Vec3>::Y
                } else {
                    <$Vec3>::Z
                };
                v.cross(other).normalize()
            }

            /// Rebuilds the matrix this SVD is the decomposition of.
            ///
            /// Returns `U * S * V^T`.
            #[inline]
            pub fn recompose(&self) -> $Mat3 {
                let u_s = <$Mat3>::from_cols(
                    self.u.col(0) * self.s.x,
                    self.u.col(1) * self.s.y,
                    self.u.col(2) * self.s.z,
                );
                u_s * self.vt
            }
        }
    };
}

impl_svd3!(Svd3, glam::Mat3, glam::Vec3, SymmetricEigen3, f32);
impl_svd3!(Svd3A, glam::Mat3A, glam::Vec3A, SymmetricEigen3A, f32);
#[cfg(feature = "f64")]
impl_svd3!(DSvd3, glam::DMat3, glam::DVec3, DSymmetricEigen3, f64);

// f32 <-> f64 conversions
#[cfg(feature = "f64")]
impl From<Svd3> for DSvd3 {
    #[inline]
    fn from(svd: Svd3) -> Self {
        Self {
            u: svd.u.as_dmat3(),
            s: svd.s.as_dvec3(),
            vt: svd.vt.as_dmat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<DSvd3> for Svd3 {
    #[inline]
    fn from(svd: DSvd3) -> Self {
        Self {
            u: svd.u.as_mat3(),
            s: svd.s.as_vec3(),
            vt: svd.vt.as_mat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<Svd3A> for DSvd3 {
    #[inline]
    fn from(svd: Svd3A) -> Self {
        Self {
            u: svd.u.as_dmat3(),
            s: svd.s.as_dvec3(),
            vt: svd.vt.as_dmat3(),
        }
    }
}

#[cfg(feature = "f64")]
impl From<DSvd3> for Svd3A {
    #[inline]
    fn from(svd: DSvd3) -> Self {
        Self {
            u: svd.u.as_mat3().into(),
            s: svd.s.as_vec3a(),
            vt: svd.vt.as_mat3().into(),
        }
    }
}

// Svd3 <-> Svd3A conversions
impl From<Svd3> for Svd3A {
    #[inline]
    fn from(svd: Svd3) -> Self {
        Self {
            u: glam::Mat3A::from(svd.u),
            s: svd.s.into(),
            vt: glam::Mat3A::from(svd.vt),
        }
    }
}

impl From<Svd3A> for Svd3 {
    #[inline]
    fn from(svd: Svd3A) -> Self {
        Self {
            u: glam::Mat3::from(svd.u),
            s: svd.s.into(),
            vt: glam::Mat3::from(svd.vt),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn svd_3x3_identity() {
        let mat = glam::Mat3::IDENTITY;
        let svd = Svd3::from_matrix(mat);

        assert_relative_eq!(svd.s, glam::Vec3::new(1.0, 1.0, 1.0), epsilon = 1e-6);
        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-6);
    }

    #[test]
    fn svd_3x3_diagonal() {
        let mat = glam::Mat3::from_diagonal(glam::Vec3::new(4.0, 3.0, 2.0));
        let svd = Svd3::from_matrix(mat);

        assert_relative_eq!(svd.s, glam::Vec3::new(4.0, 3.0, 2.0), epsilon = 1e-6);
        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-6);
    }

    #[test]
    fn svd_3x3_general_and_ill_conditioned() {
        let mat =
            glam::Mat3::from_cols_array_2d(&[[1.0, 4.0, 7.0], [2.0, 5.0, 9.0], [3.0, 6.0, 10.0]]);
        let svd = Svd3::from_matrix(mat);

        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-5);
        assert!(svd.s.x >= svd.s.y);
        assert!(svd.s.y >= svd.s.z);
        assert_relative_eq!(
            svd.u * svd.u.transpose(),
            glam::Mat3::IDENTITY,
            epsilon = 1e-5
        );
        assert_relative_eq!(
            svd.vt * svd.vt.transpose(),
            glam::Mat3::IDENTITY,
            epsilon = 1e-5
        );

        // Ill-conditioned matrix where A^T * A loses s_2^2 = 1e-10 beneath 1.0 in f32!
        let r1 = glam::Mat3::from_rotation_x(0.7) * glam::Mat3::from_rotation_y(-0.4);
        let r2 = glam::Mat3::from_rotation_z(1.1);
        let ill = r1 * glam::Mat3::from_diagonal(glam::Vec3::new(1.0, 0.5, 1.0e-5)) * r2;
        let svd_ill = Svd3::from_matrix(ill);
        assert_relative_eq!(svd_ill.s.x, 1.0, epsilon = 1e-5);
        assert_relative_eq!(svd_ill.s.y, 0.5, epsilon = 1e-5);
        assert_relative_eq!(svd_ill.s.z, 1.0e-5, epsilon = 1e-7);
        assert_relative_eq!(svd_ill.recompose(), ill, epsilon = 1e-5);

        // Svd3A SIMD-aligned check
        let svd_a = Svd3A::from_matrix(glam::Mat3A::from(mat));
        assert_relative_eq!(glam::Mat3::from(svd_a.recompose()), mat, epsilon = 1e-5);
    }

    #[test]
    fn svd_3x3_rotation() {
        let mat = glam::Mat3::from_rotation_x(0.5) * glam::Mat3::from_rotation_y(0.3);
        let svd = Svd3::from_matrix(mat);

        assert_relative_eq!(svd.s, glam::Vec3::ONE, epsilon = 1e-5);
        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-5);
    }

    #[cfg(feature = "f64")]
    #[test]
    fn svd_3x3_f64_and_sweep() {
        let mat =
            glam::DMat3::from_cols_array_2d(&[[1.0, 4.0, 7.0], [2.0, 5.0, 9.0], [3.0, 6.0, 10.0]]);
        let svd = DSvd3::from_matrix(mat);
        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-13);

        let mut state: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let mut next = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for _ in 0..300 {
            let m = glam::DMat3::from_cols(
                glam::DVec3::new(next() * 10.0, next() * 10.0, next() * 10.0),
                glam::DVec3::new(next() * 10.0, next() * 10.0, next() * 10.0),
                glam::DVec3::new(next() * 10.0, next() * 10.0, next() * 10.0),
            );
            let s = DSvd3::from_matrix(m);
            assert!(s.s.x >= s.s.y && s.s.y >= s.s.z && s.s.z >= 0.0);
            assert_relative_eq!(
                s.u * s.u.transpose(),
                glam::DMat3::IDENTITY,
                epsilon = 1e-13
            );
            assert_relative_eq!(
                s.vt * s.vt.transpose(),
                glam::DMat3::IDENTITY,
                epsilon = 1e-13
            );
            assert_relative_eq!(s.recompose(), m, epsilon = 1e-12);
        }
    }

    #[test]
    fn svd_3x3_rank_deficient() {
        let mat =
            glam::Mat3::from_cols_array_2d(&[[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]]);
        let svd = Svd3::from_matrix(mat);

        assert_relative_eq!(svd.recompose(), mat, epsilon = 1e-5);
        assert!(svd.s.z < 1e-5);
    }

    #[test]
    fn svd_3x3_small_and_oblate_scales() {
        let rot = glam::Mat3::from_rotation_x(0.6) * glam::Mat3::from_rotation_z(-0.4);
        let m_unit =
            rot * glam::Mat3::from_diagonal(glam::Vec3::new(2.0, 2.0, 7.0)) * rot.transpose();
        for scale in [1.0e-40_f32, f32::MIN_POSITIVE, 1.0e-15, 1.0, 1.0e20, 1.0e30] {
            let mat = glam::Mat3::from_cols(
                m_unit.x_axis * scale,
                m_unit.y_axis * scale,
                m_unit.z_axis * scale,
            );
            let svd = Svd3::from_matrix(mat);
            assert!(svd.s.is_finite(), "scale={scale}");
            let mat_n =
                glam::Mat3::from_cols(mat.x_axis / scale, mat.y_axis / scale, mat.z_axis / scale);
            let rec_n = glam::Mat3::from_cols(
                svd.u.col(0) * (svd.s.x / scale),
                svd.u.col(1) * (svd.s.y / scale),
                svd.u.col(2) * (svd.s.z / scale),
            ) * svd.vt;
            assert_relative_eq!(rec_n, mat_n, epsilon = 1e-5);
        }
    }

    #[test]
    fn svd_3x3_reflected_rank1_zero_and_sweep() {
        let zero = Svd3::from_matrix(glam::Mat3::ZERO);
        assert_eq!(zero.s, glam::Vec3::ZERO);

        let rank1 = glam::Mat3::from_cols(
            glam::Vec3::new(3.0, 0.0, 0.0),
            glam::Vec3::new(6.0, 0.0, 0.0),
            glam::Vec3::new(-6.0, 0.0, 0.0),
        );
        let sr1 = Svd3::from_matrix(rank1);
        assert_relative_eq!(sr1.s, glam::Vec3::new(9.0, 0.0, 0.0), epsilon = 1e-5);
        assert_relative_eq!(sr1.recompose(), rank1, epsilon = 1e-5);
        assert_relative_eq!(
            sr1.u * sr1.u.transpose(),
            glam::Mat3::IDENTITY,
            epsilon = 1e-5
        );
        assert_relative_eq!(
            sr1.vt * sr1.vt.transpose(),
            glam::Mat3::IDENTITY,
            epsilon = 1e-5
        );

        let refl = glam::Mat3::from_diagonal(glam::Vec3::new(-4.0, 3.0, 2.0));
        let sr = Svd3::from_matrix(refl);
        assert_relative_eq!(sr.s, glam::Vec3::new(4.0, 3.0, 2.0), epsilon = 1e-5);
        assert_relative_eq!(sr.recompose(), refl, epsilon = 1e-5);

        let mut state: u64 = 0x243F_6A88_85A3_08D3;
        let mut next = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for _ in 0..500 {
            let m = glam::Mat3::from_cols(
                glam::Vec3::new(next(), next(), next()),
                glam::Vec3::new(next(), next(), next()),
                glam::Vec3::new(next(), next(), next()),
            );
            let svd = Svd3::from_matrix(m);
            assert!(svd.s.x >= svd.s.y && svd.s.y >= svd.s.z && svd.s.z >= 0.0);
            assert_relative_eq!(
                svd.u * svd.u.transpose(),
                glam::Mat3::IDENTITY,
                epsilon = 1e-5
            );
            assert_relative_eq!(
                svd.vt * svd.vt.transpose(),
                glam::Mat3::IDENTITY,
                epsilon = 1e-5
            );
            assert_relative_eq!(svd.recompose(), m, epsilon = 1e-5);
        }
    }
}
