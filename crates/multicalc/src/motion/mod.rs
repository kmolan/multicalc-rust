//! Motion: waypoint paths, planned trajectories, and the geometric queries a path-following
//! controller consumes.
//!
//! - [`PolylinePath`] — a dimension-generic, stack-allocated waypoint path (fixed capacity, runtime
//!   length) with total arc-length, closest-point, and lookahead-point queries (SI units).
//! - [`MinimumSnapPlanner`] — the smoothest path through a set of waypoints, as a polynomial per
//!   segment. Planning is a one-off cost, not per-tick work.
//! - [`durations_from_average_speed`] — a first guess at how long each segment should take.
//! - [`MotionProfilePlanner`] — time-optimal point-to-point moves within velocity, acceleration and
//!   jerk limits, as a [`MotionProfile`] a control loop can evaluate at any time.
//! - [`SynchronizedProfile`] — several of those time-scaled to a common finish time.
//!
//! A planned trajectory comes back as a [`PiecewisePolynomial`], which
//! gives position and as many derivatives as asked for at any time along it. That type belongs to
//! the polynomial module, so its calls report a
//! [`PolynomialError`](crate::error::PolynomialError) rather than a
//! [`MotionError`](crate::error::MotionError), and it calls a segment's length a span where this
//! module calls it a duration.

mod minimum_snap;
mod motion_profile;
mod polyline_path;

pub use crate::polynomial::PiecewisePolynomial;
pub use minimum_snap::{
    BoundaryDerivatives, MinimumSnapPlanner, check_trajectory_limits, durations_from_average_speed,
};
pub use motion_profile::{
    MotionProfile, MotionProfilePlanner, PROFILE_PHASE_COUNT, ProfileLimits, ProfileState,
    ProfileStrategy, SynchronizedProfile, SynchronizedState,
};
pub use polyline_path::{EndOfPath, PathProjection, PolylinePath};
