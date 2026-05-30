/**
 * @file test_3d_side_inlet_cylindrical_pipe.cpp
 * @brief Simple 3D cylindrical pipe with distributed annular supply and rear local circular outlet.
 *
 * Geometry and numerical treatment:
 *   - no STL
 *   - main fluid region is a circular cylinder along x direction
 *   - front end is closed by wall
 *   - rear end is partially open; only a local circular aperture is open
 *   - the former lower local side inlet is disabled as the main supply source
 *   - a coaxial annular acceleration layer drives particles radially toward the cylinder axis
 *   - outlet particles are recycled into a full-circumference outer annular supply layer
 *   - escaped particles outside the legal fluid domain are deleted into buffer
 */

#include "sphinxsys.h"
#include <cmath>
#include <limits>
using namespace SPH;

//----------------------------------------------------------------------
// Basic geometry.
//----------------------------------------------------------------------

Real L = 6.0;                         // main cylindrical pipe length, x direction
Real pipe_radius = 1.0;               // internal cylinder radius in y-z plane
Real pipe_diameter = 2.0 * pipe_radius;
Real particle_spacing_ref = 0.1;      // coarse resolution for test
Real BW = 2.0 * particle_spacing_ref; // wall thickness
Real DL_sponge = 4.0 * particle_spacing_ref;

// The previous lower local inlet is kept in the source only as an optional
// geometry switch.  It is disabled for the annular-supply case because a
// localized inlet over-feeds the nearby circumferential acceleration layer.
bool use_local_side_inlet = false;

// Side inlet. The inlet is located on the lower cylindrical side wall and
// drives particles in +y direction.
Real inlet_center_x = 0.35 * L;
Real inlet_length_x = 1.0;
Real inlet_width_z = 1.0;
Real inlet_penetration = 2.0 * particle_spacing_ref;

// For a cylindrical wall, a rectangular inlet must penetrate beyond the local
// circular surface at z = +/- inlet_width_z / 2. Otherwise only the central
// part of the opening overlaps with the cylinder.
Real inlet_edge_z = 0.5 * inlet_width_z;
Real inlet_edge_radicand = pipe_radius * pipe_radius - inlet_edge_z * inlet_edge_z;
Real inlet_surface_y_at_edge = -sqrt(SMAX(Real(0.0), inlet_edge_radicand));
Real inlet_outer_y = -pipe_radius - DL_sponge;
Real inlet_inner_y = inlet_surface_y_at_edge + inlet_penetration;

//----------------------------------------------------------------------
// Partial rear outlet.
//----------------------------------------------------------------------
// The rear end x = L is no longer a fully open circular outlet. Only the
// following circular aperture on the end face is open; the remaining rear
// annular area is rebuilt as a solid wall. Keep outlet_radius < pipe_radius.
Real outlet_center_y = 0.0;
Real outlet_center_z = 0.0;
Real outlet_radius = 0.5;
Real outlet_cap_thickness = BW;

bool InsideOutletOpeningOnRearFace(const Vecd &p, Real tolerance)
{
    Real dy = p[1] - outlet_center_y;
    Real dz = p[2] - outlet_center_z;
    Real guarded_outlet_radius = outlet_radius + tolerance;

    return dy * dy + dz * dz <= guarded_outlet_radius * guarded_outlet_radius &&
           p[1] * p[1] + p[2] * p[2] <=
               (pipe_radius + tolerance) * (pipe_radius + tolerance);
}

//----------------------------------------------------------------------
// Internal annular radial acceleration layer.
//----------------------------------------------------------------------
// The acceleration zone is a coaxial cylindrical annulus in the main pipe.
// Its inner radius is the same as the local circular outlet radius.  Only a
// prescribed finite number of particle layers outside this inner radius are
// accelerated; the remaining outer part of the cylinder is ordinary fluid and
// is not forced.
//
// IMPORTANT: do not set radial_accel_layers so large that
// radial_accel_outer_radius reaches pipe_radius, otherwise the annulus will
// again cover all fluid outside the outlet-radius core.
Real radial_accel_x_min = 0.0;
Real radial_accel_x_max = L;
Real radial_accel_inner_radius = outlet_radius;
Real radial_accel_layers = 2.0;
Real radial_accel_thickness = radial_accel_layers * particle_spacing_ref;
Real radial_accel_outer_radius =
    radial_accel_inner_radius + radial_accel_thickness;
Real radial_accel_target_speed = 1.0;
Real radial_accel_ramp_time = 0.2;

//----------------------------------------------------------------------
// Full-circumference annular supply layer.
//----------------------------------------------------------------------
// The annular acceleration layer is still finite in radial thickness:
//     radial_accel_inner_radius <= r <= radial_accel_outer_radius.
// Outside it, a non-forced annular supply layer is kept as ordinary fluid:
//     annular_supply_inner_radius <= r <= annular_supply_outer_radius.
// Particles leaving the rear local circular outlet are recycled into this
// supply layer with uniformly distributed x-theta coordinates.  This removes
// the previous local lower-inlet over-feeding effect and makes the supply
// circumferentially distributed.
Real radial_accel_length_x = radial_accel_x_max - radial_accel_x_min;
Real radial_accel_flow_area =
    2.0 * Pi * radial_accel_inner_radius * radial_accel_length_x;
Real matched_volume_flow_rate = radial_accel_target_speed * radial_accel_flow_area;

Real annular_supply_inner_radius = radial_accel_outer_radius + 0.5 * particle_spacing_ref;
Real annular_supply_outer_radius = pipe_radius - 0.5 * particle_spacing_ref;
Real annular_supply_x_min = radial_accel_x_min + particle_spacing_ref;
Real annular_supply_x_max = radial_accel_x_max - particle_spacing_ref;

// The disabled local side inlet keeps these values only to avoid changing the
// optional legacy inflow class below. They are not used when
// use_local_side_inlet = false.
Real side_inlet_flow_area = inlet_length_x * inlet_width_z;
Real side_inlet_target_speed = 0.0;
Real side_inlet_ramp_time = radial_accel_ramp_time;

//----------------------------------------------------------------------
// Escaped-particle deletion control.
//----------------------------------------------------------------------
// A small tolerance avoids deleting particles only because of normal near-wall
// fluctuation. Particles are deleted only when they are outside both legal
// fluid regions: the main cylindrical chamber and the side inlet box.
Real escaped_particle_tolerance = 0.35 * particle_spacing_ref;

//----------------------------------------------------------------------
// Fluid properties.
//----------------------------------------------------------------------

Real rho0_f = 1.0;

// Characteristic velocity for time-step and viscosity estimates.
// The only imposed source speed in this annular-supply version is the internal
// radial forcing velocity; outlet particles are recycled into the outer supply
// layer without a prescribed inflow jet.
Real U_f = radial_accel_target_speed;
Real matched_mass_flow_rate = rho0_f * matched_volume_flow_rate;

// Do not set c_f = 10 * U_f when U_f is too small.
// Otherwise acoustic time step may become too large and skip output intervals.
Real c_f = 10.0 * SMAX(Real(1.0), U_f);

Real Re = 100.0;
Real mu_f = rho0_f * U_f * pipe_diameter / Re;

//----------------------------------------------------------------------
// Helper function for box halfsize and translation.
//----------------------------------------------------------------------

Vecd boxHalfSize(Real xmin, Real xmax, Real ymin, Real ymax, Real zmin, Real zmax)
{
    return Vecd(0.5 * (xmax - xmin), 0.5 * (ymax - ymin), 0.5 * (zmax - zmin));
}

Vecd boxTranslation(Real xmin, Real xmax, Real ymin, Real ymax, Real zmin, Real zmax)
{
    return Vecd(0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax));
}

Vecd cylinderTranslation(Real xmin, Real xmax)
{
    return Vecd(0.5 * (xmin + xmax), 0.0, 0.0);
}

Real cylinderHalfLength(Real xmin, Real xmax)
{
    return 0.5 * (xmax - xmin);
}

bool InsideSideInletBox(const Vecd &p, Real tolerance)
{
    Real ix0 = inlet_center_x - 0.5 * inlet_length_x;
    Real ix1 = inlet_center_x + 0.5 * inlet_length_x;
    Real iy0 = inlet_outer_y;
    Real iy1 = inlet_inner_y;
    Real iz0 = -0.5 * inlet_width_z;
    Real iz1 = 0.5 * inlet_width_z;

    return p[0] >= ix0 - tolerance && p[0] <= ix1 + tolerance &&
           p[1] >= iy0 - tolerance && p[1] <= iy1 + tolerance &&
           p[2] >= iz0 - tolerance && p[2] <= iz1 + tolerance;
}

bool InsideMainCylinder(const Vecd &p, Real tolerance)
{
    Real y = p[1];
    Real z = p[2];
    Real r2 = y * y + z * z;
    Real guarded_radius = pipe_radius + tolerance;

    return p[0] >= -tolerance && p[0] <= L + tolerance &&
           r2 <= guarded_radius * guarded_radius;
}

bool InsideLegalFluidDomain(const Vecd &p, Real tolerance)
{
    return InsideMainCylinder(p, tolerance) ||
           (use_local_side_inlet && InsideSideInletBox(p, tolerance));
}

bool InsideRadialAccelerationAnnulus(const Vecd &p, Real tolerance)
{
    Real y = p[1];
    Real z = p[2];
    Real r = sqrt(y * y + z * z);

    return p[0] >= radial_accel_x_min - tolerance &&
           p[0] <= radial_accel_x_max + tolerance &&
           r >= radial_accel_inner_radius - tolerance &&
           r <= radial_accel_outer_radius + tolerance;
}

//----------------------------------------------------------------------
// Fluid shape.
//----------------------------------------------------------------------

class WaterBlock : public ComplexShape
{
  public:
    explicit WaterBlock(const std::string &shape_name) : ComplexShape(shape_name)
    {
        // Main cylindrical fluid chamber:
        // x: [0, L], radius: pipe_radius in y-z plane.
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(0.0, L)),
            pipe_radius,
            cylinderHalfLength(0.0, L));

        // Optional legacy lower side inlet sponge fluid. Disabled in this
        // annular-supply version.
        if (use_local_side_inlet)
        {
            add<GeometricShapeBox>(
                Transform(boxTranslation(
                    inlet_center_x - 0.5 * inlet_length_x,
                    inlet_center_x + 0.5 * inlet_length_x,
                    inlet_outer_y,
                    inlet_inner_y,
                    -0.5 * inlet_width_z,
                    0.5 * inlet_width_z)),
                boxHalfSize(
                    inlet_center_x - 0.5 * inlet_length_x,
                    inlet_center_x + 0.5 * inlet_length_x,
                    inlet_outer_y,
                    inlet_inner_y,
                    -0.5 * inlet_width_z,
                    0.5 * inlet_width_z));
        }
    }
};

//----------------------------------------------------------------------
// Wall shape.
//----------------------------------------------------------------------

class WallBoundary : public ComplexShape
{
  public:
    explicit WallBoundary(const std::string &shape_name) : ComplexShape(shape_name)
    {
        // Outer main cylindrical wall.
        // x range starts from -BW, so the front end x = 0 is closed.
        // x range ends at L; the rear end will be partially closed by a local outlet cap.
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(-BW, L)),
            pipe_radius + BW,
            cylinderHalfLength(-BW, L));

        // Optional outer wall of the legacy side inlet channel.
        if (use_local_side_inlet)
        {
            add<GeometricShapeBox>(
                Transform(boxTranslation(
                    inlet_center_x - 0.5 * inlet_length_x - BW,
                    inlet_center_x + 0.5 * inlet_length_x + BW,
                    inlet_outer_y - BW,
                    inlet_inner_y,
                    -0.5 * inlet_width_z - BW,
                    0.5 * inlet_width_z + BW)),
                boxHalfSize(
                    inlet_center_x - 0.5 * inlet_length_x - BW,
                    inlet_center_x + 0.5 * inlet_length_x + BW,
                    inlet_outer_y - BW,
                    inlet_inner_y,
                    -0.5 * inlet_width_z - BW,
                    0.5 * inlet_width_z + BW));
        }

        // Remove main cylindrical fluid passage.
        // Stop the inner cut at x = L.  Therefore the rear end can be rebuilt as
        // a wall cap with only a local aperture, instead of a fully open circular end.
        subtract<GeometricShapeCylinder>(
            Transform(cylinderTranslation(0.0, L)),
            pipe_radius,
            cylinderHalfLength(0.0, L));

        // Add a rear end cap.  Only the
        // circular aperture defined below will be removed from this cap.
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(L, L + outlet_cap_thickness)),
            pipe_radius + BW,
            cylinderHalfLength(L, L + outlet_cap_thickness));

        // Cut the local circular outlet aperture through the rear cap.
        subtract<GeometricShapeCylinder>(
            Transform(Vecd(0.5 * (L - 0.25 * BW + L + outlet_cap_thickness + 0.25 * BW),
                           outlet_center_y,
                           outlet_center_z)),
            outlet_radius,
            cylinderHalfLength(
                L - 0.25 * BW,
                L + outlet_cap_thickness + 0.25 * BW));

        // Optional legacy side inlet passage. Disabled for the present
        // circumferential annular-supply model.
        if (use_local_side_inlet)
        {
            subtract<GeometricShapeBox>(
                Transform(boxTranslation(
                    inlet_center_x - 0.5 * inlet_length_x,
                    inlet_center_x + 0.5 * inlet_length_x,
                    inlet_outer_y,
                    inlet_inner_y + BW,
                    -0.5 * inlet_width_z,
                    0.5 * inlet_width_z)),
                boxHalfSize(
                    inlet_center_x - 0.5 * inlet_length_x,
                    inlet_center_x + 0.5 * inlet_length_x,
                    inlet_outer_y,
                    inlet_inner_y + BW,
                    -0.5 * inlet_width_z,
                    0.5 * inlet_width_z));
        }
    }
};


//----------------------------------------------------------------------
// Analytic wall normal for the cylindrical pipe plus rectangular side inlet.
// This avoids expensive normal calculation on a complex Boolean shape.
// The normal direction is defined from wall particles toward the fluid domain.
//----------------------------------------------------------------------

class CylindricalPipeWallNormalDirection : public LocalDynamics
{
  public:
    explicit CylindricalPipeWallNormalDirection(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          n_(particles_->registerStateVariableData<Vecd>("NormalDirection")),
          n0_(particles_->registerStateVariableDataFrom<Vecd>("InitialNormalDirection", "NormalDirection")),
          phi_(particles_->registerStateVariableData<Real>("SignedDistance")),
          phi0_(particles_->registerStateVariableData<Real>("InitialSignedDistance")) {}

    void update(size_t index_i, Real dt = 0.0)
    {
        Vecd p = pos_[index_i];

        Real x = p[0];
        Real y = p[1];
        Real z = p[2];
        Real r = sqrt(y * y + z * z);

        Real best_distance = std::numeric_limits<Real>::max();
        Vecd best_normal = ZeroData<Vecd>::value;

        auto tryCandidate = [&](Real distance, const Vecd &candidate_normal) {
            if (distance < best_distance)
            {
                best_distance = distance;
                best_normal = candidate_normal;
            }
        };

        // Main cylindrical passage: inner wall normal points radially inward.
        if (x >= -BW - particle_spacing_ref && x <= L + BW + particle_spacing_ref &&
            r > TinyReal && r >= pipe_radius - 0.75 * particle_spacing_ref)
        {
            tryCandidate(fabs(r - pipe_radius), Vecd(0.0, -y / r, -z / r));
        }

        // Closed front cap: fluid is located in +x direction.
        if (x <= 0.75 * BW && r <= pipe_radius + 0.75 * BW)
        {
            tryCandidate(fabs(x), Vecd(1.0, 0.0, 0.0));
        }

        // Partially closed rear cap: outside the circular aperture, the fluid side
        // is located in -x direction.
        Real outlet_dy = y - outlet_center_y;
        Real outlet_dz = z - outlet_center_z;
        Real outlet_r = sqrt(outlet_dy * outlet_dy + outlet_dz * outlet_dz);

        bool near_rear_cap_x = x >= L - particle_spacing_ref &&
                               x <= L + outlet_cap_thickness + particle_spacing_ref;
        bool inside_rear_cap_radius = r <= pipe_radius + BW + 0.75 * particle_spacing_ref;
        bool inside_outlet_yz = outlet_r <= outlet_radius + 0.5 * particle_spacing_ref;

        if (near_rear_cap_x && inside_rear_cap_radius && !inside_outlet_yz)
        {
            tryCandidate(fabs(x - L), Vecd(-1.0, 0.0, 0.0));
        }

        // Inner cylindrical side wall of the circular outlet aperture. The
        // open passage is located toward the outlet centerline in the y-z plane.
        if (near_rear_cap_x &&
            outlet_r > TinyReal &&
            fabs(outlet_r - outlet_radius) <= BW + particle_spacing_ref)
        {
            tryCandidate(fabs(outlet_r - outlet_radius),
                         Vecd(0.0, -outlet_dy / outlet_r, -outlet_dz / outlet_r));
        }

        // Side rectangular inlet channel. Its fluid passage is treated as a box.
        Real ix0 = inlet_center_x - 0.5 * inlet_length_x;
        Real ix1 = inlet_center_x + 0.5 * inlet_length_x;
        Real iy0 = inlet_outer_y;
        Real iy1 = inlet_inner_y;
        Real iz0 = -0.5 * inlet_width_z;
        Real iz1 = 0.5 * inlet_width_z;

        bool near_inlet_x = (x >= ix0 - BW - particle_spacing_ref && x <= ix1 + BW + particle_spacing_ref);
        bool near_inlet_y = (y >= iy0 - BW - particle_spacing_ref && y <= iy1 + BW + particle_spacing_ref);
        bool near_inlet_z = (z >= iz0 - BW - particle_spacing_ref && z <= iz1 + BW + particle_spacing_ref);

        if (use_local_side_inlet && near_inlet_x && near_inlet_y && near_inlet_z)
        {
            // Left/right inlet side walls.
            if (y >= iy0 - particle_spacing_ref && y <= iy1 + particle_spacing_ref &&
                z >= iz0 - particle_spacing_ref && z <= iz1 + particle_spacing_ref)
            {
                tryCandidate(fabs(x - ix0), Vecd(1.0, 0.0, 0.0));
                tryCandidate(fabs(x - ix1), Vecd(-1.0, 0.0, 0.0));
            }

            // Lower inlet cap; the injection layer is just above it, so the fluid side is +y.
            if (x >= ix0 - particle_spacing_ref && x <= ix1 + particle_spacing_ref &&
                z >= iz0 - particle_spacing_ref && z <= iz1 + particle_spacing_ref)
            {
                tryCandidate(fabs(y - iy0), Vecd(0.0, 1.0, 0.0));
            }

            // Inlet spanwise side walls.
            if (x >= ix0 - particle_spacing_ref && x <= ix1 + particle_spacing_ref &&
                y >= iy0 - particle_spacing_ref && y <= iy1 + particle_spacing_ref)
            {
                tryCandidate(fabs(z - iz0), Vecd(0.0, 0.0, 1.0));
                tryCandidate(fabs(z - iz1), Vecd(0.0, 0.0, -1.0));
            }
        }

        // Fallback for particles around Boolean intersection edges.
        if (best_normal.norm() < TinyReal)
        {
            if (x < 0.5 * BW && r < pipe_radius + BW)
            {
                best_normal = Vecd(1.0, 0.0, 0.0);
                best_distance = fabs(x);
            }
            else if (x > L - 0.5 * BW && r < pipe_radius + BW &&
                     !InsideOutletOpeningOnRearFace(p, particle_spacing_ref))
            {
                best_normal = Vecd(-1.0, 0.0, 0.0);
                best_distance = fabs(x - L);
            }
            else if (r > TinyReal)
            {
                best_normal = Vecd(0.0, -y / r, -z / r);
                best_distance = fabs(r - pipe_radius);
            }
            else
            {
                best_normal = Vecd(1.0, 0.0, 0.0);
                best_distance = 0.0;
            }
        }

        // Ensure unit normal.
        best_normal = best_normal / (best_normal.norm() + TinyReal);

        n_[index_i] = best_normal;
        n0_[index_i] = best_normal;
        phi_[index_i] = best_distance;
        phi0_[index_i] = best_distance;
    }

  protected:
    Vecd *pos_, *n_, *n0_;
    Real *phi_, *phi0_;
};

//----------------------------------------------------------------------
// Side-wall inflow velocity.
//----------------------------------------------------------------------

struct SideInflowVelocity
{
    Real u_ref_;
    Real t_ref_;

    template <class BoundaryConditionType>
    SideInflowVelocity(BoundaryConditionType &boundary_condition)
        : u_ref_(side_inlet_target_speed), t_ref_(side_inlet_ramp_time) {}

    Vecd operator()(Vecd &position, Vecd &velocity, Real current_time)
    {
        Vecd target_velocity = velocity;

        Real u_ave = current_time < t_ref_
                         ? 0.5 * u_ref_ * (1.0 - cos(Pi * current_time / t_ref_))
                         : u_ref_;

        // Side inlet direction: +y.
        target_velocity[0] = 0.0;
        target_velocity[1] = u_ave;
        target_velocity[2] = 0.0;

        return target_velocity;
    }
};

//----------------------------------------------------------------------
// Internal annular radial acceleration velocity.
//----------------------------------------------------------------------
// This condition is applied only to the particles inside the coaxial annular
// layer.  It overwrites the local velocity with a radially inward velocity,
// pointing from the acceleration layer toward the cylinder axis.
class AnnularRadialAccelerationVelocity : public LocalDynamics
{
  public:
    explicit AnnularRadialAccelerationVelocity(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          vel_(particles_->getVariableDataByName<Vecd>("Velocity")) {}

    void exec(Real current_time)
    {
        Real u_ave = current_time < radial_accel_ramp_time
                         ? 0.5 * radial_accel_target_speed *
                               (1.0 - cos(Pi * current_time / radial_accel_ramp_time))
                         : radial_accel_target_speed;

        for (size_t index_i = 0; index_i < particles_->TotalRealParticles(); index_i++)
        {
            Vecd p = pos_[index_i];
            if (!InsideRadialAccelerationAnnulus(p, 0.0))
            {
                continue;
            }

            Real y = p[1];
            Real z = p[2];
            Real r = sqrt(y * y + z * z);
            if (r <= TinyReal)
            {
                continue;
            }

            // Radially inward direction toward the cylinder axis.
            vel_[index_i][0] = 0.0;
            vel_[index_i][1] = -u_ave * y / r;
            vel_[index_i][2] = -u_ave * z / r;
        }
    }

  protected:
    Vecd *pos_, *vel_;
};

//----------------------------------------------------------------------
// Delete escaped fluid particles.
//----------------------------------------------------------------------
// This dynamics is deliberately written with an explicit while loop instead of
// a normal per-particle SimpleDynamics update.  switchToBufferParticle(index)
// swaps the deleted particle with the current last real particle; therefore
// index_i must not be advanced immediately after deletion, otherwise the
// swapped-in particle at the same index may be skipped.
class EscapedParticleDeletion : public LocalDynamics
{
  public:
    explicit EscapedParticleDeletion(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          number_of_deleted_particles_(0) {}

    void exec(Real dt = 0.0)
    {
        number_of_deleted_particles_ = 0;

        size_t index_i = 0;
        while (index_i < particles_->TotalRealParticles())
        {
            if (!InsideLegalFluidDomain(pos_[index_i], escaped_particle_tolerance))
            {
                particles_->switchToBufferParticle(index_i);
                number_of_deleted_particles_++;
            }
            else
            {
                index_i++;
            }
        }
    }

    size_t NumberOfDeletedParticles() const
    {
        return number_of_deleted_particles_;
    }

    size_t TotalRealParticles()
    {
        return particles_->TotalRealParticles();
    }

  protected:
    Vecd *pos_;
    size_t number_of_deleted_particles_;
};

//----------------------------------------------------------------------
// Circular rear outlet recycling into annular supply layer.
//----------------------------------------------------------------------
// Particles entering the local circular outlet are not simply removed.  They
// are redistributed into the non-forced outer annular supply layer.  The
// redistribution uses a deterministic low-discrepancy x-theta sequence to avoid
// concentrating particles near one circumferential location.  This is the key
// change that replaces the previous local lower inlet by a full-circumference
// supply.
class CircularOutletParticleRecycleToAnnularSupply : public LocalDynamics
{
  public:
    explicit CircularOutletParticleRecycleToAnnularSupply(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          vel_(particles_->getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_->getVariableDataByName<Real>("Density")),
          p_(particles_->getVariableDataByName<Real>("Pressure")),
          number_of_recycled_particles_(0),
          recycle_counter_(0) {}

    void exec(Real dt = 0.0)
    {
        number_of_recycled_particles_ = 0;

        for (size_t index_i = 0; index_i < particles_->TotalRealParticles(); index_i++)
        {
            Vecd p = pos_[index_i];
            Real dy = p[1] - outlet_center_y;
            Real dz = p[2] - outlet_center_z;
            Real outlet_r2 = dy * dy + dz * dz;
            Real recycling_radius = outlet_radius + 0.25 * particle_spacing_ref;

            bool inside_circular_outlet =
                outlet_r2 <= recycling_radius * recycling_radius;
            bool at_rear_recycling_layer =
                p[0] >= L - 0.5 * particle_spacing_ref &&
                p[0] <= L + outlet_cap_thickness + particle_spacing_ref;

            if (inside_circular_outlet && at_rear_recycling_layer)
            {
                recycleParticle(index_i);
                number_of_recycled_particles_++;
            }
        }
    }

    size_t NumberOfRecycledParticles() const
    {
        return number_of_recycled_particles_;
    }

  protected:
    void recycleParticle(size_t index_i)
    {
        // Two irrational increments are used for x and theta so that successive
        // recycled particles do not repeatedly fall into the same azimuthal or
        // axial location.  This is deterministic and does not require a random
        // number generator.
        size_t k = recycle_counter_++;
        Real fx = fmod(Real(k) * Real(0.7548776662466927), Real(1.0));
        Real ft = fmod(Real(k) * Real(0.6180339887498948), Real(1.0));

        Real x_span = annular_supply_x_max - annular_supply_x_min;
        Real x = annular_supply_x_min + fx * x_span;

        Real radial_span = annular_supply_outer_radius - annular_supply_inner_radius;
        Real radius = Real(0.5) * (annular_supply_inner_radius + annular_supply_outer_radius);
        if (radial_span > particle_spacing_ref)
        {
            size_t number_of_radial_layers = size_t(floor(radial_span / particle_spacing_ref));
            if (number_of_radial_layers < size_t(1))
            {
                number_of_radial_layers = size_t(1);
            }
            size_t layer_id = k % number_of_radial_layers;
            radius = annular_supply_inner_radius +
                     (Real(layer_id) + Real(0.5)) * radial_span / Real(number_of_radial_layers);
        }

        Real theta = 2.0 * Pi * ft;
        Real y = radius * cos(theta);
        Real z = radius * sin(theta);

        pos_[index_i] = Vecd(x, y, z);

        // The supply layer itself is not an acceleration layer.  Recycled
        // particles are inserted with zero velocity and are then entrained into
        // the acceleration annulus by the local SPH pressure/viscous interaction.
        vel_[index_i] = ZeroData<Vecd>::value;
        rho_[index_i] = rho0_f;
        p_[index_i] = Real(0.0);
    }

    Vecd *pos_, *vel_;
    Real *rho_, *p_;
    size_t number_of_recycled_particles_;
    size_t recycle_counter_;
};

//----------------------------------------------------------------------
// Main program.
//----------------------------------------------------------------------

int main(int ac, char *av[])
{
    //----------------------------------------------------------------------
    // Build system.
    //----------------------------------------------------------------------

    BoundingBoxd system_domain_bounds(
        Vecd(-BW, -pipe_radius - BW, -pipe_radius - BW),
        Vecd(L + BW, pipe_radius + BW, pipe_radius + BW));

    SPHSystem sph_system(system_domain_bounds, particle_spacing_ref);
    sph_system.handleCommandlineOptions(ac, av);

    std::cout << "[INIT] SPHSystem created." << std::endl;

    if (radial_accel_inner_radius <= Real(0.0) ||
        radial_accel_inner_radius >= pipe_radius)
    {
        std::cerr << "[ERROR] radial_accel_inner_radius must be inside the main pipe. "
                  << "radial_accel_inner_radius = " << radial_accel_inner_radius
                  << ", pipe_radius = " << pipe_radius << std::endl;
        return 1;
    }

    if (radial_accel_outer_radius >= pipe_radius)
    {
        std::cerr << "[ERROR] radial_accel_outer_radius reaches or exceeds pipe_radius. "
                  << "This would make all fluid outside the outlet-radius core an acceleration region. "
                  << "Please reduce radial_accel_layers. radial_accel_outer_radius = "
                  << radial_accel_outer_radius << ", pipe_radius = " << pipe_radius
                  << std::endl;
        return 1;
    }

    if (annular_supply_inner_radius >= annular_supply_outer_radius)
    {
        std::cerr << "[ERROR] annular supply layer is too thin or inverted. "
                  << "annular_supply_inner_radius = " << annular_supply_inner_radius
                  << ", annular_supply_outer_radius = " << annular_supply_outer_radius
                  << ". Reduce radial_accel_layers or enlarge pipe_radius."
                  << std::endl;
        return 1;
    }

    //----------------------------------------------------------------------
    // Bodies, materials and particles.
    //----------------------------------------------------------------------

    FluidBody water_block(sph_system, makeShared<WaterBlock>("WaterBody"));
    water_block.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(rho0_f, c_f), mu_f);

    std::cout << "[INIT] Generating fluid particles..." << std::endl;
    water_block.generateParticles<BaseParticles, Lattice>();
    std::cout << "[INIT] Fluid particles generated." << std::endl;

    SolidBody wall_boundary(sph_system, makeShared<WallBoundary>("WallBoundary"));
    wall_boundary.defineMaterial<Solid>();

    std::cout << "[INIT] Generating wall particles..." << std::endl;
    wall_boundary.generateParticles<BaseParticles, Lattice>();
    std::cout << "[INIT] Wall particles generated." << std::endl;

    //----------------------------------------------------------------------
    // Relations.
    //----------------------------------------------------------------------

    InnerRelation water_block_inner(water_block);
    ContactRelation water_wall_contact(water_block, {&wall_boundary});
    ComplexRelation water_block_complex(water_block_inner, water_wall_contact);

    //----------------------------------------------------------------------
    // Dynamics.
    //----------------------------------------------------------------------

    SimpleDynamics<CylindricalPipeWallNormalDirection>
        wall_boundary_normal_direction(wall_boundary);

    InteractionWithUpdate<SpatialTemporalFreeSurfaceIndicationComplex>
        inlet_outlet_surface_particle_indicator(water_block_inner, water_wall_contact);

    Dynamics1Level<fluid_dynamics::Integration1stHalfWithWallRiemann>
        pressure_relaxation(water_block_inner, water_wall_contact);

    Dynamics1Level<fluid_dynamics::Integration2ndHalfWithWallNoRiemann>
        density_relaxation(water_block_inner, water_wall_contact);

    InteractionWithUpdate<fluid_dynamics::ViscousForceWithWall>
        viscous_force(water_block_inner, water_wall_contact);

    InteractionWithUpdate<fluid_dynamics::TransportVelocityCorrectionComplex<BulkParticles>>
        transport_velocity_correction(water_block_inner, water_wall_contact);

    InteractionWithUpdate<fluid_dynamics::DensitySummationFreeStreamComplex>
        update_density_by_summation(water_block_inner, water_wall_contact);

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep>
        get_fluid_advection_time_step_size(water_block, U_f);

    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(water_block);

    //----------------------------------------------------------------------
    // The previous local side inlet emitter is disabled.  Supply is now
    // provided by recycling outlet particles into the full annular reservoir.

    //----------------------------------------------------------------------
    // Internal annular radial acceleration layer.
    //----------------------------------------------------------------------

    AnnularRadialAccelerationVelocity radial_acceleration_condition(water_block);

    //----------------------------------------------------------------------
    // Rear circular outlet recycling.
    //----------------------------------------------------------------------

    CircularOutletParticleRecycleToAnnularSupply outlet_outflow_recycling(water_block);

    EscapedParticleDeletion escaped_particle_deletion(water_block);

    //----------------------------------------------------------------------
    // Output.
    //----------------------------------------------------------------------

    ParticleSorting particle_sorting(water_block);

    BodyStatesRecordingToVtp write_body_states(sph_system);
    write_body_states.addToWrite<Real>(water_block, "Pressure");
    write_body_states.addToWrite<int>(water_block, "Indicator");

    //----------------------------------------------------------------------
    // Initialization.
    //----------------------------------------------------------------------

    std::cout << "[INIT] initializeSystemCellLinkedLists..." << std::endl;
    sph_system.initializeSystemCellLinkedLists();

    std::cout << "[INIT] initializeSystemConfigurations..." << std::endl;
    sph_system.initializeSystemConfigurations();

    std::cout << "[INIT] analytic wall normal direction..." << std::endl;
    wall_boundary_normal_direction.exec();
    std::cout << "[INIT] analytic wall normal direction finished." << std::endl;

    std::cout << "[INIT] write initial body states..." << std::endl;
    write_body_states.writeToFile();

    //----------------------------------------------------------------------
    // Time stepping.
    //----------------------------------------------------------------------

    Real &physical_time = *sph_system.getSystemVariableDataByName<Real>("PhysicalTime");

    size_t number_of_iterations = 0;
    int screen_output_interval = 1;

    Real end_time = 30;
    Real output_interval = 0.5;
    Real dt = 0.0;

    std::cout << "=====================================================" << std::endl;
    std::cout << "3D cylindrical pipe with annular supply recycling" << std::endl;
    std::cout << "particle_spacing_ref = " << particle_spacing_ref << std::endl;
    std::cout << "L = " << L << ", pipe_radius = " << pipe_radius
              << ", pipe_diameter = " << pipe_diameter << std::endl;
    std::cout << "use_local_side_inlet = " << use_local_side_inlet << std::endl;
    std::cout << "radial_accel_flow_area = " << radial_accel_flow_area
              << ", radial_accel_target_speed = " << radial_accel_target_speed
              << std::endl;
    std::cout << "annular_supply_inner_radius = " << annular_supply_inner_radius
              << ", annular_supply_outer_radius = " << annular_supply_outer_radius
              << ", annular_supply_x_min = " << annular_supply_x_min
              << ", annular_supply_x_max = " << annular_supply_x_max
              << std::endl;
    std::cout << "matched_volume_flow_rate = " << matched_volume_flow_rate
              << ", matched_mass_flow_rate = " << matched_mass_flow_rate
              << std::endl;
    std::cout << "U_f = " << U_f << std::endl;
    std::cout << "partial circular outlet: center_y = " << outlet_center_y
              << ", center_z = " << outlet_center_z
              << ", radius = " << outlet_radius << std::endl;
    std::cout << "radial_accel_x_min = " << radial_accel_x_min
              << ", radial_accel_x_max = " << radial_accel_x_max
              << ", radial_accel_inner_radius = " << radial_accel_inner_radius
              << ", radial_accel_outer_radius = " << radial_accel_outer_radius
              << ", radial_accel_layers = " << radial_accel_layers
              << ", radial_accel_thickness = " << radial_accel_thickness
              << ", non_accel_outer_fluid_thickness = "
              << pipe_radius - radial_accel_outer_radius
              << ", radial_accel_target_speed = " << radial_accel_target_speed
              << std::endl;
    std::cout << "c_f = " << c_f << std::endl;
    std::cout << "mu_f = " << mu_f << std::endl;
    std::cout << "escaped_particle_tolerance = " << escaped_particle_tolerance << std::endl;
    std::cout << "end_time = " << end_time << std::endl;
    std::cout << "output_interval = " << output_interval << std::endl;
    std::cout << "=====================================================" << std::endl;

    //----------------------------------------------------------------------
    // Main loop.
    //----------------------------------------------------------------------

    while (physical_time < end_time - Real(1.0e-12))
    {
        Real integration_time = 0.0;

        while (integration_time < output_interval - Real(1.0e-12) &&
               physical_time < end_time - Real(1.0e-12))
        {
            Real remaining_to_output = output_interval - integration_time;
            Real remaining_to_end = end_time - physical_time;

            Real Dt = get_fluid_advection_time_step_size.exec();
            Dt = SMIN(Dt, remaining_to_output);
            Dt = SMIN(Dt, remaining_to_end);

            inlet_outlet_surface_particle_indicator.exec();
            update_density_by_summation.exec();
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;

            while (relaxation_time < Dt - Real(1.0e-12))
            {
                Real dt_acoustic = get_fluid_time_step_size.exec();

                dt = SMIN(dt_acoustic, Dt - relaxation_time);
                dt = SMIN(dt, output_interval - integration_time);
                dt = SMIN(dt, end_time - physical_time);

                if (dt <= Real(1.0e-12))
                {
                    break;
                }

                pressure_relaxation.exec(dt);

                // Apply internal annular radial acceleration only.
                // The outer annular supply layer is not directly accelerated.
                radial_acceleration_condition.exec(physical_time);

                density_relaxation.exec(dt);

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
            }

            if (number_of_iterations % screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << " Time=" << physical_time
                          << " Dt=" << Dt
                          << " dt=" << dt
                          << std::endl;
            }

            number_of_iterations++;

            // Recycle outlet particles into the full-circumference annular
            // supply layer instead of injecting through a local lower inlet.
            outlet_outflow_recycling.exec();
            if (outlet_outflow_recycling.NumberOfRecycledParticles() > 0)
            {
                std::cout << "[RECYCLE] outlet particles = "
                          << outlet_outflow_recycling.NumberOfRecycledParticles()
                          << std::endl;
            }

            // Delete particles that have escaped through the wall or left the
            // legal computational fluid domain.  The side inlet box is kept as
            // a legal region, so inlet-buffer particles are not removed by the
            // cylindrical-wall radius check.
            escaped_particle_deletion.exec();
            if (escaped_particle_deletion.NumberOfDeletedParticles() > 0)
            {
                std::cout << "[DELETE] escaped particles = "
                          << escaped_particle_deletion.NumberOfDeletedParticles()
                          << ", remaining real particles = "
                          << escaped_particle_deletion.TotalRealParticles()
                          << std::endl;
            }

            if (number_of_iterations % 100 == 0 && number_of_iterations != 1)
            {
                particle_sorting.exec();
            }

            water_block.updateCellLinkedList();
            water_block_complex.updateConfiguration();
        }

        write_body_states.writeToFile();
    }

    std::cout << "Simulation finished." << std::endl;

    return 0;
}
