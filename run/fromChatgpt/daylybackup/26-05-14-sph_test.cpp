/**
 * @file 2_cylindrical_direct_flux_injection_path_inlet.cpp
 * @brief Clean cylindrical chamber test with local circular outlet, prescribed-flux annular injection,
 *        and a hard path-guided annular inlet without velocity relaxation.
 *
 * Current model:
 *   1. Main chamber is a cylinder along x.
 *   2. Front end is closed; rear end has only one local circular outlet.
 *   3. Particles are deleted only after crossing the rear local circular outlet.
 *   4. New particles are added by prescribed particle flux, independent of outlet deletion count.
 *   5. New particles are generated in a fixed annular band away from the wall and end caps.
 *   6. New particles are generated at the outer edge of the annular inlet path.
 *   7. Inside the annular inlet path, velocity is prescribed as an exact radial inward
 *      velocity so that particles enter the main core normally to the cylindrical surface.
 *      No velocity relaxation is used.
 *   7. A domain guard projects non-outlet leaked particles back inside the chamber for diagnosis/stability.
 */

#include "sphinxsys.h"
#include <cmath>
#include <limits>
#include <iomanip>
using namespace SPH;

//----------------------------------------------------------------------
// Geometry.
//----------------------------------------------------------------------

Real L = 6.0;
Real pipe_radius = 1.0;
Real pipe_diameter = 2.0 * pipe_radius;
Real particle_spacing_ref = 0.1;
Real BW = 2.0 * particle_spacing_ref;

// Rear local circular outlet.
Real outlet_center_y = 0.0;
Real outlet_center_z = 0.0;
Real outlet_radius = 0.5;
Real outlet_cap_thickness = BW;

//----------------------------------------------------------------------
// Direct annular path inlet.
//----------------------------------------------------------------------
// The inlet is treated as a hard path-guided annular buffer. Particles are
// generated at the outer edge of this annular path and are then prescribed to
// move radially inward until they cross the inner release surface. This keeps
// the velocity normal to the cylindrical main-flow surface without using
// velocity relaxation.

Real inlet_path_inner_radius = outlet_radius;
Real inlet_path_target_speed = 1.0;

// Generate particles at the outermost part of the annular inlet path while
// keeping a safe clearance from the solid side wall.
Real generation_wall_clearance = 1.5 * particle_spacing_ref;
Real generation_band_thickness = 0.6 * particle_spacing_ref;
Real inlet_path_outer_radius = pipe_radius - generation_wall_clearance;
Real generation_outer_radius = inlet_path_outer_radius;
Real generation_inner_radius = generation_outer_radius - generation_band_thickness;

Real generation_x_min = 1.0 * particle_spacing_ref;
Real generation_x_max = L - 1.0 * particle_spacing_ref;
Real generation_length_x = generation_x_max - generation_x_min;
Real generation_mid_radius = 0.5 * (generation_inner_radius + generation_outer_radius);
Real generation_flow_area = 2.0 * Pi * generation_mid_radius * generation_length_x;

// The exact-velocity path covers only the annular inlet region. It does not
// extend to the side wall and does not act inside the main core r < outlet_radius.
Real inlet_path_x_min = 0.0;
Real inlet_path_x_max = L;

// To avoid creating particles on top of existing ones, insertion uses a simple
// nearest-particle rejection radius. Rejected particles remain in the flux
// accumulator and will be attempted later.
Real insertion_min_spacing = 0.80 * particle_spacing_ref;
size_t insertion_max_attempts_per_particle = 20;

//----------------------------------------------------------------------
// SRM-like gas parameters.
//----------------------------------------------------------------------
// These values are placed here for later comparison with a solid rocket motor
// chamber case. Replace them with the actual propellant/chamber data when known.
// For numerical WCSPH tests, using the physical sound speed can make the acoustic
// time step extremely small, so it is switchable.

Real chamber_pressure_ref = 5.0e6;      // Pa
Real chamber_temperature_ref = 3000.0;  // K
Real gas_constant_ref = 355.0;          // J/(kg K), representative combustion gas value
Real gamma_gas_ref = 1.20;
Real rho0_f = chamber_pressure_ref / (gas_constant_ref * chamber_temperature_ref);
Real physical_sound_speed_ref = sqrt(gamma_gas_ref * gas_constant_ref * chamber_temperature_ref);

bool use_physical_sound_speed_for_eos = false;
Real U_f = inlet_path_target_speed;
Real c_f = use_physical_sound_speed_for_eos
               ? physical_sound_speed_ref
               : 10.0 * SMAX(Real(1.0), U_f);
Real mu_f = 1.0e-4; // Pa s, placeholder for hot combustion gas viscosity

Real reference_particle_volume =
    particle_spacing_ref * particle_spacing_ref * particle_spacing_ref;
Real prescribed_injection_volume_flow_rate = inlet_path_target_speed * generation_flow_area;
Real prescribed_injection_mass_flow_rate = rho0_f * prescribed_injection_volume_flow_rate;
Real prescribed_injection_particle_rate =
    prescribed_injection_volume_flow_rate / reference_particle_volume;

// 0 means no artificial cap. Use a positive value only for debugging.
size_t max_inserted_particles_per_step = 0;

// Outlet deletion: only particles inside the circular aperture and downstream
// of the rear face are deleted. No other boundary is allowed to delete particles.
Real outlet_delete_x_min = L + 0.20 * particle_spacing_ref;
Real outlet_delete_radius = outlet_radius;

// Numerical leakage guard. This is not the physical outlet; it only prevents
// non-outlet escaped particles from polluting the cell-linked-list update.
// Important: the trigger locations are outside the real fluid chamber. The old
// version clamped legal particles near r = pipe_radius, x = 0 and x = L, so the
// diagnostic value corrected could be close to the total particle count.
Real radial_guard_trigger_radius = pipe_radius + 0.02 * particle_spacing_ref;
Real radial_guard_project_radius = pipe_radius - 0.20 * particle_spacing_ref;
Real front_guard_trigger_x = -0.02 * particle_spacing_ref;
Real front_guard_project_x = 0.20 * particle_spacing_ref;
Real rear_guard_trigger_x = L + 0.02 * particle_spacing_ref;
Real rear_guard_project_x = L - 0.20 * particle_spacing_ref;

//----------------------------------------------------------------------
// Time control.
//----------------------------------------------------------------------

Real end_time = 5.0;
Real output_interval = 0.05;

//----------------------------------------------------------------------
// Geometry helpers.
//----------------------------------------------------------------------

Vecd cylinderTranslation(Real xmin, Real xmax)
{
    return Vecd(0.5 * (xmin + xmax), 0.0, 0.0);
}

Real cylinderHalfLength(Real xmin, Real xmax)
{
    return 0.5 * (xmax - xmin);
}

Real RadiusYZ(const Vecd &p)
{
    return sqrt(p[1] * p[1] + p[2] * p[2]);
}

bool InsideOutletYZ(const Vecd &p, Real tolerance)
{
    Real dy = p[1] - outlet_center_y;
    Real dz = p[2] - outlet_center_z;
    Real r_limit = outlet_radius + tolerance;
    return dy * dy + dz * dz <= r_limit * r_limit;
}

bool InsideMainCylinder(const Vecd &p, Real tolerance)
{
    Real r = RadiusYZ(p);
    return p[0] >= -tolerance && p[0] <= L + tolerance &&
           r <= pipe_radius + tolerance;
}

bool InsideAnnularInletPath(const Vecd &p, Real tolerance)
{
    Real r = RadiusYZ(p);
    return p[0] >= inlet_path_x_min - tolerance &&
           p[0] <= inlet_path_x_max + tolerance &&
           r >= inlet_path_inner_radius - tolerance &&
           r <= inlet_path_outer_radius + tolerance;
}

//----------------------------------------------------------------------
// Fluid and wall shapes.
//----------------------------------------------------------------------

class WaterBlock : public ComplexShape
{
  public:
    explicit WaterBlock(const std::string &shape_name) : ComplexShape(shape_name)
    {
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(0.0, L)),
            pipe_radius,
            cylinderHalfLength(0.0, L));
    }
};

class WallBoundary : public ComplexShape
{
  public:
    explicit WallBoundary(const std::string &shape_name) : ComplexShape(shape_name)
    {
        // Side wall plus closed front cap.
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(-BW, L)),
            pipe_radius + BW,
            cylinderHalfLength(-BW, L));

        subtract<GeometricShapeCylinder>(
            Transform(cylinderTranslation(0.0, L)),
            pipe_radius,
            cylinderHalfLength(0.0, L));

        // Rear cap.
        add<GeometricShapeCylinder>(
            Transform(cylinderTranslation(L, L + outlet_cap_thickness)),
            pipe_radius + BW,
            cylinderHalfLength(L, L + outlet_cap_thickness));

        // Local circular outlet through the rear cap.
        subtract<GeometricShapeCylinder>(
            Transform(Vecd(0.5 * (L - 0.25 * BW + L + outlet_cap_thickness + 0.25 * BW),
                           outlet_center_y,
                           outlet_center_z)),
            outlet_radius,
            cylinderHalfLength(L - 0.25 * BW,
                               L + outlet_cap_thickness + 0.25 * BW));
    }
};

//----------------------------------------------------------------------
// Analytic wall normal.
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

        // Cylindrical side wall: normal points to the chamber axis.
        if (x >= -BW - particle_spacing_ref &&
            x <= L + outlet_cap_thickness + particle_spacing_ref &&
            r > TinyReal &&
            r >= pipe_radius - particle_spacing_ref)
        {
            tryCandidate(fabs(r - pipe_radius), Vecd(0.0, -y / r, -z / r));
        }

        // Front cap: fluid side is +x.
        if (x <= particle_spacing_ref && r <= pipe_radius + BW)
        {
            tryCandidate(fabs(x), Vecd(1.0, 0.0, 0.0));
        }

        Real dy = y - outlet_center_y;
        Real dz = z - outlet_center_z;
        Real outlet_r = sqrt(dy * dy + dz * dz);
        bool near_rear_cap = x >= L - particle_spacing_ref &&
                             x <= L + outlet_cap_thickness + particle_spacing_ref;

        // Rear cap outside the aperture: fluid side is -x.
        if (near_rear_cap && r <= pipe_radius + BW &&
            outlet_r > outlet_radius + 0.5 * particle_spacing_ref)
        {
            tryCandidate(fabs(x - L), Vecd(-1.0, 0.0, 0.0));
        }

        // Cylindrical wall of the outlet aperture.
        if (near_rear_cap && outlet_r > TinyReal &&
            fabs(outlet_r - outlet_radius) <= BW + particle_spacing_ref)
        {
            tryCandidate(fabs(outlet_r - outlet_radius),
                         Vecd(0.0, -dy / outlet_r, -dz / outlet_r));
        }

        if (best_normal.norm() < TinyReal)
        {
            if (x < 0.5 * BW)
            {
                best_normal = Vecd(1.0, 0.0, 0.0);
                best_distance = fabs(x);
            }
            else if (x > L - 0.5 * BW && !InsideOutletYZ(p, particle_spacing_ref))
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
// Hard radial velocity along the annular inlet path.
//----------------------------------------------------------------------

class DirectAnnularPathVelocity : public LocalDynamics
{
  public:
    explicit DirectAnnularPathVelocity(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          vel_(particles_->getVariableDataByName<Vecd>("Velocity")) {}

    void exec(Real dt = 0.0)
    {
        for (size_t index_i = 0; index_i < particles_->TotalRealParticles(); index_i++)
        {
            Vecd p = pos_[index_i];
            if (!InsideAnnularInletPath(p, 0.0))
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

            vel_[index_i][0] = 0.0;
            vel_[index_i][1] = -inlet_path_target_speed * y / r;
            vel_[index_i][2] = -inlet_path_target_speed * z / r;
        }
    }

  protected:
    Vecd *pos_, *vel_;
};

//----------------------------------------------------------------------
// Boundary leakage guard.
//----------------------------------------------------------------------
// If particles escape through non-outlet boundaries, the guard projects them
// back into the chamber and removes the outward normal velocity component. This
// is a diagnostic/stability treatment; the physical deletion is still only the
// rear circular outlet.

class ChamberDomainGuard : public LocalDynamics
{
  public:
    explicit ChamberDomainGuard(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          vel_(particles_->getVariableDataByName<Vecd>("Velocity")),
          number_of_corrected_particles_(0),
          corrected_radial_wall_(0),
          corrected_front_cap_(0),
          corrected_rear_cap_(0) {}

    void exec(Real dt = 0.0)
    {
        number_of_corrected_particles_ = 0;
        corrected_radial_wall_ = 0;
        corrected_front_cap_ = 0;
        corrected_rear_cap_ = 0;

        for (size_t index_i = 0; index_i < particles_->TotalRealParticles(); index_i++)
        {
            bool corrected_this_particle = false;
            Vecd p = pos_[index_i];

            // 1. Radial side-wall leakage.
            // Trigger only after the particle has moved outside the real cylinder.
            // Legal near-wall fluid particles with r <= pipe_radius are not touched.
            Real y = p[1];
            Real z = p[2];
            Real r = sqrt(y * y + z * z);
            if (r > radial_guard_trigger_radius && r > TinyReal)
            {
                Real ny = y / r;
                Real nz = z / r;
                p[1] = radial_guard_project_radius * ny;
                p[2] = radial_guard_project_radius * nz;

                Real vr = vel_[index_i][1] * ny + vel_[index_i][2] * nz;
                if (vr > Real(0.0))
                {
                    vel_[index_i][1] -= vr * ny;
                    vel_[index_i][2] -= vr * nz;
                }

                corrected_this_particle = true;
                corrected_radial_wall_++;
            }

            // 2. Front closed end leakage.
            // Only particles that have actually crossed x = 0 are corrected.
            if (p[0] < front_guard_trigger_x)
            {
                p[0] = front_guard_project_x;
                if (vel_[index_i][0] < Real(0.0))
                {
                    vel_[index_i][0] = Real(0.0);
                }

                corrected_this_particle = true;
                corrected_front_cap_++;
            }

            // 3. Rear cap leakage outside the local circular outlet.
            // Particles inside the aperture are allowed to pass to the deletion layer.
            // Particles outside the aperture are not allowed to cross the rear cap.
            if (p[0] > rear_guard_trigger_x &&
                !InsideOutletYZ(p, -0.25 * particle_spacing_ref))
            {
                p[0] = rear_guard_project_x;
                if (vel_[index_i][0] > Real(0.0))
                {
                    vel_[index_i][0] = Real(0.0);
                }

                corrected_this_particle = true;
                corrected_rear_cap_++;
            }

            if (corrected_this_particle)
            {
                pos_[index_i] = p;
                number_of_corrected_particles_++;
            }
        }
    }

    size_t NumberOfCorrectedParticles() const
    {
        return number_of_corrected_particles_;
    }

    size_t NumberOfCorrectedRadialWallParticles() const
    {
        return corrected_radial_wall_;
    }

    size_t NumberOfCorrectedFrontCapParticles() const
    {
        return corrected_front_cap_;
    }

    size_t NumberOfCorrectedRearCapParticles() const
    {
        return corrected_rear_cap_;
    }

  protected:
    Vecd *pos_, *vel_;
    size_t number_of_corrected_particles_;
    size_t corrected_radial_wall_;
    size_t corrected_front_cap_;
    size_t corrected_rear_cap_;
};

//----------------------------------------------------------------------
// Local circular outlet deletion and prescribed-flux particle injection.
//----------------------------------------------------------------------

class LocalOutletDeleteAndFluxInjection : public LocalDynamics
{
  public:
    explicit LocalOutletDeleteAndFluxInjection(SPHBody &sph_body)
        : LocalDynamics(sph_body),
          pos_(particles_->getVariableDataByName<Vecd>("Position")),
          vel_(particles_->getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_->getVariableDataByName<Real>("Density")),
          p_(particles_->getVariableDataByName<Real>("Pressure")),
          number_of_deleted_particles_(0),
          number_of_inserted_particles_(0),
          injection_counter_(0),
          injection_particle_accumulator_(0.0) {}

    void exec(Real dt = 0.0)
    {
        number_of_deleted_particles_ = 0;
        number_of_inserted_particles_ = 0;
        deleteOutletParticles();
        insertParticlesByFlux(dt);
    }

    size_t NumberOfDeletedParticles() const { return number_of_deleted_particles_; }
    size_t NumberOfInsertedParticles() const { return number_of_inserted_particles_; }
    Real AccumulatedFractionalParticles() const { return injection_particle_accumulator_; }

  protected:
    void deleteOutletParticles()
    {
        size_t index_i = 0;
        while (index_i < particles_->TotalRealParticles())
        {
            Vecd particle_position = pos_[index_i];
            bool inside_circular_outlet = InsideOutletYZ(particle_position, 0.0);
            bool behind_rear_face = particle_position[0] >= outlet_delete_x_min;

            if (inside_circular_outlet && behind_rear_face)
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

    void insertParticlesByFlux(Real dt)
    {
        if (dt <= Real(0.0) || particles_->TotalRealParticles() == UnsignedInt(0))
        {
            return;
        }

        Real expected_particles = prescribed_injection_particle_rate * dt +
                                  injection_particle_accumulator_;
        size_t number_to_insert = size_t(floor(expected_particles));
        injection_particle_accumulator_ = expected_particles - Real(number_to_insert);

        if (max_inserted_particles_per_step > size_t(0) &&
            number_to_insert > max_inserted_particles_per_step)
        {
            size_t excess_particles = number_to_insert - max_inserted_particles_per_step;
            number_to_insert = max_inserted_particles_per_step;
            injection_particle_accumulator_ += Real(excess_particles);
        }

        if (number_to_insert == size_t(0))
        {
            return;
        }

        UnsignedInt template_index = UnsignedInt(0);
        size_t accepted = 0;
        size_t rejected = 0;
        size_t attempts = 0;
        size_t max_attempts = number_to_insert * insertion_max_attempts_per_particle;
        if (max_attempts < size_t(1))
        {
            max_attempts = size_t(1);
        }

        while (accepted < number_to_insert && attempts < max_attempts)
        {
            Vecd candidate_position;
            Vecd candidate_velocity;
            makeCandidateInsertedParticleState(candidate_position, candidate_velocity);
            attempts++;

            if (hasNearbyRealParticle(candidate_position, insertion_min_spacing))
            {
                rejected++;
                continue;
            }

            particles_->checkEnoughReserve();
            UnsignedInt new_index = particles_->createRealParticleFrom(template_index);
            pos_[new_index] = candidate_position;
            vel_[new_index] = candidate_velocity;
            rho_[new_index] = rho0_f;
            p_[new_index] = Real(0.0);
            accepted++;
            number_of_inserted_particles_++;
        }

        // Particles not inserted because of local crowding are not discarded.
        // They remain in the flux accumulator and will be attempted again later.
        if (accepted < number_to_insert)
        {
            injection_particle_accumulator_ += Real(number_to_insert - accepted);
        }
    }

    void makeCandidateInsertedParticleState(Vecd &candidate_position, Vecd &candidate_velocity)
    {
        size_t k = injection_counter_++;

        // Low-discrepancy deterministic distribution over x and azimuth.
        Real fx = fmod((Real(k) + Real(0.5)) * Real(0.7548776662466927), Real(1.0));
        Real ft = fmod((Real(k) + Real(0.5)) * Real(0.6180339887498948), Real(1.0));
        Real fr = fmod((Real(k) + Real(0.5)) * Real(0.4142135623730950), Real(1.0));

        Real x = generation_x_min + fx * generation_length_x;
        Real radius = generation_inner_radius + fr * (generation_outer_radius - generation_inner_radius);
        Real theta = 2.0 * Pi * ft;
        Real y = radius * cos(theta);
        Real z = radius * sin(theta);

        candidate_position = Vecd(x, y, z);
        candidate_velocity = Vecd(0.0,
                                  -inlet_path_target_speed * y / (radius + TinyReal),
                                  -inlet_path_target_speed * z / (radius + TinyReal));
    }

    bool hasNearbyRealParticle(const Vecd &candidate_position, Real min_spacing) const
    {
        Real min_spacing_sqr = min_spacing * min_spacing;
        for (size_t index_j = 0; index_j < particles_->TotalRealParticles(); index_j++)
        {
            Vecd displacement = pos_[index_j] - candidate_position;
            if (displacement.squaredNorm() < min_spacing_sqr)
            {
                return true;
            }
        }
        return false;
    }

    Vecd *pos_, *vel_;
    Real *rho_, *p_;
    size_t number_of_deleted_particles_;
    size_t number_of_inserted_particles_;
    size_t injection_counter_;
    Real injection_particle_accumulator_;
};

//----------------------------------------------------------------------
// Main.
//----------------------------------------------------------------------

int main(int ac, char *av[])
{
    BoundingBoxd system_domain_bounds(
        Vecd(-BW, -pipe_radius - BW, -pipe_radius - BW),
        Vecd(L + outlet_cap_thickness + 3.0 * particle_spacing_ref,
             pipe_radius + BW,
             pipe_radius + BW));

    SPHSystem sph_system(system_domain_bounds, particle_spacing_ref);
    sph_system.handleCommandlineOptions(ac, av);

    if (outlet_radius <= Real(0.0) || outlet_radius >= pipe_radius)
    {
        std::cerr << "[ERROR] outlet_radius must satisfy 0 < outlet_radius < pipe_radius." << std::endl;
        return 1;
    }
    if (inlet_path_outer_radius <= inlet_path_inner_radius ||
        inlet_path_outer_radius >= pipe_radius)
    {
        std::cerr << "[ERROR] invalid annular inlet path radii." << std::endl;
        return 1;
    }
    if (generation_inner_radius <= inlet_path_inner_radius ||
        generation_outer_radius > inlet_path_outer_radius ||
        generation_x_min < inlet_path_x_min ||
        generation_x_max > inlet_path_x_max ||
        generation_x_min >= generation_x_max)
    {
        std::cerr << "[ERROR] invalid particle generation band or it is not contained in the annular inlet path." << std::endl;
        return 1;
    }

    FluidBody water_block(sph_system, makeShared<WaterBlock>("WaterBody"));
    water_block.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(rho0_f, c_f), mu_f);

    ParticleBuffer<ReserveSizeFactor> fluid_particle_buffer(3.0);
    water_block.generateParticlesWithReserve<BaseParticles, Lattice>(fluid_particle_buffer);

    SolidBody wall_boundary(sph_system, makeShared<WallBoundary>("WallBoundary"));
    wall_boundary.defineMaterial<Solid>();
    wall_boundary.generateParticles<BaseParticles, Lattice>();

    InnerRelation water_block_inner(water_block);
    ContactRelation water_wall_contact(water_block, {&wall_boundary});
    ComplexRelation water_block_complex(water_block_inner, water_wall_contact);

    SimpleDynamics<CylindricalPipeWallNormalDirection> wall_boundary_normal_direction(wall_boundary);

    InteractionWithUpdate<SpatialTemporalFreeSurfaceIndicationComplex>
        surface_particle_indicator(water_block_inner, water_wall_contact);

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

    DirectAnnularPathVelocity direct_annular_path_velocity(water_block);
    ChamberDomainGuard chamber_domain_guard(water_block);
    LocalOutletDeleteAndFluxInjection outlet_delete_and_flux_injection(water_block);

    ParticleSorting particle_sorting(water_block);

    BodyStatesRecordingToVtp write_body_states(sph_system);
    write_body_states.addToWrite<Real>(water_block, "Pressure");
    write_body_states.addToWrite<Real>(water_block, "Density");
    write_body_states.addToWrite<int>(water_block, "Indicator");

    sph_system.initializeSystemCellLinkedLists();
    sph_system.initializeSystemConfigurations();
    wall_boundary_normal_direction.exec();
    write_body_states.writeToFile();

    Real &physical_time = *sph_system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;
    int screen_output_interval = 20;
    Real dt = 0.0;

    std::cout << "=====================================================" << std::endl;
    std::cout << "Cylindrical hard path-guided annular inlet case" << std::endl;
    std::cout << "L = " << L << ", pipe_radius = " << pipe_radius
              << ", outlet_radius = " << outlet_radius << std::endl;
    std::cout << "annular inlet path: x = [" << inlet_path_x_min
              << ", " << inlet_path_x_max << "], r = ["
              << inlet_path_inner_radius << ", " << inlet_path_outer_radius
              << "]" << std::endl;
    std::cout << "generation band: x = [" << generation_x_min
              << ", " << generation_x_max << "], r = ["
              << generation_inner_radius << ", " << generation_outer_radius << "]" << std::endl;
    std::cout << "prescribed_injection_volume_flow_rate = "
              << prescribed_injection_volume_flow_rate
              << ", prescribed_injection_mass_flow_rate = "
              << prescribed_injection_mass_flow_rate
              << ", prescribed_injection_particle_rate = "
              << prescribed_injection_particle_rate << std::endl;
    std::cout << "SRM-like gas: chamber_pressure_ref = " << chamber_pressure_ref
              << ", chamber_temperature_ref = " << chamber_temperature_ref
              << ", rho0_f = " << rho0_f
              << ", physical_sound_speed_ref = " << physical_sound_speed_ref
              << ", c_f_used = " << c_f
              << ", mu_f = " << mu_f << std::endl;
    std::cout << "end_time = " << end_time
              << ", output_interval = " << output_interval << std::endl;
    std::cout << "guard trigger/project: radial " << radial_guard_trigger_radius
              << " -> " << radial_guard_project_radius
              << ", front " << front_guard_trigger_x
              << " -> " << front_guard_project_x
              << ", rear " << rear_guard_trigger_x
              << " -> " << rear_guard_project_x << std::endl;
    std::cout << "=====================================================" << std::endl;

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

            surface_particle_indicator.exec();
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
                direct_annular_path_velocity.exec();
                density_relaxation.exec(dt);
                chamber_domain_guard.exec();

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
            }

            number_of_iterations++;

            outlet_delete_and_flux_injection.exec(Dt);
            direct_annular_path_velocity.exec();
            chamber_domain_guard.exec();

            if (number_of_iterations % screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << " Time=" << physical_time
                          << " Dt=" << Dt
                          << " dt=" << dt
                          << " deleted=" << outlet_delete_and_flux_injection.NumberOfDeletedParticles()
                          << " inserted=" << outlet_delete_and_flux_injection.NumberOfInsertedParticles()
                          << " corrected_total=" << chamber_domain_guard.NumberOfCorrectedParticles()
                          << " corrected_radial=" << chamber_domain_guard.NumberOfCorrectedRadialWallParticles()
                          << " corrected_front=" << chamber_domain_guard.NumberOfCorrectedFrontCapParticles()
                          << " corrected_rear=" << chamber_domain_guard.NumberOfCorrectedRearCapParticles()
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
