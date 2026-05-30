/**
 * @file test_3d_side_inlet_box_pipe.cpp
 * @brief Simple 3D box pipe with side-wall inlet and rear outflow deletion.
 *
 * Geometry:
 *   - no STL
 *   - no cylinder approximation
 *   - main fluid region is a rectangular 3D pipe
 *   - side inlet sponge is a rectangular box
 *   - front end is closed by wall
 *   - rear end is open and uses particle deletion
 */

#include "sphinxsys.h"
using namespace SPH;

//----------------------------------------------------------------------
// Basic geometry.
//----------------------------------------------------------------------

Real L = 6.0;                         // main pipe length, x direction
Real H = 2.0;                         // pipe height, y direction
Real W = 2.0;                         // pipe width, z direction
Real particle_spacing_ref = 0.1;      // coarse resolution for test
Real BW = 2.0 * particle_spacing_ref; // wall thickness
Real DL_sponge = 4.0 * particle_spacing_ref;

// side inlet
Real inlet_center_x = 0.35 * L;
Real inlet_length_x = 1.0;
Real inlet_width_z = 1.0;
Real inlet_overlap = 0.5 * particle_spacing_ref;

//----------------------------------------------------------------------
// Fluid properties.
//----------------------------------------------------------------------

Real rho0_f = 1.0;
Real U_f = 0.5;

// Do not set c_f = 10 * U_f when U_f is too small.
// Otherwise acoustic time step may become too large and skip output intervals.
Real c_f = 10.0 * SMAX(Real(1.0), U_f);

Real Re = 100.0;
Real mu_f = rho0_f * U_f * H / Re;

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

//----------------------------------------------------------------------
// Fluid shape.
//----------------------------------------------------------------------

class WaterBlock : public ComplexShape
{
  public:
    explicit WaterBlock(const std::string &shape_name) : ComplexShape(shape_name)
    {
        // Main pipe fluid:
        // x: [0, L]
        // y: [-H/2, H/2]
        // z: [-W/2, W/2]
        add<GeometricShapeBox>(
            Transform(boxTranslation(0.0, L, -0.5 * H, 0.5 * H, -0.5 * W, 0.5 * W)),
            boxHalfSize(0.0, L, -0.5 * H, 0.5 * H, -0.5 * W, 0.5 * W));

        // Side inlet sponge fluid:
        // located at lower side wall, flow direction is +y.
        add<GeometricShapeBox>(
            Transform(boxTranslation(
                inlet_center_x - 0.5 * inlet_length_x,
                inlet_center_x + 0.5 * inlet_length_x,
                -0.5 * H - DL_sponge,
                -0.5 * H + inlet_overlap,
                -0.5 * inlet_width_z,
                0.5 * inlet_width_z)),
            boxHalfSize(
                inlet_center_x - 0.5 * inlet_length_x,
                inlet_center_x + 0.5 * inlet_length_x,
                -0.5 * H - DL_sponge,
                -0.5 * H + inlet_overlap,
                -0.5 * inlet_width_z,
                0.5 * inlet_width_z));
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
        // Outer main pipe wall.
        // x range starts from -BW, so the front end x = 0 is closed.
        // x range ends at L, and the inner cut extends beyond L, so rear outlet is open.
        add<GeometricShapeBox>(
            Transform(boxTranslation(-BW, L, -0.5 * H - BW, 0.5 * H + BW, -0.5 * W - BW, 0.5 * W + BW)),
            boxHalfSize(-BW, L, -0.5 * H - BW, 0.5 * H + BW, -0.5 * W - BW, 0.5 * W + BW));

        // Outer wall of side inlet channel.
        add<GeometricShapeBox>(
            Transform(boxTranslation(
                inlet_center_x - 0.5 * inlet_length_x - BW,
                inlet_center_x + 0.5 * inlet_length_x + BW,
                -0.5 * H - DL_sponge - BW,
                -0.5 * H + inlet_overlap,
                -0.5 * inlet_width_z - BW,
                0.5 * inlet_width_z + BW)),
            boxHalfSize(
                inlet_center_x - 0.5 * inlet_length_x - BW,
                inlet_center_x + 0.5 * inlet_length_x + BW,
                -0.5 * H - DL_sponge - BW,
                -0.5 * H + inlet_overlap,
                -0.5 * inlet_width_z - BW,
                0.5 * inlet_width_z + BW));

        // Remove main fluid passage.
        // Extend the cut to L + BW, so the rear outlet is not blocked by wall particles.
        subtract<GeometricShapeBox>(
            Transform(boxTranslation(0.0, L + BW, -0.5 * H, 0.5 * H, -0.5 * W, 0.5 * W)),
            boxHalfSize(0.0, L + BW, -0.5 * H, 0.5 * H, -0.5 * W, 0.5 * W));

        // Remove side inlet fluid passage and cut through the lower wall.
        subtract<GeometricShapeBox>(
            Transform(boxTranslation(
                inlet_center_x - 0.5 * inlet_length_x,
                inlet_center_x + 0.5 * inlet_length_x,
                -0.5 * H - DL_sponge,
                -0.5 * H + inlet_overlap + BW,
                -0.5 * inlet_width_z,
                0.5 * inlet_width_z)),
            boxHalfSize(
                inlet_center_x - 0.5 * inlet_length_x,
                inlet_center_x + 0.5 * inlet_length_x,
                -0.5 * H - DL_sponge,
                -0.5 * H + inlet_overlap + BW,
                -0.5 * inlet_width_z,
                0.5 * inlet_width_z));
    }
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
        : u_ref_(U_f), t_ref_(0.2) {}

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
// Main program.
//----------------------------------------------------------------------

int main(int ac, char *av[])
{
    //----------------------------------------------------------------------
    // Build system.
    //----------------------------------------------------------------------

    BoundingBoxd system_domain_bounds(
        Vecd(-BW, -0.5 * H - DL_sponge - BW, -0.5 * W - BW),
        Vecd(L + BW, 0.5 * H + BW, 0.5 * W + BW));

    SPHSystem sph_system(system_domain_bounds, particle_spacing_ref);
    sph_system.handleCommandlineOptions(ac, av);

    std::cout << "[INIT] SPHSystem created." << std::endl;

    //----------------------------------------------------------------------
    // Bodies, materials and particles.
    //----------------------------------------------------------------------

    FluidBody water_block(sph_system, makeShared<WaterBlock>("WaterBody"));
    water_block.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(rho0_f, c_f), mu_f);

    ParticleBuffer<ReserveSizeFactor> inlet_particle_buffer(0.5);

    std::cout << "[INIT] Generating fluid particles..." << std::endl;
    water_block.generateParticlesWithReserve<BaseParticles, Lattice>(inlet_particle_buffer);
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

    SimpleDynamics<NormalDirectionFromBodyShape>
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
    // Side inlet emitter and velocity buffer.
    //----------------------------------------------------------------------

    Vecd emitter_halfsize(
        0.5 * inlet_length_x,
        0.5 * BW,
        0.5 * inlet_width_z);

    Vecd emitter_translation(
        inlet_center_x,
        -0.5 * H - DL_sponge + 0.5 * BW,
        0.0);

    AlignedBoxByParticle emitter(
        water_block,
        AlignedBox(yAxis, Transform(emitter_translation), emitter_halfsize));

    SimpleDynamics<fluid_dynamics::EmitterInflowInjection>
        emitter_inflow_injection(emitter, inlet_particle_buffer);

    Vecd inflow_buffer_halfsize(
        0.5 * inlet_length_x,
        0.5 * (DL_sponge + inlet_overlap),
        0.5 * inlet_width_z);

    Vecd inflow_buffer_translation(
        inlet_center_x,
        -0.5 * H - 0.5 * DL_sponge + 0.5 * inlet_overlap,
        0.0);

    AlignedBoxByCell inflow_buffer(
        water_block,
        AlignedBox(yAxis, Transform(inflow_buffer_translation), inflow_buffer_halfsize));

    SimpleDynamics<fluid_dynamics::InflowVelocityCondition<SideInflowVelocity>>
        inflow_condition(inflow_buffer);

    //----------------------------------------------------------------------
    // Rear outlet disposer.
    //----------------------------------------------------------------------

    Vecd outlet_disposer_halfsize(
        0.75 * BW,
        0.5 * H + BW,
        0.5 * W + BW);

    Vecd outlet_disposer_translation(
        L + 0.25 * BW,
        0.0,
        0.0);

    AlignedBoxByCell outlet_disposer(
        water_block,
        AlignedBox(xAxis, Transform(outlet_disposer_translation), outlet_disposer_halfsize));

    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion>
        outlet_outflow_deletion(outlet_disposer);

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

    std::cout << "[INIT] wall normal direction..." << std::endl;
    wall_boundary_normal_direction.exec();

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
    std::cout << "3D side-wall inlet box pipe test" << std::endl;
    std::cout << "particle_spacing_ref = " << particle_spacing_ref << std::endl;
    std::cout << "L = " << L << ", H = " << H << ", W = " << W << std::endl;
    std::cout << "U_f = " << U_f << std::endl;
    std::cout << "c_f = " << c_f << std::endl;
    std::cout << "mu_f = " << mu_f << std::endl;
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

                // Apply side-wall velocity inlet.
                inflow_condition.exec();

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

            // Official-style inlet injection and outlet deletion.
            emitter_inflow_injection.exec();
            outlet_outflow_deletion.exec();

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