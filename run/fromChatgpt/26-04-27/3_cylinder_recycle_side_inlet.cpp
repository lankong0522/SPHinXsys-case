/**
 * @file cylinder_recycle_side_inlet.cpp
 * @brief Analytic cylinder test for outlet-to-inlet particle recycling in SPHinXsys.
 *
 * Geometry idea, no external STL files:
 *   - Main chamber: cylinder, axis x, front end closed, rear end open.
 *   - Side inlet: circular side patch on y = +R side, with an external reservoir.
 *   - Outlet: rear plane x = L, with a short external support region.
 *   - No particle creation/deletion. Particles passing the outlet support are moved to
 *     precomputed side-inlet reservoir slots.
 *
 * NOTE:
 *   This file follows the API style in the user's current SPHinXsys code:
 *     FluidBody(...), SolidBody(...), defineClosure<WeaklyCompressibleFluid, Viscosity>,
 *     Integration1stHalfWithWallRiemann, etc.
 *
 *   The only version-sensitive part is TriangleMeshShapeCylinder. In many current
 *   SPHinXsys versions the constructor signature is:
 *      TriangleMeshShapeCylinder(axis_direction, radius, half_length, resolution, center)
 *   If your local version requires SimTK::UnitVec3 for the axis, replace Vecd(...) by
 *      SimTK::UnitVec3(...)
 *   in CylinderFluidShape and CylinderWallShape below.
 */

#include "sphinxsys.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace SPH;

namespace CaseParam
{
// --------------------------- Geometry ---------------------------
Real chamber_length = 2.0;          // m, main chamber length
Real chamber_radius = 0.15;         // m, main chamber radius
Real wall_thickness = 0.04;         // m, wall particle region thickness

Real side_inlet_x = 0.35;           // m, side inlet center axial location
Real side_inlet_radius = 0.045;     // m, circular side inlet radius
Real inlet_reservoir_length = 0.18; // m, external inlet reservoir length outside side wall

Real outlet_support_length = 0.16;  // m, external support region beyond rear outlet

// Cylinder mesh resolution used only by analytic mesh shapes.
int cylinder_mesh_resolution = 64;

// ----------------------- Numerical resolution --------------------
// For first validation, use a coarser spacing. Decrease to 0.01 or 0.008 later.
Real particle_spacing_ref = 0.015;  // m

// ---------------------- Gas-like fluid parameters ----------------
Real rho_f = 5.5;          // kg/m^3, hot gas density order
Real inlet_speed = 100.0;  // m/s
Real sound_speed = 1000.0; // m/s, Ma ~ 0.1 for 100 m/s
Real mu_f = 1.2e-4;        // Pa*s, hot-gas viscosity order
Real initial_pressure = 5.0e6; // Pa

// ---------------------- Time and output --------------------------
Real inlet_ramp_time = 2.0e-3; // s, fast ramp
Real end_time = 0.03;          // s, about 1.5 chamber flow-through times at 100 m/s
Real output_interval = 1.0e-3; // s
int screen_output_interval = 20;
int sorting_interval = 100;

// -------------------- Boundary/recycling layers ------------------
Real inlet_control_inside_layers = 3.0;     // inside chamber side of inlet plane
Real inlet_reservoir_layers = 8.0;          // reservoir depth measured in dp
Real outlet_sample_layers = 3.0;            // inner sample layer for free pressure
Real outlet_support_layers = 5.0;           // outside outlet support layer
Real outlet_recycle_layers = 7.0;           // recycle trigger distance outside outlet
Real backflow_damping = 0.50;               // weakly damp outlet backflow only

// If true, reset pressure/density of side reservoir particles every step.
bool strongly_reset_inlet_reservoir_state = true;
}

static inline Real clampValue(Real x, Real lo, Real hi)
{
    return std::max(lo, std::min(x, hi));
}

static inline Real smoothRamp(Real t, Real T)
{
    if (T <= TinyReal || t >= T)
        return 1.0;
    return 0.5 * (1.0 - std::cos(Pi * t / T));
}

//----------------------------------------------------------------------
// Analytic cylinder fluid shape: main cylinder + side inlet reservoir
// + outlet support cylinder. No STL input.
//----------------------------------------------------------------------
class CylinderFluidShape : public ComplexShape
{
  public:
    explicit CylinderFluidShape(const std::string &shape_name) : ComplexShape(shape_name)
    {
        using namespace CaseParam;
        const Vecd x_axis(1.0, 0.0, 0.0);
        const Vecd y_axis(0.0, 1.0, 0.0);

        // Main chamber fluid volume, 0 <= x <= L.
        add<TriangleMeshShapeCylinder>(x_axis,
                                       chamber_radius,
                                       0.5 * chamber_length,
                                       cylinder_mesh_resolution,
                                       Vecd(0.5 * chamber_length, 0.0, 0.0));

        // Side inlet reservoir tube, placed outside y = +R, axis along y.
        // It intersects the main cylinder through a circular side patch.
        add<TriangleMeshShapeCylinder>(y_axis,
                                       side_inlet_radius,
                                       0.5 * inlet_reservoir_length,
                                       cylinder_mesh_resolution,
                                       Vecd(side_inlet_x,
                                            chamber_radius + 0.5 * inlet_reservoir_length,
                                            0.0));

        // Outlet support fluid volume, x = L to x = L + outlet_support_length.
        add<TriangleMeshShapeCylinder>(x_axis,
                                       chamber_radius,
                                       0.5 * outlet_support_length,
                                       cylinder_mesh_resolution,
                                       Vecd(chamber_length + 0.5 * outlet_support_length, 0.0, 0.0));
    }
};

//----------------------------------------------------------------------
// Analytic wall shape:
//   - cylindrical wall shell around chamber,
//   - front cap at x = 0,
//   - side inlet hole cut out,
//   - rear outlet is open.
// No wall is created around the inlet reservoir or outlet support region.
//----------------------------------------------------------------------
class CylinderWallShape : public ComplexShape
{
  public:
    explicit CylinderWallShape(const std::string &shape_name) : ComplexShape(shape_name)
    {
        using namespace CaseParam;
        const Vecd x_axis(1.0, 0.0, 0.0);
        const Vecd y_axis(0.0, 1.0, 0.0);

        const Real outer_radius = chamber_radius + wall_thickness;
        const Real hole_radius = side_inlet_radius + 2.0 * particle_spacing_ref;

        // Outer closed cylinder for chamber wall.
        add<TriangleMeshShapeCylinder>(x_axis,
                                       outer_radius,
                                       0.5 * chamber_length,
                                       cylinder_mesh_resolution,
                                       Vecd(0.5 * chamber_length, 0.0, 0.0));

        // Subtract inner chamber to make a hollow shell.
        // Slightly extend the subtracting cylinder to avoid artificial caps at ends.
        subtract<TriangleMeshShapeCylinder>(x_axis,
                                            chamber_radius,
                                            0.5 * chamber_length + 1.5 * particle_spacing_ref,
                                            cylinder_mesh_resolution,
                                            Vecd(0.5 * chamber_length, 0.0, 0.0));

        // Add front cap, closing x = 0.
        add<TriangleMeshShapeCylinder>(x_axis,
                                       outer_radius,
                                       0.5 * wall_thickness,
                                       cylinder_mesh_resolution,
                                       Vecd(-0.5 * wall_thickness, 0.0, 0.0));

        // Cut side inlet tunnel through the wall and reservoir direction.
        // This removes solid particles where the fluid reservoir will be placed.
        subtract<TriangleMeshShapeCylinder>(y_axis,
                                            hole_radius,
                                            0.5 * (wall_thickness + inlet_reservoir_length + 3.0 * particle_spacing_ref),
                                            cylinder_mesh_resolution,
                                            Vecd(side_inlet_x,
                                                 chamber_radius + 0.5 * (wall_thickness + inlet_reservoir_length),
                                                 0.0));
    }
};

//----------------------------------------------------------------------
// Uniform initial pressure/density field.
//----------------------------------------------------------------------
class UniformInitialPressureField
{
  private:
    BaseParticles &particles_;
    Real *rho_;
    Real *p_;
    Real rho_ref_;
    Real c_ref_;
    Real p_init_;

  public:
    UniformInitialPressureField(FluidBody &fluid_body, Real rho_ref, Real c_ref, Real p_init)
        : particles_(fluid_body.getBaseParticles()),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_ref_(rho_ref),
          c_ref_(c_ref),
          p_init_(p_init) {}

    void exec()
    {
        const size_t total = particles_.TotalRealParticles();
        const Real rho_init = rho_ref_ + p_init_ / (c_ref_ * c_ref_);
        for (size_t i = 0; i < total; ++i)
        {
            rho_[i] = rho_init;
            p_[i] = p_init_;
        }
    }
};

//----------------------------------------------------------------------
// Analytic side inlet region and velocity condition.
// Side inlet plane is centered at (side_inlet_x, R, 0).
// Inlet inward normal points from outside to chamber: n_in = (0, -1, 0).
// Tangential directions are x and z.
//----------------------------------------------------------------------
class SideInletVelocityCondition
{
  private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *physical_time_;

    Vecd center_;
    Vecd normal_in_; // points into chamber
    Vecd tangent_u_;
    Vecd tangent_v_;
    Real radius_;
    Real inside_thickness_;
    Real reservoir_depth_;
    Real target_speed_;
    Real ramp_time_;
    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;

  public:
    SideInletVelocityCondition(FluidBody &fluid_body)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          center_(CaseParam::side_inlet_x, CaseParam::chamber_radius, 0.0),
          normal_in_(0.0, -1.0, 0.0),
          tangent_u_(1.0, 0.0, 0.0),
          tangent_v_(0.0, 0.0, 1.0),
          radius_(CaseParam::side_inlet_radius),
          inside_thickness_(CaseParam::inlet_control_inside_layers * CaseParam::particle_spacing_ref),
          reservoir_depth_(CaseParam::inlet_reservoir_layers * CaseParam::particle_spacing_ref),
          target_speed_(CaseParam::inlet_speed),
          ramp_time_(CaseParam::inlet_ramp_time),
          rho_ref_(CaseParam::rho_f),
          c_ref_(CaseParam::sound_speed),
          p_ref_(CaseParam::initial_pressure) {}

    Real currentSpeed() const
    {
        return target_speed_ * smoothRamp(*physical_time_, ramp_time_);
    }

    bool isInsideCircularPatch(const Vecd &x, Real margin = 0.0) const
    {
        Vecd r = x - center_;
        Real u = r.dot(tangent_u_);
        Real v = r.dot(tangent_v_);
        return (u * u + v * v) <= (radius_ + margin) * (radius_ + margin);
    }

    bool isInControlRegion(const Vecd &x) const
    {
        if (!isInsideCircularPatch(x, 1.5 * CaseParam::particle_spacing_ref))
            return false;

        Real d = normal_in_.dot(x - center_);
        // d < 0: outside reservoir; d > 0: just inside chamber.
        return d >= -reservoir_depth_ && d <= inside_thickness_;
    }

    void exec(Real dt = 0.0)
    {
        (void)dt;
        const Real speed = currentSpeed();
        const Real rho_init = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);
        const size_t total = particles_.TotalRealParticles();

        for (size_t i = 0; i < total; ++i)
        {
            if (!isInControlRegion(pos_[i]))
                continue;

            vel_[i] = speed * normal_in_;

            if (CaseParam::strongly_reset_inlet_reservoir_state)
            {
                Real d = normal_in_.dot(pos_[i] - center_);
                if (d < 0.0) // reservoir outside side inlet
                {
                    p_[i] = p_ref_;
                    rho_[i] = rho_init;
                }
            }
        }
    }

    const Vecd &center() const { return center_; }
    const Vecd &normalIn() const { return normal_in_; }
    const Vecd &tangentU() const { return tangent_u_; }
    const Vecd &tangentV() const { return tangent_v_; }
    Real radius() const { return radius_; }
};

//----------------------------------------------------------------------
// Free-pressure outlet: approximate zero normal pressure gradient.
// Outlet plane center is (L,0,0), outlet inward normal is (-1,0,0).
// 0 <= d <= sample_thickness: inner sample layer.
// -support_thickness <= d < 0: external support layer, set p/rho from sample.
//----------------------------------------------------------------------
class OutletFreePressureCondition
{
  private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;

    Vecd center_;
    Vecd normal_in_;  // points into chamber
    Vecd outward_;    // points out of chamber
    Real radius_;
    Real sample_thickness_;
    Real support_thickness_;
    Real rho_ref_;
    Real c_ref_;
    Real p_fallback_;

    Real sampled_p_;
    Real sampled_rho_;
    size_t sample_count_;

  public:
    OutletFreePressureCondition(FluidBody &fluid_body)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          center_(CaseParam::chamber_length, 0.0, 0.0),
          normal_in_(-1.0, 0.0, 0.0),
          outward_(1.0, 0.0, 0.0),
          radius_(CaseParam::chamber_radius),
          sample_thickness_(CaseParam::outlet_sample_layers * CaseParam::particle_spacing_ref),
          support_thickness_(CaseParam::outlet_support_layers * CaseParam::particle_spacing_ref),
          rho_ref_(CaseParam::rho_f),
          c_ref_(CaseParam::sound_speed),
          p_fallback_(CaseParam::initial_pressure),
          sampled_p_(CaseParam::initial_pressure),
          sampled_rho_(CaseParam::rho_f + CaseParam::initial_pressure / (CaseParam::sound_speed * CaseParam::sound_speed)),
          sample_count_(0) {}

    bool isInsideOutletRadius(const Vecd &x, Real margin = 0.0) const
    {
        Vecd r = x - center_;
        Real rr = r[1] * r[1] + r[2] * r[2];
        return rr <= (radius_ + margin) * (radius_ + margin);
    }

    Real signedInwardDistance(const Vecd &x) const
    {
        return normal_in_.dot(x - center_);
    }

    void sampleInnerLayer()
    {
        Real sum_p = 0.0;
        Real sum_rho = 0.0;
        size_t count = 0;
        const size_t total = particles_.TotalRealParticles();
        const Real margin = 1.5 * CaseParam::particle_spacing_ref;

        for (size_t i = 0; i < total; ++i)
        {
            if (!isInsideOutletRadius(pos_[i], margin))
                continue;

            Real d = signedInwardDistance(pos_[i]);
            if (d >= 0.0 && d <= sample_thickness_)
            {
                sum_p += p_[i];
                sum_rho += rho_[i];
                ++count;
            }
        }

        sample_count_ = count;
        if (count > 0)
        {
            sampled_p_ = sum_p / Real(count);
            sampled_rho_ = sum_rho / Real(count);
        }
        else
        {
            sampled_p_ = p_fallback_;
            sampled_rho_ = rho_ref_ + p_fallback_ / (c_ref_ * c_ref_);
        }
    }

    void applySupportLayer(Real dt = 0.0)
    {
        (void)dt;
        const size_t total = particles_.TotalRealParticles();
        const Real margin = 2.0 * CaseParam::particle_spacing_ref;

        for (size_t i = 0; i < total; ++i)
        {
            if (!isInsideOutletRadius(pos_[i], margin))
                continue;

            Real d = signedInwardDistance(pos_[i]);
            if (d < 0.0 && d >= -support_thickness_)
            {
                p_[i] = sampled_p_;
                rho_[i] = sampled_rho_;

                // Weakly damp strong backflow only; do not impose a wall condition.
                Real u_out = vel_[i].dot(outward_);
                if (u_out < 0.0)
                {
                    vel_[i] -= CaseParam::backflow_damping * u_out * outward_;
                }
            }
        }
    }

    void exec(Real dt = 0.0)
    {
        sampleInnerLayer();
        applySupportLayer(dt);
    }

    Real sampledPressure() const { return sampled_p_; }
    Real sampledDensity() const { return sampled_rho_; }
    size_t sampleCount() const { return sample_count_; }
};

//----------------------------------------------------------------------
// Outlet-to-side-inlet particle recycler.
// It precomputes reservoir slots outside side inlet, then moves particles
// passing x > L + recycle_offset to these slots. No deletion or creation.
//----------------------------------------------------------------------
class OutletToSideInletRecycler
{
  private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *rho_;
    Real *p_;
    Real *physical_time_;

    Vecd inlet_center_;
    Vecd inlet_normal_in_;
    Vecd inlet_tangent_u_;
    Vecd inlet_tangent_v_;
    Real inlet_radius_;

    Vecd outlet_center_;
    Vecd outlet_normal_in_;
    Real outlet_radius_;
    Real recycle_offset_;

    Real rho_ref_;
    Real c_ref_;
    Real p_ref_;
    Real inlet_speed_;
    Real ramp_time_;

    StdVec<Vecd> slots_;
    size_t slot_cursor_;
    size_t recycled_last_step_;
    size_t recycled_total_;

  public:
    OutletToSideInletRecycler(FluidBody &fluid_body)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          rho_(particles_.getVariableDataByName<Real>("Density")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          physical_time_(fluid_body.getSPHSystem().getSystemVariableDataByName<Real>("PhysicalTime")),
          inlet_center_(CaseParam::side_inlet_x, CaseParam::chamber_radius, 0.0),
          inlet_normal_in_(0.0, -1.0, 0.0),
          inlet_tangent_u_(1.0, 0.0, 0.0),
          inlet_tangent_v_(0.0, 0.0, 1.0),
          inlet_radius_(CaseParam::side_inlet_radius),
          outlet_center_(CaseParam::chamber_length, 0.0, 0.0),
          outlet_normal_in_(-1.0, 0.0, 0.0),
          outlet_radius_(CaseParam::chamber_radius),
          recycle_offset_(CaseParam::outlet_recycle_layers * CaseParam::particle_spacing_ref),
          rho_ref_(CaseParam::rho_f),
          c_ref_(CaseParam::sound_speed),
          p_ref_(CaseParam::initial_pressure),
          inlet_speed_(CaseParam::inlet_speed),
          ramp_time_(CaseParam::inlet_ramp_time),
          slot_cursor_(0),
          recycled_last_step_(0),
          recycled_total_(0)
    {
        buildReservoirSlots();
    }

    void buildReservoirSlots()
    {
        slots_.clear();
        const Real dp = CaseParam::particle_spacing_ref;
        const int layers = std::max(2, int(std::ceil(CaseParam::inlet_reservoir_layers)));
        const Real r = inlet_radius_ - 0.75 * dp;
        const Real du = dp;
        const Real dv = dp;

        for (int layer = 0; layer < layers; ++layer)
        {
            Real depth = (1.5 + Real(layer)) * dp;
            Real shift_u = (layer % 2) ? 0.5 * dp : 0.0;
            Real shift_v = ((layer / 2) % 2) ? 0.5 * dp : 0.0;

            for (Real u = -r; u <= r + 0.5 * dp; u += du)
            {
                for (Real v = -r; v <= r + 0.5 * dp; v += dv)
                {
                    Real us = u + shift_u;
                    Real vs = v + shift_v;
                    if (us * us + vs * vs > r * r)
                        continue;

                    // Outside side inlet is -n_in direction.
                    Vecd x = inlet_center_ + us * inlet_tangent_u_ + vs * inlet_tangent_v_ - depth * inlet_normal_in_;
                    slots_.push_back(x);
                }
            }
        }

        if (slots_.empty())
        {
            // Fallback: one slot along inlet axis.
            slots_.push_back(inlet_center_ - 2.0 * dp * inlet_normal_in_);
        }

        std::cout << "[Recycler] inlet reservoir slots = " << slots_.size() << std::endl;
    }

    bool isRecycleCandidate(const Vecd &x) const
    {
        // recycle if particle moves sufficiently outside rear outlet.
        Real d = outlet_normal_in_.dot(x - outlet_center_); // d < 0 outside rear outlet
        if (d >= -recycle_offset_)
            return false;

        Real rr = x[1] * x[1] + x[2] * x[2];
        // allow some radial margin in outlet support before recycling.
        Real r_limit = outlet_radius_ + 3.0 * CaseParam::particle_spacing_ref;
        return rr <= r_limit * r_limit;
    }

    void recycleParticle(size_t i)
    {
        Vecd slot = slots_[slot_cursor_ % slots_.size()];
        slot_cursor_++;

        // Tiny deterministic jitter to avoid repeated perfect lattice imprint.
        // Keep it very small relative to dp.
        const Real dp = CaseParam::particle_spacing_ref;
        Real a = Real((slot_cursor_ * 1103515245u + 12345u) & 0xffffu) / Real(0xffffu) - 0.5;
        Real b = Real((slot_cursor_ * 1664525u + 1013904223u) & 0xffffu) / Real(0xffffu) - 0.5;
        slot += (0.05 * dp * a) * inlet_tangent_u_ + (0.05 * dp * b) * inlet_tangent_v_;

        Real speed = inlet_speed_ * smoothRamp(*physical_time_, ramp_time_);
        Real rho_init = rho_ref_ + p_ref_ / (c_ref_ * c_ref_);

        pos_[i] = slot;
        vel_[i] = speed * inlet_normal_in_;
        p_[i] = p_ref_;
        rho_[i] = rho_init;
    }

    void exec()
    {
        recycled_last_step_ = 0;
        const size_t total = particles_.TotalRealParticles();
        for (size_t i = 0; i < total; ++i)
        {
            if (isRecycleCandidate(pos_[i]))
            {
                recycleParticle(i);
                recycled_last_step_++;
            }
        }
        recycled_total_ += recycled_last_step_;
    }

    size_t recycledLastStep() const { return recycled_last_step_; }
    size_t recycledTotal() const { return recycled_total_; }
    size_t slotCount() const { return slots_.size(); }
};

//----------------------------------------------------------------------
// Basic diagnostics.
//----------------------------------------------------------------------
class CylinderCaseDiagnostic
{
  private:
    BaseParticles &particles_;
    Vecd *pos_;
    Vecd *vel_;
    Real *p_;
    Real *rho_;

  public:
    explicit CylinderCaseDiagnostic(FluidBody &fluid_body)
        : particles_(fluid_body.getBaseParticles()),
          pos_(particles_.ParticlePositions()),
          vel_(particles_.getVariableDataByName<Vecd>("Velocity")),
          p_(particles_.getVariableDataByName<Real>("Pressure")),
          rho_(particles_.getVariableDataByName<Real>("Density")) {}

    void print(size_t ite, Real time, const OutletFreePressureCondition &outlet, const OutletToSideInletRecycler &recycler) const
    {
        size_t total = particles_.TotalRealParticles();
        Real max_speed = 0.0;
        Real min_p = std::numeric_limits<Real>::max();
        Real max_p = -std::numeric_limits<Real>::max();
        Real mean_p = 0.0;

        for (size_t i = 0; i < total; ++i)
        {
            max_speed = std::max(max_speed, vel_[i].norm());
            min_p = std::min(min_p, p_[i]);
            max_p = std::max(max_p, p_[i]);
            mean_p += p_[i];
        }
        mean_p /= Real(std::max<size_t>(1, total));

        std::cout << std::fixed << std::setprecision(8)
                  << "[Diag] N=" << ite
                  << ", t=" << time
                  << ", particles=" << total
                  << ", max|v|=" << max_speed
                  << ", mean_p=" << mean_p
                  << ", min_p=" << min_p
                  << ", max_p=" << max_p
                  << ", outlet_sample_p=" << outlet.sampledPressure()
                  << ", outlet_samples=" << outlet.sampleCount()
                  << ", recycled_last=" << recycler.recycledLastStep()
                  << ", recycled_total=" << recycler.recycledTotal()
                  << std::endl;
    }
};

int main(int ac, char *av[])
{
    using namespace CaseParam;

    const Real dp = particle_spacing_ref;
    const Real domain_margin = 6.0 * dp;

    // Domain bounds include side inlet reservoir and outlet support.
    Vecd lower_bound(-wall_thickness - domain_margin,
                     -chamber_radius - wall_thickness - domain_margin,
                     -chamber_radius - wall_thickness - domain_margin);

    Vecd upper_bound(chamber_length + outlet_support_length + domain_margin,
                     chamber_radius + inlet_reservoir_length + wall_thickness + domain_margin,
                     chamber_radius + wall_thickness + domain_margin);

    SPHSystem system(BoundingBoxd(lower_bound, upper_bound), dp);
    system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<CylinderFluidShape>("CylinderFluidShape");
    auto wall_shape = makeShared<CylinderWallShape>("CylinderWallShape");

    FluidBody fluid_body(system, fluid_shape);
    SolidBody wall_body(system, wall_shape);

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(rho_f, sound_speed), mu_f);
    fluid_body.generateParticles<BaseParticles, Lattice>();

    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    InnerRelation fluid_inner(fluid_body);
    ContactRelation fluid_wall_contact(fluid_body, {&wall_body});
    ComplexRelation fluid_complex(fluid_inner, fluid_wall_contact);

    SimpleDynamics<NormalDirectionFromBodyShape> wall_normal_direction(wall_body);

    Dynamics1Level<fluid_dynamics::Integration1stHalfWithWallRiemann>
        pressure_relaxation(fluid_inner, fluid_wall_contact);
    Dynamics1Level<fluid_dynamics::Integration2ndHalfWithWallNoRiemann>
        density_relaxation(fluid_inner, fluid_wall_contact);

    InteractionWithUpdate<fluid_dynamics::DensitySummationComplex>
        update_density_by_summation(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::ViscousForceWithWall>
        viscous_force(fluid_inner, fluid_wall_contact);
    InteractionWithUpdate<fluid_dynamics::TransportVelocityCorrectionComplex<AllParticles>>
        transport_velocity_correction(fluid_inner, fluid_wall_contact);

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep>
        get_fluid_advection_time_step_size(fluid_body, inlet_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    ParticleSorting particle_sorting(fluid_body);

    UniformInitialPressureField initialize_pressure(fluid_body, rho_f, sound_speed, initial_pressure);
    SideInletVelocityCondition inlet_velocity_condition(fluid_body);
    OutletFreePressureCondition outlet_free_pressure_condition(fluid_body);
    OutletToSideInletRecycler outlet_to_inlet_recycler(fluid_body);
    CylinderCaseDiagnostic diagnostic(fluid_body);

    BodyStatesRecordingToVtp write_result(system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Real>(fluid_body, "Density");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");

    std::cout << std::fixed << std::setprecision(8)
              << "[Case] Analytic cylinder recycling test" << std::endl
              << "[Case] L=" << chamber_length
              << ", R=" << chamber_radius
              << ", dp=" << particle_spacing_ref
              << ", inlet_speed=" << inlet_speed
              << ", c=" << sound_speed
              << ", p0=" << initial_pressure << std::endl
              << "[Case] side inlet center=(" << side_inlet_x << ", " << chamber_radius << ", 0), radius=" << side_inlet_radius << std::endl
              << "[Case] outlet support length=" << outlet_support_length
              << ", recycle offset=" << outlet_recycle_layers * dp << std::endl;

    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();
    initialize_pressure.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile(0);

    while (physical_time < end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < output_interval && physical_time < end_time)
        {
            Real dt_to_output = output_interval - integration_time;
            Real dt_to_end = end_time - physical_time;
            Real Dt = SMIN(get_fluid_advection_time_step_size.exec(), SMIN(dt_to_output, dt_to_end));

            // Configuration-dependent forces.
            update_density_by_summation.exec();
            outlet_free_pressure_condition.exec(0.0);
            inlet_velocity_condition.exec(0.0);
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                // Apply inlet/free-outlet before and after pressure update.
                inlet_velocity_condition.exec(dt);
                outlet_free_pressure_condition.exec(dt);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);

                inlet_velocity_condition.exec(dt);
                outlet_free_pressure_condition.exec(dt);

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // Move outlet particles to side inlet reservoir. No deletion, no creation.
            outlet_to_inlet_recycler.exec();
            inlet_velocity_condition.exec(0.0);

            // Moved particles require cell linked list/configuration update before next interaction.
            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % sorting_interval == 0 && number_of_iterations != 0)
            {
                particle_sorting.exec();
            }

            if (number_of_iterations % screen_output_interval == 0)
            {
                std::cout << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
                diagnostic.print(number_of_iterations, physical_time,
                                 outlet_free_pressure_condition, outlet_to_inlet_recycler);
            }

            number_of_iterations++;
        }

        write_result.writeToFile();
    }

    return 0;
}
