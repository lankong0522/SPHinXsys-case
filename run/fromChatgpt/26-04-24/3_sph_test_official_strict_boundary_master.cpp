#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace SPH;

namespace CaseParam
{
    Real rho_f = 5.5;
    Real inlet_speed = 100.0;
    Real outlet_pressure = 0.0;       // 固定出口表压
    Real sound_speed_ratio = 20.0;
    Real mu_f = 5e-5;
    Real inlet_ramp_time = 2.0;

    Real end_time = 3.0;
    Real output_interval = 0.01;
    Real reference_resolution_divisor = 100.0;

    // 官方双向缓冲区通常建议 2~4 个粒子间距；这里取 3dp
    Real bidirectional_buffer_length_ratio = 3.0;
    Real cross_section_expand_factor = 1.02;

    int sorting_interval = 100;
    int screen_output_interval = 20;
}

class StlClosedVolumeShape : public ComplexShape
{
public:
    explicit StlClosedVolumeShape(const std::string &shape_name,
                                  const std::string &filename,
                                  Real scale)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(filename, translation, scale);
    }
};

/**
 * 采用官方严格边界（BidirectionalBoundaryCK）时，入口条件建议尽量写成
 * 沿缓冲区主轴的速度处方。这个版本假设主流方向为 +x，与原程序的出口假设一致。
 * 若你的真实主轴不是 x，请把 xAxis 改成实际轴，并同步修改几何中心计算。
 */
class AxialInflowVelocityPrescribed : public VelocityPrescribed<>
{
public:
    AxialInflowVelocityPrescribed(Real target_speed, Real ramp_time)
        : VelocityPrescribed<>(),
          target_speed_(target_speed),
          ramp_time_(ramp_time)
    {
    }

    Real getAxisVelocity(const Vecd & /*input_position*/,
                         const Real & /*input_axis_velocity*/,
                         Real time)
    {
        if (time < ramp_time_)
        {
            return 0.5 * target_speed_ * (1.0 - cos(Pi * time / ramp_time_));
        }
        return target_speed_;
    }

private:
    Real target_speed_, ramp_time_;
};

template <class Kernel, class Index>
static inline std::pair<Vec3d, Vec3d>
scaledBoundingBox(const SurfaceMesh<Kernel, Index> &mesh, Real scale)
{
    auto bbox = mesh.boundingBox();
    Vec3d bmin(Real(bbox.first.x()), Real(bbox.first.y()), Real(bbox.first.z()));
    Vec3d bmax(Real(bbox.second.x()), Real(bbox.second.y()), Real(bbox.second.z()));
    bmin *= scale;
    bmax *= scale;
    return {bmin, bmax};
}

int main(int ac, char *av[])
{
    using Kernel = float;
    using Index = int;

    SPH_Parameters<Kernel, Index> parameters("../input/sph_parameter.in");

    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string wall_stl = parameters.filename_input_solid;
    const std::string inlet_stl = parameters.filename_input_inlet;
    const std::string outlet_stl = parameters.filename_input_outlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> wall_mesh = SurfaceMesh<Kernel, Index>::loadSTL(wall_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_stl);
    SurfaceMesh<Kernel, Index> outlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(outlet_stl);

    auto fluid_bbox = scaledBoundingBox(fluid_mesh, length_scale);
    auto wall_bbox = scaledBoundingBox(wall_mesh, length_scale);
    auto inlet_bbox = scaledBoundingBox(inlet_mesh, length_scale);
    auto outlet_bbox = scaledBoundingBox(outlet_mesh, length_scale);

    Vec3d bbox_min(
        std::min(std::min(fluid_bbox.first[0], wall_bbox.first[0]), std::min(inlet_bbox.first[0], outlet_bbox.first[0])) - margin,
        std::min(std::min(fluid_bbox.first[1], wall_bbox.first[1]), std::min(inlet_bbox.first[1], outlet_bbox.first[1])) - margin,
        std::min(std::min(fluid_bbox.first[2], wall_bbox.first[2]), std::min(inlet_bbox.first[2], outlet_bbox.first[2])) - margin);

    Vec3d bbox_max(
        std::max(std::max(fluid_bbox.second[0], wall_bbox.second[0]), std::max(inlet_bbox.second[0], outlet_bbox.second[0])) + margin,
        std::max(std::max(fluid_bbox.second[1], wall_bbox.second[1]), std::max(inlet_bbox.second[1], outlet_bbox.second[1])) + margin,
        std::max(std::max(fluid_bbox.second[2], wall_bbox.second[2]), std::max(inlet_bbox.second[2], outlet_bbox.second[2])) + margin);

    Real global_resolution = (bbox_max - bbox_min).norm() / CaseParam::reference_resolution_divisor;
    Real c_f = CaseParam::sound_speed_ratio * CaseParam::inlet_speed;

    SPHSystem sph_system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    sph_system.handleCommandlineOptions(ac, av);

    auto fluid_shape = makeShared<StlClosedVolumeShape>("FluidBodyShape", fluid_stl, length_scale);
    auto wall_shape = makeShared<StlClosedVolumeShape>("WallBodyShape", wall_stl, length_scale);

    FluidBody fluid_body(sph_system, fluid_shape);
    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);

    // 官方双向边界需要预留一定粒子冗余。
    ParticleBuffer<ReserveSizeFactor> particle_buffer(0.8);
    fluid_body.generateParticlesWithReserve<BaseParticles, Lattice>(particle_buffer);

    SolidBody wall_body(sph_system, wall_shape);
    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    // ------------------------------
    // 构造官方双向缓冲区（按 x 轴主流方向）
    // ------------------------------
    Real buffer_length = CaseParam::bidirectional_buffer_length_ratio * global_resolution;

    Real inlet_plane_x = 0.5 * (inlet_bbox.first[0] + inlet_bbox.second[0]);
    Real outlet_plane_x = 0.5 * (outlet_bbox.first[0] + outlet_bbox.second[0]);

    Vec3d inlet_buffer_center(
        inlet_plane_x + 0.5 * buffer_length,
        0.5 * (inlet_bbox.first[1] + inlet_bbox.second[1]),
        0.5 * (inlet_bbox.first[2] + inlet_bbox.second[2]));

    Vec3d outlet_buffer_center(
        outlet_plane_x - 0.5 * buffer_length,
        0.5 * (outlet_bbox.first[1] + outlet_bbox.second[1]),
        0.5 * (outlet_bbox.first[2] + outlet_bbox.second[2]));

    Vec3d inlet_buffer_halfsize(
        0.5 * buffer_length,
        0.5 * (inlet_bbox.second[1] - inlet_bbox.first[1]) * CaseParam::cross_section_expand_factor,
        0.5 * (inlet_bbox.second[2] - inlet_bbox.first[2]) * CaseParam::cross_section_expand_factor);

    Vec3d outlet_buffer_halfsize(
        0.5 * buffer_length,
        0.5 * (outlet_bbox.second[1] - outlet_bbox.first[1]) * CaseParam::cross_section_expand_factor,
        0.5 * (outlet_bbox.second[2] - outlet_bbox.first[2]) * CaseParam::cross_section_expand_factor);

    AlignedBoxByCell inlet_bidirectional_buffer(
        fluid_body,
        AlignedBox(xAxis, Transform(inlet_buffer_center), inlet_buffer_halfsize));

    // 说明：官方 2D 例子会对右端缓冲区做 180° 旋转。
    // 这里为了尽量保持跨版本可编译性，先使用不带显式旋转的 3D Transform。
    // 若你本地最新版支持 3D 旋转构造，可把这里替换为“绕 y 轴旋转 Pi”版本。
    AlignedBoxByCell outlet_bidirectional_buffer(
        fluid_body,
        AlignedBox(xAxis, Transform(outlet_buffer_center), outlet_buffer_halfsize));

    inlet_bidirectional_buffer.writeShapeProxy();
    outlet_bidirectional_buffer.writeShapeProxy();

    // ------------------------------
    // 关系与数值方法：采用官方较新的 CK / BidirectionalBoundary 结构
    // ------------------------------
    Inner<> fluid_inner(fluid_body);
    Contact<> fluid_wall_contact(fluid_body, {&wall_body});

    UpdateCellLinkedList<MainExecutionPolicy, RealBody> fluid_cell_linked_list(fluid_body);
    UpdateCellLinkedList<MainExecutionPolicy, RealBody> wall_cell_linked_list(wall_body);
    UpdateRelation<MainExecutionPolicy, Inner<>, Contact<>> fluid_complex_update(fluid_inner, fluid_wall_contact);

    ParticleSortCK<MainExecutionPolicy> particle_sort(fluid_body);

    StateDynamics<execution::ParallelPolicy, NormalFromBodyShapeCK> wall_normal_direction(wall_body);
    StateDynamics<MainExecutionPolicy, fluid_dynamics::AdvectionStepSetup> fluid_advection_step_setup(fluid_body);
    StateDynamics<MainExecutionPolicy, fluid_dynamics::UpdateParticlePosition> fluid_update_particle_position(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, LinearCorrectionMatrixComplex>
        fluid_linear_correction_matrix(DynamicsArgs(fluid_inner, 0.5), fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticStep1stHalfWithWallRiemannCorrectionCK>
        pressure_relaxation(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticStep2ndHalfWithWallNoRiemannCK>
        density_relaxation(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::DensitySummationCK<Inner<>, Contact<>>>
        update_density_by_summation(fluid_inner, fluid_wall_contact);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::DensityRegularization<SPHBody, Internal, ExcludeBufferParticles>>
        density_regularization(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::FreeSurfaceIndicationComplexSpatialTemporalCK>
        fluid_boundary_indicator(fluid_inner, fluid_wall_contact);

    InteractionDynamicsCK<MainExecutionPolicy, KernelGradientIntegralCorrectedComplex>
        kernel_gradient_integral(fluid_inner, fluid_wall_contact);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::TransportVelocityCorrectionCK<SPHBody, TruncatedLinear, BulkParticles>>
        transport_velocity_correction(fluid_body);

    ReduceDynamicsCK<MainExecutionPolicy, fluid_dynamics::AdvectionTimeStepCK>
        get_fluid_advection_time_step_size(fluid_body, CaseParam::inlet_speed);

    ReduceDynamicsCK<MainExecutionPolicy, fluid_dynamics::AcousticTimeStepCK<>>
        get_fluid_time_step_size(fluid_body);

    InteractionDynamicsCK<MainExecutionPolicy, fluid_dynamics::ViscousForceWithWallCK>
        viscous_force(fluid_inner, fluid_wall_contact);

    // 入口：官方双向速度边界
    fluid_dynamics::BidirectionalBoundaryCK<MainExecutionPolicy, LinearCorrectionCK, AxialInflowVelocityPrescribed>
        inlet_bidirectional_condition(inlet_bidirectional_buffer,
                                      CaseParam::inlet_speed,
                                      CaseParam::inlet_ramp_time);

    // 出口：官方双向固定压力边界
    fluid_dynamics::BidirectionalBoundaryCK<MainExecutionPolicy, LinearCorrectionCK, PressurePrescribed<>>
        outlet_bidirectional_condition(outlet_bidirectional_buffer,
                                       CaseParam::outlet_pressure);

    StateDynamics<MainExecutionPolicy, fluid_dynamics::OutflowParticleDeletion>
        outflow_particle_deletion(fluid_body);

    BodyStatesRecordingToVtpCK<MainExecutionPolicy> write_result(sph_system);
    write_result.addToWrite<Real>(fluid_body, "Pressure");
    write_result.addToWrite<Vecd>(fluid_body, "Velocity");
    write_result.addToWrite<int>(fluid_body, "BufferIndicator");

    wall_normal_direction.exec();
    fluid_cell_linked_list.exec();
    wall_cell_linked_list.exec();
    fluid_complex_update.exec();

    fluid_boundary_indicator.exec();
    inlet_bidirectional_condition.tagBufferParticles();
    outlet_bidirectional_condition.tagBufferParticles();

    SingularVariable<Real> *sv_physical_time = sph_system.getSystemVariableByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile();

    while (sv_physical_time->getValue() < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval &&
               sv_physical_time->getValue() < CaseParam::end_time)
        {
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - sv_physical_time->getValue();
            Real output_limited_dt = SMIN(dt_to_output, dt_to_end);

            update_density_by_summation.exec();
            density_regularization.exec();
            fluid_advection_step_setup.exec();
            fluid_linear_correction_matrix.exec();
            kernel_gradient_integral.exec();
            transport_velocity_correction.exec();
            viscous_force.exec();

            Real advection_dt = SMIN(get_fluid_advection_time_step_size.exec(), output_limited_dt);

            Real relaxation_time = 0.0;
            Real acoustic_dt = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < advection_dt)
            {
                acoustic_dt = SMIN(get_fluid_time_step_size.exec(), advection_dt - relaxation_time);

                pressure_relaxation.exec(acoustic_dt);
                inlet_bidirectional_condition.applyBoundaryCondition(acoustic_dt);
                outlet_bidirectional_condition.applyBoundaryCondition(acoustic_dt);
                density_relaxation.exec(acoustic_dt);

                relaxation_time += acoustic_dt;
                integration_time += acoustic_dt;
                sv_physical_time->incrementValue(acoustic_dt);
                inner_ite_dt++;
            }

            fluid_update_particle_position.exec();

            // 官方严格边界的关键步骤：边界补粒子、标记外流粒子、统一删除
            inlet_bidirectional_condition.injectParticles();
            outlet_bidirectional_condition.injectParticles();
            inlet_bidirectional_condition.indicateOutFlowParticles();
            outlet_bidirectional_condition.indicateOutFlowParticles();
            outflow_particle_deletion.exec();

            if (number_of_iterations % CaseParam::sorting_interval == 0 &&
                number_of_iterations != 0)
            {
                particle_sort.exec();
            }

            fluid_cell_linked_list.exec();
            wall_cell_linked_list.exec();
            fluid_complex_update.exec();

            fluid_boundary_indicator.exec();
            inlet_bidirectional_condition.tagBufferParticles();
            outlet_bidirectional_condition.tagBufferParticles();

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << sv_physical_time->getValue()
                          << ", Dt=" << advection_dt
                          << ", dt=" << acoustic_dt
                          << ", inner_ite=" << inner_ite_dt
                          << ", RealParticles=" << fluid_body.getBaseParticles().TotalRealParticles()
                          << std::endl;
            }

            number_of_iterations++;
        }

        write_result.writeToFile();
    }

    return 0;
}
