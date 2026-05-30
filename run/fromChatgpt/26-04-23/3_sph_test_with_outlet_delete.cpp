#include "sphinxsys.h"
#include "surfaceMesh.hpp"
#include "sph_parameters.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

using namespace SPH;

namespace CaseParam
{
    //==================== 物性与时间控制 ====================
    Real rho_f = 5.5;
    Real inlet_speed = 100.0;
    Real sound_speed_ratio = 10.0;
    Real mu_f = 5e-5;
    Real inlet_ramp_time = 2.0;

    Real end_time = 0.5;
    Real output_interval = 0.01;

    //==================== 网格与输出控制 ====================
    Real reference_resolution_divisor = 100.0;
    int sorting_interval = 100;
    int screen_output_interval = 100;

    //==================== 入口速度方向 ====================
    // 默认沿 +x 方向；程序中会自动单位化。
    Vecd inlet_direction_raw(1.0, 0.0, 0.0);

    //==================== 出口删除层设置 ====================
    // 当前版本采用轴对齐的 x 向出口删除盒。
    // 对于你现在这个圆柱沿 x 方向布置的算例是合适的。
    Real outlet_buffer_cells = 4.0;
}

class StlShape : public ComplexShape
{
public:
    explicit StlShape(const std::string &filename, Real scale, const std::string &shape_name)
        : ComplexShape(shape_name)
    {
        Vecd translation = Vecd::Zero();
        add<TriangleMeshShapeSTL>(filename, translation, scale);
    }
};

class InletCondition : public fluid_dynamics::FlowVelocityBuffer
{
private:
    Vecd inlet_direction_;
    Real u_ave_, u_ref_, t_ref_;
    Real *physical_time_;

public:
    InletCondition(BodyPartByCell &constrained_region, const Vecd &inlet_direction, Real u_ref, Real t_ref)
        : fluid_dynamics::FlowVelocityBuffer(constrained_region),
          u_ave_(0.0),
          u_ref_(u_ref),
          t_ref_(t_ref),
          physical_time_(sph_system_->getSystemVariableDataByName<Real>("PhysicalTime"))
    {
        Real nrm = inlet_direction.norm();
        inlet_direction_ = (nrm > TinyReal) ? inlet_direction / nrm : Vecd(1.0, 0.0, 0.0);
    }

    Vecd getTargetVelocity(Vecd &position, Vecd &velocity) override
    {
        return u_ave_ * inlet_direction_;
    }

    void setupDynamics(Real dt = 0.0) override
    {
        Real run_time = *physical_time_;
        u_ave_ = (run_time < t_ref_)
                     ? 0.5 * u_ref_ * (1.0 - cos(Pi * run_time / t_ref_))
                     : u_ref_;
    }
};

template <class Kernel, class Index>
static inline std::pair<Vec3d, Vec3d> scaledBoundingBox(const SurfaceMesh<Kernel, Index> &mesh, Real scale)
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

    // 这里仍然沿用你现有的参数字段命名。
    // 其中 filename_input_inlet 需要你在 SPH_Parameters 中自行新增并读取。
    const std::string fluid_stl = parameters.filename_input_fluid;
    const std::string wall_stl = parameters.filename_input_solid;
    const std::string inlet_stl = parameters.filename_input_inlet;

    const Real length_scale = parameters.lengthScale;
    const Real margin = Real(parameters.margin);

    //==================== 读取 STL 并计算包围盒 ====================
    SurfaceMesh<Kernel, Index> fluid_mesh = SurfaceMesh<Kernel, Index>::loadSTL(fluid_stl);
    SurfaceMesh<Kernel, Index> wall_mesh = SurfaceMesh<Kernel, Index>::loadSTL(wall_stl);
    SurfaceMesh<Kernel, Index> inlet_mesh = SurfaceMesh<Kernel, Index>::loadSTL(inlet_stl);

    auto fluid_bbox = scaledBoundingBox(fluid_mesh, length_scale);
    auto wall_bbox = scaledBoundingBox(wall_mesh, length_scale);
    auto inlet_bbox = scaledBoundingBox(inlet_mesh, length_scale);

    Vec3d bbox_min(
        std::min(std::min(fluid_bbox.first[0], wall_bbox.first[0]), inlet_bbox.first[0]) - margin,
        std::min(std::min(fluid_bbox.first[1], wall_bbox.first[1]), inlet_bbox.first[1]) - margin,
        std::min(std::min(fluid_bbox.first[2], wall_bbox.first[2]), inlet_bbox.first[2]) - margin);

    Vec3d bbox_max(
        std::max(std::max(fluid_bbox.second[0], wall_bbox.second[0]), inlet_bbox.second[0]) + margin,
        std::max(std::max(fluid_bbox.second[1], wall_bbox.second[1]), inlet_bbox.second[1]) + margin,
        std::max(std::max(fluid_bbox.second[2], wall_bbox.second[2]), inlet_bbox.second[2]) + margin);

    Real global_resolution = (bbox_max - bbox_min).norm() / CaseParam::reference_resolution_divisor;
    Real c_f = CaseParam::sound_speed_ratio * CaseParam::inlet_speed;

    //==================== 系统与 body ====================
    SPHSystem system(BoundingBoxd(bbox_min, bbox_max), global_resolution);
    system.handleCommandlineOptions(ac, av);

    FluidBody fluid_body(system, makeShared<StlShape>(fluid_stl, length_scale, "fluidBody"));
    SolidBody wall_body(system, makeShared<StlShape>(wall_stl, length_scale, "wallBody"));

    fluid_body.defineClosure<WeaklyCompressibleFluid, Viscosity>(
        ConstructArgs(CaseParam::rho_f, c_f), CaseParam::mu_f);
    fluid_body.generateParticles<BaseParticles, Lattice>();

    wall_body.defineMaterial<Solid>();
    wall_body.generateParticles<BaseParticles, Lattice>();

    //==================== 邻接关系 ====================
    InnerRelation fluid_inner(fluid_body);
    ContactRelation fluid_wall_contact(fluid_body, {&wall_body});
    ComplexRelation fluid_complex(fluid_inner, fluid_wall_contact);

    //==================== 预处理与流体动力学 ====================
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
    InteractionDynamics<fluid_dynamics::VorticityInner> compute_vorticity(fluid_inner);

    ReduceDynamics<fluid_dynamics::AdvectionViscousTimeStep>
        get_fluid_advection_time_step_size(fluid_body, CaseParam::inlet_speed);
    ReduceDynamics<fluid_dynamics::AcousticTimeStep>
        get_fluid_time_step_size(fluid_body);

    ParticleSorting particle_sorting(fluid_body);

    //==================== 复杂曲面入口：STL 薄层速度约束 ====================
    BodyRegionByCell inlet_buffer(
        fluid_body,
        makeShared<StlShape>(inlet_stl, length_scale, "inletBuffer"));

    SimpleDynamics<InletCondition> inlet_condition(
        inlet_buffer,
        CaseParam::inlet_direction_raw,
        CaseParam::inlet_speed,
        CaseParam::inlet_ramp_time);

    //==================== 轴对齐出口：删除区 ====================
    // 注意：这里不使用 outlet STL，而是根据 fluid STL 的 x 向末端自动构造删除区。
    // 这是因为你当前安装的 SPHinXsys 版本中，
    // DisposerOutflowDeletion 只接受 AlignedBoxByCell。
    Real outlet_thickness = CaseParam::outlet_buffer_cells * global_resolution;

    Vecd outlet_center(
        fluid_bbox.second[0] - 0.5 * outlet_thickness,
        0.5 * (fluid_bbox.first[1] + fluid_bbox.second[1]),
        0.5 * (fluid_bbox.first[2] + fluid_bbox.second[2]));

    Vecd outlet_halfsize(
        0.5 * outlet_thickness,
        0.5 * (fluid_bbox.second[1] - fluid_bbox.first[1]),
        0.5 * (fluid_bbox.second[2] - fluid_bbox.first[2]));

    AlignedBox outlet_aligned_box(xAxis, Transform(outlet_center), outlet_halfsize);
    AlignedBoxByCell outlet_buffer(fluid_body, outlet_aligned_box);

    SimpleDynamics<fluid_dynamics::DisposerOutflowDeletion>
        outlet_deletion(outlet_buffer);

    //==================== 输出 ====================
    BodyStatesRecordingToVtp write_result(system);

    //==================== 初始化 ====================
    system.initializeSystemCellLinkedLists();
    system.initializeSystemConfigurations();
    wall_normal_direction.exec();

    Real &physical_time = *system.getSystemVariableDataByName<Real>("PhysicalTime");
    size_t number_of_iterations = 0;

    write_result.writeToFile(0);

    //==================== 主循环 ====================
    while (physical_time < CaseParam::end_time)
    {
        Real integration_time = 0.0;

        while (integration_time < CaseParam::output_interval &&
               physical_time < CaseParam::end_time)
        {
            // 本轮最多只能推进到：输出时刻 or 总终止时刻
            Real dt_to_output = CaseParam::output_interval - integration_time;
            Real dt_to_end = CaseParam::end_time - physical_time;
            Real Dt_limit = SMIN(dt_to_output, dt_to_end);

            Real Dt = SMIN(get_fluid_advection_time_step_size.exec(), Dt_limit);

            update_density_by_summation.exec();
            viscous_force.exec();
            transport_velocity_correction.exec();

            Real relaxation_time = 0.0;
            size_t inner_ite_dt = 0;

            while (relaxation_time < Dt)
            {
                Real dt = SMIN(get_fluid_time_step_size.exec(), Dt - relaxation_time);

                pressure_relaxation.exec(dt);
                density_relaxation.exec(dt);
                inlet_condition.exec(dt);

                relaxation_time += dt;
                integration_time += dt;
                physical_time += dt;
                inner_ite_dt++;
            }

            // 关键修改：在外层步末删除进入后端出口缓冲区的粒子
            outlet_deletion.exec();

            if (number_of_iterations % CaseParam::sorting_interval == 0 &&
                number_of_iterations != 0)
            {
                particle_sorting.exec();
            }

            fluid_body.updateCellLinkedList();
            wall_body.updateCellLinkedList();
            fluid_complex.updateConfiguration();

            if (number_of_iterations % CaseParam::screen_output_interval == 0)
            {
                std::cout << std::fixed << std::setprecision(9)
                          << "N=" << number_of_iterations
                          << ", Time=" << physical_time
                          << ", Dt=" << Dt
                          << ", inner_ite=" << inner_ite_dt
                          << std::endl;
            }

            number_of_iterations++;
        }

        compute_vorticity.exec();
        write_result.writeToFile();
    }

    return 0;
}
