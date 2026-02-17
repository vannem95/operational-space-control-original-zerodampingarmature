#include <filesystem>
#include <cmath>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iostream>

#include "absl/status/status.h"
#include "absl/log/absl_check.h"
#include "rules_cc/cc/runfiles/runfiles.h"

#include "mujoco/mujoco.h"
#include "Eigen/Dense"
#include "GLFW/glfw3.h"

#include "operational-space-control/walter_sr/aliases.h"
#include "operational-space-control/walter_sr/containers.h"
#include "operational-space-control/walter_sr/constants.h"
#include "operational-space-control/walter_sr/operational_space_controller.h"

using namespace operational_space_controller::aliases;
using namespace operational_space_controller::containers;
using namespace operational_space_controller::constants;
using rules_cc::cc::runfiles::Runfiles;

// -----------------------------------------------------------------------------
// HELPER FUNCTIONS
// -----------------------------------------------------------------------------

// Helper to find the actuator ID associated with a specific Joint ID
int getActuatorIdForJoint(const mjModel* m, int joint_id) {
    for (int i = 0; i < m->nu; ++i) {
        // trntype 1 = Joint transmission
        if (m->actuator_trntype[i] == mjTRN_JOINT) {
            if (m->actuator_trnid[2 * i] == joint_id) {
                return i;
            }
        }
    }
    return -1;
}

// -----------------------------------------------------------------------------
// MAIN EXECUTION
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    // 1. SETUP: Paths and Model Loading
    std::string error_msg;
    std::unique_ptr<Runfiles> runfiles(
        Runfiles::Create(argv[0], BAZEL_CURRENT_REPOSITORY, &error_msg)
    );

    std::filesystem::path osc_model_path = 
        runfiles->Rlocation("mujoco-models/models/walter_sr/WaLTER_Senior.xml");
    
    std::filesystem::path simulation_model_path = 
        runfiles->Rlocation("mujoco-models/models/walter_sr/scene_walter_sr.xml");

    char mj_error[1000];
    mjModel* mj_model = mj_loadXML(simulation_model_path.c_str(), nullptr, mj_error, 1000);
    if (!mj_model) {
        printf("MuJoCo Load Error: %s\n", mj_error);
        return 1;
    }
    mjData* mj_data = mj_makeData(mj_model);

    // Reset to Keyframe (Standing pose)
    mj_resetDataKeyframe(mj_model, mj_data, 4);
    mj_forward(mj_model, mj_data);

    // 2. VISUALIZATION SETUP
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(800, 600, "Walter SR - Rolling", NULL, NULL);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    mjvCamera cam;
    mjvPerturb pert;
    mjvOption opt;
    mjvScene scn;
    mjrContext con;

    mjv_defaultCamera(&cam);
    mjv_defaultPerturb(&pert);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);
    mjv_makeScene(mj_model, &scn, 1000);
    mjr_makeContext(mj_model, &con, mjFONTSCALE_150);

    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    // 3. CONTROLLER INITIALIZATION
    OperationalSpaceController controller(osc_model_path);

    Vector<model::nq_size> qpos = Eigen::Map<Vector<model::nq_size>>(mj_data->qpos);
    Vector<model::nv_size> qvel = Eigen::Map<Vector<model::nv_size>>(mj_data->qvel);
    Vector<model::nv_size> qfrc_actuator = Eigen::Map<Vector<model::nv_size>>(mj_data->qfrc_actuator);

    // --- State Initialization ---
    State initial_state;
    initial_state.motor_position = qpos(Eigen::seqN(7, model::nu_size));
    initial_state.motor_velocity = qvel(Eigen::seqN(6, model::nu_size));
    initial_state.torque_estimate = qfrc_actuator(Eigen::seqN(6, model::nu_size));
    initial_state.body_rotation = qpos(Eigen::seqN(3, 4));
    initial_state.linear_body_velocity = qvel(Eigen::seqN(0, 3));
    initial_state.angular_body_velocity = qvel(Eigen::seqN(3, 3));
    // CRITICAL: Initialize contact mask to ZERO.
    initial_state.contact_mask = Vector<model::contact_site_ids_size>::Constant(0.0);

    absl::Status result;
    result.Update(controller.initialize(initial_state));
    result.Update(controller.initialize_optimization());
    ABSL_CHECK(result.ok()) << result.message();

    TaskspaceTargets taskspace_targets = Matrix<model::site_ids_size, 6>::Zero();
    controller.update_taskspace_targets(taskspace_targets);
    result.Update(controller.initialize_thread());
    ABSL_CHECK(result.ok()) << result.message();

    // 4. ACTUATOR & JOINT MAPPING
    // Indices for Knees (TL, TR, HL, HR) based on your qpos access pattern [2, 4, 6, 8]
    int tl_knee_joint_id = 2; 
    int tr_knee_joint_id = 4;
    int hl_knee_joint_id = 6;
    int hr_knee_joint_id = 8;

    // Map these Joints to Actuators (for overwriting torque)
    int tl_knee_act_id = getActuatorIdForJoint(mj_model, tl_knee_joint_id);
    int tr_knee_act_id = getActuatorIdForJoint(mj_model, tr_knee_joint_id);
    int hl_knee_act_id = getActuatorIdForJoint(mj_model, hl_knee_joint_id);
    int hr_knee_act_id = getActuatorIdForJoint(mj_model, hr_knee_joint_id);

    // Initial Angles
    double initial_tl_ang_pos = mj_data->qpos[mj_model->jnt_qposadr[tl_knee_joint_id]];
    double initial_tr_ang_pos = mj_data->qpos[mj_model->jnt_qposadr[tr_knee_joint_id]];
    double initial_hl_ang_pos = mj_data->qpos[mj_model->jnt_qposadr[hl_knee_joint_id]];
    double initial_hr_ang_pos = mj_data->qpos[mj_model->jnt_qposadr[hr_knee_joint_id]];

    // History for Velocity Calc
    double last_tl_ang_pos = initial_tl_ang_pos;
    double last_tr_ang_pos = initial_tr_ang_pos;
    double last_hl_ang_pos = initial_hl_ang_pos;
    double last_hr_ang_pos = initial_hr_ang_pos;

    // Logging
    std::vector<double> data_time;
    std::vector<double> data_vel, data_pos, data_trq; 

    // 5. CONTROL LOOP
    double visualization_timer = mj_data->time;
    double visualization_start_time = visualization_timer;
    const double visualization_interval = 0.01;
    
    double simulation_time = 30.0;
    double current_time = mj_data->time;
    double last_time = current_time;

    // -------------------------------------------------------------------------
    // TUNING PARAMETERS
    // -------------------------------------------------------------------------
    
    // A. SUSPENSION (Feedforward Lift)
    // We supply a constant upward acceleration (approx 1G + friction).
    // This allows the hips to "float" while the T-legs rotate underneath.
    double constant_lift_accel = 1.0; 
    
    // B. PROPULSION (Direct PD on Knees)
    double shin_kp = 5000.0;  // High stiffness to force the wheel to turn
    double shin_kv = 200.0;   // Damping
    double target_rolling_velocity = 8.0; // rad/s

    // -------------------------------------------------------------------------

    while(current_time < simulation_time) {
        current_time = mj_data->time;
        double dt = current_time - last_time;
        if (dt <= 0) dt = 0.002;

        // --- 1. UPDATE STATE ---
        qpos = Eigen::Map<Vector<model::nq_size>>(mj_data->qpos);
        qvel = Eigen::Map<Vector<model::nv_size>>(mj_data->qvel);
        qfrc_actuator = Eigen::Map<Vector<model::nv_size>>(mj_data->qfrc_actuator);
        
        State state;
        state.motor_position = qpos(Eigen::seqN(7, model::nu_size));
        state.motor_velocity = qvel(Eigen::seqN(6, model::nu_size));
        state.torque_estimate = qfrc_actuator(Eigen::seqN(6, model::nu_size));
        state.body_rotation = qpos(Eigen::seqN(3, 4));
        state.linear_body_velocity = qvel(Eigen::seqN(0, 3));
        state.angular_body_velocity = qvel(Eigen::seqN(3, 3));
        
        // FORCE CONTACT MASK TO ZERO
        state.contact_mask = Vector<model::contact_site_ids_size>::Constant(0.0);
        controller.update_state(state);

        // --- 2. CALCULATE PROPULSION (Joint Space) ---
        double tl_ang = mj_data->qpos[mj_model->jnt_qposadr[tl_knee_joint_id]];
        double tr_ang = mj_data->qpos[mj_model->jnt_qposadr[tr_knee_joint_id]];
        double hl_ang = mj_data->qpos[mj_model->jnt_qposadr[hl_knee_joint_id]];
        double hr_ang = mj_data->qpos[mj_model->jnt_qposadr[hr_knee_joint_id]];

        double tl_vel = (tl_ang - last_tl_ang_pos) / dt;
        double tr_vel = (tr_ang - last_tr_ang_pos) / dt;
        double hl_vel = (hl_ang - last_hl_ang_pos) / dt;
        double hr_vel = (hr_ang - last_hr_ang_pos) / dt;

        // Soft start ramp
        double ramp = std::min(current_time, 1.0); 
        double current_target_vel = target_rolling_velocity * ramp;

        double tl_target = initial_tl_ang_pos + current_target_vel * current_time;
        double tr_target = initial_tr_ang_pos + current_target_vel * current_time;
        double hl_target = initial_hl_ang_pos + current_target_vel * current_time;
        double hr_target = initial_hr_ang_pos + current_target_vel * current_time;

        double tl_torque = shin_kp * (tl_target - tl_ang) + shin_kv * (current_target_vel - tl_vel);
        double tr_torque = shin_kp * (tr_target - tr_ang) + shin_kv * (current_target_vel - tr_vel);
        double hl_torque = shin_kp * (hl_target - hl_ang) + shin_kv * (current_target_vel - hl_vel);
        double hr_torque = shin_kp * (hr_target - hr_ang) + shin_kv * (current_target_vel - hr_vel);

        last_tl_ang_pos = tl_ang; last_tr_ang_pos = tr_ang;
        last_hl_ang_pos = hl_ang; last_hr_ang_pos = hr_ang;


        // --- 3. CALCULATE SUSPENSION (Task Space) ---
        // Torso Orientation (Keep it somewhat level but compliant)
        Eigen::Quaternion<double> body_rot_quat(state.body_rotation(0), state.body_rotation(1), state.body_rotation(2), state.body_rotation(3));
        Vector<3> rotation_error = (Eigen::Quaternion<double>(1, 0, 0, 0) * body_rot_quat.conjugate()).vec();
        Vector<3> ang_vel_error = -state.angular_body_velocity;
        
        // Low gains allow the body to rock with the leg motion
        double torso_kp = 20.0;
        double torso_kv = 2.0;
        Vector<3> ang_ctrl = torso_kp * rotation_error + torso_kv * ang_vel_error;

        // --- 4. OSC COMMAND CONSTRUCTION ---
        taskspace_targets = TaskspaceTargets::Zero();

        // Row 0: Torso Orientation
        taskspace_targets.row(0) << 0, 0, 0, ang_ctrl(0), ang_ctrl(1), ang_ctrl(2);

        // Rows 1-4: Knees (Shins) -> ZERO (OSC ignores propulsion)
        // Rows 5-8: Thighs (Hips) -> CONSTANT LIFT
        // We inject the 'constant_lift_accel' into the Z-axis slot.
        for(int i=5; i<=8; i++) {
            taskspace_targets.row(i) << 0, 0, constant_lift_accel, 0, 0, 0;
        }

        controller.update_taskspace_targets(taskspace_targets);


        // --- 5. EXECUTE ---
        
        // A. Get Base Torques from OSC (Gravity Comp / Lift)
        Vector<model::nu_size> final_torques = controller.get_torque_command();

        // B. Overwrite Knee Actuators with Propulsion Torques
        if (tl_knee_act_id >= 0) final_torques[tl_knee_act_id] = tl_torque;
        if (tr_knee_act_id >= 0) final_torques[tr_knee_act_id] = tr_torque;
        if (hl_knee_act_id >= 0) final_torques[hl_knee_act_id] = hl_torque;
        if (hr_knee_act_id >= 0) final_torques[hr_knee_act_id] = hr_torque;

        // C. Step Physics
        mj_data->ctrl = final_torques.data();
        mj_step(mj_model, mj_data);


        // --- 6. LOGGING & RENDER ---
        visualization_timer = current_time - visualization_start_time;
        if(visualization_timer > visualization_interval) {
            visualization_start_time = mj_data->time;
            
            // Camera tracking
            cam.lookat[0] = qpos(0);
            mjv_updateScene(mj_model, mj_data, &opt, &pert, &cam, mjCAT_ALL, &scn);
            mjr_render(viewport, &scn, &con);
            glfwSwapBuffers(window);
            glfwPollEvents();
        }

        // Simple Logging
        data_time.push_back(current_time);
        data_pos.push_back(tl_ang);
        data_vel.push_back(tl_vel);
        
        last_time = current_time;
    }

    // 7. CLEANUP
    glfwTerminate();
    mjv_freeScene(&scn);
    mjr_freeContext(&con);
    result.Update(controller.stop_thread());
    mj_deleteData(mj_data);
    mj_deleteModel(mj_model);
    ABSL_CHECK(result.ok()) << result.message();

    // Save Logs
    std::ofstream outfile("osc_rolling_log.txt");
    if (outfile.is_open()) {
        outfile << "time pos vel" << std::endl;
        for (size_t i = 0; i < data_time.size(); ++i) {
            outfile << data_time[i] << " " << data_pos[i] << " " << data_vel[i] << std::endl;
        }
        outfile.close();
    }

    return 0;
}