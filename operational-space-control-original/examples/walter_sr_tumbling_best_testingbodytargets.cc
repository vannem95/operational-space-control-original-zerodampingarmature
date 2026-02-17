#include <filesystem>
#include <cmath>
#include <fstream>
#include <vector>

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



// checks if the <value> is in the <vector>
template <typename T>
bool contains(const std::vector<T>& vec, const T& value) {
    // std::find returns an iterator to the first occurrence of the value,
    // or vec.end() if the value is not found.
    return std::find(vec.begin(), vec.end(), value) != vec.end();
}



// find sites on the same geom id
std::vector<int> getSiteIdsOnSameBodyAsGeom(const mjModel* m, int geom_id) {
    std::vector<int> associated_site_ids; // Vector to store the found site IDs

    if (geom_id < 0 || geom_id >= m->ngeom) {
        std::cerr << "Error: Invalid geom ID: " << geom_id << std::endl;
        return associated_site_ids; // Return empty vector
    }

    const char* geom_name = mj_id2name(m, mjOBJ_GEOM, geom_id);
    if (!geom_name) geom_name = "Unnamed Geom";

    int geom_body_id = m->geom_bodyid[geom_id];
    const char* geom_body_name = mj_id2name(m, mjOBJ_BODY, geom_body_id);
    if (!geom_body_name) geom_body_name = "Unnamed Body";

    // std::cout << "\nChecking for sites on the same body as Geom '" << geom_name
    //           << "' (ID: " << geom_id << ", Body ID: " << geom_body_id << ", Body Name: '" << geom_body_name << "'):" << std::endl;


    for (int i = 0; i < m->nsite; ++i) {
        if (m->site_bodyid[i] == geom_body_id) {
            associated_site_ids.push_back(i); // Add the site ID to the vector
        }
    }

    if (associated_site_ids.empty()) {
        std::cout << "  No sites found on the same body." << std::endl;
    } else {
        // std::cout << "  Found " << associated_site_ids.size() << " site(s) on the same body. IDs: ";
        for (int site_id : associated_site_ids) {
            // std::cout << site_id << " ";
            // Optionally, print the site name as well
            const char* site_name = mj_id2name(m, mjOBJ_SITE, site_id);
            // if (site_name) {
            //     std::cout << "('" << site_name << "') ";
            // }
        }
        // std::cout << std::endl;
    }

    return associated_site_ids; // Return the vector of IDs
}



// outputs vector C as binary of if vector A elements are in vector B
std::vector<int> getBinaryRepresentation_std_find(const std::vector<int>& A, const std::vector<int>& B) {
    std::vector<int> C;
    C.reserve(B.size());

    for (int b_element : B) {
        // std::find returns an iterator to the element if found, or A.end() if not.
        auto it = std::find(A.begin(), A.end(), b_element);
        C.push_back((it != A.end()) ? 1 : 0);
    }
    return C;
}



int main(int argc, char** argv) {
    // Use runfiles to find the path to the model file
    std::string error;
    std::unique_ptr<Runfiles> runfiles(
        Runfiles::Create(argv[0], BAZEL_CURRENT_REPOSITORY, &error)
    );

    std::filesystem::path osc_model_path = 
        runfiles->Rlocation("mujoco-models/models/walter_sr/WaLTER_Senior_updated_noda.xml");
    
    std::filesystem::path simulation_model_path = 
        runfiles->Rlocation("mujoco-models/models/walter_sr/scene_walter_sr_updated_noda.xml");

    // Load Simulation Model
    char mj_error[1000];
    mjModel* mj_model = mj_loadXML(simulation_model_path.c_str(), nullptr, mj_error, 1000);
    if (!mj_model) {
        printf("%s\n", mj_error);
        return 1;
    }
    mjData* mj_data = mj_makeData(mj_model);

    // Reset Data to match Keyframe 2
    mj_resetDataKeyframe(mj_model, mj_data, 4);


    // Initialize mj_data:
    // mj_data->qpos = mj_model->key_qpos;
    // mj_data->qvel = mj_model->key_qvel;
    // mj_data->ctrl = mj_model->key_ctrl;
    mj_forward(mj_model, mj_data);

    // Visualization:
    mjvCamera cam;
    mjvPerturb pert;
    mjvOption opt;
    mjvScene scn;
    mjrContext con;

    // Create GLFW window
    glfwInit();
    //---------------------------------------------------------------------------------------------------
    // GLFWwindow* window = glfwCreateWindow(800, 600, "Slow tumbling", NULL, NULL);
    // glfwMakeContextCurrent(window);
    // glfwSwapInterval(1);

    // // Initialize visualization data structures:
    // mjv_defaultCamera(&cam);
    // mjv_defaultPerturb(&pert);
    // mjv_defaultOption(&opt);
    // mjv_defaultScene(&scn);
    // mjr_defaultContext(&con);
    // mjv_makeScene(mj_model, &scn, 1000);
    // mjr_makeContext(mj_model, &con, mjFONTSCALE_150);

    // 1. WIDEN THE WINDOW (e.g., 800 -> 1200 to add 400px for plot)
    GLFWwindow* window = glfwCreateWindow(1200, 600, "Sim + Plot", NULL, NULL); 
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // Initialize visualization data structures:
    mjv_defaultCamera(&cam);
    mjv_defaultPerturb(&pert);
    mjv_defaultOption(&opt);
    mjv_defaultScene(&scn);
    mjr_defaultContext(&con);
    mjv_makeScene(mj_model, &scn, 1000);
    mjr_makeContext(mj_model, &con, mjFONTSCALE_150);

    // 2. INITIALIZE THE FIGURE
    mjvFigure fig;
    mjv_defaultFigure(&fig);

    // Setup Titles
    strcpy(fig.title, "Torque - Torso left knee");
    strcpy(fig.xlabel, "Time (s)");

    // Configure Options

    // --- CUSTOM LIMITS & TICKS ---
    fig.flg_extend = 0;       // DISABLE auto-scaling to use manual limits
    
    // X-Axis (Time 0-30s)
    fig.range[0][0] = 0.0f; 
    fig.range[0][1] = 30.0f; 
    fig.gridsize[0] = 6;      // 6 divisions (0, 5, 10, 15, 20, 25, 30)
    strcpy(fig.xformat, "%.0f"); 

    // Y-Axis (Torque -50 to 50)
    fig.range[1][0] = -500.0f; 
    fig.range[1][1] =  500.0f;
    fig.gridsize[1] = 10;     // 10 divisions
    strcpy(fig.yformat, "%.1f"); 
    // -----------------------------

    

    fig.flg_barplot = 0;     // 0 = Line plot, 1 = Bar plot  <-- CORRECTED NAME
    
    // Setup Legends (up to mjMAXLINE lines)
    // Setup Legends (up to mjMAXLINE lines)
    strcpy(fig.linename[0], "PD");
    strcpy(fig.linename[1], "QP");
    strcpy(fig.linename[2], "Real");
    
    // Set colors (R, G, B) - Note: newer MuJoCo uses RGB [0-1]
    fig.linergb[0][0] = 1.0f; fig.linergb[0][1] = 0.0f; fig.linergb[0][2] = 0.0f; // Red
    fig.linergb[1][0] = 0.0f; fig.linergb[1][1] = 0.0f; fig.linergb[1][2] = 1.0f; // Blue
    fig.linergb[2][0] = 0.0f; fig.linergb[2][1] = 1.0f; fig.linergb[2][2] = 0.0f; // Blue

    // 1. Disable Auto-Scaling
    fig.flg_extend = 0; // 0 = Manual limits, 1 = Auto-scale

    // 2. Set X-Axis Limits (Time)
    // Example: Show exactly 0 to 30 seconds
    // fig.range[0][0] = 0.0f;  // Min X
    // fig.range[0][1] = 30.0f; // Max X

    // 3. Set Y-Axis Limits (Torque/Accel)
    // Example: Fix vertical view between -100 and 100
    // fig.range[1][0] = -50.0f; // Min Y
    // fig.range[1][1] =  50.0f; // Max Y    

    // 4. Set Number of Grid Lines (Hashes)
    // 5 divisions on X-axis (e.g., 0, 6, 12, 18, 24, 30)
    fig.gridsize[0] = 5; 
    
    // 10 divisions on Y-axis (e.g., -100, -80, ..., 100)
    fig.gridsize[1] = 10;

    // 5. Format the Label Text (Optional)
    // "%.0f" = No decimals (100), "%.2f" = Two decimals (100.00)
    strcpy(fig.xformat, "%.1f"); // Time: 1 decimal (e.g., 10.5)
    strcpy(fig.yformat, "%.1f"); // Value: 1 decimal    

    //---------------------------------------------------------------------------------------------------

    // Framebuffer viewport:
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);

    mjv_updateScene(mj_model, mj_data, &opt, &pert, &cam, mjCAT_ALL, &scn);
    mjr_render(viewport, &scn, &con);

    // Swap OpenGL buffers:
    glfwSwapBuffers(window);

    // Process pendings GUI events:
    glfwPollEvents();

    // Initialize Operational Space Controller
    OperationalSpaceController controller(
        osc_model_path
    );

    Vector<model::nq_size> qpos = Eigen::Map<Vector<model::nq_size>>(mj_data->qpos);
    Vector<model::nv_size> qvel = Eigen::Map<Vector<model::nv_size>>(mj_data->qvel);
    Vector<model::nv_size> qfrc_actuator = Eigen::Map<Vector<model::nv_size>>(mj_data->qfrc_actuator);
    //===================================================
    //           initialize variables
    //===================================================
    Vector<3> initial_position = qpos(Eigen::seqN(0, 3));

    // site positions (0-torso, 1-4 -> shin, 5-8 -> thigh)
    Eigen::Matrix<double, model::site_ids_size, 3> site_data;
    Eigen::Matrix<double, model::site_ids_size, 3> initial_site_data;

    // used to check distance between wheel height to determine contact
    Eigen::Vector<double, model::contact_site_ids_size> contact_check;
    Eigen::Vector<double, model::contact_site_ids_size> contact_check2;
    // double wheel_contact_check_height = 0.065;
    double wheel_contact_check_height = 0.0615;
    double wheel_contact_check_height2 = 0.0;

    // site orientation
    Eigen::Matrix<double, model::site_ids_size, 9> site_rotational_data;
    Eigen::Matrix<double, model::site_ids_size, 9> initial_site_rotational_data;


    State initial_state;
    initial_state.motor_position = qpos(Eigen::seqN(7, model::nu_size));
    initial_state.motor_velocity = qvel(Eigen::seqN(6, model::nu_size));
    initial_state.torque_estimate = qfrc_actuator(Eigen::seqN(6, model::nu_size));
    initial_state.body_rotation = qpos(Eigen::seqN(3, 4));
    initial_state.linear_body_velocity = qvel(Eigen::seqN(0, 3));
    initial_state.angular_body_velocity = qvel(Eigen::seqN(3, 3));
    initial_state.contact_mask = Vector<model::contact_site_ids_size>::Constant(0.0);

    TaskspaceTargets taskspace_targets = Matrix<model::site_ids_size, 6>::Zero();

    absl::Status result;
    result.Update(controller.initialize(initial_state));
    result.Update(controller.initialize_optimization());
    ABSL_CHECK(result.ok()) << result.message();

    // Initalize Controller Thread:
    controller.update_taskspace_targets(taskspace_targets);
    result.Update(controller.initialize_thread());
    ABSL_CHECK(result.ok()) << result.message();

    // Control loop
    double visualization_timer = mj_data->time;
    double visualization_start_time = visualization_timer;
    double visualization_interval = 0.01;

    // TEST TIME
    double simulation_time = 30.0;
    auto current_time = mj_data->time;

    // to get points / site position --> we need to build site-ids using sites
    std::vector<std::string> sites;
    std::vector<int> site_ids;

    // initialize data array variables to record
    std::vector<double> data1_1;
    std::vector<double> data1_2;
    std::vector<double> data1_3;
    std::vector<double> data1_4;
    std::vector<double> data1t_1;
    std::vector<double> data1t_2;
    std::vector<double> data1t_3;
    std::vector<double> data1t_4;

    std::vector<double> data2_1;
    std::vector<double> data2_2;
    std::vector<double> data2_3;
    std::vector<double> data2_4;
    std::vector<double> data2t_1;
    std::vector<double> data2t_2;
    std::vector<double> data2t_3;
    std::vector<double> data2t_4;    

    std::vector<double> data3_1;
    std::vector<double> data3_2;
    std::vector<double> data3_3;
    std::vector<double> data3_4;
    std::vector<double> data3t_1;
    std::vector<double> data3t_2;
    std::vector<double> data3t_3;
    std::vector<double> data3t_4;    

    std::vector<double> data4_1;
    std::vector<double> data4_2;
    std::vector<double> data4_3;
    std::vector<double> data4_4;
    std::vector<double> data4t_1;
    std::vector<double> data4t_2;
    std::vector<double> data4t_3;
    std::vector<double> data4t_4;    

    std::vector<double> data5_1;
    std::vector<double> data5_2;
    std::vector<double> data5_3;
    std::vector<double> data5t_1;
    std::vector<double> data5t_2;
    std::vector<double> data5t_3;

    std::vector<double> data6_1;
    std::vector<double> data6_2;
    std::vector<double> data6_3;

    std::vector<double> data6t_1;
    std::vector<double> data6t_2;
    std::vector<double> data6t_3;
    std::vector<double> data6t_4;
    std::vector<double> data6t_5;
    std::vector<double> data6t_6;
    std::vector<double> data6t_7;
    std::vector<double> data6t_8;
    std::vector<double> data6t_9;

    std::vector<double> data7_1;
    std::vector<double> data7_2;
    std::vector<double> data7_3;
    std::vector<double> data7_4;
    std::vector<double> data7_5;
    std::vector<double> data7_6;
    std::vector<double> data7_7;
    std::vector<double> data7_8;

    std::vector<double> data7t_1;
    std::vector<double> data7t_2;
    std::vector<double> data7t_3;
    std::vector<double> data7t_4;
    std::vector<double> data7t_5;
    std::vector<double> data7t_6;
    std::vector<double> data7t_7;
    std::vector<double> data7t_8;  
    std::vector<double> data_time;
    

    // loop to get site ids
    for(const std::string_view& site : model::site_list) {
        std::string site_str = std::string(site);
        int id = mj_name2id(mj_model, mjOBJ_SITE, site_str.data());
        assert(id != -1 && "Site not found in model.");
        sites.push_back(site_str);
        site_ids.push_back(id);
    }

    // site id remapping because mjdata gets data from top to bottom and we need site ids as we assign in the config
    initial_site_data = Eigen::Map<Matrix<model::site_ids_size, 3>>(mj_data->site_xpos)(site_ids, Eigen::placeholders::all);
    initial_site_rotational_data = Eigen::Map<Matrix<model::site_ids_size, 9>>(mj_data->site_xmat)(site_ids, Eigen::placeholders::all);

    double last_tl_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[2]];        
    double last_tr_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[4]];        
    double last_hl_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[6]];        
    double last_hr_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[8]];        
    
    double last_tl_angular_position = last_tl_shin_angle;
    double last_tr_angular_position = last_tr_shin_angle;
    double last_hl_angular_position = last_hl_shin_angle;
    double last_hr_angular_position = last_hr_shin_angle;

    double initial_tl_angular_position = last_tl_shin_angle;
    double initial_tr_angular_position = last_tr_shin_angle;
    double initial_hl_angular_position = last_hl_shin_angle;
    double initial_hr_angular_position = last_hr_shin_angle;
    
    //===================================================
    //  last (for velocity) and initial angular position of the thigh sites 
    //===================================================
    double last_tlh_angular_position = atan2(initial_site_rotational_data(5,2),initial_site_rotational_data(5,0));
    double last_trh_angular_position = atan2(initial_site_rotational_data(6,2),initial_site_rotational_data(6,0));
    double last_hlh_angular_position = atan2(initial_site_rotational_data(7,2),initial_site_rotational_data(7,0));
    double last_hrh_angular_position = atan2(initial_site_rotational_data(8,2),initial_site_rotational_data(8,0));

    double initial_tlh_angular_position = atan2(initial_site_rotational_data(5,2),initial_site_rotational_data(5,0));
    double initial_trh_angular_position = atan2(initial_site_rotational_data(6,2),initial_site_rotational_data(6,0));
    double initial_hlh_angular_position = atan2(initial_site_rotational_data(7,2),initial_site_rotational_data(7,0));
    double initial_hrh_angular_position = atan2(initial_site_rotational_data(8,2),initial_site_rotational_data(8,0));

    //  last (for velocity) linear position of the thigh sites 
    Vector<3> last_tlh_linear_position = initial_site_data(5,Eigen::seqN(0, 3));
    Vector<3> last_trh_linear_position = initial_site_data(6,Eigen::seqN(0, 3));
    Vector<3> last_hlh_linear_position = initial_site_data(7,Eigen::seqN(0, 3));
    Vector<3> last_hrh_linear_position = initial_site_data(8,Eigen::seqN(0, 3));

    Vector<3> last_tls_linear_position = initial_site_data(1,Eigen::seqN(0, 3));
    Vector<3> last_trs_linear_position = initial_site_data(2,Eigen::seqN(0, 3));
    Vector<3> last_hls_linear_position = initial_site_data(3,Eigen::seqN(0, 3));
    Vector<3> last_hrs_linear_position = initial_site_data(4,Eigen::seqN(0, 3));

    double last_time = current_time;

    // std::vector<int> wheel_sites_mujoco = {3, 4, 7, 8, 11, 12, 15, 16};
    // std::vector<int> wheel_sites_mujoco = {3, 4, 7, 8, 11, 12, 15, 16};
    std::vector<int> wheel_site_ids_ref = {3, 4, 7, 8, 11, 12, 15, 16}; 

    // 2. The GEOM IDs used to detect if a wheel touched the ground (from your previous logs)
    // These correspond to the physical shapes of the wheels.
    std::vector<int> wheel_geom_ids = {4, 5, 8, 9, 13, 14, 17, 18};    

    while(current_time < simulation_time) {
        current_time = mj_data->time;
        visualization_timer = current_time - visualization_start_time;

        // Update State Struct:
        Vector<model::nq_size> qpos = Eigen::Map<Vector<model::nq_size>>(mj_data->qpos);
        Vector<model::nv_size> qvel = Eigen::Map<Vector<model::nv_size>>(mj_data->qvel);
        Vector<model::nv_size> qfrc_actuator = Eigen::Map<Vector<model::nv_size>>(mj_data->qfrc_actuator);

        // Eigen::Matrix<double, model::site_ids_size, 3> site_data;
        site_data = Eigen::Map<Matrix<model::site_ids_size, 3>>(mj_data->site_xpos)(site_ids, Eigen::placeholders::all);
        site_rotational_data = Eigen::Map<Matrix<model::site_ids_size, 9>>(mj_data->site_xmat)(site_ids, Eigen::placeholders::all);

        // ------------------------------------------------ 
        // original contact calculation
        // std::vector<int> contact_site_ids_test;
        // for (int i = 0; i < mj_data->ncon; ++i) {
            
        //     if (contains(wheel_sites_mujoco,mj_data->contact[i].geom[1])){
        //     // std::cout << "mj_data->contact[i].geom[1]: " << mj_data->contact[i].geom[1] << std::endl;

        //     std::vector<int> site_of_geom = getSiteIdsOnSameBodyAsGeom(mj_model, mj_data->contact[i].geom[1]);
        //     contact_site_ids_test.push_back(site_of_geom[0]);
        //     }
        //     else{}
        // }

        // for (int i = 0; i < mj_data->ncon; ++i) {
        //     // std::cout << "i: " << i << std::endl;
        //     // std::cout << "mj_data->contact[i].geom[0]: " << mj_data->contact[i].geom[0] << std::endl;
        //     if (contains(wheel_sites_mujoco,mj_data->contact[i].geom[0])){
        //     // std::cout << "mj_data->contact[i].geom[0]: " << mj_data->contact[i].geom[0] << std::endl;

        //     std::vector<int> site_of_geom = getSiteIdsOnSameBodyAsGeom(mj_model, mj_data->contact[i].geom[0]);
        //     contact_site_ids_test.push_back(site_of_geom[0]);
        //     }
        //     else{}
        // }        

        
        // std::vector<int> contact_check2_temp = getBinaryRepresentation_std_find(contact_site_ids_test,wheel_sites_mujoco);


        // // Create a temporary Eigen::Map of the int data, then cast to double and assign
        // contact_check2 = Eigen::Map<Eigen::VectorXi>(contact_check2_temp.data(), contact_check2_temp.size()).cast<double>();
        // ------------------------------------------------ 
        // original contact calculation
        // ------------------------------------------------ 


        // =================contact mask redo==========================
        // ------------------------  CHECK contact ------------------------  

        std::vector<int> contact_site_ids_found;

        // Iterate through all active contacts
        for (int i = 0; i < mj_data->ncon; ++i) {
            int geom1 = mj_data->contact[i].geom[0];
            int geom2 = mj_data->contact[i].geom[1];
            
            int active_wheel_geom_id = -1;

            // 1. DETECTION: Check if one of the colliding geoms is a wheel GEOMETRY
            if (contains(wheel_geom_ids, geom1)) {
                active_wheel_geom_id = geom1;
            } 
            else if (contains(wheel_geom_ids, geom2)) {
                active_wheel_geom_id = geom2;
            }

            // 2. TRANSLATION: If a wheel is in contact, find its corresponding SITE ID
            if (active_wheel_geom_id != -1) {
                std::vector<int> sites_on_body = getSiteIdsOnSameBodyAsGeom(mj_model, active_wheel_geom_id);
                
                if (!sites_on_body.empty()) {
                    // We found the site associated with this contact
                    // (e.g., Contact on Geom 4 -> Found Site 3)
                    contact_site_ids_found.push_back(sites_on_body[0]);
                }
            }
        } 

        // 3. MASKING: Compare "Found Sites" vs "Reference Sites"
        // This ensures we compare Site IDs to Site IDs
        std::vector<int> contact_check_temp = getBinaryRepresentation_std_find(contact_site_ids_found, wheel_site_ids_ref);

        // Convert to Eigen for the controller
        contact_check2 = Eigen::Map<Eigen::VectorXi>(contact_check_temp.data(), contact_check_temp.size()).cast<double>();
        // =================contact mask redo==========================
        


        // Debug print (optional)
        std::cout << "Contact Mask: " << contact_check2.transpose() << std::endl;    

        State state;
        state.motor_position = qpos(Eigen::seqN(7, model::nu_size));
        state.motor_velocity = qvel(Eigen::seqN(6, model::nu_size));
        state.torque_estimate = qfrc_actuator(Eigen::seqN(6, model::nu_size));
        state.body_rotation = qpos(Eigen::seqN(3, 4));
        state.linear_body_velocity = qvel(Eigen::seqN(0, 3));
        state.angular_body_velocity = qvel(Eigen::seqN(3, 3));
        // state.contact_mask = Vector<model::contact_site_ids_size>::Constant(0.0);
        state.contact_mask = contact_check2;
        // state.contact_mask = Vector<model::contact_site_ids_size>::Constant(0.0);
        
        controller.update_state(state);
        
        // Update Taskspace Targets:
        TaskspaceTargets taskspace_targets = TaskspaceTargets::Zero();

        // Sinusoidal Position and Velocity Tracking:
        double amplitude = 0.04;
        double frequency = 0.1;

        
        // ------------------------------------------------------------------------------------------------------------------------------------
        //       shin angular position - off - feedforward 1000 test
        // ------------------------------------------------------------------------------------------------------------------------------------
        // shin angular position
        // Sinusoidal Position and Velocity Tracking:
        double shin_rot_pos = 0.1*5.0;
        // double shin_rot_vel = 0.1*8.0*5.0; 
        double shin_rot_vel = 0.1*8.0*1.0*1.0; 
        // double shin_rot_frequency = 0.1;

        double tl_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[2]];        
        double tr_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[4]];        
        double hl_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[6]];        
        double hr_shin_angle = mj_data->qpos[mj_model->jnt_qposadr[8]];        
        
        double tl_angular_position = tl_shin_angle;
        double tr_angular_position = tr_shin_angle;
        double hl_angular_position = hl_shin_angle;
        double hr_angular_position = hr_shin_angle;

        double tl_angular_velocity = (tl_angular_position - last_tl_angular_position)/(current_time - last_time);
        double tr_angular_velocity = (tr_angular_position - last_tr_angular_position)/(current_time - last_time);
        double hl_angular_velocity = (hl_angular_position - last_hl_angular_position)/(current_time - last_time);
        double hr_angular_velocity = (hr_angular_position - last_hr_angular_position)/(current_time - last_time);

        // targets
        double tl_angular_position_target = initial_tl_angular_position + shin_rot_vel * current_time;
        double tr_angular_position_target = initial_tr_angular_position + shin_rot_vel * current_time;
        double hl_angular_position_target = initial_hl_angular_position + shin_rot_vel * current_time;
        double hr_angular_position_target = initial_hr_angular_position + shin_rot_vel * current_time;

        double tl_angular_velocity_target = shin_rot_vel;
        double tr_angular_velocity_target = shin_rot_vel;
        double hl_angular_velocity_target = shin_rot_vel;
        double hr_angular_velocity_target = shin_rot_vel;

        double tl_angular_position_error = (tl_angular_position_target - tl_angular_position);
        double tr_angular_position_error = (tr_angular_position_target - tr_angular_position);
        double hl_angular_position_error = (hl_angular_position_target - hl_angular_position);
        double hr_angular_position_error = (hr_angular_position_target - hr_angular_position);
        
        double tl_angular_velocity_error = (tl_angular_velocity_target - tl_angular_velocity);
        double tr_angular_velocity_error = (tr_angular_velocity_target - tr_angular_velocity);
        double hl_angular_velocity_error = (hl_angular_velocity_target - hl_angular_velocity);
        double hr_angular_velocity_error = (hr_angular_velocity_target - hr_angular_velocity);

        // double shin_kp = 850; 
        // double shin_kv = 200;
        // double shin_kp = 10.0; 
        // double shin_kv = 800.0;

        // double shin_kp = 800.0 * 30.0; 
        // double shin_kv = 800.0 * 1.0;
        
        // --------------------------------------------// --------------------------------------------// --------------------------------------------

        // last good - no passive
        // double shin_kp = 50.0*20.0; 
        // double shin_kv = 2.0*20.0;

        //  no damping armature
        double shin_kp = 1.0*30.0; 
        double shin_kv = 0.5*30.0;


        // passive 
        // double shin_kp = 50.0*20.0*0.1; 
        // double shin_kv = 2.0*20.0*2.0;


        // double shin_kp = 100.0*10.0; 
        // double shin_kv = 50.0; // originally 400
        // --------------------------------------------// --------------------------------------------// --------------------------------------------

        // double shin_kp = 1000.0; 
        // double shin_kv = 200.0;

        double tl_angular_control = shin_kp * (tl_angular_position_error) + shin_kv * (tl_angular_velocity_error);
        double tr_angular_control = shin_kp * (tr_angular_position_error) + shin_kv * (tr_angular_velocity_error);
        double hl_angular_control = shin_kp * (hl_angular_position_error) + shin_kv * (hl_angular_velocity_error);
        double hr_angular_control = shin_kp * (hr_angular_position_error) + shin_kv * (hr_angular_velocity_error);
        
        double last_tl_angular_position = tl_angular_position;
        double last_tr_angular_position = tr_angular_position;
        double last_hl_angular_position = hl_angular_position;
        double last_hr_angular_position = hr_angular_position;

        // =================================         

        // ------------------------------------------------------------------
        //       feedback angular velocity tracking
        // ------------------------------------------------------------------        

        Eigen::Vector<double, 6> cmd1 {0, 0, 0, 0, tl_angular_control, 0};        
        Eigen::Vector<double, 6> cmd2 {0, 0, 0, 0, tr_angular_control, 0};        
        Eigen::Vector<double, 6> cmd3 {0, 0, 0, 0, hl_angular_control, 0};        
        Eigen::Vector<double, 6> cmd4 {0, 0, 0, 0, hr_angular_control, 0};        

        taskspace_targets.row(1) = cmd1;
        taskspace_targets.row(2) = cmd2;
        taskspace_targets.row(3) = cmd3;
        taskspace_targets.row(4) = cmd4;


        // ------------------------------------------------------------------------------------------------------------------------------------
        //       thigh angular position - on // thigh linear position - on
        // ------------------------------------------------------------------------------------------------------------------------------------
        // thigh angular position
        // constant position and zero velocity Tracking:
        // double thigh_rot_vel = 0.0;
        // double thigh_kp = 1000.0;
        // double thigh_kv = 100.0;

        // double tlh_angular_position = atan2(site_rotational_data(5,2),site_rotational_data(5,0));
        // double trh_angular_position = atan2(site_rotational_data(6,2),site_rotational_data(6,0));
        // double hlh_angular_position = atan2(site_rotational_data(7,2),site_rotational_data(7,0));
        // double hrh_angular_position = atan2(site_rotational_data(8,2),site_rotational_data(8,0));

        // double tlh_angular_velocity = (tlh_angular_position - last_tlh_angular_position)/(current_time - last_time);
        // double trh_angular_velocity = (trh_angular_position - last_trh_angular_position)/(current_time - last_time);
        // double hlh_angular_velocity = (hlh_angular_position - last_hlh_angular_position)/(current_time - last_time);
        // double hrh_angular_velocity = (hrh_angular_position - last_hrh_angular_position)/(current_time - last_time);

        // ------------------------------------------------------------------------------------------------------------------------------------
        //       thigh linear position
        // ------------------------------------------------------------------------------------------------------------------------------------
        double thigh_lin_vel = 0.0;
        // double thigh_lin_kp = 400.0;
        // double thigh_lin_kv = 60.0;

        // double thigh_lin_kp = 4000.0 * 2.0;
        // double thigh_lin_kv = 600.0 * 2.0;

        // --------------------------------------------
        // double thigh_lin_kp = 4000.0 * 0.7;
        // // double thigh_lin_kv = 600.0 * 0.5;
        // double thigh_lin_kv = 0.0 * 0.5;
        // --------------------------------------------

        // --------------------------------------------// --------------------------------------------// --------------------------------------------
        // double thigh_lin_kp = 2000.0*1.0*0.4*0.1;
        // // double thigh_lin_kv = 600.0 * 0.5;
        // double thigh_lin_kv = 300.0*1.0*0.4*0.1;

        // last good - no passive
        // double thigh_lin_kp = 80.0*3.0;
        // double thigh_lin_kv = 12.0*3.0;

        //  no damping armature
        double thigh_lin_kp = 1.0*100.0;
        double thigh_lin_kv = 0.5*1000.0;

        // passive
        // double thigh_lin_kp = 80.0*3.0*0.1;
        // double thigh_lin_kv = 12.0*3.0*2.0;        

        // double thigh_lin_kp = 100.0*10.0; // originally 1000
        // // double thigh_lin_kv = 600.0 * 0.5;
        // double thigh_lin_kv = 10.0*20.0; 
        // --------------------------------------------// --------------------------------------------// --------------------------------------------


        Vector<3> tlh_linear_position = site_data(5,Eigen::seqN(0, 3));
        Vector<3> trh_linear_position = site_data(6,Eigen::seqN(0, 3));
        Vector<3> hlh_linear_position = site_data(7,Eigen::seqN(0, 3));
        Vector<3> hrh_linear_position = site_data(8,Eigen::seqN(0, 3));
    
        Vector<3> tlh_linear_velocity = (tlh_linear_position - last_tlh_linear_position)/(current_time - last_time);
        Vector<3> trh_linear_velocity = (trh_linear_position - last_trh_linear_position)/(current_time - last_time);
        Vector<3> hlh_linear_velocity = (hlh_linear_position - last_hlh_linear_position)/(current_time - last_time);
        Vector<3> hrh_linear_velocity = (hrh_linear_position - last_hrh_linear_position)/(current_time - last_time);

        // targets
        double tlh_linear_velocity_target = thigh_lin_vel;
        double trh_linear_velocity_target = thigh_lin_vel;
        double hlh_linear_velocity_target = thigh_lin_vel;
        double hrh_linear_velocity_target = thigh_lin_vel;
        Vector<3> body_position = qpos(Eigen::seqN(0, 3));

        double thigh_height_increase_stairs = -0.0;

        double tlh_linear_position_error = ( (initial_site_data(5,2) - 0.0 + thigh_height_increase_stairs) - tlh_linear_position(2));
        double trh_linear_position_error = ( (initial_site_data(6,2) - 0.0 + thigh_height_increase_stairs) - trh_linear_position(2));
        double hlh_linear_position_error = ( (initial_site_data(7,2) - 0.0 + thigh_height_increase_stairs) - hlh_linear_position(2));
        double hrh_linear_position_error = ( (initial_site_data(8,2) - 0.0 + thigh_height_increase_stairs) - hrh_linear_position(2));

        double tlh_linear_velocity_error = (tlh_linear_velocity_target - tlh_linear_velocity(2));
        double trh_linear_velocity_error = (trh_linear_velocity_target - trh_linear_velocity(2));
        double hlh_linear_velocity_error = (hlh_linear_velocity_target - hlh_linear_velocity(2));
        double hrh_linear_velocity_error = (hrh_linear_velocity_target - hrh_linear_velocity(2));

        double tlh_linear_control = thigh_lin_kp * (tlh_linear_position_error) + thigh_lin_kv * (tlh_linear_velocity_error);
        double trh_linear_control = thigh_lin_kp * (trh_linear_position_error) + thigh_lin_kv * (trh_linear_velocity_error);
        double hlh_linear_control = thigh_lin_kp * (hlh_linear_position_error) + thigh_lin_kv * (hlh_linear_velocity_error);
        double hrh_linear_control = thigh_lin_kp * (hrh_linear_position_error) + thigh_lin_kv * (hrh_linear_velocity_error);
        
        Vector<3> last_tlh_linear_position = tlh_linear_position;
        Vector<3> last_trh_linear_position = trh_linear_position;
        Vector<3> last_hlh_linear_position = hlh_linear_position;
        Vector<3> last_hrh_linear_position = hrh_linear_position;
        // =================================         
        double last_time = current_time;
        // =================================         

        // ------------------------------------------------------------------
        //       feedback angular velocity tracking
        // ------------------------------------------------------------------        

        // Eigen::Vector<double, 6> cmd5 {0, 0, tlh_linear_control, 0, 0, 0};        
        // Eigen::Vector<double, 6> cmd6 {0, 0, trh_linear_control, 0, 0, 0};        
        // Eigen::Vector<double, 6> cmd7 {0, 0, hlh_linear_control, 0, 0, 0};        
        // Eigen::Vector<double, 6> cmd8 {0, 0, hrh_linear_control, 0, 0, 0};        




        // 1. Define a target forward velocity for the body (e.g., 0.5 m/s)
        double forward_velocity_target = 0.2; 
        double current_forward_velocity = state.linear_body_velocity(0); // Body X velocity

        // 2. Simple P-Controller for Forward Acceleration
        double forward_kp = 100.0*0.1; // Tune this (how aggressively to reach speed)
        double x_accel_cmd = forward_kp * (forward_velocity_target - current_forward_velocity);

        // 3. Update the command vectors to include X acceleration
        //                                   X            Y          Z
        Eigen::Vector<double, 6> cmd5 {x_accel_cmd, 0, tlh_linear_control, 0, 0, 0};
        Eigen::Vector<double, 6> cmd6 {x_accel_cmd, 0, trh_linear_control, 0, 0, 0};
        Eigen::Vector<double, 6> cmd7 {x_accel_cmd, 0, hlh_linear_control, 0, 0, 0};
        Eigen::Vector<double, 6> cmd8 {x_accel_cmd, 0, hrh_linear_control, 0, 0, 0};        





        taskspace_targets.row(5) = cmd5;
        taskspace_targets.row(6) = cmd6;
        taskspace_targets.row(7) = cmd7;
        taskspace_targets.row(8) = cmd8;        


        // ------------------------------------------------------------------------------------------------------------------------------------
        //       track head height - off // orientation - on
        // ------------------------------------------------------------------------------------------------------------------------------------
        // initial_position(0), initial_position(1), initial_position(2)-0.02
        double xvel = 0.1;

        Vector<3> position_target = Vector<3>(
            initial_position(0) + xvel*current_time, initial_position(1), initial_position(2)
        );
        Vector<3> velocity_target = Vector<3>(
            xvel,0.0,0.0
        );

        Eigen::Quaternion<double> body_rotation = Eigen::Quaternion<double>(state.body_rotation(0), state.body_rotation(1), state.body_rotation(2), state.body_rotation(3));
        // Vector<3> body_position = qpos(Eigen::seqN(0, 3));
        Vector<3> position_error = position_target - body_position;
        Vector<3> velocity_error = velocity_target - state.linear_body_velocity;
        // Vector<3> velocity_error = Vector<3>(0.0, 0.0, 0.0-state.linear_body_velocity(2));
        Vector<3> rotation_error = (Eigen::Quaternion<double>(1, 0, 0, 0) * body_rotation.conjugate()).vec();
        Vector<3> angular_velocity_error = Vector<3>::Zero() - state.angular_body_velocity;



        // double torso_lin_kp = 1000.0;
        // double torso_lin_kv = 10.0;

        double torso_lin_kp = 10.0;
        double torso_lin_kv = 1.0;

        // double torso_ang_kp = 100.0;
        // double torso_ang_kv = 100.0;

        // double torso_ang_kp = 10.0;
        // double torso_ang_kv = 10.0;

        // double torso_ang_kp = 5.0;
        // double torso_ang_kv = 1.0;        

        double torso_ang_kp = 0.0;
        double torso_ang_kv = 0.0;        

        Vector<3> linear_control = torso_lin_kp * (position_error) + torso_lin_kv * (velocity_error);
        Vector<3> angular_control = torso_ang_kp * (rotation_error) + torso_ang_kv * (angular_velocity_error);
        Eigen::Vector<double, 6> cmd {linear_control(0), 0, 0, angular_control(0), angular_control(1), angular_control(2)};
        // taskspace_targets.row(0) = cmd;
        

        // ------------------------------------------------------------------------------------------------------------------------------------
        //       camera track head x
        // ------------------------------------------------------------------------------------------------------------------------------------
        cam.lookat[0] = body_position(0);


        // shin angular position 
        data1_1.push_back(tl_angular_position);
        data1_2.push_back(tr_angular_position);
        data1_3.push_back(hl_angular_position);
        data1_4.push_back(hr_angular_position);
        data1t_1.push_back(tl_angular_position_target);
        data1t_2.push_back(tr_angular_position_target);
        data1t_3.push_back(hl_angular_position_target);
        data1t_4.push_back(hr_angular_position_target);

        // shin angular velocity
        data2_1.push_back(tl_angular_velocity);
        data2_2.push_back(tr_angular_velocity);
        data2_3.push_back(hl_angular_velocity);
        data2_4.push_back(hr_angular_velocity);
        data2t_1.push_back(tl_angular_velocity_target);
        data2t_2.push_back(tr_angular_velocity_target);
        data2t_3.push_back(hl_angular_velocity_target);
        data2t_4.push_back(hr_angular_velocity_target);

        // thigh z position
        data3_1.push_back(tlh_linear_position(2));
        data3_2.push_back(trh_linear_position(2));
        data3_3.push_back(hlh_linear_position(2));
        data3_4.push_back(hrh_linear_position(2));
        data3t_1.push_back(initial_site_data(5,2) - 0.0 + thigh_height_increase_stairs);
        data3t_2.push_back(initial_site_data(6,2) - 0.0 + thigh_height_increase_stairs);
        data3t_3.push_back(initial_site_data(7,2) - 0.0 + thigh_height_increase_stairs);
        data3t_4.push_back(initial_site_data(8,2) - 0.0 + thigh_height_increase_stairs);

        // thigh z velocity
        data4_1.push_back(tlh_linear_velocity(2));
        data4_2.push_back(trh_linear_velocity(2));
        data4_3.push_back(hlh_linear_velocity(2));
        data4_4.push_back(hrh_linear_velocity(2));
        data4t_1.push_back(tlh_linear_velocity_target);
        data4t_2.push_back(trh_linear_velocity_target);
        data4t_3.push_back(hlh_linear_velocity_target);
        data4t_4.push_back(hrh_linear_velocity_target);

        // rotation error
        data5_1.push_back(rotation_error(0));
        data5_2.push_back(rotation_error(1));
        data5_3.push_back(rotation_error(2));

        
        // data5t_1.push_back(tl_angular_control);
        // data5t_2.push_back(0.0);
        // data5t_3.push_back(linear_control(0));

        // angular velocity error
        data6_1.push_back(angular_velocity_error(0));
        data6_2.push_back(angular_velocity_error(1));
        data6_3.push_back(angular_velocity_error(2));
        // data6t_1.push_back(0);
        // data6t_2.push_back(0);
        // data6t_3.push_back(0);

        // time
        data_time.push_back(current_time);


        // print joints and joint ids
        // for (int i = 0; i < mj_model->njnt; ++i) {
        //     // Get the joint ID (which is 'i' in this loop)
        //     int joint_id = i;

        //     // Get the joint name using mj_id2name
        //     // mj_id2name returns a const char*
        //     const char* joint_name = mj_id2name(mj_model, mjOBJ_JOINT, joint_id);

        //     // Print the ID and name
        //     if (joint_name) {
        //         std::cout << "ID: " << joint_id << ", Name: " << joint_name << std::endl;
        //     } else {
        //         // This case typically indicates an unnamed joint
        //         std::cout << "ID: " << joint_id << ", Name: (Unnamed Joint)" << std::endl;
        //     }
        // }



        controller.update_taskspace_targets(taskspace_targets);

        // Get Torque Command:
        Vector<model::nu_size> torque_command = controller.get_torque_command();
        double current_qp_obj = controller.get_last_qp_objective_value();

        int joint_id = mj_name2id(mj_model, mjOBJ_JOINT, "torso_left_thigh_shin_joint"); 
        int qp_index = mj_model->jnt_dofadr[joint_id];
        Vector<optimization::design_vector_size> solution = controller.get_solution();
        double tl_shin_qp_accel = solution(qp_index);

        double tl_shin_real_accel = mj_data->qacc[qp_index];        

        data5t_1.push_back(tl_angular_control);  // Desired (PD)
        data5t_2.push_back(tl_shin_qp_accel);    // Planned (QP)
        data5t_3.push_back(tl_shin_real_accel);  // Actual (Sim)
        
        // data5t_1.push_back(torque_command[0]);
        // data5t_2.push_back(torque_command[1]);
        // data5t_3.push_back(torque_command[2]);




        int tl_joint_id = mj_name2id(mj_model, mjOBJ_JOINT, "torso_left_thigh_shin_joint");
        int tl_dof_adr = mj_model->jnt_dofadr[tl_joint_id];
        double tl_angular_velocity2 = mj_data->qvel[tl_dof_adr]; // <--- Use this instead of (pos - last_pos)/dt        
        




        data6t_1.push_back(tl_angular_velocity2);
        data6t_2.push_back(torque_command[1]);
        data6t_3.push_back(torque_command[2]);        
        data6t_4.push_back(torque_command[3]);
        data6t_5.push_back(torque_command[4]);
        data6t_6.push_back(torque_command[5]);        
        data6t_7.push_back(torque_command[6]);
        data6t_8.push_back(torque_command[7]);
        data6t_9.push_back(current_qp_obj);        

        // Update Mujoco Data and Step:
        mj_data->ctrl = torque_command.data();
        mj_step(mj_model, mj_data);




        // ... after mj_step(mj_model, mj_data); ...

        // std::cout << "\n--- Torque Diagnostics (Time: " << mj_data->time << ") ---" << std::endl;
        // std::cout << "| Actuator Name          | Commanded (QP) | Actual (Sim)   | Diff        |" << std::endl;
        // std::cout << "|------------------------|----------------|----------------|-------------|" << std::endl;

        // for (int i = 0; i < mj_model->nu; ++i) {
        //     // Get Actuator Name
        //     const char* name = mj_id2name(mj_model, mjOBJ_ACTUATOR, i);
        //     if (!name) name = "Unnamed";

        //     double cmd = torque_command[i];
        //     double actual = mj_data->actuator_force[i];
        //     double diff = cmd - actual;

        //     // Print with fixed width for readability
        //     printf("| %-22s | %14.3f | %14.3f | %11.3f |\n", name, cmd, actual, diff);
        // }
        // std::cout << "--------------------------------------------------------------------------" << std::endl;        

        // ... inside your while(current_time < simulation_time) loop ...

        // 1. Get the DOF index for the Front Left Knee
        // int joint_id = mj_name2id(mj_model, mjOBJ_JOINT, "torso_left_thigh_shin_joint"); // Verify this name in your XML!
        // int dof_adr = mj_model->jnt_dofadr[joint_id];
        // int actuator_id = mj_name2id(mj_model, mjOBJ_ACTUATOR, "bl_knee"); // Verify this name!

        // // 2. Get the forces
        // double motor_torque = mj_data->qfrc_actuator[dof_adr]; // What the motor pushes
        // double friction     = mj_data->qfrc_passive[dof_adr];  // What the air/joints push back
        // double gravity      = mj_data->qfrc_bias[dof_adr];     // Gravity + Coriolis
        // double net_force    = motor_torque + friction - gravity; 

        // // 3. Print the Budget Breakdown
        // printf("Time: %.3f | Motor: %6.2f | Friction: %6.2f | Net: %6.2f | Accel(Sim): %6.2f\n", 
        //     mj_data->time, motor_torque, friction, net_force, mj_data->qacc[dof_adr]);        


        // // ... inside your loop ...

        // // Calculate current errors (you already have the variables, just print them)
        // double z_error = tlh_linear_position_error; // (Target Height - Actual Height)
        // double x_vel_error = forward_velocity_target - current_forward_velocity;
        // double angle_error = tl_angular_position_error;

        // // Print Diagnostic Line
        // printf("ERRORS | Z-Hgt: %6.3f | X-Vel: %6.3f | Ang: %6.3f || CMD | Z-Frc: %6.1f | X-Frc: %6.1f\n", 
        //     z_error, x_vel_error, angle_error, tlh_linear_control, x_accel_cmd);

        // printf("\n=== ACTUATOR DYNAMICS ===\n");
        // printf("| %-20s | %-10s | %-10s | %-10s |\n", "Name", "Type", "Gain", "Bias");
        // printf("|----------------------|------------|------------|------------|\n");

        // for (int i = 0; i < mj_model->nu; ++i) {
        //     const char* name = mj_id2name(mj_model, mjOBJ_ACTUATOR, i);
        //     if (!name) name = "Unnamed";

        //     // 1. Get Type (0=Motor, 1=Position, 2=Velocity, etc.)
        //     int type = mj_model->actuator_biastype[i]; 
        //     const char* type_str = "Unknown";
        //     if (type == mjBIAS_NONE) type_str = "Motor (Torque)"; 
        //     else if (type == mjBIAS_AFFINE) type_str = "Affine";
        //     else type_str = "Servo/Other";

        //     // 2. Get Gain (How much torque per unit of ctrl)
        //     // For a standard motor, this is usually the Gear ratio.
        //     double gain = mj_model->actuator_gear[6*i]; 

        //     printf("| %-20s | %-10s | %10.2f | %10.2f |\n", name, type_str, gain, 0.0);
        // }
        // printf("=========================\n\n");

        // ________________________________________________________________________    
        data7_1.push_back(mj_data->qacc[6]);
        data7_2.push_back(mj_data->qacc[7]);
        data7_3.push_back(mj_data->qacc[8]);        
        data7_4.push_back(mj_data->qacc[9]);
        data7_5.push_back(mj_data->qacc[10]);
        data7_6.push_back(mj_data->qacc[11]);        
        data7_7.push_back(mj_data->qacc[12]);
        data7_8.push_back(current_forward_velocity);        
        // ________________________________________________________________________    


        if(visualization_timer > visualization_interval) {
            visualization_start_time = mj_data->time;

            // MuJoCo HARD LIMIT is 1000. Do not exceed this or memory corrupts.
            int max_points = 1000; 
            int total_history = data_time.size();
            
            // We can only draw 'max_points'. If we have more, we must skip some.
            int count_to_plot = std::min(total_history, max_points);
            
            for (int k = 0; k < count_to_plot; ++k) {
                // Calculate the index 'i' in your large history vector
                // corresponding to the plot point 'k'.
                // If you have 5000 points, this picks indices 0, 5, 10, 15...
                int i = (int)((double)k / (count_to_plot - 1) * (total_history - 1));

                // --- LINE 0: Red (Desired) ---
                fig.linedata[0][2*k]   = (float)data_time[i];      // X: Time
                fig.linedata[0][2*k+1] = (float)data5t_1[i];     // Y: Desired
                
                // --- LINE 1: Blue (Actual) ---
                fig.linedata[1][2*k]   = (float)data_time[i];      // X: Time
                fig.linedata[1][2*k+1] = (float)data5t_2[i];     // Y: Actual

                // --- LINE 1: Blue (Actual) ---
                fig.linedata[2][2*k]   = (float)data_time[i];      // X: Time
                fig.linedata[2][2*k+1] = (float)data5t_3[i];     // Y: Actual

            }
            
            // Tell MuJoCo to draw exactly the number of points we filled
            fig.linepnt[0] = count_to_plot;
            fig.linepnt[1] = count_to_plot;
            fig.linepnt[2] = count_to_plot;

            // Inside the render loop:
            if (!fig.flg_extend) {
                // Keep a 5-second window ending at current time
                fig.range[0][0] = std::max(0.0, current_time - 5.0); 
                fig.range[0][1] = std::max(5.0, current_time);       
            }

            // --- 2. RENDER (Standard logic) ---
            mjrRect viewport_sim = {0, 0, 0, 0};
            glfwGetFramebufferSize(window, &viewport_sim.width, &viewport_sim.height);

            mjrRect viewport_plot = viewport_sim;
            viewport_plot.width = viewport_sim.width / 3;
            viewport_plot.left = viewport_sim.width - viewport_plot.width; 
            viewport_sim.width -= viewport_plot.width;

            mjv_updateScene(mj_model, mj_data, &opt, &pert, &cam, mjCAT_ALL, &scn);
            mjr_render(viewport_sim, &scn, &con);
            mjr_figure(viewport_plot, &fig, &con);

            // Overlay Text
            std::stringstream ss;
            ss << std::fixed << std::setprecision(3) << "Time: " << mj_data->time << " s";
            mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport_sim, ss.str().c_str(), 0, &con);

            glfwSwapBuffers(window);
            glfwPollEvents();
        }
    }

    // Clean up visualization:
    glfwTerminate();
    mjv_freeScene(&scn);
    mjr_freeContext(&con);

    // Stop Threads and Clean up:
    result.Update(controller.stop_thread());
    mj_deleteData(mj_data);
    mj_deleteModel(mj_model);
    ABSL_CHECK(result.ok()) << result.message();

    // save data to file
    std::ofstream outfile("osc_test_slowtumbling.txt");
    if (outfile.is_open()) {
        
        outfile << "time data1_1 data1_2 data1_3 data1_4 data1t_1 data1t_2 data1t_3 data1t_4 "
            << "data2_1 data2_2 data2_3 data2_4 data2t_1 data2t_2 data2t_3 data2t_4 "
            << "data3_1 data3_2 data3_3 data3_4 data3t_1 data3t_2 data3t_3 data3t_4 "
            << "data4_1 data4_2 data4_3 data4_4 data4t_1 data4t_2 data4t_3 data4t_4 "
            << "data5_1 data5_2 data5_3 data5t_1 data5t_2 data5t_3 "
            << "data6_1 data6_2 data6_3 data6t_1 data6t_2 data6t_3 data6t_4 data6t_5 data6t_6 data6t_7 data6t_8 data6t_9 "
            << "data7_1 data7_2 data7_3 data7_4 data7_5 data7_6 data7_7 data7_8 " << std::endl;

        for (size_t i = 0; i < data1_1.size(); ++i) {
            // Inside your loop where 'i' iterates from 0 to data1_1.size() - 1
            outfile << data_time[i] << " " << 
                       data1_1[i] << " " << data1_2[i] << " " << data1_3[i] << " " << data1_4[i] << " "
                    << data1t_1[i] << " " << data1t_2[i] << " " << data1t_3[i] << " " << data1t_4[i] << " "

                    << data2_1[i] << " " << data2_2[i] << " " << data2_3[i] << " " << data2_4[i] << " "
                    << data2t_1[i] << " " << data2t_2[i] << " " << data2t_3[i] << " " << data2t_4[i] << " "

                    << data3_1[i] << " " << data3_2[i] << " " << data3_3[i] << " " << data3_4[i] << " "
                    << data3t_1[i] << " " << data3t_2[i] << " " << data3t_3[i] << " " << data3t_4[i] << " "

                    << data4_1[i] << " " << data4_2[i] << " " << data4_3[i] << " " << data4_4[i] << " "
                    << data4t_1[i] << " " << data4t_2[i] << " " << data4t_3[i] << " " << data4t_4[i] << " "

                    << data5_1[i] << " " << data5_2[i] << " " << data5_3[i] << " "
                    << data5t_1[i] << " " << data5t_2[i] << " " << data5t_3[i] << " "

                    << data6_1[i] << " " << data6_2[i] << " " << data6_3[i]  << " "
                    << data6t_1[i] << " " << data6t_2[i] << " " << data6t_3[i] << " " << data6t_4[i] << " " << data6t_5[i] << " " << data6t_6[i] << " " << data6t_7[i] << " " << data6t_8[i] << " " << data6t_9[i]  << " "            

                    << data7_1[i] << " " << data7_2[i] << " " << data7_3[i] << " " << data7_4[i] << " " << data7_5[i] << " " << data7_6[i] << " " << data7_7[i] << " " << data7_8[i] << std::endl;               
        }
        outfile.close();
        std::cout << "Data saved to data.txt" << std::endl;
    } else {
        std::cerr << "Unable to open file for writing." << std::endl;
    }

    return 0;
}