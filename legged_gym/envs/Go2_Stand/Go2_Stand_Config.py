from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# ===== 两阶段课程开关 =====
# 'stage1' 简单站立：锁定 stand_command=-1（只练后腿站立），速度命令置零（不许走），
#          俯仰奖励加重收紧，关掉迈步/抬脚奖励，只要求"后腿撑稳、机身竖直"。
# 'stage2' 进阶：放开速度命令与迈步奖励，并把前腿从"收紧贴 default"改为"自然下垂"。
STAND_STAGE = 'stage2'
STAGE1 = STAND_STAGE == 'stage1'

class Go2_Stand_Cfg_Yu( LeggedRobotCfg ):

    class env:
        frame_stack = 1 #action stack
        c_frame_stack = 1 #critic 网络的堆叠帧数
        num_single_obs = 54 # =3(ang)+3(grav)+3(cmd)+12+12+12+8(分腿相位sin/cos×4)+1(stand_command)
        num_observations = int(frame_stack * num_single_obs)
        # privileged: obs(54) + lin_vel(3) + domain_rand(45) + contact_mask(4) = 106
        single_num_privileged_obs = 106
        num_privileged_obs = single_num_privileged_obs
        num_obs_hist = 5
        num_latent_dims = 16
        num_explicit_dims = 3  # estimated base lin_vel
        num_history_obs = num_obs_hist * num_single_obs
        num_actions = 12
        env_spacing = 3.  # not used with heightfields/trimeshes 
        send_timeouts = True # send time out information to the algorithm
        episode_length_s = 20 # episode length in seconds
        num_envs=4096
        test = False

    class terrain:
        mesh_type = 'trimesh' # "heightfield" # none, plane, heightfield or trimesh
        horizontal_scale = 0.1 # [m]
        vertical_scale = 0.005 # [m]
        border_size = 25 # [m]
        curriculum = False
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.
        # rough terrain only:
        measure_heights = True
        measured_points_x = [-0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] # 1mx1.6m rectangle (without center line)
        measured_points_y = [-0.5, -0.4, -0.3, -0.2, -0.1, 0., 0.1, 0.2, 0.3, 0.4, 0.5]
        selected = False# select a unique terrain type and pass all arguments
        terrain_kwargs = None # Dict of arguments for selected terrain
        max_init_terrain_level = 5 # starting curriculum state
        terrain_length = 8.
        terrain_width = 8.
        num_rows= 10 # number of terrain rows (levels)
        num_cols = 20 # number of terrain cols (types)
        # 15 项（严格对齐 terrain.py idx 0..14）：
        # [0:smooth_slope, 1:rough_slope, 2:stairs_up, 3:stairs_down, 4:discrete,
        #  5:single-gap, 6:step-stone, 7:stones-2rows, 8:stones-1row, 9:bridge,
        #  10:hurdle, 11:ramp, 12:half_stairs_25, 13:half_stairs_30, 14:pure_rough]
        terrain_proportions = [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1.0]
        rough_height = 0.025             # pure_rough 回退默认幅值（±2.5cm）
        rough_height_range = [0.005, 0.025]  # 梯度微粗糙地：±0.5cm ~ ±2.5cm（峰谷 1~5cm）
        rough_flat_prob = 0.20           # 20% 子地形保留纯平地，确保平地零速稳态与抗扰零退化
        rough_downsampled_scale = 0.2    # 20cm 水平起伏间距
        add_roughness = False
        # trimesh only:
        slope_treshold = 0.75 # slopes above this threshold will be corrected to vertical surfaces
    class commands:
        curriculum = False
        max_curriculum = 1.
        num_commands = 4 # default: lin_vel_x, lin_vel_y, ang_vel_yaw, heading (in heading mode ang_vel_yaw is recomputed from heading error)
        resampling_time = 8. # time before command are changed[s]
        heading_command = False # if true: compute ang vel command from heading error
        # 非 None 时锁定 stand_command 不再随机（stage1 只练后腿站立）
        fixed_stand_command = -1 if STAGE1 else None
        # 四足 stand_command=0
        class ranges_quad:
            lin_vel_x = [-1.0, 1.0]
            lin_vel_y = [-0.8, 0.8]
            ang_vel_yaw = [-1.0, 1.0]
            heading = [-3.14, 3.14]
        # 双足 handstand/legstand stand_command=±1
        class ranges_hand:
            # stage1：命令全零 → tracking_lin_vel/ang_vel 变成"站住别动"的奖励
            lin_vel_x = [0., 0.] if STAGE1 else [-0.4, 0.4]
            lin_vel_y = [-0.0, 0.0]
            ang_vel_yaw = [0., 0.] if STAGE1 else [-0.5, 0.5]
            heading = [-3.14, 3.14]
        # ===== 后腿站立零速防漂移门控配置 =====
        zero_cmd_prob_handstand = 0.25   # 后腿站立额外 25% 概率采全零命令
        yaw_deadband_handstand = 0.1     # |yaw_cmd|<0.1 置零
        zero_cmd_lin_thresh = 0.05       # 判定零速命令的阈值
        zero_cmd_yaw_thresh = 0.05

    class init_state( LeggedRobotCfg.init_state ):
        pos = [0.0, 0.0, 0.42] # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0] # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]
        default_joint_angles = { # = target angles [rad] when action = 0.0
            'FL_hip_joint': 0.1,   # [rad]
            'RL_hip_joint': 0.1,   # [rad]
            'FR_hip_joint': -0.1 ,  # [rad]
            'RR_hip_joint': -0.1,   # [rad]
            'FL_thigh_joint': 0.8,     # [rad]
            'RL_thigh_joint': 0.8,#1.,   # [rad]
            'FR_thigh_joint': 1.0,     # [rad]
            'RR_thigh_joint': 1.0,#1.,   # [rad]

            'FL_calf_joint': -1.5,   # [rad]
            'RL_calf_joint': -1.5,    # [rad]
            'FR_calf_joint': -1.5,  # [rad]
            'RR_calf_joint': -1.5,    # [rad]
        }

    class control( LeggedRobotCfg.control ):
        # PD Drive parameters:
        control_type = 'P'
        stiffness = {'joint': 28.}  # [N*m/rad]
        damping = {'joint': 0.7}     # [N*m*s/rad]
        # action scale: target angle = actionScale * action + defaultAngle
        action_scale = 0.25
        # decimation: Number of control action updates @ sim DT per policy DT
        decimation = 4
    class asset:
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go2/urdf/go2.urdf'
        name = "go2"
        foot_name = "foot"
        penalize_contacts_on = ["thigh", "calf","Head","hip",]
        terminate_after_contacts_on = ["base",]
        front_feet=['FL_foot', 'FR_foot']  # legstand 支撑腿（后腿腾空）
        rear_feet=['RL_foot', 'RR_foot']   # handstand 支撑腿（前腿腾空）
        threshold=5.0
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        disable_gravity = False
        collapse_fixed_joints = True # merge bodies connected by fixed joints. Specific fixed joints can be kept by adding " <... dont_collapse="true">
        fix_base_link = False # fixe the base of the robot
        default_dof_drive_mode = 3 # see GymDofDriveModeFlags (0 is none, 1 is pos tgt, 2 is vel tgt, 3 effort)
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter
        replace_cylinder_with_capsule = True # replace collision cylinders with capsules, leads to faster/more stable simulation
        flip_visual_attachments = True # Some .obj meshes must be flipped from y-up to z-up
        
        density = 0.001
        angular_damping = 0.
        linear_damping = 0.
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.0  # 分关节设置，见 armature_hip / armature_calf
        # mjlab Go2: ROTOR_INERTIA=0.000111842; hip gear=6.33; calf gear=6.33*1.92
        armature_hip = 0.0044813859138   # hip & thigh reflected
        armature_calf = 0.016520181032632315
        thickness = 0.01
    class domain_rand:
        randomize_friction = True
        friction_range = [0.15,1.2]  # 覆盖 μ=0.2 低摩擦边界

        randomize_restitution = True
        restitution_range = [0.0, 1.0]

        # ===== 瞬时速度冲量推扰（Impulse Push）=====
        push_robots = True
        push_interval_s = 6.0                       # 保留原字段（全局间隔，兼容旧逻辑）
        push_interval_range_s = [4.0, 8.0]          # 每 env 独立随机间隔，4096 env 自然错峰
        push_grace_s = 2.0                          # reset 后起身保护期，期间不施加任何推扰
        push_mode = 'additive'                      # 'additive' 叠加 += / 'overwrite' 旧覆写兼容
        max_push_vel_xy = 0.8                       # 四足水平冲量上限 ±0.8 m/s
        max_push_ang_vel = 0.6                      # 角速度冲量上限 ±0.6 rad/s
        max_push_vel_x_biped = 0.7                  # 双足前后冲量上限 ±0.7 m/s
        max_push_vel_y_biped = 0.75                 # 双足侧向冲量定向强化 ±0.75 m/s

        # ===== 持续外力 & 倾覆力矩扰动（Persistent Force/Torque）=====
        persistent_disturbance = True
        disturbance_grace_s = 2.0                   # 与起身保护期一致
        disturbance_interval_range_s = [4.0, 8.0]   # 每 env 独立空闲倒计时
        disturbance_duration_range_s = [0.25, 0.60] # 单次持续推搡时长
        disturbance_mode_probs = [0.6, 0.2, 0.2]    # 纯外力 / 纯力矩 / 外力+力矩
        # 世界/环境系（ENV_SPACE）幅值上限
        disturbance_force_xy_quad = 55.0            # N
        disturbance_force_z_quad = 15.0             # N
        disturbance_torque_xy_quad = 15.0           # N·m
        disturbance_force_x_biped = 45.0            # N，覆盖 -X 40N 翻车区
        disturbance_force_y_biped = 45.0            # N，重点补强 +Y 20N 弱点
        disturbance_force_z_biped = 10.0            # N
        disturbance_torque_x_biped = 18.0           # N·m
        disturbance_torque_y_biped = 20.0           # N·m，覆盖 -My 20N·m 仰翻区

        # ===== 防崩盘抗扰渐进课程 =====
        disturbance_curriculum = True
        disturbance_curriculum_start_scale = 0.65   # 基于满抗扰平地模型切入粗糙微地形：0.65 平滑起步
        disturbance_curriculum_ramp_steps = 24000   # ≈1000 PPO iter × 24 steps 爬坡回满额 1.0

        randomize_base_mass = True
        added_base_mass_range = [-1.0,3.0]

        randomize_link_mass = True
        multiplied_link_mass_range = [0.9, 1.1]

        randomize_base_com = True
        added_base_com_range = [-0.03, 0.03]

        randomize_pd_gains = True
        stiffness_multiplier_range = [0.9, 1.1]  
        damping_multiplier_range = [0.9, 1.1]
        torque_multiplier_range = [0.8, 1.2]

        randomize_motor_zero_offset = True
        motor_zero_offset_range = [-0.035, 0.035] # Offset to add to the motor angles

        delay = True  # HIMLoco 式 action delay：0~decimation 子步内随机切换点

        randomize_joint_friction = True
        joint_friction_range = [0.02, 0.05]

        randomize_joint_damping = True
        joint_damping_range = [0.02, 0.06]

        randomize_joint_armature = False
        joint_armature_range = [0.003, 0.006]    # unused when randomize_joint_armature=False
    class rewards:
        soft_dof_pos_limit = 0.9 # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 0.95
        soft_torque_limit = 0.95

        class scales:
            termination = -200.0
            tracking_lin_vel = 1.75
            tracking_ang_vel = 1.2
            # lin_vel_z = 0.2
            # 注意：本仓库 _reward_ang_vel_xy 是 exp(-|w_xy|)（静止=1），
            # 所以正系数才是"抑制抖动"，与标准 legged_gym 的负系数写法相反
            ang_vel_xy = 0.2 if STAGE1 else 0.
            torques = -0.0001
            dof_vel = -1e-4
            dof_acc = -2.5e-7
            action_rate = -0.01
            collision = -2.0  # 惩罚非足端连杆碰撞
            dof_pos_limits=-2.0

            body_orientation_quad = 1.2
            body_orientation_handstand = 1.2  # 后腿直立无奇异重力投影姿态跟踪
            body_orientation_legstand = 1.2
            pitch_rate_handstand = 0.0  # 消融保留项（默认关闭）
            base_height_quad = 1.
            base_height_handstand = 1.  # 后腿直立目标基座高度 0.52 m
            base_height_legstand = 1.
            default_hip_pos=-0.5
            # default_pos_reward=0.2

            gait_quad = 0.9       # stand_command=0 四足步态相位跟踪
            gait_handstand = 0.9   # stand_command=-1 后腿支撑（零速时由门控切为双后足共支撑）
            gait_legstand = 0.9    # stand_command=+1 前腿支撑（后腿腾空）

            # 消融保留项（默认关闭，双足共支撑由零速门控 gait_handstand 接管）
            rear_feet_contact_handstand = 0.0

            rear_contact_hand =-1.0  # 惩罚腾空腿触地（handstand 前腿 / legstand 后腿）
            foot_slip = -0.1
            foot_clearance_quad = 0.3
            foot_clearance_handstand = 0.3  # 后腿摆动抬脚高度跟踪
            foot_clearance_legstand = 0.3
            dof_pos_handstand = -0.2  # 腾空前腿关节姿态正则化
            dof_pos_legstand = -0.2   # 腾空后腿关节姿态正则化
            # ===== 后腿站立零速防漂移与静力学平衡（仅 stand_command=-1 生效） =====
            stand_still_handstand = 1.5          # 零速时窄核奖励静止（抹平 tracking_sigma=0.25 平顶区）
            com_over_feet_handstand = 1.0        # 零速时真实整机质心水平投影对准两后脚中点
            lin_vel_z_world_handstand = -0.2     # 世界系竖直速度²阻尼（不影响起身）
            ang_vel_xy_world_handstand = -0.02   # 世界系水平横滚/俯仰角速度²阻尼


        only_positive_rewards = False # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        base_height_target_quad = 0.35
        base_height_target_handstand = 0.52  # 双足（必须够高，四足蹲不到 0.52 → 逼它站上后腿）
        base_height_target_legstand = 0.5   # 双足
        base_height_sigma_quad = 0.05
        base_height_sigma_stand = 0.25

        body_pitch_target_quad = 0.0
        body_orientation_sigma_quad = 0.04

        # 本仓库 get_euler_xyz：绕 +y 的正 pitch 让机身 +x 指向世界 -z（低头）
        # handstand 后腿撑、+x 朝上 → pitch ≈ -π/2；legstand 前腿撑、+x 朝下 → pitch ≈ +π/2
        body_pitch_target_handstand = -1.5708 # -90°，后腿撑地竖直（重力投影无死锁，后仰平衡连续）
        # 由 0.50 收紧至 0.25：抑制稳态前倾 12°，同时对 2°~4° 质心平衡微调几乎不扣分
        body_orientation_sigma_handstand = 0.25
        body_pitch_target_legstand = 1.466    # ≈+84°，前腿撑地、机身 x 朝下
        body_orientation_sigma_legstand = 0.50

        # 后腿站立时前腿目标位姿 [FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf]
        # 与默认关节角对齐，确保四足→后腿起身过渡平顺
        handstand_front_dof_target = [0.1, 0.8, -1.5, -0.1, 1.0, -1.5]

        stand_still_sigma = 0.01     # v=0.1m/s → exp(-1)=0.37
        com_over_feet_sigma = 0.01   # 偏 10cm → 0.37

        foot_clearance_target = 0.05
        foot_height_offset = 0.02
        foot_clearance_tracking_sigma = 0.01

        max_contact_force = 200. # forces above this value are penalized

        cycle_time=0.5
        duty_factor_quad = 0.5    # 四足：leg_phase∈[0,duty) 支撑，[duty,1) 摆动
        duty_factor_biped = 0.6   # 双足（handstand/legstand）：支撑占比更大更稳
        gait_offsets = [0.0, 0.5, 0.5, 0.0]  # FL, FR, RL, RR 对角同相


    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.

    class noise:
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    # viewer camera:
    class viewer:
        ref_env = 0
        pos = [10, 0, 6]  # [m]
        lookat = [11., 5, 3.]  # [m]

    class sim:
        dt =  0.005
        substeps = 1
        gravity = [0., 0. ,-9.81]  # [m/s^2]
        up_axis = 1  # 0 is y, 1 is z

        class physx:
            num_threads = 10
            solver_type = 1  # 0: pgs, 1: tgs
            num_position_iterations = 4
            num_velocity_iterations = 0
            contact_offset = 0.01  # [m]
            rest_offset = 0.0   # [m]
            bounce_threshold_velocity = 0.5 #0.5 [m/s]
            max_depenetration_velocity = 1.0
            max_gpu_contact_pairs = 2**23 #2**24 -> needed for 8000 envs and more
            default_buffer_size_multiplier = 5
            contact_collection = 2 # 0: never, 1: last sub-step, 2: all sub-steps (default=2)


class Go2_Stand_PPO_Yu(LeggedRobotCfgPPO):
    seed = 1
    runner_class_name = 'DreamWaQRunner'
    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        
    class algorithm:
        # training params
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.001 # 微调阶段降至 0.001，防止探索噪声缓慢爬升引起零速抖动或熵膨胀
        num_learning_epochs = 5
        num_mini_batches = 4 # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-4 # 续训微调推荐使用 1e-4；从零训练请改回 3e-4
        schedule = 'fixed' # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.
        vae_kl_weight = 1.0
        sym_loss = True
        # 54 维 obs 镜像置换表（与 compute_observations 布局严格对齐）：
        # [0:3]角速度: 轴向量 (-wx, wy, -wz) | [3:6]重力投影: 极向量 (gx, -gy, gz)
        # [6:9]命令: (vx, -vy, -wyaw) | [9:21/21:33/33:45] dof_pos/vel/action: FL<->FR, RL<->RR, hip 取反
        # [45:49]分腿sin(FL,FR,RL,RR) [49:53]cos(同序)：镜像 FL<->FR、RL<->RR 段内互换
        # [53] stand_command 不变
        obs_permutation = [-0.0001, 1, -2,            # ang_vel
                           3, -4, 5,                   # gravity (gy 取反)
                           6, -7, -8,                  # commands
                           -12, 13, 14,                # dof_pos FL <- FR(hip取反)
                           -9, 10, 11,                 # dof_pos FR <- FL
                           -18, 19, 20,                # dof_pos RL <- RR
                           -15, 16, 17,                # dof_pos RR <- RL
                           -24, 25, 26,                # dof_vel FL <- FR
                           -21, 22, 23,                # dof_vel FR <- FL
                           -30, 31, 32,                # dof_vel RL <- RR
                           -27, 28, 29,                # dof_vel RR <- RL
                           -36, 37, 38,                # actions FL <- FR
                           -33, 34, 35,                # actions FR <- FL
                           -42, 43, 44,                # actions RL <- RR
                           -39, 40, 41,                # actions RR <- RL
                           46, 45, 48, 47,             # 分腿 sin：FL<->FR, RL<->RR
                           50, 49, 52, 51,             # 分腿 cos：FL<->FR, RL<->RR
                           53]                         # stand_command
        act_permutation = [-3, 4, 5,-0.0001, 1, 2 , -9, 10, 11,-6, 7, 8,]#关节电机的对陈关系
        frame_stack = 5  # obs_hist = 5 * 54，与 num_obs_hist 一致
        sym_coef = 1.0
    class runner:
        policy_class_name = 'ActorCriticDreamWaQ'
        algorithm_class_name = 'PPO_DreamWaQ'
        num_steps_per_env = 24 # per iteration
        max_iterations = 50000 # number of policy updates

        # logging
        save_interval = 100 # 每 100 轮保存一个 model 检查点
        experiment_name = 'go2_stand'
        run_name = ''
        # load and resume
        resume = False
        load_run = -1 # -1 = last run
        checkpoint = -1 # -1 = last saved model
        resume_path = None # updated from load_run and chkpt
