from collections import defaultdict
import hashlib
import math
import os
import xml.etree.ElementTree as ET

import numpy as np


SIDES = ('L', 'R')
JOINTS = ('hip', 'knee', 'ankle')
GROUPS = ('ankle_E', 'ankle_F', 'hip_E', 'hip_F', 'knee_E', 'knee_F')
PATH_ARMS_M = {'hip_E': -.004, 'hip_F': .0045, 'knee_E': .003, 'knee_F': -.0125}
ANKLE_PATH_ARMS_M = {'ankle_E': -.006, 'ankle_F': .0051}
ANKLE_PATH_LENGTHS_MM = {'ankle_E': 15.3, 'ankle_F': 14.6}
ANKLE_PATH_REFERENCE_RAD = 1.05  # effective MuJoCo qpos, calibrated on recorded muscle responses
KNEE_F_HIP_ARM_M = -.0025  # biceps femoris also extends the hip
PEAK_FORCE_N = {'ankle_E': 3.5, 'ankle_F': 5.6, 'hip_E': 4., 'hip_F': 15.7,
                'knee_E': 4., 'knee_F': 3.1}
# Initial kinetics calibrated on short replays of the recorded muscle voltage and length.
NEURAL_ACTIVATION_KINETICS = {
    'hip_E': {'release_decay_ms': 25., 'am_rise_scale': 1., 'am_fall_scale': .85},
    'hip_F': {'release_decay_ms': 25., 'am_rise_scale': .90, 'am_fall_scale': .95},
    'ankle_E': {'release_decay_ms': 9., 'am_rise_scale': .85, 'am_fall_scale': .40},
    'ankle_F': {'release_decay_ms': 25., 'am_rise_scale': .27, 'am_fall_scale': .75},
    'knee_E': {'release_decay_ms': 17., 'am_rise_scale': .70, 'am_fall_scale': .58},
    'knee_F': {'release_decay_ms': 25., 'am_rise_scale': .50, 'am_fall_scale': .70},
}
# Representative path and optimal fibre lengths (mm). The longer fibres of
# the proximal flexors accommodate the excursion from their moment arms.
PROXIMAL_FLEXOR_LENGTHS_MM = {'hip_F': (55.5, 23.6), 'knee_F': (51., 34.)}
SOURCE_ANKLE_NEUTRAL_RAD = 1.59  # in the validation rig's coordinate convention
ANKLE_MIN_INTERIOR_RAD = math.radians(30)
ANKLE_SPRING_INTERIOR_RAD = math.radians(48)
FLAT_SHANK_CLEARANCE_M = .0035
ANKLE_PASSIVE_STIFFNESS_SCALE = .80
ANKLE_EXTENSION_STIFFNESS_RATIO = .90
KNEE_PASSIVE_STIFFNESS_NM_PER_RAD = .008
KNEE_PASSIVE_REFERENCE_RAD = .10
TOE_RANGE_RAD = (-.8, .3)
MAX_PHYSICS_DT_MS = .25
TOE_COMPLIANCE = dict(range='-1.0 0.8', stiffness='0.011', damping='0.0005', armature='0.00001')
PELVIS_LINKS = {'x': (40., .32, .004), 'z': (100., .8, 0.)}


def _couple_pelvis_and_toes(root):
    for side in SIDES:
        root.find(f".//joint[@name='toe_m_jnt_{side}']").attrib.update(TOE_COMPLIANCE)
    for axis, (stiffness, damping, travel) in PELVIS_LINKS.items():
        link = ET.SubElement(root.find('tendon'), 'fixed', name=f'pelvis_link_{axis}',
                             stiffness=str(stiffness), damping=str(damping),
                             springlength=f'{-travel} {travel}' if travel else '0')
        for side, sign in zip(SIDES, ('1', '-1')):
            ET.SubElement(link, 'joint', joint=f'pelvis_{axis}_m_{side}', coef=sign)

RIG_FORCE_SCALE = {'ankle_E': .75, 'ankle_F': 1., 'hip_E': 1., 'hip_F': 1.25,
                   'knee_E': .47, 'knee_F': 1.25}
RIG_HINGE_SCALE = {'armature': .20, 'damping': .30, 'stiffness': .65}
RIG_CONTACT_S = .012
NEUTRAL_ANGLES = dict(zip(JOINTS, (-.25, .65, .65)))
LEADING_ANGLE_OFFSETS = dict(zip(JOINTS, (-.08, .20, -.06)))
REST_FIBRE_FRACTION = .6
STANCE_KNEE_ANGLE_RAD = math.radians(100)  # interior angle of the weight-bearing knee
PELVIS_SUPPORT_FRACTION = .50
PELVIS_MAX_ELASTIC_SUPPORT_FRACTION = .70
PELVIS_SUPPORT_TRAVEL_M = .003
PELVIS_DAMPING_RATIO = 1.
PELVIS_JOINT = 'pelvis_slide_z'
PELVIS_SUPPORT_ACTUATOR = 'pelvis_support'
HINGE_DAMPING = {'hip': .0003, 'knee': .0003, 'ankle': .0001, 'toe': .0001}


def source_path():
    from constants import CPG_TREADMILL_XML

    return CPG_TREADMILL_XML


def _position_sole(world, side):
    shank = world.find(f".//geom[@name='shank_m_geom_{side}']")
    shank.set('contype', '2')
    shank.set('conaffinity', '1')
    body = world.find(f".//body[@name='foot_m_{side}']")
    foot = body.find(f"geom[@name='foot_m_geom_{side}']")
    heel, forefoot = np.fromstring(foot.get('fromto'), sep=' ').reshape(2, 3)
    dx, _, dz = forefoot - heel
    down = np.array([dz, 0., -dx]) / math.hypot(dx, dz)
    sole_depth = float(heel @ down) + float(foot.get('size').split()[0])
    target = float(shank.get('size').split()[0]) + FLAT_SHANK_CLEARANCE_M
    shift = max(0., target - sole_depth) * down
    foot.set('fromto', ' '.join(map(str, np.r_[heel + shift, forefoot + shift])))
    for element in body.findall('site') + body.findall('body'):
        pos = np.fromstring(element.get('pos'), sep=' ')
        element.set('pos', ' '.join(map(str, pos + shift)))
    return math.atan2(dz, dx)


def make_force_scene(xml, controlled_mass_kg, exchange_ms, belt_mps):
    root = ET.fromstring(xml)
    root.set('model', 'memcpg_treadmill')
    root.find('compiler').set('settotalmass', str(controlled_mass_kg))
    root.find('option').set('timestep', str(exchange_ms / 1000))
    world = root.find('worldbody')
    rail = ET.SubElement(world, 'body', name='shared_pelvis')
    pelvis_joint = ET.SubElement(rail, 'joint', name=PELVIS_JOINT, type='slide',
                                 axis='0 0 1', armature='0')
    for side in SIDES:
        reference = world.find(f"body[@name='pelvis_ref_{side}']")
        if reference is not None:
            world.remove(reference)
        pelvis = world.find(f"body[@name='pelvis_m_{side}']")
        mount = np.array(pelvis.get('pos').split(), dtype=float)
        # Put the original pelvis mass on the rail and keep each hip at its mount offset.
        geom = pelvis.find(f"geom[@name='pelvis_m_geom_{side}']")
        ends = np.array(geom.get('fromto').split(), dtype=float).reshape(2, 3)
        geom.set('fromto', ' '.join(map(str, (ends + mount).ravel())))
        pelvis.remove(geom)
        rail.append(geom)
        del pelvis.attrib['mocap']
        world.remove(pelvis)
        rail.append(pelvis)
    belt = world.find("geom[@name='treadmill']")
    belt.set('surfacevel', f'{-belt_mps} 0 0 0 0 0')
    constraints = root.find('actuator')
    sensors = root.find('sensor')
    root.remove(constraints)
    if sensors is not None:
        root.remove(sensors)
    actuators = ET.SubElement(root, 'actuator')
    gravity_z = float(root.find('option').get('gravity', '0 0 -9.81').split()[2])
    weight_n = -controlled_mass_kg * gravity_z
    if not math.isfinite(weight_n) or weight_n <= 0.:
        raise ValueError('Body weight support requires downward vertical gravity')
    if not 0. <= PELVIS_SUPPORT_FRACTION < PELVIS_MAX_ELASTIC_SUPPORT_FRACTION < 1.:
        raise ValueError('Pelvis support fractions must increase from the preload to a limit below full weight')
    preload_n = PELVIS_SUPPORT_FRACTION * weight_n
    limit_n = PELVIS_MAX_ELASTIC_SUPPORT_FRACTION * weight_n
    stiffness = (limit_n - preload_n) / PELVIS_SUPPORT_TRAVEL_M
    damping = 2 * PELVIS_DAMPING_RATIO * math.sqrt(stiffness * controlled_mass_kg)
    pelvis_joint.set('damping', str(damping))
    ET.SubElement(actuators, 'general', name=PELVIS_SUPPORT_ACTUATOR, joint=PELVIS_JOINT,
                  dyntype='none', gaintype='fixed', gainprm='0', biastype='affine',
                  biasprm=f'{preload_n} {-stiffness} 0',
                  forcelimited='true', forcerange=f'0 {limit_n}')
    tendons = root.find('tendon')
    for side in SIDES:
        for joint, damping in HINGE_DAMPING.items():
            name = f'toe_m_jnt_{side}' if joint == 'toe' else f'{joint}_m_{side}'
            hinge = world.find(f".//joint[@name='{name}']")
            hinge.set('armature', '0')
            hinge.set('damping', str(damping))
        knee = world.find(f".//joint[@name='knee_m_{side}']")
        knee.set('stiffness', str(KNEE_PASSIVE_STIFFNESS_NM_PER_RAD))
        knee.set('springref', str(KNEE_PASSIVE_REFERENCE_RAD))
        toe = world.find(f".//joint[@name='toe_m_jnt_{side}']")
        toe.set('stiffness', '.004')
        # A passive toe yields upward under load and has limited downward curl.
        toe.set('range', ' '.join(map(str, TOE_RANGE_RAD)))
        sole_pitch = _position_sole(world, side)
        ankle = world.find(f".//joint[@name='ankle_m_{side}']")
        ankle.set('ref', str(sum(NEUTRAL_ANGLES.values()) - sole_pitch))
        for group in GROUPS:
            joint = group.split('_')[0]
            tendon_name = f'{group}_path_{side}'
            tendon = ET.SubElement(tendons, 'fixed', name=tendon_name)
            arm = ANKLE_PATH_ARMS_M[group] if joint == 'ankle' else PATH_ARMS_M[group]
            ET.SubElement(tendon, 'joint', joint=f'{joint}_m_{side}', coef=str(arm))
            if group == 'knee_F':
                ET.SubElement(tendon, 'joint', joint=f'hip_m_{side}', coef=str(KNEE_F_HIP_ARM_M))
            ET.SubElement(actuators, 'motor', name=f'tension_{group}_{side}',
                          tendon=tendon_name, gear='1')
    return ET.tostring(root, encoding='unicode')


class TreadmillBody:
    def __init__(self, path, exchange_ms, belt_mps, leading_side='none', cut_fields=0, *, balance=False, paw_pelvis=False):
        import mujoco

        self.mj = mujoco
        source = path.read_bytes()
        self.physics_substeps = max(1, math.ceil(exchange_ms / MAX_PHYSICS_DT_MS))
        self.dynamic_pelvis = ET.fromstring(source).find(".//joint[@name='pelvis_z_m_L']") is not None
        if self.dynamic_pelvis:
            self._init_rig(source, path, exchange_ms, belt_mps, leading_side, cut_fields, balance, paw_pelvis)
            return
        # Older mocap scenes still need the shared vertical support.
        original = mujoco.MjModel.from_xml_string(source.decode())
        controlled_mass = self._controlled_mass(original)
        physics_dt_ms = exchange_ms / self.physics_substeps
        scene = make_force_scene(source, controlled_mass, physics_dt_ms, belt_mps)
        self.model = model = mujoco.MjModel.from_xml_string(scene)
        self.data = data = mujoco.MjData(model)
        self._bind_rig()
        self.pelvis_support_id = model.actuator(PELVIS_SUPPORT_ACTUATOR).id
        pelvis_joint = model.joint(PELVIS_JOINT).id
        self.pelvis_qpos = int(model.jnt_qposadr[pelvis_joint])
        self.pelvis_dof = int(model.jnt_dofadr[pelvis_joint])
        for joints in self.joint_ids.values():
            for joint, joint_id in joints.items():
                data.qpos[model.jnt_qposadr[joint_id]] = NEUTRAL_ANGLES[joint]
        mujoco.mj_forward(model, data)
        neutral_tendon_lengths = data.ten_length[self.tendon_ids].copy()
        for side in SIDES:
            thigh = model.body(f'shank_m_{side}').pos[[0, 2]]
            shank = model.body(f'foot_m_{side}').pos[[0, 2]]
            turn = math.pi - STANCE_KNEE_ANGLE_RAD
            l1, l2 = np.linalg.norm(thigh), np.linalg.norm(shank)
            thigh_angle = -math.pi / 2 + math.atan2(l2 * math.sin(turn), l1 + l2 * math.cos(turn))
            hip = math.atan2(thigh[1], thigh[0]) - thigh_angle
            knee = math.atan2(shank[1], shank[0]) - (thigh_angle - turn) - hip
            ankle = sum(NEUTRAL_ANGLES.values()) - hip - knee
            for joint, angle in zip(JOINTS, (hip, knee, ankle)):
                data.joint(f'{joint}_m_{side}').qpos[0] = angle
        mujoco.mj_forward(model, data)
        stance_tendon_lengths = data.ten_length[self.tendon_ids].copy()
        standing_ankles = {side: float(data.joint(f'ankle_m_{side}').qpos[0]) for side in SIDES}
        standing_qpos = data.qpos.copy()
        belt_pos = data.geom_xpos[self.belt_id].copy()
        belt_pos[2] = min(self._paw_bottom(side) for side in SIDES) + .0005
        root = ET.fromstring(scene)
        root.find("worldbody/geom[@name='treadmill']").set('pos', ' '.join(map(str, belt_pos)))
        self.ankle_interior_offset = {}
        ankle_springs = {}
        for side in SIDES:
            ankle = root.find(f".//joint[@name='ankle_m_{side}']")
            pivot = data.joint(f'ankle_m_{side}').xanchor
            u = data.joint(f'knee_m_{side}').xanchor - pivot
            v = data.joint(f'toe_m_jnt_{side}').xanchor - pivot
            interior = math.atan2(u[2] * v[0] - u[0] * v[2], u @ v)
            offset = self.ankle_interior_offset[side] = interior - standing_ankles[side]
            limits = np.fromstring(ankle.get('range'), sep=' ')
            limits += standing_ankles[side] - SOURCE_ANKLE_NEUTRAL_RAD
            limits[0] = max(limits[0], ANKLE_MIN_INTERIOR_RAD - offset)
            if not (limits[0] < ANKLE_SPRING_INTERIOR_RAD - offset < limits[1]
                    and limits[0] < standing_ankles[side] < limits[1]):
                raise ValueError(f'Incompatible ankle geometry or limits on side {side}')
            ankle.set('range', ' '.join(map(str, limits)))
            ankle_id = self.joint_ids[side]['ankle']
            neutral = ANKLE_SPRING_INTERIOR_RAD - offset
            flexion_k = float(ANKLE_PASSIVE_STIFFNESS_SCALE * model.jnt_stiffness[ankle_id])
            extension_k = flexion_k * ANKLE_EXTENSION_STIFFNESS_RATIO
            ankle.set('springref', str(neutral))
            ankle.set('stiffness', str(extension_k))
            supplement = ET.SubElement(
                root.find('tendon'), 'fixed', name=f'ankle_flexion_spring_{side}',
                stiffness=str(flexion_k - extension_k), springlength=f'{neutral} {neutral + math.pi}')
            ET.SubElement(supplement, 'joint', joint=ankle.get('name'), coef='1')
            ankle_springs[side] = {
                'reference_rad': neutral, 'reference_interior_rad': ANKLE_SPRING_INTERIOR_RAD,
                'stiffness_Nm_per_rad': extension_k,
                'flexion_stiffness_Nm_per_rad': flexion_k,
                'extension_stiffness_Nm_per_rad': extension_k,
            }
        self.model = model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = data = mujoco.MjData(model)
        data.qpos[:] = standing_qpos
        mujoco.mj_forward(model, data)
        self._configure_cut(cut_fields)
        reference_paths_mm = np.array([ANKLE_PATH_LENGTHS_MM.get(group, 25.) for _, group in self.pairs])
        rest_fibres = REST_FIBRE_FRACTION * reference_paths_mm
        reference_tendon_lengths = neutral_tendon_lengths.copy()
        for i, (_, group) in enumerate(self.pairs):
            if group in ANKLE_PATH_ARMS_M:
                reference_tendon_lengths[i] = ANKLE_PATH_ARMS_M[group] * ANKLE_PATH_REFERENCE_RAD
            elif group in PROXIMAL_FLEXOR_LENGTHS_MM:
                reference_paths_mm[i], rest_fibres[i] = PROXIMAL_FLEXOR_LENGTHS_MM[group]
                reference_tendon_lengths[i] = stance_tendon_lengths[i]
        self.path_offset_m = reference_paths_mm / 1000 - reference_tendon_lengths
        if leading_side != 'none':
            for joint, idx in self.joint_ids[leading_side].items():
                data.qpos[model.jnt_qposadr[idx]] += LEADING_ANGLE_OFFSETS[joint]
            mujoco.mj_forward(model, data)
        weight_n = -controlled_mass * float(model.opt.gravity[2])
        nominal_paw_load_n = (1. - PELVIS_SUPPORT_FRACTION) * weight_n
        standing_load = self._place_pelvis(nominal_paw_load_n)
        stiffness = -float(model.actuator_biasprm[self.pelvis_support_id, 1])
        initial_paw_load = dict.fromkeys(SIDES, 0.)
        for side, _, _, normal in self._paw_contacts():
            initial_paw_load[side] += normal
        self.rest_fibres_mm = rest_fibres
        self.metadata = {
            'source_xml_sha256': hashlib.sha256(source).hexdigest(), 'source_xml': str(path),
            'engine_version': mujoco.__version__, 'belt_mps': belt_mps, 'exchange_ms': exchange_ms,
            'physics_dt_ms': physics_dt_ms, 'physics_substeps': self.physics_substeps,
            'belt_height_m': float(data.geom_xpos[self.belt_id, 2]),
            'pelvis': 'shared vertical slide with a force-limited spring and viscous damping',
            'hinge_damping_Nm_s_per_rad': HINGE_DAMPING, 'hinge_armature_kg_m2': 0.,
            'pelvis_support': {
                'body_weight_N': weight_n,
                'nominal_support_fraction': PELVIS_SUPPORT_FRACTION,
                'maximum_support_fraction': PELVIS_MAX_ELASTIC_SUPPORT_FRACTION,
                'force_limit_applies_to': 'elastic support',
                'nominal_paw_load_N': nominal_paw_load_n,
                'initial_support_N': float(data.actuator_force[self.pelvis_support_id]),
                'initial_pelvis_displacement_mm': 1000 * float(data.qpos[self.pelvis_qpos]),
                'standing_paw_load_N': standing_load,
                'initial_paw_load_N': initial_paw_load,
                'stiffness_N_per_m': stiffness,
                'damping_N_s_per_m': float(model.dof_damping[self.pelvis_dof]),
            },
            'initial_fibre_equilibrium': 'passive tendon and fibre force balance',
            'muscle_groups': self.names,
            'controlled_mass_kg': controlled_mass, 'leading_side': leading_side,
            'initial_angles_rad': {side: {joint: float(data.qpos[model.jnt_qposadr[idx]])
                                          for joint, idx in joints.items()}
                                   for side, joints in self.joint_ids.items()},
            'proximal_dlength_dangle_m': PATH_ARMS_M, 'peak_force_N': PEAK_FORCE_N,
            'ankle_dlength_dangle_m': ANKLE_PATH_ARMS_M,
            'neutral_foot_pitch_rad': 0.,
            'standing_knee_interior_rad': STANCE_KNEE_ANGLE_RAD,
            'knee_F_dlength_dhip_m_per_rad': KNEE_F_HIP_ARM_M,
            'ankle_length_reference_angles_rad': dict.fromkeys(SIDES, ANKLE_PATH_REFERENCE_RAD),
            'standing_ankle_angles_rad': standing_ankles,
            'ankle_interior_offset_rad': self.ankle_interior_offset,
            'flat_shank_clearance_m': FLAT_SHANK_CLEARANCE_M,
            'ankle_interior_limits_rad': {
                s: (model.jnt_range[joints['ankle']] + self.ankle_interior_offset[s]).tolist()
                for s, joints in self.joint_ids.items()},
            'ankle_limits_rad': {side: model.jnt_range[joints['ankle']].tolist()
                                 for side, joints in self.joint_ids.items()},
            'ankle_passive_spring': ankle_springs,
            'knee_passive_spring': {
                'stiffness_Nm_per_rad': KNEE_PASSIVE_STIFFNESS_NM_PER_RAD,
                'reference_rad': KNEE_PASSIVE_REFERENCE_RAD,
            },
            'toe_limits_rad': TOE_RANGE_RAD,
            'reference_path_length_mm': reference_paths_mm.tolist(),
            'reference_fibre_length_mm': rest_fibres.tolist(),
            'tendon_slack_length_mm': (reference_paths_mm - rest_fibres).tolist(),
            'initial_path_length_mm': self.lengths_mm().tolist(),
        }

    def _bind_rig(self):
        model = self.model
        self.pairs = [(side, group) for side in SIDES for group in GROUPS]
        self.names = [f'{side}_{group}' for side, group in self.pairs]
        self.motor_ids = [model.actuator(f'tension_{group}_{side}').id for side, group in self.pairs]
        self.tendon_ids = [int(model.actuator_trnid[i, 0]) for i in self.motor_ids]
        self.joint_ids = {side: {joint: model.joint(f'{joint}_m_{side}').id for joint in JOINTS}
                          for side in SIDES}
        self.belt_id = model.geom('treadmill').id
        self.paw_geoms = {side: {model.geom(f'{part}_m_geom_{side}').id for part in ('foot', 'toe')}
                          for side in SIDES}
        self.paw_side = {geom: side for side, geoms in self.paw_geoms.items() for geom in geoms}
        self.shank_geoms = {s: model.geom(f'shank_m_geom_{s}').id for s in SIDES}

    def _configure_cut(self, cut_fields):
        model, data = self.model, self.data
        self.cut_fields = cut_fields
        self.cut_layout = {}
        if cut_fields:
            for side in SIDES:
                geoms = np.array([model.geom(f'{part}_m_geom_{side}').id for part in ('foot', 'toe')])
                lengths = 2 * model.geom_size[geoms, 1]
                width = lengths.sum() / cut_fields
                distances = (np.arange(cut_fields) + .5) * width
                part = (distances >= lengths[0]).astype(int)
                offsets = distances - part * lengths[0] - lengths[part] / 2
                axes = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, :, 2]
                forward = data.xmat[model.geom_bodyid[geoms]].reshape(-1, 3, 3)[:, :, 0]
                signs = np.sign(np.sum(axes * forward, axis=1))
                self.cut_layout[side] = geoms[part], offsets * signs[part], width

    def _init_rig(self, source, path, exchange_ms, belt_mps, leading_side, cut_fields, balance, paw_pelvis):
        root = ET.fromstring(source)
        if paw_pelvis:
            _couple_pelvis_and_toes(root)
        actuators = root.find('actuator')
        peak = {}
        ankle_paths = {}
        for side in SIDES:
            for group in GROUPS:
                stem = {'ankle_E': 'sol', 'ankle_F': 'ta'}.get(group, group.lower())
                muscle = actuators.find(f"muscle[@name='{stem}_m_{side}']")
                force = float(muscle.attrib['force'])
                if peak.setdefault(group, force) != force:
                    raise ValueError(f'Expected symmetric peak force for {group}')
                if group.startswith('ankle'):
                    lo, hi = np.fromstring(muscle.attrib['lengthrange'], sep=' ')
                    lmin, lmax = float(muscle.attrib['lmin']), float(muscle.attrib['lmax'])
                    optimal = (hi - lo) / (lmax - lmin)
                    ankle_paths[group, side] = optimal, lo + (1 - lmin) * optimal
                ET.SubElement(actuators, 'motor', name=f'tension_{group}_{side}',
                              tendon=muscle.attrib['tendon'], forcerange=muscle.attrib['forcerange'])
                actuators.remove(muscle)
        self.model = model = self.mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = data = self.mj.MjData(model)
        self._bind_rig()
        model.opt.timestep = exchange_ms * .001 / self.physics_substeps
        model.geom_surfacevel[self.belt_id, 0] = -belt_mps

        xml_peak = peak.copy()
        if balance:
            peak = {g: force * RIG_FORCE_SCALE[g] for g, force in xml_peak.items()}
            for joints in self.joint_ids.values():
                for joint in joints.values():
                    dof = model.jnt_dofadr[joint]
                    model.dof_armature[dof] *= RIG_HINGE_SCALE['armature']
                    model.dof_damping[dof] *= RIG_HINGE_SCALE['damping']
                    model.jnt_stiffness[joint] *= RIG_HINGE_SCALE['stiffness']
            model.geom_solref[[self.belt_id, *self.paw_side], 0] = RIG_CONTACT_S

        lengths = (.03049, .03550, .02154)
        for side in SIDES:
            ratios = []
            for part, length in zip(('shank', 'foot', 'toe'), lengths):
                offset = model.body(f'{part}_m_{side}').pos
                ratios.append(length / np.linalg.norm(offset))
                offset *= ratios[-1]
            for part, ratio in zip(('thigh', 'shank', 'foot', 'toe'), (*ratios, ratios[-1])):
                body_id = model.body(f'{part}_m_{side}').id
                geoms = model.geom_bodyid == body_id
                model.geom_pos[geoms] *= ratio
                model.geom_size[geoms] *= ratio
                model.site_pos[model.site_bodyid == body_id] *= ratio
        self.mj.mj_setConst(model, data)
        self.mj.mj_resetData(model, data)
        self.mj.mj_forward(model, data)
        reference = data.ten_length[self.tendon_ids].copy()
        paths = np.full(len(self.pairs), 25.)
        fibres = paths * REST_FIBRE_FRACTION
        for i, (side, group) in enumerate(self.pairs):
            if (group, side) in ankle_paths:
                optimal, reference[i] = ankle_paths[group, side]
                fibres[i] = 1000 * optimal
                paths[i] = fibres[i] + (1 - REST_FIBRE_FRACTION) * ANKLE_PATH_LENGTHS_MM[group]
            elif group in PROXIMAL_FLEXOR_LENGTHS_MM:
                paths[i], fibres[i] = PROXIMAL_FLEXOR_LENGTHS_MM[group]
        self.path_offset_m = paths * .001 - reference
        self.rest_fibres_mm = fibres
        self.pelvis_ids = np.array([[model.joint(f'pelvis_{axis}_m_{s}').id for axis in 'xyz']
                                    for s in SIDES])
        self.pelvis_qpos = model.jnt_qposadr[self.pelvis_ids]
        self.pelvis_dof = model.jnt_dofadr[self.pelvis_ids]
        for side in SIDES:
            for joint, angle in zip(JOINTS, (0., .10, .50)):
                delta = LEADING_ANGLE_OFFSETS[joint] if side == leading_side else 0.
                data.joint(f'{joint}_m_{side}').qpos[0] = angle + delta
        self.mj.mj_forward(model, data)
        self._configure_cut(cut_fields)
        self.ankle_interior_offset = {}
        for side, joints in self.joint_ids.items():
            pivot = data.xanchor[joints['ankle']]
            u = data.xanchor[joints['knee']] - pivot
            v = data.joint(f'toe_m_jnt_{side}').xanchor - pivot
            interior = math.atan2(u[2]*v[0] - u[0]*v[2], u @ v)
            self.ankle_interior_offset[side] = interior - float(data.joint(f'ankle_m_{side}').qpos[0])
        mass = float(model.body_mass.sum())
        weight = -mass * float(model.opt.gravity[2])
        support = float(data.qfrc_spring[self.pelvis_dof[:, 2]].sum())
        if not 0 <= support < weight:
            raise ValueError('Check pelvis spring preload against the total rig weight')
        loads = dict.fromkeys(SIDES, 0.)
        for side, _, _, normal in self._paw_contacts():
            loads[side] += normal
        self.metadata = {
            'source_xml_sha256': hashlib.sha256(source).hexdigest(), 'source_xml': str(path),
            'engine_version': self.mj.__version__, 'belt_mps': belt_mps, 'exchange_ms': exchange_ms,
            'physics_dt_ms': model.opt.timestep * 1000, 'physics_substeps': self.physics_substeps,
            'belt_height_m': float(data.geom_xpos[self.belt_id, 2]),
            'rig_balance': balance, 'xml_peak_force_N': xml_peak,
            'hinge_scale': RIG_HINGE_SCALE if balance else {},
            'contact_solref_s': float(model.geom_solref[self.belt_id, 0]),
            'paw_pelvis': paw_pelvis,
            'pelvis_links': PELVIS_LINKS if paw_pelvis else {},
            'toe_joint_override': TOE_COMPLIANCE if paw_pelvis else {},
            'pelvis': ('elastically linked x/z slides' if paw_pelvis else 'independent xyz slides')
                      + ' per side; vertical traces are means, support is summed',
            'pelvis_support': {'body_weight_N': weight, 'initial_support_N': support,
                               'nominal_paw_load_N': weight - support, 'initial_paw_load_N': loads},
            'controlled_mass_kg': mass, 'leading_side': leading_side, 'segment_lengths_m': lengths,
            'initial_angles_rad': {s: {j: float(data.joint(f'{j}_m_{s}').qpos[0]) for j in JOINTS}
                                   for s in SIDES},
            'initial_fibre_equilibrium': 'passive tendon and fibre force balance',
            'muscle_groups': self.names, 'peak_force_N': peak,
            'ankle_interior_offset_rad': self.ankle_interior_offset,
            'ankle_limits_rad': {s: model.joint(f'ankle_m_{s}').range.tolist() for s in SIDES},
            'ankle_interior_limits_rad': {
                s: (model.joint(f'ankle_m_{s}').range + self.ankle_interior_offset[s]).tolist()
                for s in SIDES},
            'reference_path_length_mm': paths.tolist(), 'reference_fibre_length_mm': fibres.tolist(),
            'tendon_slack_length_mm': (paths - fibres).tolist(),
            'initial_path_length_mm': self.lengths_mm().tolist(),
        }

    def _capsule_bottom(self, g):
        model, data = self.model, self.data
        return float(data.geom_xpos[g, 2] - model.geom_size[g, 0]
                     - model.geom_size[g, 1] * abs(data.geom_xmat[g, 8]))

    def _paw_bottom(self, side):
        return min(self._capsule_bottom(g) for g in self.paw_geoms[side])

    def _belt_contacts(self):
        wrench = np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self.belt_id not in (contact.geom1, contact.geom2):
                continue
            geom = contact.geom2 if contact.geom1 == self.belt_id else contact.geom1
            self.mj.mj_contactForce(self.model, self.data, i, wrench)
            yield geom, contact.pos, float(wrench[0])

    def _paw_contacts(self):
        for geom, position, normal in self._belt_contacts():
            if geom in self.paw_side:
                yield self.paw_side[geom], geom, position, normal

    def _standing_paw_load(self, height):
        self.data.qpos[self.pelvis_qpos] = height
        self.mj.mj_forward(self.model, self.data)
        self.data.qacc[:] = 0.
        self.mj.mj_inverse(self.model, self.data)
        loads = dict.fromkeys(SIDES, 0.)
        for side, _, _, normal in self._paw_contacts():
            loads[side] += normal
        return loads

    def _place_pelvis(self, target_load_n):
        model, data = self.model, self.data
        touching = (data.qpos[self.pelvis_qpos] + data.geom_xpos[self.belt_id, 2]
                    - min(self._paw_bottom(side) for side in SIDES))
        max_compression = max(model.geom_size[geom, 0] for geom in self.paw_side)
        low, high = touching - max_compression, touching
        belt_velocity = model.geom_surfacevel[self.belt_id].copy()
        model.geom_surfacevel[self.belt_id] = 0.
        try:
            if sum(self._standing_paw_load(low).values()) < target_load_n:
                raise ValueError('The standing paws cannot support the configured starting load')
            for _ in range(24):
                height = (low + high) / 2
                if sum(self._standing_paw_load(height).values()) > target_load_n:
                    low = height
                else:
                    high = height
            height = (low + high) / 2
            loads = self._standing_paw_load(height)
        finally:
            model.geom_surfacevel[self.belt_id] = belt_velocity
        bias = model.actuator_biasprm[self.pelvis_support_id]
        bias[0] -= bias[1] * height
        self.mj.mj_forward(model, data)
        return loads

    def _controlled_mass(self, model):
        roots = {model.body(f'pelvis_m_{side}').id for side in SIDES}
        total = 0.
        for body in range(1, model.nbody):
            ancestor = body
            while ancestor and ancestor not in roots:
                ancestor = int(model.body_parentid[ancestor])
            if ancestor:
                total += model.body_mass[body]
        if total <= 0:
            raise ValueError('The treadmill XML has no mass in the controlled limbs')
        return float(total)

    def lengths_mm(self):
        lengths = 1000 * (self.data.ten_length[self.tendon_ids] + self.path_offset_m)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise FloatingPointError('Invalid musculotendon length returned by MuJoCo')
        return lengths

    def step(self, tension_n):
        self.data.ctrl[self.motor_ids] = -np.asarray(tension_n)
        for _ in range(self.physics_substeps):
            self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError('Non-finite MuJoCo joint state')
        return self.lengths_mm().tolist()

    def sample(self, lengths, muscle_states, time_ms, passive_forces=None, activations=None,
               active_forces=None):
        model, data = self.model, self.data
        row = {'time_ms': time_ms}
        if self.dynamic_pelvis:
            pos = data.qpos[self.pelvis_qpos]
            vel = data.qvel[self.pelvis_dof]
            for i, side in enumerate(SIDES):
                for j, axis in enumerate('xyz'):
                    row[f'{side}_pelvis_{axis}_mm'] = 1000 * pos[i, j]
                    row[f'{side}_pelvis_{axis}_velocity_mm_s'] = 1000 * vel[i, j]
            height, velocity = pos[:, 2].mean(), vel[:, 2].mean()
            z = self.pelvis_dof[:, 2]
            elastic_support = data.qfrc_spring[z].sum()
            damping_force = data.qfrc_damper[z].sum()
        else:
            height, velocity = data.qpos[self.pelvis_qpos], data.qvel[self.pelvis_dof]
            elastic_support = data.actuator_force[self.pelvis_support_id]
            damping_force = data.qfrc_passive[self.pelvis_dof]
        row.update(pelvis_vertical_displacement_mm=1000 * height,
                   pelvis_vertical_velocity_mm_s=1000 * velocity,
                   pelvis_support_N=elastic_support + damping_force,
                   pelvis_elastic_support_N=elastic_support, pelvis_damping_force_N=damping_force)
        for side, joints in self.joint_ids.items():
            toe = model.joint(f'toe_m_jnt_{side}').id
            for joint, idx in (*joints.items(), ('toe', toe)):
                dof = model.jnt_dofadr[idx]
                row[f'{side}_{joint}_angle_rad'] = data.qpos[model.jnt_qposadr[idx]]
                row[f'{side}_{joint}_velocity_rad_s'] = data.qvel[dof]
                row[f'{side}_{joint}_muscle_torque_Nm'] = data.qfrc_actuator[dof]
                row[f'{side}_{joint}_passive_torque_Nm'] = data.qfrc_passive[dof]
                row[f'{side}_{joint}_constraint_torque_Nm'] = data.qfrc_constraint[dof]
                if joint == 'hip':
                    row[f'{side}_hip_spring_torque_Nm'] = data.qfrc_spring[dof]
                    row[f'{side}_hip_damper_torque_Nm'] = data.qfrc_damper[dof]
            row[f'{side}_ankle_interior_rad'] = row[f'{side}_ankle_angle_rad'] + self.ankle_interior_offset[side]
            row[f'{side}_ankle_spring_torque_Nm'] = data.qfrc_spring[model.jnt_dofadr[joints['ankle']]]
        geom_loads = defaultdict(float)
        forces = {side: 0. for side in SIDES}
        local_loads = {side: np.zeros(self.cut_fields) for side in self.cut_layout}
        for geom, position, normal in self._belt_contacts():
            geom_loads[geom] += normal
            if geom not in self.paw_side:
                continue
            side = self.paw_side[geom]
            forces[side] += normal
            if self.cut_fields:
                ids, offsets, width = self.cut_layout[side]
                axes = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
                centres = data.geom_xpos[ids] + offsets[:, None] * axes
                distance2 = np.sum((centres - position)**2, axis=1)
                weights = np.exp(-.5 * (distance2 - distance2.min()) / width**2)
                local_loads[side] += normal * weights / weights.sum()
        belt_z = data.geom_xpos[self.belt_id, 2]
        for side, force in forces.items():
            shank = self.shank_geoms[side]
            row[f'{side}_shank_contact_N'] = geom_loads[shank]
            row[f'{side}_shank_clearance_mm'] = 1000 * (self._capsule_bottom(shank) - belt_z)
            row[f'{side}_contact_N'] = force
            for part in ('foot', 'toe'):
                geom = model.geom(f'{part}_m_geom_{side}').id
                row[f'{side}_{part}_contact_N'] = geom_loads[geom]
                if part == 'foot':
                    row[f'{side}_paw_forward_position_mm'] = 1000 * data.geom_xpos[geom, 0]
            if self.cut_fields:
                for layer, load in enumerate(local_loads[side], 1):
                    row[f'{side}_CV{layer}_contact_N'] = float(load)
            row[f'{side}_paw_clearance_mm'] = 1000 * (self._paw_bottom(side) - belt_z)
        for index, (name, length, (force, fibre, velocity)) in enumerate(zip(self.names, lengths, muscle_states)):
            row[f'{name}_path_length_mm'] = length
            row[f'{name}_fiber_length_mm'] = fibre
            row[f'{name}_fiber_velocity_mm_s'] = velocity
            row[f'{name}_force_N'] = force
            row[f'{name}_fiber_stretch_mm'] = fibre - self.rest_fibres_mm[index]
            row[f'{name}_fiber_stretch_fraction'] = fibre / self.rest_fibres_mm[index] - 1
            if passive_forces is not None:
                row[f'{name}_passive_fiber_force_N'] = passive_forces[index]
            if active_forces is not None:
                row[f'{name}_active_fiber_force_N'] = active_forces[index]
            if activations is not None:
                row[f'{name}_activation'] = activations[index]
        return row


def active_fiber_force(cell):
    seg = cell.muscle_unit(.5)
    u = 1000. * seg.velocity_fHill / (seg.max_shortening_rate_fHill * seg.fiber_length0_fHill)
    if u < 0.:
        factor = max(0., 1. + u) / (1. - u / seg.fv_shape_fHill)
    else:
        factor = 1. + (seg.fv_max_fHill - 1.) * u / (u + seg.fv_shape_fHill)
    return seg.Fc_fHill * factor


class TreadmillCoupling:
    def __init__(self, h, pc, legs, exchange_ms, tstop_ms, feedback=None):
        from constants import NEURAL_FEEDBACK

        if not math.isfinite(exchange_ms) or exchange_ms <= 0:
            raise ValueError('CPG_TREADMILL_DT_MS must be finite and positive')
        if len(legs) != len(SIDES):
            raise ValueError('Pass the left and right leg to the treadmill coupling')
        self.h, self.pc = h, pc
        self.master = int(pc.id()) == 0
        self.exchange_ms, self.tstop_ms = exchange_ms, tstop_ms
        self.feedback = feedback
        self.record_history = None
        self.body = None
        self.history = defaultdict(list)
        self.metadata = self._on_master(self._make_body)
        if feedback is not None:
            feedback.peak_force_n = self.metadata['peak_force_N']
            if NEURAL_FEEDBACK:
                support = self.metadata['pelvis_support']
                feedback.configure_paw_load(
                    support['nominal_paw_load_N'],
                    body_weight_n=support['body_weight_N'] if self.metadata.get('rig_balance') else None)
            self.metadata['sensory_feedback'] = feedback.metadata
        activation_kinetics = NEURAL_ACTIVATION_KINETICS if NEURAL_FEEDBACK else {}
        self.metadata['activation_kinetics'] = activation_kinetics
        self.counts = [len(leg.treadmill_muscles[group]) for leg in legs for group in GROUPS]
        self.pools = [tuple(pc.gid2cell(gid) for gid in leg.treadmill_muscles[group]
                            if pc.gid_exists(gid)) for leg in legs for group in GROUPS]
        for cells, rest_mm, fibre_mm, path_mm, group in zip(
                self.pools, self.metadata['reference_path_length_mm'], self.metadata['reference_fibre_length_mm'],
                self.metadata['initial_path_length_mm'], GROUPS * len(legs)):
            for cell in cells:
                cell.configure_mechanics(rest_mm, fiber_length_mm=fibre_mm)
                cell.set_musculotendon_length(path_mm)
                kinetics = activation_kinetics.get(group)
                for segment in cell.muscle_unit:
                    segment.p0_fHill = self.metadata['peak_force_N'][group]
                    if not hasattr(segment, 'passive_start_fHill'):
                        raise RuntimeError('Recompile NEURON mechanisms: nrnivmodl mod_files '
                                           '(treadmill requires passive fibre initialization)')
                    segment.passive_start_fHill = 1
                    if kinetics is not None:
                        if not hasattr(segment, 'am_rise_scale_CaSP'):
                            raise RuntimeError('Recompile NEURON mechanisms: nrnivmodl mod_files '
                                               '(treadmill requires updated CaSP kinetics)')
                        segment.t2_CaSP = kinetics['release_decay_ms']
                        segment.am_rise_scale_CaSP = kinetics['am_rise_scale']
                        segment.am_fall_scale_CaSP = kinetics['am_fall_scale']

    def _make_body(self):
        from constants import NEURAL_FEEDBACK, TREADMILL_LEADING_SIDE

        belt_mps = float(os.environ.get('CPG_BELT_MPS', '.2'))
        if not math.isfinite(belt_mps) or belt_mps < 0:
            raise ValueError('CPG_BELT_MPS must be finite and non-negative')
        balance = os.environ.get('CPG_RIG_BALANCE', '1')
        if balance not in ('0', '1'):
            raise ValueError('CPG_RIG_BALANCE must be 0 or 1')
        paw_pelvis = os.environ.get('CPG_PAW_PELVIS', '1')
        if paw_pelvis not in ('0', '1'):
            raise ValueError('CPG_PAW_PELVIS must be 0 or 1')
        self.body = TreadmillBody(source_path(), self.exchange_ms, belt_mps, TREADMILL_LEADING_SIDE,
                                  cut_fields=getattr(self.feedback, 'cut_fields', 0),
                                  balance=NEURAL_FEEDBACK and balance == '1',
                                  paw_pelvis=NEURAL_FEEDBACK and balance == '1' and paw_pelvis == '1')
        return self.body.metadata

    def _on_master(self, operation):
        message = None
        if self.master:
            try:
                message = (None, operation())
            except Exception as exc:
                message = (f'{type(exc).__name__}: {exc}', None)
        error, value = self.pc.py_broadcast(message, 0)
        if error is not None:
            raise RuntimeError(f'Treadmill: {error}')
        return value

    def _collect(self):
        local = np.zeros((len(self.pools), 6))
        invalid = 0.
        for idx, cells in enumerate(self.pools):
            for cell in cells:
                sample = (*cell.mechanical_state(), cell.passive_fibre_force(),
                          cell.fibre_activation(), active_fiber_force(cell))
                if not np.isfinite(sample).all() or sample[0] < 0:
                    invalid = 1.
                else:
                    local[idx] += sample
        vector = self.h.Vector(np.r_[local.ravel(), invalid])
        self.pc.allreduce(vector, 1)
        reduced = np.array(vector.to_python())
        if reduced[-1]:
            raise FloatingPointError('Non-finite muscle state or negative tension')
        return reduced[:-1].reshape(local.shape) / np.asarray(self.counts)[:, None]

    def _sample_and_step(self, time_ms, muscle_states, advance):
        lengths = (self.body.step(muscle_states[:, 0]) if advance
                   else self.body.lengths_mm().tolist())
        if not math.isclose(self.body.data.time * 1000, time_ms, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError('MuJoCo did not reach the requested time; physics may have reset')
        row = self.body.sample(lengths, muscle_states[:, :3], time_ms,
                               passive_forces=muscle_states[:, 3], activations=muscle_states[:, 4],
                               active_forces=muscle_states[:, 5])
        currents = None
        if self.feedback is not None:
            currents = self.feedback.update(row, time_ms, min(time_ms + self.exchange_ms, self.tstop_ms))
        for key, value in row.items():
            self.history[key].append(value)
        if self.record_history is not None and (
                len(self.history['time_ms']) % 256 == 0 or math.isclose(time_ms, self.tstop_ms, abs_tol=1e-9)):
            self.record_history(self)
        return lengths, currents

    def run(self, use_psolve):
        dt = float(self.h.dt)
        ticks = round(self.exchange_ms / dt)
        steps = round(self.tstop_ms / self.exchange_ms)
        if (ticks < 1 or steps < 1 or self.h.cvode_active()
                or not math.isclose(ticks * dt, self.exchange_ms, abs_tol=1e-9)
                or not math.isclose(steps * self.exchange_ms, self.tstop_ms, abs_tol=1e-9)
                or not math.isclose(self.h.t, 0., abs_tol=1e-9)):
            raise ValueError('Initialize at t=0 and use a fixed dt dividing the exchange and run duration')
        for step in range(steps + 1):
            target_ms = step * self.exchange_ms
            if step:
                if use_psolve:
                    self.pc.psolve(target_ms)
                else:
                    for _ in range(ticks):
                        self.h.fadvance()
            muscle_states = self._collect()
            lengths, currents = self._on_master(
                lambda: self._sample_and_step(target_ms, muscle_states, step > 0))
            for cells, length in zip(self.pools, lengths):
                for cell in cells:
                    cell.set_musculotendon_length(length)
            if currents is not None:
                self.feedback.apply(currents)
