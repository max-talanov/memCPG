from collections import defaultdict
import hashlib
import math
import os
import xml.etree.ElementTree as ET

import numpy as np


SIDES = ('L', 'R')
JOINTS = ('hip', 'knee', 'ankle')
GROUPS = ('ankle_E', 'ankle_F', 'hip_E', 'hip_F', 'knee_E', 'knee_F')
# Iliopsoas and biceps femoris parameters from Table 2 of
# https://pmc.ncbi.nlm.nih.gov/articles/PMC6978804/ (length derivatives in m/rad).
PATH_ARMS_M = {'hip_E': -.004, 'hip_F': .0045, 'knee_E': .003, 'knee_F': -.0125}
KNEE_F_HIP_ARM_M = -.0025  # biceps femoris also extends the hip
PEAK_FORCE_N = {'ankle_E': 8., 'ankle_F': 2.8, 'hip_E': 4., 'hip_F': 15.7,
                'knee_E': 4., 'knee_F': 3.1}
NEUTRAL_ANGLES = dict(zip(JOINTS, (-.25, .65, .65)))
LEADING_ANGLE_OFFSETS = dict(zip(JOINTS, (-.08, .20, -.06)))
REST_FIBRE_FRACTION = .6
PELVIS_UNLOADED_DROP_M = .01
PELVIS_JOINT = 'pelvis_slide_z'
HINGE_DAMPING = {'hip': .0003, 'knee': .0003, 'ankle': .0001, 'toe': .0001}


def source_path():
    from constants import CPG_TREADMILL_XML

    return CPG_TREADMILL_XML


def make_force_scene(xml, controlled_mass_kg, exchange_ms, belt_mps):
    root = ET.fromstring(xml)
    root.set('model', 'memcpg_treadmill')
    root.find('compiler').set('settotalmass', str(controlled_mass_kg))
    root.find('option').set('timestep', str(exchange_ms / 1000))
    world = root.find('worldbody')
    rail = ET.SubElement(world, 'body', name='shared_pelvis')
    gravity_z = float(root.find('option').get('gravity', '0 0 -9.81').split()[2])
    # A passive support bears the model weight at the specified drop without paw contact.
    stiffness = controlled_mass_kg * abs(gravity_z) / PELVIS_UNLOADED_DROP_M
    damping = 2 * math.sqrt(stiffness * controlled_mass_kg)
    ET.SubElement(rail, 'joint', name=PELVIS_JOINT, type='slide', axis='0 0 1',
                  stiffness=str(stiffness), damping=str(damping), armature='0')
    for side in SIDES:
        world.remove(world.find(f"body[@name='pelvis_ref_{side}']"))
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
    tendons = root.find('tendon')
    for side in SIDES:
        for joint, damping in HINGE_DAMPING.items():
            name = f'toe_m_jnt_{side}' if joint == 'toe' else f'{joint}_m_{side}'
            hinge = world.find(f".//joint[@name='{name}']")
            hinge.set('armature', '0')
            hinge.set('damping', str(damping))
        toe = world.find(f".//joint[@name='toe_m_jnt_{side}']")
        toe.set('stiffness', '.004')
        for group in GROUPS:
            if group.startswith('ankle'):
                muscle = 'sol' if group.endswith('_E') else 'ta'
                tendon_name = f'{muscle}_tendon_m_{side}'
            else:
                joint = group.split('_')[0]
                tendon_name = f'{group}_path_{side}'
                tendon = ET.SubElement(tendons, 'fixed', name=tendon_name)
                ET.SubElement(tendon, 'joint', joint=f'{joint}_m_{side}',
                              coef=str(PATH_ARMS_M[group]))
                if group == 'knee_F':
                    ET.SubElement(tendon, 'joint', joint=f'hip_m_{side}', coef=str(KNEE_F_HIP_ARM_M))
            ET.SubElement(actuators, 'motor', name=f'tension_{group}_{side}',
                          tendon=tendon_name, gear='1')
    return ET.tostring(root, encoding='unicode')


class TreadmillBody:
    def __init__(self, path, exchange_ms, belt_mps, leading_side='none', cut_fields=0):
        import mujoco

        self.mj = mujoco
        source = path.read_bytes()
        original = mujoco.MjModel.from_xml_string(source.decode())
        controlled_mass = self._controlled_mass(original)
        scene = make_force_scene(source, controlled_mass, exchange_ms, belt_mps)
        self.model = model = mujoco.MjModel.from_xml_string(scene)
        self.data = data = mujoco.MjData(model)
        self.pairs = [(side, group) for side in SIDES for group in GROUPS]
        self.names = [f'{side}_{group}' for side, group in self.pairs]
        self.motor_ids = [model.actuator(f'tension_{group}_{side}').id for side, group in self.pairs]
        self.tendon_ids = [int(model.actuator_trnid[i, 0]) for i in self.motor_ids]
        self.joint_ids = {side: {joint: model.joint(f'{joint}_m_{side}').id for joint in JOINTS}
                          for side in SIDES}
        self.belt_id = model.geom('treadmill').id
        self.paw_geoms = {side: {model.geom(f'{part}_m_geom_{side}').id for part in ('foot', 'toe')}
                          for side in SIDES}
        pelvis_joint = model.joint(PELVIS_JOINT).id
        self.pelvis_qpos = int(model.jnt_qposadr[pelvis_joint])
        self.pelvis_dof = int(model.jnt_dofadr[pelvis_joint])
        for joints in self.joint_ids.values():
            for joint, joint_id in joints.items():
                data.qpos[model.jnt_qposadr[joint_id]] = NEUTRAL_ANGLES[joint]
        mujoco.mj_forward(model, data)
        neutral_qpos = data.qpos.copy()
        belt_pos = data.geom_xpos[self.belt_id].copy()
        belt_pos[2] = min(self._paw_bottom(side) for side in SIDES) + .0005
        root = ET.fromstring(scene)
        root.find("worldbody/geom[@name='treadmill']").set('pos', ' '.join(map(str, belt_pos)))
        self.model = model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = data = mujoco.MjData(model)
        data.qpos[:] = neutral_qpos
        mujoco.mj_forward(model, data)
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
        self.path_offset_m = np.array([
            0. if group.startswith('ankle') else .025 - data.ten_length[tendon]
            for (_, group), tendon in zip(self.pairs, self.tendon_ids)])
        neutral_paths = self.lengths_mm()
        neutral_paths = np.tile(neutral_paths.reshape(len(SIDES), -1).mean(axis=0), len(SIDES))
        rest_fibres = REST_FIBRE_FRACTION * neutral_paths
        if leading_side != 'none':
            for joint, idx in self.joint_ids[leading_side].items():
                data.qpos[model.jnt_qposadr[idx]] += LEADING_ANGLE_OFFSETS[joint]
            mujoco.mj_forward(model, data)
        self.rest_fibres_mm = rest_fibres
        self.metadata = {
            'source_xml_sha256': hashlib.sha256(source).hexdigest(), 'source_xml': str(path),
            'engine_version': mujoco.__version__, 'belt_mps': belt_mps, 'exchange_ms': exchange_ms,
            'belt_height_m': float(data.geom_xpos[self.belt_id, 2]),
            'pelvis': 'shared vertical slide with passive spring and damper',
            'hinge_damping_Nm_s_per_rad': HINGE_DAMPING, 'hinge_armature_kg_m2': 0.,
            'pelvis_support': {'unloaded_drop_mm': 1000 * PELVIS_UNLOADED_DROP_M,
                               'stiffness_N_per_m': float(model.jnt_stiffness[pelvis_joint]),
                               'damping_N_s_per_m': float(model.dof_damping[self.pelvis_dof])},
            'initial_fibre_equilibrium': 'passive tendon and fibre force balance',
            'muscle_groups': self.names,
            'controlled_mass_kg': controlled_mass, 'leading_side': leading_side,
            'initial_angles_rad': {side: {joint: float(data.qpos[model.jnt_qposadr[idx]])
                                          for joint, idx in joints.items()}
                                   for side, joints in self.joint_ids.items()},
            'proximal_dlength_dangle_m': PATH_ARMS_M, 'peak_force_N': PEAK_FORCE_N,
            'knee_F_dlength_dhip_m_per_rad': KNEE_F_HIP_ARM_M,
            'reference_path_length_mm': neutral_paths.tolist(),
            'reference_fibre_length_mm': rest_fibres.tolist(),
            'initial_path_length_mm': self.lengths_mm().tolist(),
        }

    def _paw_bottom(self, side):
        model, data = self.model, self.data
        return min(float(data.geom_xpos[g, 2] - model.geom_size[g, 0]
                         - model.geom_size[g, 1] * abs(data.geom_xmat[g, 8]))
                   for g in self.paw_geoms[side])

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
        self.mj.mj_step(self.model, self.data)
        self.mj.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError('Non-finite MuJoCo joint state')
        return self.lengths_mm().tolist()

    def sample(self, lengths, muscle_states, time_ms, passive_forces=None):
        model, data = self.model, self.data
        row = {'time_ms': time_ms,
               'pelvis_vertical_displacement_mm': 1000 * data.qpos[self.pelvis_qpos],
               'pelvis_vertical_velocity_mm_s': 1000 * data.qvel[self.pelvis_dof],
               'pelvis_support_N': data.qfrc_passive[self.pelvis_dof]}
        for side, joints in self.joint_ids.items():
            for joint, idx in joints.items():
                row[f'{side}_{joint}_angle_rad'] = data.qpos[model.jnt_qposadr[idx]]
                row[f'{side}_{joint}_velocity_rad_s'] = data.qvel[model.jnt_dofadr[idx]]
        forces = {side: 0. for side in SIDES}
        local_loads = {side: np.zeros(self.cut_fields) for side in self.cut_layout}
        wrench = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            if self.belt_id not in (contact.geom1, contact.geom2):
                continue
            for side, geoms in self.paw_geoms.items():
                if contact.geom1 in geoms or contact.geom2 in geoms:
                    self.mj.mj_contactForce(model, data, i, wrench)
                    forces[side] += wrench[0]
                    if self.cut_fields:
                        ids, offsets, width = self.cut_layout[side]
                        axes = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
                        centres = data.geom_xpos[ids] + offsets[:, None] * axes
                        distance2 = np.sum((centres - contact.pos)**2, axis=1)
                        weights = np.exp(-.5 * (distance2 - distance2.min()) / width**2)
                        local_loads[side] += wrench[0] * weights / weights.sum()
        for side, force in forces.items():
            row[f'{side}_contact_N'] = force
            if self.cut_fields:
                for layer, load in enumerate(local_loads[side], 1):
                    row[f'{side}_CV{layer}_contact_N'] = float(load)
            row[f'{side}_paw_clearance_mm'] = 1000 * (self._paw_bottom(side) - data.geom_xpos[self.belt_id, 2])
        for index, (name, length, (force, fibre, velocity)) in enumerate(zip(self.names, lengths, muscle_states)):
            row[f'{name}_path_length_mm'] = length
            row[f'{name}_fiber_length_mm'] = fibre
            row[f'{name}_fiber_velocity_mm_s'] = velocity
            row[f'{name}_force_N'] = force
            row[f'{name}_fiber_stretch_mm'] = fibre - self.rest_fibres_mm[index]
            row[f'{name}_fiber_stretch_fraction'] = fibre / self.rest_fibres_mm[index] - 1
            if passive_forces is not None:
                row[f'{name}_passive_fiber_force_N'] = passive_forces[index]
        return row


class TreadmillCoupling:
    def __init__(self, h, pc, legs, exchange_ms, tstop_ms, feedback=None):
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
            self.metadata['sensory_feedback'] = feedback.metadata
        self.counts = [len(leg.treadmill_muscles[group]) for leg in legs for group in GROUPS]
        self.pools = [tuple(pc.gid2cell(gid) for gid in leg.treadmill_muscles[group]
                            if pc.gid_exists(gid)) for leg in legs for group in GROUPS]
        for cells, rest_mm, fibre_mm, path_mm, group in zip(
                self.pools, self.metadata['reference_path_length_mm'], self.metadata['reference_fibre_length_mm'],
                self.metadata['initial_path_length_mm'], GROUPS * len(legs)):
            for cell in cells:
                cell.configure_mechanics(rest_mm, fiber_length_mm=fibre_mm)
                cell.set_musculotendon_length(path_mm)
                for segment in cell.muscle_unit:
                    segment.p0_fHill = PEAK_FORCE_N[group]
                    if not hasattr(segment, 'passive_start_fHill'):
                        raise RuntimeError('Recompile NEURON mechanisms: nrnivmodl mod_files '
                                           '(treadmill requires passive fibre initialization)')
                    segment.passive_start_fHill = 1

    def _make_body(self):
        from constants import TREADMILL_LEADING_SIDE

        belt_mps = float(os.environ.get('CPG_BELT_MPS', '.2'))
        if not math.isfinite(belt_mps) or belt_mps < 0:
            raise ValueError('CPG_BELT_MPS must be finite and non-negative')
        self.body = TreadmillBody(source_path(), self.exchange_ms, belt_mps, TREADMILL_LEADING_SIDE,
                                  cut_fields=getattr(self.feedback, 'cut_fields', 0))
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
        local = np.zeros((len(self.pools), 4))
        invalid = 0.
        for idx, cells in enumerate(self.pools):
            for cell in cells:
                sample = (*cell.mechanical_state(), cell.passive_fibre_force())
                if not np.isfinite(sample).all() or sample[0] < 0:
                    invalid = 1.
                else:
                    local[idx] += sample
        vector = self.h.Vector(np.r_[local.ravel(), invalid])
        self.pc.allreduce(vector, 1)
        reduced = np.array(vector.to_python())
        if reduced[-1]:
            raise FloatingPointError('Non-finite muscle state or negative tension')
        return reduced[:-1].reshape(-1, 4) / np.asarray(self.counts)[:, None]

    def _sample_and_step(self, time_ms, muscle_states, advance):
        lengths = (self.body.step(muscle_states[:, 0]) if advance
                   else self.body.lengths_mm().tolist())
        if not math.isclose(self.body.data.time * 1000, time_ms, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError('MuJoCo did not reach the requested time; physics may have reset')
        row = self.body.sample(lengths, muscle_states[:, :3], time_ms, muscle_states[:, 3])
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
