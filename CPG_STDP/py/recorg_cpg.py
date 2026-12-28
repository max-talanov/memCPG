from constants import *
from contextlib import contextmanager
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import neuron

OVERVIEW_ORDER = ("RG_F", "RG_E", "InF", "InE", "V2a", "V0v", "V0d", "V3f")


@contextmanager
def recording_output(path, archive, destination):
    with hdf5.File(path, 'w') as output:
        yield output
        if archive is not None:
            group = archive.create_group(destination)
            for name, value in output.attrs.items():
                group.attrs[name] = value
            for name in output:
                output.copy(name, group)


def save_run_metadata(legs=(), treadmill=None, archive=None):
    if rank != 0:
        return
    source_dir = Path(__file__).resolve().parent
    sources = sorted(source_dir.glob('*.py')) + sorted((source_dir / 'mod_files').glob('*.mod'))
    metadata = {
        'neuron_version': neuron.__version__, 'mpi_ranks': nhost,
        'random_seed': RANDOM_SEED, 'steps': step_number,
        'step_inputs': {'mode': STEP_INPUTS, 'scheduled_cut': SCHEDULE_CUT,
                        'scheduled_ib': SCHEDULE_IB, 'live_cut': LIVE_CUT, 'live_ib': LIVE_IB,
                        'brainstem': ('tonic' if NEURAL_TONIC_NA else 'none') if NEURAL_FEEDBACK else 'startup_burst'},
        'speed': speed, 'bs_fr': bs_fr, 'k': k, 'bws': BWS, 'injury': INJURY,
        'tstop_ms': time_sim, 'electrical_dt_ms': 0.025,
        'joint_enabled': JOINT_ENABLED, 'joint_exchange_ms': JOINT_EXCHANGE_MS,
        'joint_parameters_si': asdict(JOINT_PARAMETERS),
        'ia_scale': IA_WEIGHT_SCALE, 'ib_inhib_scale': IB_INHIB_WEIGHT_SCALE,
        'ia_weights': {'mn': IA_MN_WEIGHT, 'rg': IA_RG_WEIGHT,
                       'interneuron': IA_INTERNEURON_WEIGHT,
                       'pattern': IA_PATTERN_WEIGHT, 'reciprocal': IA_RECIPROCAL_WEIGHT},
        'ia_baseline_hz': IA_BASE_RATE_HZ,
        'ia_generator': {'model': 'sampled_phase_accumulator',
                         'input_per_afferent': True,
                         'length_gain_hz_per_mm': IA_LENGTH_GAIN_HZ_PER_MM,
                         'velocity_gain_hz_per_mm_s': IA_VELOCITY_GAIN_HZ_PER_MM_S,
                         'update_ms': IA_UPDATE_MS},
        'environment': {key: value for key, value in os.environ.items() if key.startswith('CPG_')},
        'source_sha256': {str(path.relative_to(source_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sources},
    }
    if legs:
        metadata['ia_spindles'] = {
            'left' if leg.leg_l else 'right': leg.ia_spindle_map for leg in legs
        }
    if NEURAL_FEEDBACK:
        from motoneuron import MOTOR_NODE_PARAMETERS

        metadata['neural_feedback'] = {'cut_rg_scale': NEURAL_CUT_RG_SCALE,
                                       'cut_rg_stdp_enabled': False,
                                       'ib_rg_scale': NEURAL_IB_RG_SCALE, 'ib_mn_scale': NEURAL_IB_MN_SCALE,
                                       'flexor_ib_rg_enabled': False, 'flexor_ib_mn_excitation_enabled': False,
                                       'rg_inhibition_weight': NEURAL_RG_INHIB_WEIGHT,
                                       'InE_to_RG_F_weight': NEURAL_RG_INHIB_WEIGHT,
                                       'InF_to_RG_E_weight': NEURAL_INF_RG_E_WEIGHT,
                                       'InF_to_PF_hip_E': HIP_EXTENSOR_INHIBITION,
                                       'slow_InE_to_RG_F': SLOW_INE_RG_F_INHIBITION,
                                       'slow_InF_to_RG_E': SLOW_INF_RG_E_INHIBITION,
                                       'slow_RG_F_within_layer': SLOW_RG_F_EXCITATION,
                                       'extensor_tonic_nA': NEURAL_TONIC_NA,
                                       'flexor_tonic_nA': NEURAL_TONIC_NA * FLEXOR_TONIC_RATIO,
                                       'flexor_nap_S_per_cm2': FLEXOR_NAP_GBAR,
                                       'hip_ia_rg_weight': HIP_IA_RG_WEIGHT,
                                       'hip_ia_InF_weight': HIP_IA_RG_WEIGHT, 'hip_ia_scale': HIP_IA_SCALE,
                                       'hip_ia_PF_knee_F_weight': HIP_IA_KNEE_PF_WEIGHT,
                                       'Ia_hip_E_to_In_hip_E_weight': (
                                           HIP_E_IA_INTERNEURON_WEIGHT * IA_WEIGHT_SCALE * HIP_IA_SCALE),
                                       'In_hip_E_to_RG_F': HIP_E_FLEXOR_INHIBITION,
                                       'In_load_F_inhibition': FLEXOR_LOAD_INHIBITION,
                                       'In_support_F_inhibition': PARTIAL_SUPPORT_INHIBITION,
                                       'In_support_F_to_RG_F': SUPPORT_RG_F_INHIBITION,
                                       'motor_output': {'source': 'last axon node',
                                                        'axnode_parameters': MOTOR_NODE_PARAMETERS},
                                       'motor_pattern': 'direct ankle; proximal PF with fast synapses'}
    if treadmill is not None:
        metadata['treadmill'] = treadmill.metadata
        if NEURAL_FEEDBACK:
            metadata['neural_feedback']['InF_to_PF_knee_E'] = {
                'total_uS': KNEE_EXTENSOR_INHIBITION_US,
                'rise_ms': KNEE_EXTENSOR_INHIBITION_RISE_MS,
                'decay_ms': KNEE_EXTENSOR_INHIBITION_DECAY_MS,
                'delay_ms': KNEE_EXTENSOR_INHIBITION_DELAY_MS,
                'reversal_mV': KNEE_EXTENSOR_INHIBITION_REVERSAL_MV,
            }
    config = json.dumps(metadata, indent=2, sort_keys=True)
    Path(file_name, 'run_config.json').write_text(config, encoding='utf-8')
    if archive is not None:
        archive.create_dataset('metadata/run_config_json', data=config, dtype=hdf5.string_dtype('utf-8'))
        archive.file.flush()


def _treadmill_recording_attrs(group, treadmill):
    group.attrs['model'] = json.dumps(treadmill.metadata)
    group.attrs['sampling'] = ('Muscle tension used for the physics step; angles and paths at its end. '
                               'Sensory commands are held over the next exchange interval.')
    group.attrs['passive_fiber_force'] = 'Hill fibre component; not a separate force applied to MuJoCo.'
    group.attrs['active_fiber_force'] = ('Mean of Fc times the Hill force-velocity factor per fibre, '
                                         'excluding passive tension and fibre damping.')
    group.attrs['joint_torques'] = ('Positive follows the MuJoCo hinge axis. Constraint torque includes '
                                  'contact, joint limits and friction. Muscle torque is from tendon actuators '
                                  'and passive torque includes joint elasticity and damping.')
    group.attrs['paw_forward_position'] = 'MuJoCo world x of the foot geometry centre; the belt moves toward -x.'
    group.attrs['ankle_interior_rad'] = 'Knee–ankle–toe base angle. ankle_angle_rad remains the MuJoCo coordinate.'
    group.attrs['ankle_spring_torque_Nm'] = ('Elastic part of passive ankle torque, including the flexion spring. '
                                            'Positive opens the knee–ankle–toe base angle.')
    group.attrs['liftoff_sampling'] = ('Liftoff values in completed_paw_swings_json use the first unloaded '
                                      'sample of each completed swing, before the clearance threshold.')
    group.attrs['shank_contact_N'] = 'Shank load on the belt, excluded from paw contact and plantar feedback.'


def append_treadmill_history(group, treadmill):
    end = len(treadmill.history['time_ms'])
    if 'time_ms' not in group:
        _treadmill_recording_attrs(group, treadmill)
        for name in treadmill.history:
            group.create_dataset(name, shape=(0,), maxshape=(None,), dtype='float64',
                                 chunks=(256,), compression='gzip')
    start = len(group['time_ms'])
    for name, values in treadmill.history.items():
        dataset = group[name]
        dataset.resize((end,))
        dataset[start:end] = values[start:end]
    group.file.flush()


def _leg_unloaded(history, side):
    unloaded = np.asarray(history[f'{side}_contact_N']) <= 0.001
    if f'{side}_shank_contact_N' in history:
        unloaded &= np.asarray(history[f'{side}_shank_contact_N']) <= 0.001
    return unloaded


def completed_paw_swings(history, side):
    time = np.asarray(history['time_ms'])
    height = np.asarray(history[f'{side}_paw_clearance_mm'])
    forward = history.get(f'{side}_paw_forward_position_mm')
    unloaded = _leg_unloaded(history, side)
    other_side = 'R' if side == 'L' else 'L'
    other_in_contact = np.asarray(history[f'{other_side}_contact_N']) > 0.001
    bounds = np.flatnonzero(np.diff(np.r_[False, unloaded, False]))
    swings = []
    for start, stop in zip(bounds[::2], bounds[1::2]):
        if start == 0 or stop == len(time):
            continue
        above = height[start:stop] >= 1.0
        edges = np.flatnonzero(np.diff(np.r_[False, above, False])) + start
        if any(time[j-1] - time[i] >= 30.0 for i, j in zip(edges[::2], edges[1::2])):
            intervals = np.diff(time[start:stop+1])
            support_fraction = intervals[other_in_contact[start:stop]].sum() / intervals.sum()
            event = {'side': side, 'liftoff_ms': float(time[start]),
                     'landing_ms': float(time[stop]), 'peak_mm': float(height[start:stop].max()),
                     'opposite_contact_fraction': float(support_fraction)}
            if forward is not None:
                event['forward_displacement_mm'] = float(forward[stop] - forward[start])
            if f'{side}_ankle_interior_rad' in history:
                event['liftoff_ankle_deg'] = float(np.degrees(history[f'{side}_ankle_interior_rad'][start]))
            for component in ('muscle', 'passive', 'spring', 'constraint'):
                field = f'ankle_{component}_torque_Nm'
                if f'{side}_{field}' in history:
                    event[f'liftoff_{field}'] = float(history[f'{side}_{field}'][start])
            event['liftoff_opposite_contact_N'] = float(history[f'{other_side}_contact_N'][start])
            if f'{side}_In_load_F_current_nA' in history:
                event['liftoff_In_load_F_current_nA'] = float(history[f'{side}_In_load_F_current_nA'][start])
            for field in ('hip_E_fiber_stretch_fraction', 'Ia_hip_E_current_nA', 'hip_F_force_N'):
                key = f'{side}_{field}'
                if key in history:
                    event[f'peak_{field}'] = float(max(history[key][start:stop]))
            knee = f'{side}_knee_E_force_N'
            sample_ms = time[start] + 60.
            if knee in history and sample_ms < time[stop]:
                event['knee_E_force_60ms_N'] = float(np.interp(
                    sample_ms, time[start:stop+1], history[knee][start:stop+1]))
            swings.append(event)
    return swings


def unsupported_intervals(history):
    time = np.asarray(history['time_ms'])
    unloaded = _leg_unloaded(history, 'L') & _leg_unloaded(history, 'R')
    bounds = np.flatnonzero(np.diff(np.r_[False, unloaded[:-1], False]))
    return [{'start_ms': float(time[i]), 'end_ms': float(time[j]), 'duration_ms': float(time[j] - time[i])}
            for i, j in zip(bounds[::2], bounds[1::2])]


def short_paw_contacts(history, max_ms=20.):
    """Brief, bounded paw contacts. Do not merge or discard the original swings."""
    time = np.asarray(history['time_ms'])
    touches = []
    for side in ('L', 'R'):
        force = np.asarray(history[f'{side}_contact_N'])
        bounds = np.flatnonzero(np.diff(np.r_[False, force > .001, False]))
        for start, stop in bounds.reshape(-1, 2):
            if start == 0 or stop == len(time) or time[stop] - time[start] > max_ms:
                continue
            touches.append({'side': side, 'start_ms': float(time[start]), 'end_ms': float(time[stop]),
                            'duration_ms': float(time[stop] - time[start]),
                            'peak_N': float(force[start:stop].max())})
    return sorted(touches, key=lambda event: event['start_ms'])


def gather_rg_spikes(recorders):
    pools = {'E': 'RG_E', 'F': 'RG_F', 'InF': 'InF', 'Ib_aff_E': 'Ib_aff_E'}
    local = {(side, key): [float(t) for _, vector in recorders[label, pool] for t in vector]
             for side, label in (('L', 'left'), ('R', 'right')) for key, pool in pools.items()}
    gathered = pc.py_gather(local, 0)
    if rank == 0:
        return {key: np.sort([t for part in gathered for t in part[key]]) for key in local}


def rg_coactivity(spikes, swings, window_ms=4., late_ms=50.):
    """Count F spikes with at least one ipsilateral E spike within ±window_ms."""
    result = {'window_ms': window_ms, 'late_after_liftoff_ms': late_ms, 'swings': []}
    for side in ('L', 'R'):
        flex = np.asarray(spikes[side, 'F'])
        ext = np.asarray(spikes[side, 'E'])
        paired = (np.searchsorted(ext, flex + window_ms, side='right')
                  > np.searchsorted(ext, flex - window_ms))
        result[side] = {'RG_F_spikes': len(flex), 'RG_E_spikes': len(ext),
                        'paired_F_spikes': int(paired.sum())}
        for event in swings:
            if event['side'] != side:
                continue
            start, end = event['liftoff_ms'], event['landing_ms']
            i, j, k = np.searchsorted(flex, [start, min(start + late_ms, end), end])
            result['swings'].append({'side': side, 'liftoff_ms': start, 'landing_ms': end,
                                     'RG_F_spikes': int(k - i), 'paired_F_spikes': int(paired[i:k].sum()),
                                     'late_F_spikes': int(k - j), 'late_paired_F_spikes': int(paired[j:k].sum())})
    result['swings'].sort(key=lambda event: event['liftoff_ms'])
    return result


def coordination_diagnostics(history, swings, spikes, gap_ms=40.):
    time = np.asarray(history['time_ms'])
    result = {
        'burst_gap_ms': gap_ms,
        'onset_definition': 'First population spike after a gap > burst_gap_ms or start of recording.',
        'landing_definition': 'Opposite landing ending an ongoing completed swing, otherwise last '
                              'completed opposite landing. Negative offset means onset before landing.',
        'load_sampling': 'Last sample at or before onset; raw and CUT-filtered paw forces.',
        'bursts': [],
    }
    for side, other in (('L', 'R'), ('R', 'L')):
        opposite = sorted((e['liftoff_ms'], e['landing_ms']) for e in swings if e['side'] == other)
        times = np.asarray(spikes[side, 'F'])
        if not len(times):
            continue
        starts = np.r_[0, np.flatnonzero(np.diff(times) > gap_ms) + 1]
        for i, j in zip(starts, np.r_[starts[1:], len(times)]):
            onset = float(times[i])
            sample = max(0, np.searchsorted(time, onset, side='right') - 1)
            landing = max((end for start, end in opposite if start <= onset), default=None)
            burst = {'side': side, 'start_ms': onset, 'last_spike_ms': float(times[j-1]),
                     'spike_count': int(j - i), 'opposite_landing_ms': landing,
                     'onset_minus_opposite_landing_ms': None if landing is None else onset - landing}
            for label, leg in (('own', side), ('opposite', other)):
                for field in ('contact_N', 'CUT_filtered_load_N', 'paw_clearance_mm'):
                    key = f'{leg}_{field}'
                    if key in history:
                        burst[f'{label}_{field}'] = float(history[key][sample])
            result['bursts'].append(burst)
    result['bursts'].sort(key=lambda b: b['start_ms'])
    return result


def swing_diagnostics(history, swings, spikes):
    time = np.asarray(history['time_ms'])
    both_free = _leg_unloaded(history, 'L') & _leg_unloaded(history, 'R')
    lower_paw = np.minimum(history['L_paw_clearance_mm'], history['R_paw_clearance_mm'])
    airborne = both_free & (lower_paw > .1)
    edges = np.flatnonzero(np.diff(np.r_[False, airborne[:-1], False]))
    result = {
        'both_unloaded_and_clear_above_0.1mm_ms': float(np.diff(time)[airborne[:-1]].sum()),
        'both_clear_intervals': [
            {'start_ms': float(time[i]), 'end_ms': float(time[j]),
             'duration_ms': float(time[j] - time[i]), 'peak_lower_paw_mm': float(lower_paw[i:j].max())}
            for i, j in edges.reshape(-1, 2)],
        'peak_lower_paw_when_both_unloaded_mm': (
            float(lower_paw[both_free].max()) if both_free.any() else None),
        'phase_definition': 'All opposite liftoffs in [this liftoff, next same-side liftoff), '
                            'as fractions of that cycle. Null means incomplete cycle.',
        'phase_error_definition': 'Phase minus 0.5. Drift is the change from the preceding same-side '
                                  'cycle, wrapped to [-0.5, 0.5). Both require one opposite liftoff per cycle.',
        'swings': [],
    }
    lifts = {s: np.sort([e['liftoff_ms'] for e in swings if e['side'] == s]) for s in 'LR'}
    last_phase = {'L': None, 'R': None}
    for event in sorted(swings, key=lambda e: e['liftoff_ms']):
        side, start, end = event['side'], event['liftoff_ms'], event['landing_ms']
        opposite = 'R' if side == 'L' else 'L'
        i, j = np.searchsorted(time, [start, end])
        record = {'side': side, 'liftoff_ms': start, 'landing_ms': end,
                  'opposite_liftoff_phases': None, 'phase_error': None, 'phase_drift': None,
                  'overlap_ms': sum(max(0., min(end, e['landing_ms']) - max(start, e['liftoff_ms']))
                                    for e in swings if e['side'] == opposite)}
        next_idx = np.searchsorted(lifts[side], start, side='right')
        if next_idx < len(lifts[side]):
            stop = lifts[side][next_idx]
            other = lifts[opposite]
            in_cycle = other[(other >= start) & (other < stop)]
            record['opposite_liftoff_phases'] = ((in_cycle - start) / (stop - start)).tolist()
            phase = record['opposite_liftoff_phases'][0] if len(in_cycle) == 1 else None
            if phase is not None:
                record['phase_error'] = phase - .5
                if last_phase[side] is not None:
                    record['phase_drift'] = (phase - last_phase[side] + .5) % 1. - .5
            last_phase[side] = phase
        for key, name in (('F', 'RG_F'), ('InF', 'InF'), ('E', 'RG_E'), ('Ib_aff_E', 'Ib_aff_E')):
            times = np.asarray(spikes[side, key])
            left, right = np.searchsorted(times, [start, end])
            first = key in ('E', 'Ib_aff_E')
            field = ('first_' if first else 'last_') + name + '_after_liftoff_ms'
            record[field] = float(times[left if first else right - 1] - start) if right > left else None
            record[name + '_spikes_first_40ms'] = int(np.searchsorted(times, min(start + 40., end)) - left)

        early_end = min(start + 40., end)
        k = np.searchsorted(time, early_end)
        dt = np.diff(np.r_[time[i:k], early_end])
        for field in ('force_N', 'active_fiber_force_N', 'passive_fiber_force_N'):
            key = f'{side}_ankle_E_{field}'
            if key in history:
                record[f'mean_ankle_E_{field}_first_40ms'] = float(np.average(history[key][i:k], weights=dt))

        t = time[i:j+1]
        midpoint = (start + end) / 2.
        for component in ('muscle', 'passive', 'spring', 'damper'):
            key = f'{side}_hip_{component}_torque_Nm'
            if key not in history:
                continue
            power = np.multiply(history[key][i:j+1], history[f'{side}_hip_velocity_rad_s'][i:j+1])
            half = np.searchsorted(t, midpoint)
            for label, x, y in (('full', t, power),
                                ('first_half', np.r_[t[:half], midpoint],
                                 np.r_[power[:half], np.interp(midpoint, t, power)])):
                record[f'hip_{component}_work_{label}_mJ'] = float(
                    np.dot(np.diff(x), .5 * (y[1:] + y[:-1])))
        result['swings'].append(record)
    return result


def save_treadmill_recordings(treadmill, version, archive=None, rg_spikes=None):
    if rank != 0:
        return
    stem = os.path.join(file_name, f'treadmill_v{version}')
    swings = sorted((event for side in ('L', 'R') for event in completed_paw_swings(treadmill.history, side)),
                    key=lambda event: event['liftoff_ms'])
    unsupported = unsupported_intervals(treadmill.history)
    touches = short_paw_contacts(treadmill.history)
    diagnostics = {'completed_paw_swings_json': json.dumps(swings),
                   'short_paw_contacts_json': json.dumps(touches),
                   'unsupported_intervals_json': json.dumps(unsupported)}
    print(f'Brief paw contacts (<=20 ms): {len(touches)}')
    if rg_spikes is not None:
        coactivity = rg_coactivity(rg_spikes, swings)
        diagnostics['rg_coactivity_json'] = json.dumps(coactivity)
        diagnostics['swing_diagnostics_json'] = json.dumps(
            swing_diagnostics(treadmill.history, swings, rg_spikes), allow_nan=False)
        diagnostics['coordination_json'] = json.dumps(
            coordination_diagnostics(treadmill.history, swings, rg_spikes), allow_nan=False)
        for side in ('L', 'R'):
            stats = coactivity[side]
            late = sum(e['late_paired_F_spikes'] for e in coactivity['swings'] if e['side'] == side)
            print(f"{side} RG_F spikes within ±4 ms of RG_E: {stats['paired_F_spikes']}/"
                  f"{stats['RG_F_spikes']}, including {late} from 50 ms into completed swings")
    with hdf5.File(stem + '.hdf5', 'w') as output:
        _treadmill_recording_attrs(output, treadmill)
        output.attrs.update(diagnostics)
        for name, values in treadmill.history.items():
            output.create_dataset(name, data=np.asarray(values), compression='gzip')
    if archive is not None:
        archive['mechanics'].attrs.update(diagnostics)
    durations = [e['duration_ms'] for e in unsupported]
    print(f'Both legs unloaded: {len(durations)} intervals, {sum(durations):.2f} ms total, '
          f'{max(durations, default=0.):.2f} ms longest')
    order = ''.join(event['side'] for event in swings)
    print(f'Completed paw swings (>=1 mm for >=30 ms): L={order.count("L")}, '
          f'R={order.count("R")}, order={order or "none"}')
    supported = ''.join(event['side'] for event in swings if event['opposite_contact_fraction'] >= .5)
    print(f'Swings with opposite paw in contact for >=50%: L={supported.count("L")}, '
          f'R={supported.count("R")}, order={supported or "none"}')
    for side in ('L', 'R'):
        events = [e for e in swings if e['side'] == side]
        if events:
            metrics = []
            for key, label, scale in (('liftoff_ankle_deg', 'angle (deg)', 1.),
                                      ('liftoff_ankle_muscle_torque_Nm', 'muscle (mN m)', 1000.),
                                      ('liftoff_ankle_spring_torque_Nm', 'spring (mN m)', 1000.)):
                if key in events[0]:
                    metrics.append(f'{label}={scale * np.median([e[key] for e in events]):.2f}')
            if metrics:
                print(f'{side} ankle at liftoff, median over {len(events)} swings: ' + ', '.join(metrics))
    if 'L_paw_forward_position_mm' in treadmill.history:
        midpoint = (treadmill.history['time_ms'][0] + treadmill.history['time_ms'][-1]) / 2
        forward_supported = ''.join(event['side'] for event in swings
                                    if event['liftoff_ms'] >= midpoint
                                    and event['forward_displacement_mm'] > 0
                                    and event['opposite_contact_fraction'] >= .5)
        print(f'Forward supported swings in second half: L={forward_supported.count("L")}, '
              f'R={forward_supported.count("R")}, order={forward_supported or "none"}')
    plot_treadmill_history(treadmill.history, stem + '.png', swings=swings)


def plot_treadmill_history(history, path, title='Supported hindlimbs · force-driven treadmill', swings=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    receptor_current = 'L_CUT_current_nA' in history
    has_feedback = 'L_CUT_rate_Hz' in history or receptor_current
    has_pelvis = 'pelvis_vertical_displacement_mm' in history
    has_paw_position = 'L_paw_forward_position_mm' in history
    has_torques = 'L_ankle_spring_torque_Nm' in history
    paw_row = 4 + has_feedback + has_torques
    rows = paw_row + has_paw_position + has_pelvis
    figure = Figure(figsize=(12, 2.2 * rows), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, 2, sharex=True)
    t = np.asarray(history['time_ms']) / 1000
    for interval in unsupported_intervals(history):
        for ax in axes[3]:
            ax.axvspan(interval['start_ms'] / 1000, interval['end_ms'] / 1000, color='tab:red', alpha=.18)
    for row in range(paw_row + has_paw_position):
        axes[row, 1].sharey(axes[row, 0])
    for col, (side, label) in enumerate((('L', 'Left'), ('R', 'Right'))):
        events = (completed_paw_swings(history, side) if swings is None
                  else [e for e in swings if e['side'] == side])
        for row, joint in enumerate(('hip', 'knee', 'ankle')):
            ax = axes[row, col]
            interior = joint == 'ankle' and f'{side}_ankle_interior_rad' in history
            key = f'{side}_ankle_interior_rad' if interior else f'{side}_{joint}_angle_rad'
            ax.plot(t, np.degrees(history[key]), color='black', lw=1.2)
            if interior and events:
                ax.scatter([e['liftoff_ms'] / 1000 for e in events], [e['liftoff_ankle_deg'] for e in events],
                           s=18, color='tab:green', zorder=3, label='Liftoff')
                ax.legend(loc='upper right', fontsize=8)
            convention = 'knee–ankle–toe base' if interior else 'MuJoCo'
            ax.set_title(f'{label} {joint} ({convention})', loc='left')
            ax.set_ylabel('Angle (deg)')
            force_ax = ax.twinx()
            for phase, color in (('E', 'tab:blue'), ('F', 'tab:orange')):
                force_ax.plot(t, history[f'{side}_{joint}_{phase}_force_N'], color=color, label=phase)
            force_ax.set_ylabel('Tension (N)')
            force_ax.legend(loc='upper left', fontsize=8)
            ax.grid(alpha=.18)
        contact_ax = axes[3, col]
        contact_ax.plot(t, history[f'{side}_contact_N'], color='tab:green', label='Whole paw')
        if f'{side}_shank_contact_N' in history and np.max(history[f'{side}_shank_contact_N']) > .001:
            contact_ax.plot(t, history[f'{side}_shank_contact_N'], color='tab:red', label='Shank')
        if f'{side}_toe_contact_N' in history:
            contact_ax.plot(t, history[f'{side}_toe_contact_N'], color='tab:brown', label='Toe')
            contact_ax.legend(loc='upper right', fontsize=8)
        contact_ax.set_ylabel('Belt contact (N)')
        contact_ax.grid(alpha=.18)
        if has_feedback:
            sens = [('CUT', 'CV mean' if receptor_current else 'CUT', 'tab:green'),
                    ('Ib_E', 'Ib E', 'tab:blue'), ('Ib_F', 'Ib F', 'tab:orange')]
            suffix = 'current_nA' if receptor_current else 'rate_Hz'
            if receptor_current:
                sens += [('Ia_E', 'Ia E', 'tab:purple'), ('Ia_F', 'Ia F', 'tab:red')]
                if f'{side}_Ia_hip_F_current_nA' in history:
                    sens.append(('Ia_hip_F', 'Hip flexor Ia', 'black'))
                if f'{side}_Ia_hip_E_current_nA' in history:
                    sens.append(('Ia_hip_E', 'Hip extensor Ia', 'tab:cyan'))
                if f'{side}_In_load_F_current_nA' in history:
                    sens.append(('In_load_F', 'Flexor load inhibition', 'tab:brown'))
                if f'{side}_In_support_F_current_nA' in history:
                    sens.append(('In_support_F', 'Partial support', 'tab:pink'))
            for name, label, color in sens:
                axes[4, col].plot(t, history[f'{side}_{name}_{suffix}'], label=label, color=color)
            axes[4, col].set_ylabel('Receptor current (nA)' if receptor_current else 'Input rate (Hz)')
            axes[4, col].legend(loc='upper right', fontsize=8, ncol=2)
            axes[4, col].grid(alpha=.18)
        if has_torques:
            ax = axes[paw_row - 1, col]
            for component, color in (('muscle', 'tab:blue'), ('spring', 'tab:orange')):
                values = np.asarray(history[f'{side}_ankle_{component}_torque_Nm'])
                ax.plot(t, 1000 * values, lw=1, color=color, label=component.capitalize())
            for event in events:
                ax.axvline(event['liftoff_ms'] / 1000, lw=.7, color='tab:green', alpha=.6)
            ax.axhline(0., color='black', lw=.5)
            ax.set_ylabel('Ankle torque (mN m)')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(alpha=.18)
        if has_paw_position:
            ax = axes[paw_row, col]
            ax.plot(t, history[f'{side}_paw_forward_position_mm'], color='tab:blue', label='Forward position')
            ax.plot(t, history[f'{side}_paw_clearance_mm'], color='tab:orange', label='Clearance')
            ax.set_ylabel('Paw position (mm)')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(alpha=.18)
        axes[-1, col].set_xlabel('Time (s)')
    if has_pelvis:
        for ax, key, label, unit in zip(axes[-1],
                                        ('pelvis_vertical_displacement_mm', 'pelvis_support_N'),
                                        ('Shared pelvis height change', 'Passive pelvis support'),
                                        ('Displacement (mm)', 'Vertical force (N)')):
            ax.plot(t, history[key], color='tab:purple')
            ax.set_title(label, loc='left')
            ax.set_ylabel(unit)
            ax.grid(alpha=.18)
    figure.suptitle(title)
    figure.savefig(path, dpi=150)


def save_joint_recordings(joints, version, archive=None):
    """Save mechanics on its own exchange grid, with explicit units/parameters."""
    if rank != 0:
        return
    for joint in joints:
        if not joint.history:
            continue
        stem = os.path.join(file_name, f'joint_{joint.name}_v{version}')
        with recording_output(stem + '.hdf5', archive, f'joint_mechanics/{joint.name}') as output:
            output.attrs['parameters_si'] = json.dumps(asdict(joint.model.parameters))
            output.attrs['force_aggregation'] = 'population mean of representative units'
            output.attrs['exchange_ms'] = JOINT_EXCHANGE_MS
            output.attrs['time_grid'] = 'mechanical exchange endpoints'
            for name, values in joint.history.items():
                output.create_dataset(name, data=np.asarray(values), compression='gzip')

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        figure = Figure(figsize=(10, 9), constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.subplots(4, 1, sharex=True)
        history = joint.history
        time_s = np.asarray(history['time_ms']) / 1000
        axes[0].plot(time_s, np.degrees(history['angle_rad']))
        axes[0].set_ylabel('Angle (deg)')
        for side, color in (('E', 'tab:blue'), ('F', 'tab:orange')):
            axes[1].plot(time_s, history[f'length_mt_{side}_mm'], color=color, label=side)
            axes[2].plot(time_s, history[f'fiber_length_{side}_mm'], color=color, label=side)
            axes[3].plot(time_s, history[f'force_{side}_N'], color=color, label=side)
        for axis, label in zip(axes[1:], ('Path length (mm)', 'Fibre length (mm)', 'Tension (N)')):
            axis.set_ylabel(label)
            axis.legend(loc='upper right')
        for axis in axes:
            axis.grid(alpha=0.25)
        axes[-1].set_xlabel('Time (s)')
        figure.suptitle(f'{joint.name}: separate extensor E and flexor F')
        figure.savefig(stem + '.png', dpi=150)
        logging.info('Joint recordings saved: %s', stem)


def normalize_overview_name(raw_name):
    if not raw_name:
        return None
    name = str(raw_name)
    lower = name.lower()
    if name.startswith("RG") and name.endswith("_F"):
        return "RG_F"
    if name.startswith("RG") and name.endswith("_E"):
        return "RG_E"
    if lower.startswith("inf"):
        return "InF"
    if lower.startswith("ine"):
        return "InE"
    if lower.startswith("v2a"):
        return "V2a"
    if lower.startswith("v0v"):
        return "V0v"
    if lower.startswith("v0d"):
        return "V0d"
    if lower.startswith("v3f"):
        return "V3f"
    return None


def _average_trace_list(trace_list):
    if not trace_list:
        return np.empty(0, dtype=np.float32)
    min_len = min(np.asarray(t).size for t in trace_list if np.asarray(t).size > 0)
    if min_len <= 0:
        return np.empty(0, dtype=np.float32)
    acc = np.zeros(min_len, dtype=np.float32)
    used = 0
    for trace in trace_list:
        arr = np.asarray(trace, dtype=np.float32)
        if arr.size < min_len:
            continue
        acc += arr[:min_len]
        used += 1
    if used == 0:
        return np.empty(0, dtype=np.float32)
    return acc / used


def build_overview_series(left_named_traces, right_named_traces):
    def collect(entries):
        buckets = {key: [] for key in OVERVIEW_ORDER}
        for raw_name, trace in entries:
            key = normalize_overview_name(raw_name)
            if key is None:
                continue
            arr = np.asarray(trace, dtype=np.float32)
            if arr.size == 0:
                continue
            buckets[key].append(arr)
        ordered = []
        for key in OVERVIEW_ORDER:
            avg = _average_trace_list(buckets[key])
            if avg.size:
                ordered.append((key, avg))
        return ordered

    left_ordered = collect(left_named_traces)
    right_ordered = collect(right_named_traces)

    series = []
    for name, arr in left_ordered:
        series.append((f"{name} left", arr))
    left_count = len(series)
    for name, arr in right_ordered:
        series.append((f"{name} right", arr))
    return series, left_count


def gather_population_average(pool, v_vec):
    global rank
    pc.barrier()

    n_local = len(v_vec)
    if n_local > 0:
        outavg = np.asarray(v_vec[0], dtype=np.float32).copy()
        for j in range(1, n_local):
            outavg += np.asarray(v_vec[j], dtype=np.float32)
    else:
        outavg = np.empty(0, dtype=np.float32)

    vec = h.Vector()
    vec.from_python(outavg)

    pc.barrier()
    result = pc.py_gather((vec, n_local), 0)

    if rank != 0:
        return None

    if not result:
        return np.empty(0, dtype=np.float32)

    arrays = []
    total_cells = 0
    for values, count in result:
        arr = np.asarray(values, dtype=np.float32)
        if arr.size > 0 and count > 0:
            arrays.append(arr)
            total_cells += count

    if not arrays:
        return np.empty(0, dtype=np.float32)

    min_len = min(arr.size for arr in arrays)
    if min_len <= 0:
        return np.empty(0, dtype=np.float32)

    out = np.zeros(min_len, dtype=np.float32)
    for arr in arrays:
        out += arr[:min_len]
    out /= total_cells
    return out


def draw_overview_plot(t_values, labeled_traces, output_path, title="CPG overview", separator_after=0):
    global rank
    if rank != 0:
        return
    if not labeled_traces:
        return

    import matplotlib
    if not os.environ.get("DISPLAY", "").strip():
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_values = np.asarray(t_values, dtype=np.float32)
    fig_height = max(6, 0.45 * len(labeled_traces))
    fig, ax = plt.subplots(figsize=(14, fig_height))

    y_positions = []
    y_labels = []
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])

    for idx, (label, trace) in enumerate(labeled_traces):
        arr = np.asarray(trace, dtype=np.float32)
        if arr.size == 0:
            continue
        n = min(arr.size, t_values.size)
        if n == 0:
            continue
        arr = arr[:n]
        t_local = t_values[:n]

        span = float(np.max(arr) - np.min(arr))
        if span < 1e-9:
            norm = np.zeros_like(arr)
        else:
            norm = (arr - np.median(arr)) / span

        row = len(labeled_traces) - idx
        y = row + 0.8 * norm
        color = color_cycle[idx % len(color_cycle)]
        ax.plot(t_local, y, lw=1.0, color=color)
        y_positions.append(row)
        y_labels.append(label)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    if separator_after > 0 and separator_after < len(labeled_traces):
        y_sep = len(labeled_traces) - separator_after + 0.5
        ax.axhline(y=y_sep, color="black", lw=0.8, alpha=0.6)
    ax.set_xlabel("t (ms)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    if t_values.size:
        ax.set_xlim(float(t_values[0]), float(t_values[-1]))
    plt.tight_layout()
    plt.savefig(output_path, dpi=140)
    plt.close(fig)


def spike_record(pool, extra=False, location='soma', max_units = None, seed = 0):
    ''' Records spikes from gids
      Parameters
      ----------
      pool: list
        list of neurons gids
      extra: bool
          extracellular or intracellular voltages to record
      Returns
      -------
      v_vec: list of h.Vector()
          recorded voltages
    '''

    pool = list(pool)
    pool = [gid for gid in pool if pc.gid_exists(gid)]

    if max_units is not None and len(pool) > max_units:
        rng = np.random.default_rng(seed)
        pool = rng.choice(pool, size=max_units, replace=False).tolist()

    n = len(pool)
    n_pts = int(time_sim / 0.025 + 200)
    v_vec = [None] * n
    _gid2cell = pc.gid2cell
    _Vector = h.Vector

    if extra:
        get_ref = lambda c: c.soma(0.5)._ref_vext[0]
    elif location == 'axon':
        get_ref = lambda c: c.node[0](1.0)._ref_v
    elif location == 'muscle':
        get_ref = lambda c: c.muscle_unit(0.5)._ref_v
    elif location == 'am':
        get_ref = lambda c: c.muscle_unit(0.5)._ref_AM_CaSP
    else:
        get_ref = lambda c: c.soma(0.5)._ref_v

    for idx in range(n):
        cell = _gid2cell(pool[idx])
        vec = _Vector(n_pts)
        vec.record(get_ref(cell))
        v_vec[idx] = vec
    return v_vec


def force_record(pool):
    ''' Records force from gids of motor neurons muscle unit
      Parameters
      ----------
      Returns
      -------
      v_vec: list of h.Vector()
          recorded voltage
    '''
    v_vec = []
    for i in pool:
        if not pc.gid_exists(i):
            continue
        cell = pc.gid2cell(i)
        vec = h.Vector(np.zeros(int(time_sim / 0.025 + 1), dtype=np.float32))
        vec.record(cell.muscle_unit(0.5)._ref_F_fHill)
        v_vec.append(vec)
    return v_vec


def velocity_record(gids, attr='_ref_vel'):
    """
    Records velocity-related variable (vel or v0) from IbGenerator instances

    Parameters
    ----------
    gids : list of int
        gids of IbGenerator processes
    attr : str
        which attribute to record ('_ref_vel' or '_ref_v0')

    Returns
    -------
    vecs : list of h.Vector()
        list of recorded vectors for each gid
    """
    vecs = []
    for gid in gids:
        if not pc.gid_exists(gid):
            continue
        cell = pc.gid2cell(gid)
        vec = h.Vector(np.zeros(int(time_sim / 0.025 + 1), dtype=np.float32))
        vec.record(getattr(cell, attr))
        vecs.append(vec)
    return vecs


def spikeout(pool, name, version, v_vec, leg, archive=None):
    ''' Reports simulation results
      Parameters
      ----------
      pool: list
        list of neurons gids
      name: string
        pool name
      version: int
          test number
      v_vec: list of h.Vector()
          recorded voltage
    '''
    global rank
    pc.barrier()

    out = gather_population_average(pool, v_vec)
    if rank == 0:
        logging.info("start recording " + name)
        if out.size == 0:
            logging.warning(f"skip recording {name}: empty averaged trace")
            return

        bs_offset = int(1000 / bs_fr) * 40
        step_width = one_step_time * 40
        fname = f'./{file_name}/{name}_sp_{speed}_CVs_{CV_number}_bs_{bs_fr}_{leg}.hdf5'
        with recording_output(fname, archive, f'signals/{Path(fname).stem}') as file:
            if STEP_INPUTS != 'scheduled':
                file.attrs['trace_layout'] = 'continuous'
                file.attrs['start_ms'] = bs_offset * h.dt
                file.attrs['dt_ms'] = h.dt
                file.create_dataset('#0_step_0', data=out[bs_offset:], compression="gzip")
                return
            for i in range(step_number * 2):
                start = bs_offset + i * step_width
                end = start + step_width
                if start >= out.size:
                    logging.warning(f"{name}: step {i} start={start} exceeds recorded length {out.size}, stopping early")
                    break
                actual_end = min(end, out.size)
                if actual_end < end:
                    logging.warning(f"{name}: step {i} truncated at {actual_end} (expected {end}), recorded data too short")
                file.create_dataset(f'#0_step_{i}', data=out[start:actual_end], compression="gzip")
        logging.info("done recording average")
    else:
        logging.info(rank)

def setup_recorders(leg, recorder_list, group_attr, group_name):
    """Настраивает рекордеры для указанной группы нейронов"""
    print(f"      Setting up {group_name} recorders...")
    recorder_list.extend([spike_record(group[k_nrns], max_units=2, seed=123) for group in getattr(leg, group_attr)])


def cell_output_spike_record(pool):
    """Record each local cell at the same axonal threshold used by the network."""
    netcons, vectors = [], []
    for gid in pool:
        if pc.gid_exists(gid):
            nc = pc.gid2cell(gid).connect2target(None)
            times = h.Vector()
            nc.record(times)
            netcons.append(nc)
            vectors.append((gid, times))
    return netcons, vectors


def generator_spikeout(gen_vecs, name, version, leg, archive=None):
    """
    Saves generator spike times
    Parameters
    ----------
    gen_vecs : list of (gid, h.Vector)
        recorded generator spike times
    name : str
        generator group name
    version : int
        test number
    leg : str
        left / right
    """
    global rank
    pc.barrier()

    if rank == 0:
        gen_dir = f'./{file_name}/{name}_generators'
        if not os.path.exists(gen_dir):
            os.makedirs(gen_dir)

    pc.barrier()

    local_data = [(gid, list(vec)) for gid, vec in gen_vecs]

    gathered = pc.py_gather(local_data, 0)

    if rank == 0:
        logging.info(f"start recording generators {name}")

        # gathered = [rank0_data, rank1_data, ...]
        for source_rank, rank_data in enumerate(gathered):
            if rank_data is None:
                continue
            for gid, spikes in rank_data:
                fname = (
                    f'{gen_dir}/gen_{gid}_rank{source_rank}_'
                    f'sp_{speed}_CVs_{CV_number}_bs_{bs_fr}_{leg}_v{version}.hdf5'
                )
                destination = f'spikes/{name}_generators/{Path(fname).stem}'
                with recording_output(fname, archive, destination) as f:
                    f.create_dataset(
                        'spike_times',
                        data=np.array(spikes, dtype=np.float32),
                        compression="gzip"
                    )

        logging.info("done recording generators")
