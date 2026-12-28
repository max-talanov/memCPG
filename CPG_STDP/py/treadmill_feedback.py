import math
import random

from constants import (BWS, CUT_RG_FLEXION_MODULATION, CV_number, HIGH_LOAD_RG_F_MAX_GAIN,
                       HIP_E_IA_STRETCH_RANGE, HIP_IA_BRAKE_RELEASE_ACTIVATION, HIP_IA_SINGLE_SUPPORT_MIN_GAIN,
                       IB_RG_UNLOADED_MODULATION, RANDOM_SEED, h, k, pc, rank, speed)
from treadmill_mechanics import GROUPS, PEAK_FORCE_N, SIDES
from utils_cpg import genconnect, get_gid


CUT_THRESHOLD_N = .04
CUT_FULL_SCALE_N = .6
CUT_MAX_HZ = 90.
IB_THRESHOLD_FRACTION = .015
IB_FULL_SCALE_FRACTION = .2
IB_MAX_HZ = 100.
PHASE_GROUPS = {phase: tuple(group for group in GROUPS if group.endswith(phase)) for phase in 'EF'}


def load_rate(load, threshold, full_scale, max_rate):
    return max_rate * min(1., max(0., (load - threshold) / (full_scale - threshold)))


def relative_tension(row, side, phase, peak_force_n=PEAK_FORCE_N):
    groups = PHASE_GROUPS[phase]
    return sum(row[f'{side}_{group}_force_N'] / peak_force_n[group] for group in groups) / len(groups)


class SensorySource:
    def __init__(self, leg, gid, phase):
        self.phase = phase
        self.gid = gid
        pc.set_gid2node(gid, 0)
        if rank == 0:
            relay = h.IntFire1()
            relay.refrac = 0
            self.event = h.NetCon(None, relay)
            self.event.weight[0] = 2
            output = h.NetCon(relay, None)
            spikes = h.Vector()
            output.record(spikes)
            pc.cell(gid, output)
            leg.stims.append(relay)
            leg.netcons.extend((self.event, output))
            leg.gen_spike_vectors.append((gid, spikes))

    def advance(self, rate_hz, start_ms, end_ms):
        if rate_hz <= 0 or end_ms <= start_ms:
            return
        cycles = rate_hz * (end_ms - start_ms) / 1000
        total = self.phase + cycles
        count = int(total)
        for spike in range(count):
            self.event.event(min(end_ms, start_ms + (spike + 1 - self.phase) * 1000 / rate_hz))
        self.phase = total - count


class TreadmillFeedback:
    peak_force_n = PEAK_FORCE_N

    def __init__(self, legs, *, cut, ib):
        self.cut = cut
        self.ib = ib
        self.sources = {}
        self.cut_gids = {side: [] for side in SIDES}
        self.metadata = {
            'cut': {'enabled': cut, 'threshold_N': CUT_THRESHOLD_N, 'full_scale_N': CUT_FULL_SCALE_N,
                    'max_Hz': CUT_MAX_HZ * (1 - BWS)},
            'ib': {'enabled': ib, 'threshold_fraction': IB_THRESHOLD_FRACTION,
                   'full_scale_fraction': IB_FULL_SCALE_FRACTION, 'max_Hz': IB_MAX_HZ,
                   'input': 'mean peak-normalized tendon tension of hip, knee and ankle for each phase'},
        }
        for side, leg in zip(SIDES, legs):
            cut_gids = [get_gid() for _ in range(CV_number)]
            ib_gids = {phase: get_gid() for phase in 'EF'}
            if cut:
                key = f'{side}_CUT_rate_Hz'
                offset = random.Random(f'{RANDOM_SEED}:{side}:CUT').random()
                self.sources[key] = []
                for layer, gid in enumerate(cut_gids):
                    source = SensorySource(leg, gid, (layer + offset) / CV_number)
                    self.sources[key].append(source)
                    self.cut_gids[side].append(source.gid)
                    genconnect(leg, source.gid, leg.dict_CV_pool[layer], .15 * k * speed, 2, N=20,
                               gen_name='CUT_load', target_name=f'CV_{layer + 1}')
            if ib:
                for phase, targets, contacts in (('E', leg.Ib_aff_E, 20), ('F', leg.Ib_aff_F, 30)):
                    offset = random.Random(f'{RANDOM_SEED}:{side}:Ib:{phase}').random()
                    source = SensorySource(leg, ib_gids[phase], offset)
                    self.sources[f'{side}_Ib_{phase}_rate_Hz'] = [source]
                    leg.gener_Ibgids.append(source.gid)
                    genconnect(leg, source.gid, targets, .01, 1, N=contacts,
                               gen_name=f'Ib_tension_{phase}', target_name=f'Ib_aff_{phase}')
        self.metadata['source_gids'] = {key: [source.gid for source in sources]
                                        for key, sources in self.sources.items()}

    def update(self, row, start_ms, end_ms):
        for side in SIDES:
            row[f'{side}_CUT_rate_Hz'] = (load_rate(row[f'{side}_contact_N'], CUT_THRESHOLD_N,
                                                   CUT_FULL_SCALE_N, CUT_MAX_HZ) * (1 - BWS)
                                         if self.cut else 0.)
            for phase in PHASE_GROUPS:
                row[f'{side}_Ib_{phase}_rate_Hz'] = (load_rate(relative_tension(row, side, phase, self.peak_force_n), IB_THRESHOLD_FRACTION,
                                                            IB_FULL_SCALE_FRACTION, IB_MAX_HZ)
                                                   if self.ib else 0.)
        for key, sources in self.sources.items():
            for source in sources:
                source.advance(row[key], start_ms, end_ms)


class TreadmillReceptors:
    peak_force_n = PEAK_FORCE_N
    cut_fields = CV_number
    # Sampled bioaffrat cells began sustained firing between 0.45 and 0.55 nA.
    CUT_MAX_NA = .58
    CUT_HALF_SATURATION_N = .015
    CUT_FILTER_MS = 5.
    FLEXOR_OWN_LOAD_FRACTIONS = (.06, .60)
    FLEXOR_OPPOSITE_SUPPORT_FRACTIONS = (.06, .28)
    FLEXOR_OPPOSITE_BRAKE_FRACTION = .50
    SINGLE_SUPPORT_BRAKE_FRACTION = .75
    FLEXOR_LOAD_MAX_NA = .38
    OPPOSITE_SUPPORT_REFERENCE_BW = .35
    PARTIAL_LOAD_REFERENCE_BW = .20
    HIGH_LOAD_EXTRA_NA = .06
    # Additional inhibition only during partial support. In_load_F covers high loads.
    SUPPORT_RISE_FRACTIONS = (.06, .15)
    SUPPORT_FADE_FRACTIONS = (.42, .60)
    RIG_SUPPORT_FADE_FRACTIONS = (.75, 1.30)
    SUPPORT_OPPOSITE_FRACTIONS = (.18, .42)
    IB_MAX_NA = 1.5
    IB_HALF_SATURATION_FRACTION = .25
    IA_REST_NA = {'E': .50, 'F': .70}  # near-threshold E, tonic F at reference length
    IA_LENGTH_NA_PER_FRACTION = .55
    IA_VELOCITY_NA_PER_FIBRE_LENGTH_S = .05
    IA_MAX_NA = .95
    HIP_IA_REST_NA = .20
    HIP_IA_STRETCH_THRESHOLD = .02
    HIP_IA_FULL_STRETCH = .25
    HIP_IA_VELOCITY_NA_PER_MM_S = .008

    def __init__(self, legs):
        self.clamps = {}
        self.projections = {}
        self.last_gain = {}
        self.cut_load = {}
        self.last_sample_ms = None
        for side, leg in zip(SIDES, legs):
            # Only local targets. Snapshot the final weights including injury scaling.
            for name, connections in (('Ib_E_to_RG_E', leg.ib_rg_connections),
                                      ('CV_to_RG_E', leg.cut_rg_connections),
                                      ('Ia_hip_F_to_RG_F', leg.hip_ia_rg_connections),
                                      ('In_support_F_to_RG_F', leg.support_rg_connections),
                                      ('In_load_F_to_RG_F', leg.load_rg_connections)):
                self.projections[f'{side}_{name}_gain'] = [(nc, nc.weight[0]) for nc in connections]
            for layer in range(self.cut_fields):
                self.clamps[f'{side}_CV{layer+1}_current_nA'] = [
                    self._clamp(gid) for gid in leg.dict_CV_pool[layer] if pc.gid_exists(gid)]
            for name in ('Ia_aff_E', 'Ia_aff_F', 'Ib_aff_E', 'Ib_aff_F', 'Ia_hip_F', 'Ia_hip_E',
                         'In_load_F', 'In_support_F'):
                channel = name.replace('_aff', '')
                self.clamps[f'{side}_{channel}_current_nA'] = [
                    self._clamp(gid) for gid in getattr(leg, name) if pc.gid_exists(gid)]
        self.metadata = {'model': 'membrane_currents', 'artificial_spike_sources': False,
                         'cut_fields': 'overlapping plantar fields ordered heel to toe; width = centre spacing',
                         'cv_layer_gids': {side: [list(leg.dict_CV_pool[n]) for n in range(self.cut_fields)]
                                            for side, leg in zip(SIDES, legs)},
                         'cut_current_summary': 'mean of CV currents; each CV gets its local filtered load',
                         'cut_max_nA': self.CUT_MAX_NA, 'ib_max_nA': self.IB_MAX_NA,
                         'cut_threshold_N_per_field': CUT_THRESHOLD_N / self.cut_fields,
                         'cut_half_saturation_above_threshold_N_per_field':
                             self.CUT_HALF_SATURATION_N / self.cut_fields,
                         'cut_filter_ms': self.CUT_FILTER_MS,
                         'partial_support_inhibition': {
                             'interneurons': 'In_support_F', 'targets': ['InF', 'PF_knee_F', 'RG_F'],
                             'rise_fractions': self.SUPPORT_RISE_FRACTIONS,
                             'fade_fractions': self.SUPPORT_FADE_FRACTIONS,
                             'opposite_fractions': self.SUPPORT_OPPOSITE_FRACTIONS,
                             'max_nA': self.FLEXOR_LOAD_MAX_NA,
                         },
                         'flexor_load_inhibition': {
                             'interneurons': 'In_load_F', 'targets': ['RG_F', 'InF', 'PF_knee_F'],
                             'own_load_fractions': self.FLEXOR_OWN_LOAD_FRACTIONS,
                             'opposite_support_fractions': self.FLEXOR_OPPOSITE_SUPPORT_FRACTIONS,
                             'opposite_brake_fraction': self.FLEXOR_OPPOSITE_BRAKE_FRACTION,
                             'max_nA': self.FLEXOR_LOAD_MAX_NA,
                         },
                         'ib_threshold_fraction': IB_THRESHOLD_FRACTION,
                         'ib_half_saturation_above_threshold_fraction': self.IB_HALF_SATURATION_FRACTION,
                         'ib_input': 'homonymous ankle tendon tension divided by its peak force',
                         'Ib_E_to_RG_E_modulation': IB_RG_UNLOADED_MODULATION,
                         'ia_rest_nA': self.IA_REST_NA, 'ia_max_nA': self.IA_MAX_NA,
                         'ia_length_nA_per_fraction': self.IA_LENGTH_NA_PER_FRACTION,
                         'ia_velocity_nA_per_fibre_length_per_s': self.IA_VELOCITY_NA_PER_FIBRE_LENGTH_S,
                         'hip_ia_rest_nA': self.HIP_IA_REST_NA,
                         'hip_extensor_ia': {
                             'stretch_range_fraction': HIP_E_IA_STRETCH_RANGE,
                             'max_nA': self.IA_MAX_NA,
                             'lengthening_gain_nA_per_mm_s': self.HIP_IA_VELOCITY_NA_PER_MM_S,
                             'pathway': 'Ia_hip_E -> In_hip_E -| ipsilateral RG_F',
                         },
                         'hip_ia_stretch_threshold_fraction': self.HIP_IA_STRETCH_THRESHOLD,
                         'hip_ia_full_stretch_fraction': self.HIP_IA_FULL_STRETCH,
                         'hip_ia_velocity_nA_per_mm_s': self.HIP_IA_VELOCITY_NA_PER_MM_S}

    @classmethod
    def hip_extensor_current(cls, stretch, velocity_mm_s):
        recruitment = load_rate(stretch, *HIP_E_IA_STRETCH_RANGE, 1.)
        dynamic = cls.HIP_IA_VELOCITY_NA_PER_MM_S * max(0., velocity_mm_s)
        return min(cls.IA_MAX_NA, recruitment * (cls.IA_MAX_NA + dynamic))

    @classmethod
    def partial_support_current(cls, own_fraction, opposite_fraction, fade_fractions=None):
        contact = load_rate(own_fraction, *cls.SUPPORT_RISE_FRACTIONS, 1.)
        high_load = load_rate(own_fraction, *(fade_fractions or cls.SUPPORT_FADE_FRACTIONS), 1.)
        supported = load_rate(opposite_fraction, *cls.SUPPORT_OPPOSITE_FRACTIONS, 1.)
        return cls.FLEXOR_LOAD_MAX_NA * contact * (1. - high_load) * (1. - supported)

    def configure_paw_load(self, nominal_load_n, *, body_weight_n=None):
        self.hip_f_range = (self.HIP_IA_STRETCH_THRESHOLD, self.HIP_IA_FULL_STRETCH)
        own_reference = nominal_load_n
        self.nominal_load_n = nominal_load_n
        self.opposite_reference_n = self.partial_reference_n = nominal_load_n
        self.high_load_extra_nA = 0.
        self.high_load_max_gain = 1.
        self.balanced = body_weight_n is not None
        self.support_fade = self.SUPPORT_FADE_FRACTIONS
        self.single_support_brake = self.FLEXOR_OPPOSITE_BRAKE_FRACTION
        if body_weight_n is not None:
            own_reference = max(nominal_load_n, .75 * body_weight_n)
            self.opposite_reference_n = max(nominal_load_n, self.OPPOSITE_SUPPORT_REFERENCE_BW * body_weight_n)
            self.partial_reference_n = max(nominal_load_n, self.PARTIAL_LOAD_REFERENCE_BW * body_weight_n)
            self.high_load_extra_nA = self.HIGH_LOAD_EXTRA_NA
            self.high_load_max_gain = HIGH_LOAD_RG_F_MAX_GAIN
            self.support_fade = self.RIG_SUPPORT_FADE_FRACTIONS
            self.single_support_brake = self.SINGLE_SUPPORT_BRAKE_FRACTION
            self.hip_f_range = (.01, .085)
        self.metadata.update(hip_ia_stretch_threshold_fraction=self.hip_f_range[0],
                             hip_ia_full_stretch_fraction=self.hip_f_range[1])
        self.metadata['support_modulation'] = {
            'enabled': self.balanced,
            'Ia_hip_F_to_RG_F_min_gain': HIP_IA_SINGLE_SUPPORT_MIN_GAIN,
            'Ia_hip_F_brake_release_ankle_F_activation': HIP_IA_BRAKE_RELEASE_ACTIVATION,
            'In_support_F_to_RG_F_gain': 'Own minus opposite load over opposite_support_range_N, clipped to [0,1]',
            'CV_to_RG_E': CUT_RG_FLEXION_MODULATION,
            'CV_weights': 'Effective transmission including sensory gain; STDP disabled',
        }
        self.own_load_range_n = tuple(own_reference * fraction for fraction in self.FLEXOR_OWN_LOAD_FRACTIONS)
        self.high_load_range_n = (self.own_load_range_n[1], own_reference)
        self.opposite_support_range_n = tuple(self.opposite_reference_n * fraction
                                              for fraction in self.FLEXOR_OPPOSITE_SUPPORT_FRACTIONS)
        self.metadata['partial_support_inhibition'].update(
            single_support_fade_fractions=self.support_fade,
            fade_blend='Filtered load difference scaled over opposite_support_range_N',
            own_reference_N=self.partial_reference_n, opposite_reference_N=self.opposite_reference_n)
        self.metadata['flexor_load_inhibition'].update(
            nominal_paw_load_N=nominal_load_n, own_reference_N=own_reference,
            opposite_reference_N=self.opposite_reference_n,
            high_load_range_N=self.high_load_range_n, high_load_extra_nA=self.high_load_extra_nA,
            RG_F_max_gain=self.high_load_max_gain,
            single_support_brake_fraction=self.single_support_brake,
            max_nA=self.FLEXOR_LOAD_MAX_NA + self.high_load_extra_nA,
            own_load_range_N=self.own_load_range_n,
            opposite_support_range_N=self.opposite_support_range_n)

    @staticmethod
    def _clamp(gid):
        clamp = h.IClamp(pc.gid2cell(gid).soma(.5))
        clamp.dur = 1e9
        return clamp

    def _filtered_load(self, row, channel, decay):
        load = row[f'{channel}_contact_N']
        sensed = load + decay * (self.cut_load.get(channel, load) - load)
        self.cut_load[channel] = sensed
        return sensed

    def update(self, row, start_ms, _end_ms):
        currents = {}
        decay = (0. if self.last_sample_ms is None else
                 math.exp(-(start_ms - self.last_sample_ms) / self.CUT_FILTER_MS))
        self.last_sample_ms = start_ms
        loads = {side: self._filtered_load(row, side, decay) for side in SIDES}
        for side, opposite in zip(SIDES, reversed(SIDES)):
            row[f'{side}_CUT_filtered_load_N'] = loads[side]
            local_currents = []
            for n in range(1, self.cut_fields + 1):
                channel = f'{side}_CV{n}'
                sensed = self._filtered_load(row, channel, decay)
                row[f'{channel}_filtered_load_N'] = sensed
                # Preserve the old CUT response when the load is uniform over all fields.
                excess = max(0., self.cut_fields * sensed - CUT_THRESHOLD_N)
                current = (1 - BWS) * self.CUT_MAX_NA * excess / (self.CUT_HALF_SATURATION_N + excess)
                currents[f'{channel}_current_nA'] = current
                local_currents.append(current)
            row[f'{side}_CUT_current_nA'] = sum(local_currents) / self.cut_fields

            own_load = load_rate(loads[side], *self.own_load_range_n, 1.)
            support = load_rate(loads[opposite], *self.opposite_support_range_n, 1.)
            imbalance = load_rate(loads[side] - loads[opposite], *self.opposite_support_range_n, 1.)
            base = self.FLEXOR_OPPOSITE_BRAKE_FRACTION
            opposite_brake = (base + imbalance * (self.single_support_brake - base)) * (1. - support)
            brake = own_load + (1. - own_load) * opposite_brake
            extra = load_rate(loads[side], *self.high_load_range_n, self.high_load_extra_nA)
            currents[f'{side}_In_load_F_current_nA'] = self.FLEXOR_LOAD_MAX_NA * brake + extra
            currents[f'{side}_In_load_F_to_RG_F_gain'] = 1. + load_rate(
                loads[side], *self.high_load_range_n, self.high_load_max_gain - 1.)
            cfg = IB_RG_UNLOADED_MODULATION
            unloaded = 1. - load_rate(loads[side], 0., cfg['full_transmission_N'], 1.)
            flexion = load_rate(row[f'{side}_ankle_F_activation'], *cfg['ankle_F_activation_range'], 1.)
            currents[f'{side}_Ib_E_to_RG_E_gain'] = 1. - (1. - cfg['min_gain']) * unloaded * flexion
            currents[f'{side}_In_support_F_to_RG_F_gain'] = imbalance if self.balanced else 0.
            release = load_rate(row[f'{side}_ankle_F_activation'], *HIP_IA_BRAKE_RELEASE_ACTIVATION, 1.)
            single = imbalance * (1. - support) * (1. - release) if self.balanced else 0.
            currents[f'{side}_Ia_hip_F_to_RG_F_gain'] = 1. - (1. - HIP_IA_SINGLE_SUPPORT_MIN_GAIN) * single
            cut = CUT_RG_FLEXION_MODULATION
            light = 1. - load_rate(loads[side], *cut['load_range_N'], 1.)
            flex = load_rate(row[f'{side}_ankle_F_activation'], *cut['ankle_F_activation_range'], 1.)
            transfer = light * flex if self.balanced else 0.
            currents[f'{side}_CV_to_RG_E_gain'] = 1. - (1. - cut['min_gain']) * transfer
            own_fraction = loads[side] / self.partial_reference_n
            other_fraction = loads[opposite] / self.opposite_reference_n
            partial = self.partial_support_current(own_fraction, other_fraction)
            extended = self.partial_support_current(own_fraction, other_fraction, self.support_fade)
            currents[f'{side}_In_support_F_current_nA'] = partial + imbalance * (extended - partial)
            for phase in PHASE_GROUPS:
                group = f'{side}_ankle_{phase}'
                tension = row[f'{group}_force_N'] / self.peak_force_n[f'ankle_{phase}']
                row[f'{side}_Ib_{phase}_normalized_tension'] = tension
                load_above_threshold = max(0., tension - IB_THRESHOLD_FRACTION)
                currents[f'{side}_Ib_{phase}_current_nA'] = (
                    self.IB_MAX_NA * load_above_threshold /
                    (self.IB_HALF_SATURATION_FRACTION + load_above_threshold))
                stretch = row[f'{group}_fiber_stretch_fraction']
                rest_mm = row[f'{group}_fiber_length_mm'] / (1 + stretch)
                velocity = row[f'{group}_fiber_velocity_mm_s'] / rest_mm
                drive = (self.IA_REST_NA[phase] + self.IA_LENGTH_NA_PER_FRACTION * stretch
                         + self.IA_VELOCITY_NA_PER_FIBRE_LENGTH_S * velocity)
                currents[f'{side}_Ia_{phase}_current_nA'] = min(self.IA_MAX_NA, max(0., drive))
            group = f'{side}_hip_F'
            stretch = row[f'{group}_fiber_stretch_fraction']
            velocity = row[f'{group}_fiber_velocity_mm_s']
            stretch_drive = load_rate(stretch, *self.hip_f_range,
                                      self.IA_MAX_NA - self.HIP_IA_REST_NA)
            drive = (self.HIP_IA_REST_NA + stretch_drive
                     + self.HIP_IA_VELOCITY_NA_PER_MM_S * velocity)
            currents[f'{side}_Ia_hip_F_current_nA'] = min(self.IA_MAX_NA, max(0., drive))
            currents[f'{side}_Ia_hip_E_current_nA'] = self.hip_extensor_current(
                row[f'{side}_hip_E_fiber_stretch_fraction'], row[f'{side}_hip_E_fiber_velocity_mm_s'])
        row.update(currents)
        return currents

    def apply(self, currents):
        for name, projection in self.projections.items():
            gain = currents[name]
            if gain != self.last_gain.get(name):
                for nc, base in projection:
                    nc.weight[0] = base * gain
                self.last_gain[name] = gain
        for name, clamps in self.clamps.items():
            for clamp in clamps:
                clamp.amp = currents[name]
