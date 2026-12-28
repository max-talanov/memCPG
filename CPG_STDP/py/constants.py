import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'disable')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from neuron import h
import numpy as np
import h5py as hdf5
import logging
import random
import re
from joint_mechanics import JointParameters

logging.basicConfig(filename='logs_new_new_2.log',
                    filemode='w',
                    format='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.DEBUG)
logging.info("let's get it started")

# --- ОТДЕЛЬНЫЕ ЛОГГЕРЫ ДЛЯ addgener и genconnect ---

formatter = logging.Formatter(
    fmt='%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s',
    datefmt='%H:%M:%S'
)

# addgener log
logger_addgener = logging.getLogger("addgener")
logger_addgener.setLevel(logging.DEBUG)

handler_add = logging.FileHandler("addgener.log", mode="w")
handler_add.setFormatter(formatter)
logger_addgener.addHandler(handler_add)

# genconnect log
logger_genconnect = logging.getLogger("genconnect")
logger_genconnect.setLevel(logging.DEBUG)

handler_conn = logging.FileHandler("genconnect.log", mode="w")
handler_conn.setFormatter(formatter)
logger_genconnect.addHandler(handler_conn)

h.load_file("stdgui.hoc")
h.load_file('nrngui.hoc')
h.load_file('stdrun.hoc')

# paralleling NEURON stuff
def check_mpi_status():
    # nrniv -mpi initializes MPI before Python is entered. Do not replace the
    # real ranks with 0/1 when an optional version-specific diagnostic is absent.
    pc = h.ParallelContext()
    rank = int(pc.id())
    nhost = int(pc.nhost())
    print(f'MPI Status: rank {rank} of {nhost}')
    return pc, rank, nhost

# Initialize MPI properly
pc, rank, nhost = check_mpi_status()
file_name = 'res_alina_50_stdp'
RANDOM_SEED = 1729

N = 5
speed = 100
bs_fr = 100  # 40 # frequency of brainstem inputs
versions = 1
CV_number = 6
k = 0.017  # CV weights multiplier to take into account air and toe stepping
CV_0_len = 12  # 125 # Duration of the CV generator with no sensory inputs
extra_layers = 0  # 1 + layers

step_number = int(os.environ.get('CPG_STEP_NUMBER', 6))
if step_number < 1:
    raise ValueError('CPG_STEP_NUMBER must be positive')

one_step_time = int((6 * speed + CV_0_len) / (int(1000 / bs_fr))) * (int(1000 / bs_fr))
time_sim = (one_step_time * step_number + 30)*2

IB_MIN_RATE_HZ = 40  # Ib generator never drops below its baseline rate inside its phase
STDP_MAX_WEIGHT_FACTOR = 2.0  # prevent CV->RG_E weights from dominating the rhythm
STDP_HEBB_STEP_FRACTION = 0.01  # at most 1% of the initial weight per LTP event

'''Locomotion mode / injury, set per run from the environment (defaults = intact network):
   CPG_SPEED=125|100|50  CPG_K=0.017|0.01  CPG_BWS=0..0.9  CPG_INJURY=0..1  CPG_OUT=<results dir>'''
speed = int(os.environ.get("CPG_SPEED", speed))
# CUT strength per stepping mode, as in rat_cpg_stdp.py: plantar 0.017, TOE 0.01, QUAD 0.003, AIR 0.001
k = float(os.environ.get("CPG_K", k))
BWS = float(os.environ.get("CPG_BWS", 0.0))  # body weight support: scales the CUT afferent rate by (1 - BWS)
# injury of the extensor side, see leg.injury_scales(): fraction of the Ib_aff_E drive (to RG_E and
# directly to mns_E) removed at t=0; at INJURY = 1 CUT -> RG_E is CUT_RESIDUAL of the plantar weight
INJURY = float(os.environ.get("CPG_INJURY", 0.0))
CUT_RESIDUAL = float(os.environ.get("CPG_CUT_RESIDUAL", 0.015))  # calibrate_injury.py: visible in all modes
if not 0.0 <= BWS < 1.0:
    raise ValueError(f"CPG_BWS must be in [0, 1), got {BWS}")
if not 0.0 <= INJURY <= 1.0:
    raise ValueError(f"CPG_INJURY must be in [0, 1], got {INJURY}")
one_step_time = int((6 * speed + CV_0_len) / (int(1000 / bs_fr))) * (int(1000 / bs_fr))
time_sim = (one_step_time * step_number + 30)*2
MECHANICS = os.environ.get('CPG_MECHANICS', 'treadmill')
if MECHANICS not in ('legacy', 'treadmill'):
    raise ValueError('CPG_MECHANICS must be legacy or treadmill')
TREADMILL_ENABLED = MECHANICS == 'treadmill'
CPG_TREADMILL_XML = Path(os.environ.get(
    'CPG_TREADMILL_XML', Path(__file__).with_name('dual_rat_hindlimb.xml')
)).expanduser().resolve()
STEP_INPUTS = os.environ.get('CPG_STEP_INPUTS', 'neural' if TREADMILL_ENABLED else 'scheduled')
STEP_INPUT_MODES = ('scheduled', 'cut-only', 'ib-only', 'none', 'feedback', 'feedback-cut', 'feedback-ib', 'neural')
if STEP_INPUTS not in STEP_INPUT_MODES:
    raise ValueError(f'CPG_STEP_INPUTS must be one of: {", ".join(STEP_INPUT_MODES)}')
NEURAL_FEEDBACK = STEP_INPUTS == 'neural'
TREADMILL_LEADING_SIDE = os.environ.get('CPG_LEADING_SIDE', 'L' if NEURAL_FEEDBACK else 'none')
if TREADMILL_LEADING_SIDE not in {'L', 'R', 'none'}:
    raise ValueError('CPG_LEADING_SIDE must be L, R or none')
NEURAL_CUT_RG_SCALE = .025
NEURAL_IB_RG_SCALE = .003
IB_RG_UNLOADED_MODULATION = {
    'full_transmission_N': .10, 'ankle_F_activation_range': (.30, .75),
    'min_gain': .40,
}
HIGH_LOAD_RG_F_MAX_GAIN = 2.5
HIP_IA_SINGLE_SUPPORT_MIN_GAIN = .40
HIP_IA_BRAKE_RELEASE_ACTIVATION = (.15, .65)
CUT_RG_FLEXION_MODULATION = {
    'min_gain': .50, 'load_range_N': (.18, .30), 'ankle_F_activation_range': (.50, .80),
}
NEURAL_IB_MN_SCALE = .02
NEURAL_RG_INHIB_WEIGHT = .035
NEURAL_INF_RG_E_WEIGHT = .0385
HIP_EXTENSOR_INHIBITION = {
    'total_uS': .012, 'rise_ms': 1., 'decay_ms': 12.,
    'delay_ms': 1., 'reversal_mV': -80.,
}
SLOW_INE_RG_F_INHIBITION = {
    'total_uS': .009, 'rise_ms': 1., 'decay_ms': 10.,
    'delay_ms': 1., 'reversal_mV': -75.,
}
SLOW_INF_RG_E_INHIBITION = {
    'total_uS': .009, 'rise_ms': 1., 'decay_ms': 16.,
    'delay_ms': 1., 'reversal_mV': -75.,
}
SLOW_RG_F_EXCITATION = {
    'total_uS': .00035, 'rise_ms': 2., 'decay_ms': 20.,
    'delay_ms': 1., 'reversal_mV': 0.,
}
KNEE_EXTENSOR_INHIBITION_US = .09  # summed slow InF -> PF_knee_E conductance per target
KNEE_EXTENSOR_INHIBITION_RISE_MS = 1.
KNEE_EXTENSOR_INHIBITION_DECAY_MS = 12.
KNEE_EXTENSOR_INHIBITION_DELAY_MS = 1.
KNEE_EXTENSOR_INHIBITION_REVERSAL_MV = -80.
FLEXOR_LOAD_INHIBITION = {
    'total_uS': .02, 'rise_ms': .8, 'decay_ms': 6.,
    'delay_ms': 1., 'reversal_mV': -75.,
}
PARTIAL_SUPPORT_INHIBITION = {
    'total_uS': .02, 'rise_ms': .8, 'decay_ms': 8.,
    'delay_ms': 1., 'reversal_mV': -75.,
}
# Weaker than the existing inhibition of InF and PF_knee_F.
SUPPORT_RG_F_INHIBITION = dict(PARTIAL_SUPPORT_INHIBITION, total_uS=.012)
LIVE_CUT = STEP_INPUTS in {'feedback', 'feedback-cut', 'neural'}
LIVE_IB = STEP_INPUTS in {'feedback', 'feedback-ib', 'neural'}
if (LIVE_CUT or LIVE_IB) and not TREADMILL_ENABLED:
    raise ValueError('Live CUT and Ib need CPG_MECHANICS=treadmill')
SCHEDULE_CUT = STEP_INPUTS in {'scheduled', 'cut-only'}
SCHEDULE_IB = STEP_INPUTS in {'scheduled', 'ib-only'}
if "CPG_OUT" in os.environ:
    file_name = os.environ["CPG_OUT"]
elif (speed, k, BWS, INJURY) != (100, 0.017, 0.0, 0.0):
    file_name = f"res_sp{speed}_k{k:g}_bws{BWS:g}_inj{INJURY:g}"
if STEP_INPUTS != 'scheduled' and 'CPG_OUT' not in os.environ:
    file_name += f'_step_inputs_{STEP_INPUTS}'

# One independent mechanical joint per leg. Set CPG_JOINT=0 for a fixed-path
# control run (the updated muscle/tendon model is still used).
if os.environ.get('CPG_JOINT', '1') not in ('0', '1'):
    raise ValueError('CPG_JOINT must be 0 or 1')
JOINT_ENABLED = not TREADMILL_ENABLED and os.environ.get('CPG_JOINT', '1') == '1'
JOINT_EXCHANGE_MS = float(os.environ.get('CPG_JOINT_DT_MS', '0.1'))
if not np.isfinite(JOINT_EXCHANGE_MS) or JOINT_EXCHANGE_MS <= 0:
    raise ValueError('CPG_JOINT_DT_MS must be finite and positive')
# Physical joint parameters are edited in joint_mechanics.JointParameters.
JOINT_PARAMETERS = JointParameters()
if JOINT_ENABLED and 'CPG_OUT' not in os.environ:
    file_name += '_joint'
if TREADMILL_ENABLED and 'CPG_OUT' not in os.environ:
    file_name += '_treadmill'
if 'CPG_TSTOP_MS' in os.environ:
    time_sim = float(os.environ['CPG_TSTOP_MS'])
    if not np.isfinite(time_sim) or time_sim <= 0:
        raise ValueError('CPG_TSTOP_MS must be finite and positive')

'''Ia and Ib gains are independent. Ia is tonic, so its excitatory weights
must be smaller than the weights used for phase-limited Ib bursts.
These initial gains require validation in the full coupled network.'''
IA_WEIGHT_SCALE = float(os.environ.get("CPG_IA_SCALE", 1.0))
IB_INHIB_WEIGHT_SCALE = float(os.environ.get("CPG_IB_INHIB_SCALE", 1.0))
for gain_name, gain in (("CPG_IA_SCALE", IA_WEIGHT_SCALE),
                        ("CPG_IB_INHIB_SCALE", IB_INHIB_WEIGHT_SCALE)):
    if not np.isfinite(gain) or gain < 0:
        raise ValueError(f"{gain_name} must be finite and non-negative")
IA_BASE_RATE_HZ = 50.0  # tonic Ia rate at resting length and zero stretch velocity
IA_LENGTH_GAIN_HZ_PER_MM = 25.0
IA_VELOCITY_GAIN_HZ_PER_MM_S = 8.0
IA_UPDATE_MS = 1.0
IA_MN_WEIGHT = 0.0003
IA_RG_WEIGHT = 0.0003
IA_INTERNEURON_WEIGHT = 0.0005
IA_PATTERN_WEIGHT = 0.003
IA_RECIPROCAL_WEIGHT = 0.002

NEURAL_TONIC_NA = float(os.environ.get('CPG_TONIC_NA', '.23'))
HIP_IA_SCALE = float(os.environ.get('CPG_HIP_IA_SCALE', '1'))
for name, value in (('CPG_TONIC_NA', NEURAL_TONIC_NA), ('CPG_HIP_IA_SCALE', HIP_IA_SCALE)):
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and non-negative')
HIP_IA_RG_WEIGHT = .006
HIP_IA_KNEE_PF_WEIGHT = .004
HIP_E_IA_STRETCH_RANGE = (.06, .09)
HIP_E_IA_INTERNEURON_WEIGHT = .006
HIP_E_FLEXOR_INHIBITION = {
    'total_uS': .03, 'rise_ms': .8, 'decay_ms': 10.,
    'delay_ms': 1., 'reversal_mV': -75.,
}
FLEXOR_NAP_GBAR = .003
FLEXOR_TONIC_RATIO = .70

STDP_RECOVERY_WMAX_FACTOR = 1.0  # wmax = factor * INJURY * w_Ib
STDP_RECOVERY_HEBB_FRACTION = 0.02  # LTP step, fraction of the post-injury CUT weight per event
STDP_RECOVERY_LTD_RATIO = 1.0  # LTD step at w = wmax relative to the LTP step

k_nrns = 0
k_name = 1

global_gid = 0
