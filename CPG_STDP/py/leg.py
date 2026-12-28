from constants import *
from utils_cpg import *


CUT_REFERENCE_WEIGHT = 0.0035 * 0.017 * 100  # CUT -> RG_E of plantar walking at speed 100


def injury_scales(injury=None, cut_residual=None):
    '''Weight factors of the extensor pathways after injury (all 1 for the intact network).
    Every input below fires RG_E / mns_E on its own when left at full strength: the Ib_aff_E
    and CUT pools fire in synchronous volleys, which drive RG_E even at 1% of their weight.'''
    injury = INJURY if injury is None else injury
    cut_residual = CUT_RESIDUAL if cut_residual is None else cut_residual
    w_cut = 0.0035 * k * speed
    return {
        "ib_rg": 1 - injury,  # Ib_aff_E -> RG_E
        "ib_mn": 1 - injury,  # Ib_aff_E -> mns_E: monosynaptic path that bypasses RG_E
        # CUT -> RG_E: after a complete injury the same weak synapse (cut_residual of the plantar
        # weight, near the RG_E firing threshold) in every mode; the modes then differ in how
        # many CUT volleys arrive (speed, BWS)
        "cut": 1 - injury + injury * cut_residual * CUT_REFERENCE_WEIGHT / w_cut,
    }


def cut_recovery_stdp(w_ib, w_cut, injury=None, hebb_fraction=None, ltd_ratio=None):
    '''STDP parameters of CUT -> RG_E after injury ({} for the intact network).
    w_cut is the CUT weight right after the injury; LTP steps are a fraction of it, so a
    few pairings cannot undo the injury at once.'''
    injury = INJURY if injury is None else injury
    hebb_fraction = STDP_RECOVERY_HEBB_FRACTION if hebb_fraction is None else hebb_fraction
    ltd_ratio = STDP_RECOVERY_LTD_RATIO if ltd_ratio is None else ltd_ratio
    if injury <= 0:
        return {}
    cut_wmax = STDP_RECOVERY_WMAX_FACTOR * injury * w_ib
    hebbwt = hebb_fraction * w_cut
    return dict(
        stdp_wmax=cut_wmax,
        stdp_hebbwt=hebbwt,
        # stdp.mod scales LTD by synweight**2/wmax: at w = wmax it equals ltd_ratio * the LTP step
        stdp_antiwt=-ltd_ratio * hebbwt / cut_wmax,
    )


class LEG:

    def __init__(self, speed, bs_fr, inh_p, step_number, n, leg_l=False):
        logging.info(f"Hello from rank {rank} of {nhost}")
        logging.info("NEURON version: " + h.nrnversion())
        self.name = "LEG left?=" + str(leg_l)
        self.leg_l = leg_l
        self.threshold = 10
        self.delay = 1
        self.nAff = 5 #15 #35 #5
        self.nInt = 5 #10 #21 #5
        self.nMn = 5 #10 #21 #5
        self.ncell = n
        self.affs = []
        self.ints = []
        self.motos = []
        self.muscles = []
        self.affgroups = []
        self.intgroups = []
        self.motogroups = []
        self.musclegroups = []
        self.gener_gids = []
        self.gener_Ibgids = []
        self.gener_Iagids = []
        self.gen_spike_vectors = []
        # self.n_gid = get_gid()

        self.RG_E = []  # Rhythm generators of extensors
        self.RG_F = []  # Rhythm generators of flexor
        self.CV = []
        self.netstims = []
        self.stims = []

        self.stdpmechs = []
        self.netcons = []
        self.stimnclist = []

        self.presyns = []
        self.postsyns = []

        self.weight_changes_vectors = []
        self.time_t_vectors = []

        self.C_0 = []
        self.V0v = []
        self.V3F = []
        self.V0d = []
        self.V2a = []

        self.dict_CV_pool = {} # CV pools
        self.dict_RG_E ={} # RG Extensor pools
        self.dict_RG_F = {} # RG Flexor pools
        self.dict_V3F ={} # V3F pools
        self.dict_CV_gener = {} # cutaneous generators

        '''cut and muscle feedback'''
        for layer in range(CV_number):
            '''Cutaneous pools'''
            self.dict_CV_pool[layer] = addpool(self, self.ncell, "CV" + str(layer + 1) + "_1", "aff")
            '''Rhythm generator pools'''
            self.dict_RG_E[layer] = addpool(self, self.ncell, "RG" + str(layer + 1) + "_E", "int")
            self.dict_RG_F[layer] = addpool(self, self.ncell, "RG" + str(layer + 1) + "_F", "int")
            self.dict_V3F[layer] = addpool(self, self.ncell, "V3" + str(layer + 1) + "_F", "int")
            self.RG_E.append(self.dict_RG_E[layer])
            self.RG_F.append(self.dict_RG_F[layer])
            self.CV.append(self.dict_CV_pool[layer])
            self.V3F.append(self.dict_V3F[layer])

        '''RG'''
        self.RG_E = sum(self.RG_E, [])
        self.InE = addpool(self, self.nInt, "InE", "int")
        self.RG_F = sum(self.RG_F, [])
        self.InF = addpool(self, self.nInt, "InF", "int")
        self.In1 = addpool(self, self.nInt, "In1", "int")
        self.V0v = addpool(self, self.nInt, "V0v", "int")
        self.V2a = addpool(self, self.nInt, "V2a", "int")
        self.V0d = addpool(self, self.nInt, "V0d", "int")

        self.CV = sum(self.CV, [])
        self.V3F = sum(self.V3F, [])

        '''sensory and muscle afferents and brainstem and V3F'''
        self.Ib_aff_E = addpool(self, self.nAff, "Ib_aff_E", "aff")
        self.Ib_aff_F = addpool(self, self.nAff, "Ib_aff_F", "aff")
        # self.BS_aff_E = addpool(self, self.nAff, "BS_aff_E", "aff")
        # self.BS_aff_F = addpool(self, self.nAff, "BS_aff_F", "aff")
        
        '''muscles'''
        self.muscle_E = addpool(self, self.nMn, "muscle_E", "muscle")
        self.muscle_F = addpool(self, self.nMn, "muscle_F", "muscle")

        '''moto neuron pools'''
        self.mns_E = addpool(self, self.nMn, "mns_E", "moto")
        self.mns_F = addpool(self, self.nMn, "mns_F", "moto")

        # '''reflex arc'''
        # Ia inhibitory interneurons: reciprocal inhibition of the antagonist motoneurons.
        # Their spindle input is added in add_ia_pathway().
        self.Ia_E = addpool(self, self.nInt, "Ia_E", "int")
        self.R_E = addpool(self, self.nInt, "R_E", "int")  # Renshaw cells
        self.Ia_F = addpool(self, self.nInt, "Ia_F", "int")
        self.R_F = addpool(self, self.nInt, "R_F", "int")  # Renshaw cells



        '''cutaneous inputs'''
        cfr = 90

        '''cutaneous inputs generators'''
        for layer in range(CV_number):
            self.dict_CV_gener[layer] = []
            if NEURAL_FEEDBACK:
                continue
            for i in range(step_number):
                step_leg = 10 + speed * layer + i * (2 * one_step_time) + 7 - layer * 12
                if leg_l:
                    step_leg += one_step_time
                self.dict_CV_gener[layer].append(
                    addgener(self, step_leg, cfr, cv=True, rate_scale=1 - BWS,
                             enabled=SCHEDULE_CUT))
                    ## int((one_step_time / CV_number) * 0.15), cv=True))
        #
        # '''Generators'''
        # '''TODO: need it?'''
        # for i in range(step_number):
        #     self.C_0.append(
        #         self.addgener(25 + speed * 6 + i * (speed * 6 + CV_0_len), cfr, int(CV_0_len / c_int), False))
        #

        # ''' BS '''
        # for E_bs_gid in self.E_bs_gids:
        #     self.genconnect(E_bs_gid, self.BS_aff_E, 3.5, 3)
        #
        # for F_bs_gid in self.F_bs_gids:
        #     self.genconnect(F_bs_gid, self.BS_aff_F, 3.5, 3)

        # connectcells(self, self.BS_aff_F, self.V3F, 1.5, 3)
        '''STDP synapse'''
        #connectcells(self, self.BS_aff_F, self.RG_F, 0.1, 3, stdptype=False)
        #connectcells(self, self.BS_aff_E, self.RG_E, 0.1, 3, stdptype=False)

        '''Ib inputs'''
        self.E_ib_gids, self.F_ib_gids = ([], []) if NEURAL_FEEDBACK else self.add_ib_geners(leg_l)

        for E_ib_gids in self.E_ib_gids:
            genconnect(self, E_ib_gids, self.Ib_aff_E, 0.01, 1, inhtype=False, N=20)

        for F_ib_gids in self.F_ib_gids:
            genconnect(self, F_ib_gids, self.Ib_aff_F, 0.01, 1, inhtype=False, N=30)

        # # '''muscle afferents generators'''
        # self.Ibgener_E = self.addIbgener(self.muscle_E, self.muscle_F, 10, weight=3)
        # self.Ibgener_F = self.addIbgener(self.muscle_F, self.muscle_E, one_step_time, weight=3)
        #
        # # # '''Create connectcells'''
        # self.genconnect(self.Ibgener_E, self.Ib_aff_E, 5.5, 1, False, 20)
        # self.genconnect(self.Ibgener_F, self.Ib_aff_F, 5.5, 1, False, 30)

        # connectcells(self, self.muscle_E, self.Ib_aff_E, 3.5, 1, 10, False)
        # connectcells(self, self.muscle_F, self.Ib_aff_F, 3.5, 1, 10, False)

        w_Ib =  0.3 #0.3 #1.3
        stdp_Ib = False
        stdp_CV = True

        # injury: the extensor pathways keep their synapses and delays (same as the intact
        # network), only the weights are scaled, see injury_scales()
        scales = injury_scales()
        ib_rg_scale = NEURAL_IB_RG_SCALE if NEURAL_FEEDBACK else 1.
        self.ib_rg_connections = self._scaled(ib_rg_scale * scales["ib_rg"], lambda: connectcells(
            self, self.Ib_aff_E, self.RG_E, weight=w_Ib, delay=3, stdptype=stdp_Ib))
        if not NEURAL_FEEDBACK:
            connectcells(self, self.Ib_aff_F, self.RG_F, weight=w_Ib, delay=3, stdptype=stdp_Ib)

        for layer in range(CV_number):
            for gen_gid in self.dict_CV_gener[layer]:
                genconnect(self, gen_gid, self.dict_CV_pool[layer], 0.15 * k * speed, 2, False, 20)

        '''cutaneous inputs'''
        # connect with the plantar weight (k = 0.017) so the random wiring does not depend on k
        # (connectcells seeds it with the weight), then scale to this mode and injury
        w_cut_plantar = 0.0035 * 0.017 * speed
        cut_factor = k / 0.017 * scales["cut"]
        if NEURAL_FEEDBACK:
            cut_factor *= NEURAL_CUT_RG_SCALE
        w_cut = w_cut_plantar * cut_factor
        cut_stdp = cut_recovery_stdp(w_Ib, w_cut) or dict(
            stdp_wmax=w_cut * STDP_MAX_WEIGHT_FACTOR, stdp_hebbwt=w_cut * STDP_HEBB_STEP_FRACTION)
        first_cut_stdp = len(self.stdpmechs)
        first_cut_connection = len(self.netcons)
        for layer in range(CV_number):
            self._scaled(cut_factor, lambda: connectcells(
                self, self.dict_CV_pool[layer], self.dict_RG_E[layer], w_cut_plantar, 3,
                stdptype=stdp_CV, **cut_stdp))
        if NEURAL_FEEDBACK:
            self.cut_rg_connections = self.netcons[first_cut_connection:]
            for synapse in self.stdpmechs[first_cut_stdp:]:
                synapse.STDPon = 0

        '''Ib2motor'''
        ib_mn_scale = NEURAL_IB_MN_SCALE if NEURAL_FEEDBACK else 1.
        self._scaled(ib_mn_scale * scales["ib_mn"], lambda: connectcells(self, self.Ib_aff_E, self.mns_E, 1.55, 2))
        if not NEURAL_FEEDBACK:
            connectcells(self, self.Ib_aff_F, self.mns_F, 1.55, 2)

        for layer in range(CV_number):
            '''Internal to RG topology'''
            self.connectinsidenucleus(self.dict_RG_F[layer])
            self.connectinsidenucleus(self.dict_RG_E[layer])
            '''RG2Motor'''
            connectcells(self, self.dict_RG_E[layer], self.mns_E, 2.75, 3)
            connectcells(self, self.dict_RG_F[layer], self.mns_F, 2.75, 3)
            connectcells(self, self.dict_RG_F[layer], self.V2a, 0.75, 3)
            connectcells(self, self.dict_RG_F[layer], self.V0d, 0.75, 3)
            connectcells(self, self.dict_RG_E[layer], self.InE, 2.75, 3)
            connectcells(self, self.dict_RG_F[layer], self.InF, 2.75, 3)
            connectcells(self, self.dict_RG_F[layer], self.dict_V3F[layer], 1.5, 3)

        '''motor2muscles'''
        connectcells(self, self.mns_E, self.muscle_E, 10, 2, inhtype=False, N=45, sect="muscle")
        connectcells(self, self.mns_F, self.muscle_F, 10, 2, inhtype=False, N=45, sect="muscle")

        '''Ib2RG, RG2Motor'''
        connectcells(self, self.InE, self.RG_F, 0.8, 1, inhtype=True)
        connectcells(self, self.InF, self.RG_E, 0.8, 1, inhtype=True)

        connectcells(self, self.InE, self.mns_F, 0.8, 1, inhtype=True)
        connectcells(self, self.InF, self.mns_E, 0.4, 1, inhtype=True)

        connectcells(self, self.InE, self.Ib_aff_F, 1.2, 1, inhtype=True)
        connectcells(self, self.InF, self.Ib_aff_E, 0.5, 1, inhtype=True)

        connectcells(self, self.In1, self.RG_F, 0.5, 1, inhtype=True)

        connectcells(self, self.mns_E, self.R_E, 0.015, 1, inhtype=False)
        connectcells(self, self.mns_F, self.R_F, 0.015, 1, inhtype=False)

        connectcells(self, self.R_E, self.mns_E, 0.015, 1, inhtype=True)
        connectcells(self, self.R_F, self.mns_F, 0.015, 1, inhtype=True)

        connectcells(self, self.R_E, self.Ia_E, 0.001, 1, inhtype=True)
        connectcells(self, self.R_F, self.Ia_F, 0.001, 1, inhtype=True)

        connectcells(self, self.Ia_E, self.mns_F, 0.08, 1, inhtype=True)
        connectcells(self, self.Ia_F, self.mns_E, 0.08, 1, inhtype=True)

        ''' Commisural projections '''
        #connectcells(self, self.RG_F, self.V2a, 0.75, 3)
        #connectcells(self, self.RG_F, self.V0d, 0.75, 3)
        connectcells(self, self.V2a, self.V0v, 1.2, 3)
        # add_ia_pathway() is deliberately NOT called here, see its docstring

    def add_proximal_muscles(self):
        self.treadmill_muscles = {'ankle_E': self.muscle_E, 'ankle_F': self.muscle_F}
        self.treadmill_patterns = {}
        for joint in ('hip', 'knee'):
            for phase, rg, antagonist in (('E', self.RG_E, self.InF), ('F', self.RG_F, self.InE)):
                group = f'{joint}_{phase}'
                pattern = addpool(self, self.nInt, f'PF_{group}', 'int')
                motors = addpool(self, self.nMn, f'mns_{group}', 'moto')
                muscles = addpool(self, self.nMn, f'muscle_{group}', 'muscle')
                self.treadmill_muscles[group] = muscles
                self.treadmill_patterns[group] = pattern
                connectcells(self, rg, pattern, 0.01, 1, pre_name=f'RG_{phase}', post_name=f'PF_{group}')
                connectcells(self, antagonist, pattern, 0.01, 1, inhtype=True,
                             pre_name=f'In_antagonist_{phase}', post_name=f'PF_{group}')
                if NEURAL_FEEDBACK and group == 'hip_E':
                    self._add_somatic_projection(self.InF, pattern, **HIP_EXTENSOR_INHIBITION)
                if NEURAL_FEEDBACK and group == 'knee_E':
                    self._add_somatic_projection(
                        self.InF, pattern, total_uS=KNEE_EXTENSOR_INHIBITION_US,
                        rise_ms=KNEE_EXTENSOR_INHIBITION_RISE_MS, decay_ms=KNEE_EXTENSOR_INHIBITION_DECAY_MS,
                        delay_ms=KNEE_EXTENSOR_INHIBITION_DELAY_MS, reversal_mV=KNEE_EXTENSOR_INHIBITION_REVERSAL_MV)
                connectcells(self, pattern, motors, 2.75, 3,
                             pre_name=f'PF_{group}', post_name=f'mns_{group}')
                connectcells(self, motors, muscles, 10, 2, N=45, sect='muscle',
                             pre_name=f'mns_{group}', post_name=f'muscle_{group}')

    def _add_somatic_projection(self, sources, targets, *, total_uS, rise_ms, decay_ms,
                                delay_ms, reversal_mV):
        first = len(self.netcons)
        weight = total_uS / len(sources)
        for gid in targets:
            if not pc.gid_exists(gid):
                continue
            synapse = h.Exp2Syn(pc.gid2cell(gid).soma(.5))
            synapse.e = reversal_mV
            synapse.tau1 = rise_ms
            synapse.tau2 = decay_ms
            self.stims.append(synapse)
            for source in sources:
                connection = pc.gid_connect(source, synapse)
                connection.weight[0] = weight
                connection.delay = delay_ms
                self.netcons.append(connection)
        return self.netcons[first:]

    def add_flexor_load_inhibition(self):
        self.In_load_F = addpool(self, self.nInt, 'In_load_F', 'int')
        self.load_rg_connections = self._add_somatic_projection(
            self.In_load_F, self.RG_F, **FLEXOR_LOAD_INHIBITION)
        targets = self.InF + self.treadmill_patterns['knee_F']
        self._add_somatic_projection(self.In_load_F, targets, **FLEXOR_LOAD_INHIBITION)

    def add_partial_support_inhibition(self):
        # Also resist initiation from Ia_hip_F while this paw carries the load alone.
        self.In_support_F = addpool(self, self.nInt, 'In_support_F', 'int')
        targets = self.InF + self.treadmill_patterns['knee_F']
        self._add_somatic_projection(self.In_support_F, targets, **PARTIAL_SUPPORT_INHIBITION)
        self.support_rg_connections = self._add_somatic_projection(
            self.In_support_F, self.RG_F, **SUPPORT_RG_F_INHIBITION)

    def add_hip_extensor_feedback(self):
        self.Ia_hip_E = addpool(self, self.nAff, 'Ia_hip_E', 'aff')
        self.In_hip_E = addpool(self, self.nInt, 'In_hip_E', 'int')
        self._scaled(IA_WEIGHT_SCALE * HIP_IA_SCALE, lambda: connectcells(
            self, self.Ia_hip_E, self.In_hip_E, HIP_E_IA_INTERNEURON_WEIGHT, 2,
            pre_name='Ia_hip_E', post_name='In_hip_E', N=12))
        self._add_somatic_projection(self.In_hip_E, self.RG_F, **HIP_E_FLEXOR_INHIBITION)

    def add_neural_locomotor_inputs(self):
        self._add_somatic_projection(self.InE, self.RG_F, **SLOW_INE_RG_F_INHIBITION)
        self._add_somatic_projection(self.InF, self.RG_E, **SLOW_INF_RG_E_INHIBITION)
        for layer in self.dict_RG_F.values():
            self._add_somatic_projection(layer, layer, **SLOW_RG_F_EXCITATION)
        self.Ia_hip_F = addpool(self, self.nAff, 'Ia_hip_F', 'aff')
        for target_name, target in (('RG_F', self.RG_F), ('InF', self.InF)):
            connections = self._scaled(IA_WEIGHT_SCALE * HIP_IA_SCALE, lambda: connectcells(
                self, self.Ia_hip_F, target, HIP_IA_RG_WEIGHT, 2,
                pre_name='Ia_hip_F', post_name=target_name, N=12))
            if target_name == 'RG_F':
                self.hip_ia_rg_connections = connections
        self._scaled(IA_WEIGHT_SCALE * HIP_IA_SCALE, lambda: connectcells(
            self, self.Ia_hip_F, self.treadmill_patterns['knee_F'], HIP_IA_KNEE_PF_WEIGHT, 2,
            pre_name='Ia_hip_F', post_name='PF_knee_F', N=8))

        for pool, conductance, tonic_nA in ((self.RG_E, 0., NEURAL_TONIC_NA),
                                           (self.RG_F, FLEXOR_NAP_GBAR, NEURAL_TONIC_NA * FLEXOR_TONIC_RATIO)):
            for gid in pool:
                if pc.gid_exists(gid):
                    soma = pc.gid2cell(gid).soma
                    if conductance:
                        soma.insert('nap')
                        soma.gbar_nap = conductance
                    if tonic_nA:
                        drive = h.IClamp(soma(.5))
                        drive.dur = 1e9
                        drive.amp = tonic_nA
                        self.stims.append(drive)

    def addIbgener(self, mn: list, mn2: list, start, weight=1.0):
        '''
        Creates self.Ib generators and returns generator gid
        Parameters
        ----------
        mn: list
            motor neurons of agonist muscle that contract spindle
        mn2: list
            motor neurons of antagonist muscle that extend spindle
        start: int
            generator start up
        weight: float
            weight of the connection
        Returns
        -------
        gid: int
            generators gid
        '''
        pair_count = min(len(mn), len(mn2))
        if pair_count == 0:
            raise ValueError("IbGenerator requires non-empty agonist and antagonist muscle pools")

        # the seed string keeps its old "Ia" spelling: it picks the muscle-fibre pair, so changing
        # it would change the network
        rng = random.Random(f"{self.name}:Ia:{start}")
        pair_index = rng.randrange(pair_count)
        muscle_gid = mn[pair_index]
        antagonist_gid = mn2[pair_index]
        owner_rank = pair_index % nhost
        gid = get_gid()

        if rank == owner_rank:
            if not pc.gid_exists(muscle_gid) or not pc.gid_exists(antagonist_gid):
                raise RuntimeError(
                    f"IbGenerator gid={gid}: paired muscles {muscle_gid}/{antagonist_gid} "
                    f"are not both local on expected rank {owner_rank}"
                )

            muscle_cell = pc.gid2cell(muscle_gid)
            antagonist_cell = pc.gid2cell(antagonist_gid)
            if not hasattr(muscle_cell, "muscle_unit") or not hasattr(antagonist_cell, "muscle_unit"):
                raise TypeError(
                    f"IbGenerator gid={gid}: selected GIDs are not muscle cells"
                )

            interval = int(1000 / bs_fr)
            number = int(one_step_time / interval) - 2
            stim = h.IbGenerator()
            stim.start = start if SCHEDULE_IB else -1
            stim.interval = interval
            stim.number = number if SCHEDULE_IB else 0
            try:
                stim.dur = interval * (number - 1)
                stim.vmin = IB_MIN_RATE_HZ
            except LookupError as err:
                raise RuntimeError(
                    "IbGenerator has no 'dur'/'vmin' parameters: recompile the "
                    "mechanisms (nrnivmodl mod_files) after updating ibgen.mod"
                ) from err

            h.setpointer(
                muscle_cell.muscle_unit(0.5)._ref_F_fHill, "fhill", stim
            )
            h.setpointer(
                antagonist_cell.muscle_unit(0.5)._ref_F_fHill, "fhill2", stim
            )

            pc.set_gid2node(gid, owner_rank)
            ncstim = h.NetCon(stim, None)
            ncstim.weight[0] = weight
            spike_times = h.Vector()
            ncstim.record(spike_times)
            pc.cell(gid, ncstim)

            self.stims.append(stim)
            self.netcons.append(ncstim)
            self.gen_spike_vectors.append((gid, spike_times))
            logging.info(
                "IbGenerator created: gid=%s rank=%s pair_index=%s muscles=%s/%s",
                gid, owner_rank, pair_index, muscle_gid, antagonist_gid,
            )
        else:
            pc.set_gid2node(gid, owner_rank)

        self.gener_Ibgids.append(gid)
        return gid

    def add_ia_pathway(self, defer_spindles=False):
        if hasattr(self, "Ia_aff_E"):
            raise RuntimeError("Ia/Ib feedback has already been added to this leg")
        logging.info("add_ia_pathway: %s | Ia=%s Ib inhibition=%s",
                     self.name, IA_WEIGHT_SCALE, IB_INHIB_WEIGHT_SCALE)

        '''Ia afferents (muscle spindles) and Ib inhibitory interneurons'''
        self.Ia_aff_E = addpool(self, self.nAff, "Ia_aff_E", "aff")
        self.Ia_aff_F = addpool(self, self.nAff, "Ia_aff_F", "aff")
        self.Ib_E = addpool(self, self.nInt, "Ib_E", "int")
        self.Ib_F = addpool(self, self.nInt, "Ib_F", "int")

        self._first_ia_gids = {label: get_gid() for label in "EF"}
        self.ia_spindle_map = []
        if not defer_spindles:
            self.connect_ia_spindles()

        scale = IA_WEIGHT_SCALE
        '''Ia2motor: monosynaptic stretch reflex onto the homonymous motoneurons'''
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_E, self.mns_E, IA_MN_WEIGHT, 2))
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_F, self.mns_F, IA_MN_WEIGHT, 2))

        '''Ia2Ia-interneuron: reciprocal inhibition of the antagonist'''
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_E, self.Ia_E, IA_INTERNEURON_WEIGHT, 1))
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_F, self.Ia_F, IA_INTERNEURON_WEIGHT, 1))

        self._scaled(scale, lambda: connectcells(self, self.RG_E, self.Ia_E, IA_PATTERN_WEIGHT, 1))
        self._scaled(scale, lambda: connectcells(self, self.RG_F, self.Ia_F, IA_PATTERN_WEIGHT, 1))
        self._scaled(scale, lambda: connectcells(self, self.Ia_E, self.Ia_F,
                                               IA_RECIPROCAL_WEIGHT, 1, inhtype=True))
        self._scaled(scale, lambda: connectcells(self, self.Ia_F, self.Ia_E,
                                               IA_RECIPROCAL_WEIGHT, 1, inhtype=True))

        '''Ia2RG'''
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_E, self.RG_E, IA_RG_WEIGHT, 3))
        self._scaled(scale, lambda: connectcells(self, self.Ia_aff_F, self.RG_F, IA_RG_WEIGHT, 3))

        '''Ib2Ib-interneuron -> autogenic inhibition of its own motoneurons'''
        scale = IB_INHIB_WEIGHT_SCALE
        self._scaled(scale, lambda: connectcells(self, self.Ib_aff_E, self.Ib_E, 0.08, 1))
        self._scaled(scale, lambda: connectcells(self, self.Ib_aff_F, self.Ib_F, 0.08, 1))
        self._scaled(scale, lambda: connectcells(self, self.Ib_E, self.mns_E, 0.08, 1, inhtype=True))
        self._scaled(scale, lambda: connectcells(self, self.Ib_F, self.mns_F, 0.08, 1, inhtype=True))

    def connect_ia_spindles(self):
        if self.ia_spindle_map:
            raise RuntimeError("Ia spindle inputs have already been connected")
        for label, muscles, afferents, contacts in (
                ("E", self.muscle_E, self.Ia_aff_E, 20),
                ("F", self.muscle_F, self.Ia_aff_F, 30)):
            if not muscles or not afferents:
                raise ValueError("Ia spindles require non-empty muscle and afferent pools")
            rng = random.Random(f"{RANDOM_SEED}:{self.name}:Ia_phase:{label}")
            phases = list(range(len(afferents)))
            rng.shuffle(phases)
            offset = rng.random()
            baseline_period = 1000 / IA_BASE_RATE_HZ
            for index, (afferent_gid, phase) in enumerate(zip(afferents, phases)):
                fiber_index = index % len(muscles)
                muscle_gid = muscles[fiber_index]
                gid = self._first_ia_gids[label] if index == 0 else get_gid()
                start = 5 + baseline_period * (phase + offset) / len(afferents)
                self._add_ia_generator(gid, muscle_gid, fiber_index % nhost, start)
                genconnect(self, gid, [afferent_gid], 0.01, 1, N=contacts,
                           gen_name=f"Ia_spindle_{label}", target_name=f"Ia_aff_{label}")
                self.ia_spindle_map.append({'pool': label, 'generator_gid': gid,
                                            'afferent_gid': afferent_gid, 'muscle_gid': muscle_gid,
                                            'start_ms': start})

    def _add_ia_generator(self, gid, muscle_gid, owner_rank, start):
        pc.set_gid2node(gid, owner_rank)
        if rank == owner_rank:
            if not pc.gid_exists(muscle_gid):
                raise RuntimeError(
                    f"IaGenerator gid={gid}: muscle {muscle_gid} is not local on rank {owner_rank}"
                )
            muscle_cell = pc.gid2cell(muscle_gid)
            if not hasattr(muscle_cell, "muscle_unit"):
                raise TypeError(f"IaGenerator gid={gid}: gid {muscle_gid} is not a muscle cell")

            stim = h.IaGenerator()
            stim.start = start
            stim.rate0 = IA_BASE_RATE_HZ
            stim.k_len = IA_LENGTH_GAIN_HZ_PER_MM
            stim.k_vel = IA_VELOCITY_GAIN_HZ_PER_MM_S
            stim.update_ms = IA_UPDATE_MS
            seg = muscle_cell.muscle_unit(0.5)
            stim.xm_rest = seg.fiber_length0_fHill
            h.setpointer(seg._ref_fiber_length_fHill, "xm", stim)

            ncstim = h.NetCon(stim, None)
            spike_times = h.Vector()
            ncstim.record(spike_times)
            pc.cell(gid, ncstim)

            self.stims.append(stim)
            self.netcons.append(ncstim)
            self.gen_spike_vectors.append((gid, spike_times))
        self.gener_Iagids.append(gid)

    def _scaled(self, factor, connect):
        '''Run connect() and scale the weights of the NetCons it created.'''
        n_before = len(self.netcons)
        connect()
        connections = self.netcons[n_before:]
        for nc in connections:
            nc.weight[0] *= factor
        return connections

    def connectinsidenucleus(self, nucleus, weight=None):
        w = weight if weight is not None else 0.25
        connectcells(self, nucleus, nucleus, pre_name="", post_name="", weight=w, delay=0.5)

    def add_ib_geners(self, leg_l):
        E_ib_gids = []
        F_ib_gids = []
        for step in range(step_number):
            # E_ib_gids.append(self.addIbgener(self.muscle_E, self.muscle_F, 10, weight=5))
            # F_ib_gids.append(self.addIbgener(self.muscle_F, self.muscle_E, one_step_time, weight=8))
            start_time_e = 15 + one_step_time * 2 * step
            start_time_f = 15 + one_step_time * (1 + 2 * step)
            if leg_l:
                start_time_e, start_time_f = start_time_f, start_time_e
            E_ib_gids.append(self.addIbgener(self.muscle_E, self.muscle_F, start_time_e, weight=0.1))
            F_ib_gids.append(
                self.addIbgener(self.muscle_F, self.muscle_E, start_time_f, weight=0.1))
        return E_ib_gids, F_ib_gids
