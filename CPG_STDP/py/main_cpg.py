#!/usr/bin/env python3
import sys
import os
import time
import gc
from dataclasses import replace
from functools import partial
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile

# Fix for macOS having PYTHONPATH pointing to system NEURON
if "darwin" in sys.platform:
    sys.path = [p for p in sys.path if "/Applications/NEURON/lib/python" not in p]
    # Also unset PYTHONPATH for subprocesses
    if "PYTHONPATH" in os.environ:
        del os.environ["PYTHONPATH"]

from constants import *
from utils_cpg import *
from leg import *
from recorg_cpg import *
from bs_command import WALK, apply_bs_mode_to_cpg
from joint_mechanics import LegJoint, run_coupled


def prun(speed, step_number, joints=(), treadmill=None):
    print(f"🚀 [rank {rank}] Starting simulation: speed={speed}, steps={step_number}")
    logging.info(f"prun start: speed={speed}, steps={step_number}, time_sim={time_sim}")

    try:
        print(f"   Setting timeout...")
        pc.timeout(0)

        h.tstop = time_sim
        sim_t0 = time.perf_counter()

        print(f"   Setting tstop={time_sim}")

        import platform
        is_macos = platform.system() == "Darwin"

        h.dt = 0.025
        h.cvode_active(0)
        if is_macos:
            pc.set_maxstep(1)
        else:
            pc.set_maxstep(10)

        print(f"   Initializing with h.finitialize(-65)...")
        h.finitialize(-65)
        print(f"   ✅ finitialize completed")

        print(f"   Starting main simulation...")
        if treadmill is not None:
            treadmill.run(use_psolve=not is_macos or nhost > 1)
        elif joints:
            run_coupled(h, pc, joints, time_sim, JOINT_EXCHANGE_MS,
                        use_psolve=not is_macos or nhost > 1)
        elif platform.system() == "Darwin" and nhost == 1:
            # Альтернативный подход для macOS
            while h.t < time_sim:
                h.fadvance()
                if int(h.t) % 500 == 0:  # Логирование каждые 500ms
                    print(f"   Progress: {h.t:.1f}/{time_sim} ms")
        else:
            pc.psolve(time_sim)

        sim_elapsed = time.perf_counter() - sim_t0
        logging.info(f"Simulation completed successfully in {sim_elapsed:.3f} s")
        return sim_elapsed

    except Exception as sim_error:
        print(f"❌ Simulation error: {sim_error}")
        logging.error(f"Simulation error: {sim_error}")
        raise sim_error

STDP_DIR_LEFT = f'./{file_name}/stdp_1'
STDP_DIR_RIGHT = f'./{file_name}/stdp_2'


def save_stdp_weights(leg, stdp_dir, version, archive):
    stdp_count = 0
    local_weights = []
    for src_gid, post_gid, weight_vec in leg.weight_changes_vectors:
        try:
            src_obj = pc.gid2cell(src_gid) if pc.gid_exists(src_gid) else None
            post_obj = pc.gid2cell(post_gid) if pc.gid_exists(post_gid) else None

            src_type = type(src_obj).__name__ if src_obj is not None else "None"
            post_type = type(post_obj).__name__ if post_obj is not None else "None"

            safe_name = safe_filename(f'{src_type}_{src_gid}_to_{post_type}_{post_gid}.hdf5')
            fname = f'{stdp_dir}/{safe_name}'
            weights = np.array(weight_vec)
            local_weights.append((src_gid, post_gid, weights))

            with hdf5.File(fname, 'w') as file:
                file.create_dataset(f'#0_step_{version}', data=weights, compression="gzip")
            stdp_count += 1

        except Exception as e:
            print(f"      ⚠️ Error saving STDP weight {src_gid} → {post_gid}: {e}")

    logging.info(f"      ✅ [rank {rank}] Saved {stdp_count} STDP weight change files to {stdp_dir}")
    gathered = pc.py_gather(local_weights, 0)
    if archive is not None:
        group = archive.create_group(f'stdp/{Path(stdp_dir).name}')
        group.attrs['sample_interval_ms'] = 10.
        for source_rank, weights_on_rank in enumerate(gathered):
            for index, (src_gid, post_gid, weights) in enumerate(weights_on_rank):
                trace = group.create_dataset(f'rank{source_rank}_{index}', data=weights, compression='gzip')
                trace.attrs['src_gid'] = src_gid
                trace.attrs['post_gid'] = post_gid


def finish():
    ''' proper exit '''
    pc.runworker()
    pc.done()
    # print("hi after finish")
    h.quit()

if __name__ == '__main__':
    '''
    cpg_ex: cpg
        topology of central pattern generation + reflex arc
    '''
    print(f"🎬 [rank {rank}] MAIN EXECUTION START")
    print(f"   Rank {rank} of {nhost} processes")
    print(f"   Parameters: N={N}, speed={speed}, bs_fr={bs_fr}, versions={versions}")
    print(f"   Step number: {step_number}, one_step_time: {one_step_time}")
    print(f"   Total simulation time: {time_sim} ms")
    logging.info("=== MAIN EXECUTION START ===")
    logging.info(f"Rank {rank}/{nhost}, N={N}, Step number: {step_number}, speed={speed}, versions={versions}")
    logging.info(f"Mode: speed={speed}, k={k}, BWS={BWS}, INJURY={INJURY}, CUT_RESIDUAL={CUT_RESIDUAL}, output={file_name}")
    print(f"   Mode: speed={speed}, k={k}, BWS={BWS}, INJURY={INJURY}, CUT_RESIDUAL={CUT_RESIDUAL}, output={file_name}")

    archive = None
    archive_path = Path(file_name, 'memcpg_all_parameters.h5')
    if rank == 0:
        for directory in (file_name, STDP_DIR_LEFT, STDP_DIR_RIGHT):
            os.makedirs(directory, exist_ok=True)
        print(f"   ✅ Output directory: {file_name}")
        with NamedTemporaryFile(prefix='.memcpg-', suffix='.partial.h5', dir=file_name, delete=False) as pending:
            pending_path = Path(pending.name)
        archive = hdf5.File(pending_path, 'w')
        archive.attrs['format'] = 'memCPG consolidated run'
        archive.attrs['format_version'] = 1
        archive.attrs['complete'] = False

    print(f"   Feedback gains: Ia={IA_WEIGHT_SCALE}, Ib inhibition={IB_INHIB_WEIGHT_SCALE}")
    print(f"   Step inputs: {STEP_INPUTS} (CUT schedule={SCHEDULE_CUT}, Ib schedule={SCHEDULE_IB})")
    print(f"   Live feedback: CUT={LIVE_CUT}, Ib={LIVE_IB}")

    for i in range(versions):
        print(f"🔄 [rank {rank}] VERSION {i + 1}/{versions} START")
        logging.info(f"=== VERSION {i + 1} START ===")

        try:
            version_archive = archive
            if archive is not None and i:
                version_archive = archive.create_group(f'versions/v{i}')
            print(f"   Creating CPG network...")
            random.seed(RANDOM_SEED + rank)
            np.random.seed(RANDOM_SEED + rank)
            LEG_L = LEG(speed, bs_fr, 100, step_number, N, leg_l=True)

            random.seed(RANDOM_SEED + rank)
            np.random.seed(RANDOM_SEED + rank)
            LEG_R = LEG(speed, bs_fr, 100, step_number, N, leg_l=False)

            bs_cmd = None
            if NEURAL_FEEDBACK:
                mode = replace(WALK, InE_to_RG_F_weight=NEURAL_RG_INHIB_WEIGHT,
                               InF_to_RG_E_weight=NEURAL_RG_INHIB_WEIGHT)
                apply_bs_mode_to_cpg(LEG_L, LEG_R, mode)
            else:
                bs_cmd = create_connect_bs_command(LEG_L, LEG_R, mode=WALK)
            add_external_connections(LEG_L, LEG_R, mode=WALK)

            LEG_L.add_ia_pathway(defer_spindles=True)
            LEG_R.add_ia_pathway(defer_spindles=True)
            if not NEURAL_FEEDBACK:
                LEG_L.connect_ia_spindles()
                LEG_R.connect_ia_spindles()
            treadmill = None
            if TREADMILL_ENABLED:
                from treadmill_mechanics import TreadmillCoupling
                from treadmill_feedback import TreadmillFeedback, TreadmillReceptors
                LEG_L.add_proximal_muscles()
                LEG_R.add_proximal_muscles()
                legs = (LEG_L, LEG_R)
                if NEURAL_FEEDBACK:
                    for leg in legs:
                        leg.add_neural_locomotor_inputs()
                    for leg in legs:
                        leg.add_flexor_load_inhibition()
                    for leg in legs:
                        leg.add_hip_extensor_feedback()
                    # Preserve existing GIDs on both sides (used to seed the wiring).
                    for leg in legs:
                        leg.add_partial_support_inhibition()
                    feedback = TreadmillReceptors(legs)
                else:
                    feedback = TreadmillFeedback(legs, cut=LIVE_CUT, ib=LIVE_IB)
                treadmill = TreadmillCoupling(h, pc, legs,
                                              float(os.environ.get('CPG_TREADMILL_DT_MS', '1')),
                                              time_sim, feedback=feedback)
            save_run_metadata((LEG_L, LEG_R), treadmill, archive=version_archive)
            if treadmill is not None and version_archive is not None:
                treadmill.record_history = partial(append_treadmill_history, version_archive.create_group('mechanics'))
            feedback_cell_recorders = {}
            for leg, label in ((LEG_L, 'left'), (LEG_R, 'right')):
                pools = (('Ia_int_E', leg.Ia_E), ('Ia_int_F', leg.Ia_F),
                         ('R_E', leg.R_E), ('R_F', leg.R_F),
                         ('Ia_aff_E', leg.Ia_aff_E), ('Ia_aff_F', leg.Ia_aff_F),
                         ('RG_E', leg.RG_E), ('RG_F', leg.RG_F))
                if treadmill is not None:
                    pools += (('CV', leg.CV), ('Ib_aff_E', leg.Ib_aff_E), ('Ib_aff_F', leg.Ib_aff_F))
                if NEURAL_FEEDBACK:
                    pools += (('Ia_hip_F', leg.Ia_hip_F), ('Ia_hip_E', leg.Ia_hip_E),
                              ('In_hip_E', leg.In_hip_E), ('InE', leg.InE), ('InF', leg.InF),
                              ('In_load_F', leg.In_load_F), ('In_support_F', leg.In_support_F),
                              ('In1', leg.In1), ('V0d', leg.V0d), ('V0v', leg.V0v),
                              ('V2a', leg.V2a))
                    pools += tuple((f'PF_{group}', gids) for group, gids in leg.treadmill_patterns.items())
                    pools += tuple((name, gids) for gids, name in leg.motogroups)
                for pool_name, gids in pools:
                    netcons, vectors = cell_output_spike_record(gids)
                    leg.netcons.extend(netcons)
                    feedback_cell_recorders[(label, pool_name)] = vectors
            joints = ()
            if JOINT_ENABLED:
                joints = (LegJoint(LEG_L, pc, JOINT_PARAMETERS),
                          LegJoint(LEG_R, pc, JOINT_PARAMETERS))
                print(f'   Joint mechanics enabled, exchange={JOINT_EXCHANGE_MS} ms')
                logging.info('Joint mechanics: %s', JOINT_PARAMETERS)
            #create_connect_bs(LEG_R, LEG_L)
            #add_external_connections(LEG_R, LEG_L)
            print(f"   ✅ CPG network created successfully")
            logging.info("CPG created successfully")

            # Synchronize after network creation
            pc.barrier()

            print(f"   Setting up voltage recorders...")
            motorecorders_l = []
            motorecorders_mem_l = []
            musclerecorders_l = []
            muscle_units_recorders_l = []
            muscle_am_recorders_l = []
            force_recorders_l = []
            affrecorders_l = []
            recorders_l = []

            motorecorders_r = []
            motorecorders_mem_r = []
            musclerecorders_r = []
            muscle_units_recorders_r = []
            muscle_am_recorders_r = []
            force_recorders_r = []
            affrecorders_r = []
            recorders_r = []

            setup_recorders(LEG_L, motorecorders_mem_l, 'motogroups', 'motor')
            setup_recorders(LEG_R, motorecorders_mem_r, 'motogroups', 'motor')
            setup_recorders(LEG_L, affrecorders_l, 'affgroups', 'afferent')
            setup_recorders(LEG_R, affrecorders_r, 'affgroups', 'afferent')
            setup_recorders(LEG_L, recorders_l, 'intgroups', 'interneuron')
            setup_recorders(LEG_R, recorders_r, 'intgroups', 'interneuron')

            # print(f"      Setting up muscle recorders...")
            for group in getattr(LEG_L, "musclegroups"):
                musclerecorders_l.append(spike_record(group[k_nrns]))
                force_recorders_l.append(force_record(group[k_nrns]))
                muscle_units_recorders_l.append(spike_record(group[k_nrns], location='muscle'))
                muscle_am_recorders_l.append(spike_record(group[k_nrns], location='am'))
            for group in LEG_R.musclegroups:
                musclerecorders_r.append(spike_record(group[k_nrns]))
                force_recorders_r.append(force_record(group[k_nrns]))
                muscle_units_recorders_r.append(spike_record(group[k_nrns], location='muscle'))
                muscle_am_recorders_r.append(spike_record(group[k_nrns], location='am'))
            print(f"      ✅ {len(musclerecorders_l)} muscle recorder groups")

            # print(f"      Setting up Ib generator recorders...")
            # vel_vecs_recorders = velocity_record(cpg_ex.gener_Ibgids, attr='_ref_vel')
            # v0_vecs_recorders = velocity_record(cpg_ex.gener_Ibgids, attr='_ref_v0')
            # print(f"      ✅ {len(vel_vecs_recorders)} Ib generator recorders")

            print(f"   ✅ All recorders set up successfully")
            logging.info("Added recorders")

            # Synchronize before simulation
            pc.barrier()

            logging.info(f"[version {i + 1}] simulation start")
            sim_time_sec = prun(speed, step_number, joints, treadmill)
            logging.info(f"[version {i + 1}] simulation time: {sim_time_sec:.3f} s")

            logging.info("Simulation done")

            print(f"   💾 Saving results...")
            save_joint_recordings(joints, i, archive=version_archive)
            if treadmill is not None:
                rg_spikes = gather_rg_spikes(feedback_cell_recorders) if NEURAL_FEEDBACK else None
                save_treadmill_recordings(treadmill, i, archive=version_archive, rg_spikes=rg_spikes)

            left_raw = []
            right_raw = []
            for group, recorder in zip(LEG_L.intgroups, recorders_l):
                trace = gather_population_average(group[k_nrns], recorder)
                if rank == 0 and trace is not None and trace.size:
                    left_raw.append((group[k_name], trace))
            for group, recorder in zip(LEG_R.intgroups, recorders_r):
                trace = gather_population_average(group[k_nrns], recorder)
                if rank == 0 and trace is not None and trace.size:
                    right_raw.append((group[k_name], trace))

            plot_series, left_count = build_overview_series(left_raw, right_raw)
            if rank == 0 and plot_series:
                overview_path = f'./{file_name}/overview_v{i}.png'
                draw_overview_plot(
                    t_values=np.arange(0.0, time_sim + h.dt * 0.5, h.dt, dtype=np.float32),
                    labeled_traces=plot_series,
                    output_path=overview_path,
                    title=f'Overview, speed={speed}, bs={bs_fr}, version={i}',
                    separator_after=left_count
                )
                print(f"      ✅ Overview saved: {overview_path}")

            if rank == 0:
                t_arr = np.arange(0.0, time_sim + h.dt * 0.5, h.dt, dtype=np.float32)
                time_data = version_archive.create_dataset('electrical_time_ms', data=t_arr, compression='gzip')
                time_data.attrs['units'] = 'ms'
                with open(f'./{file_name}/time.txt', 'w') as time_file:
                    for time_val in t_arr:
                        time_file.write(str(time_val) + "\n")
                del t_arr

            save_trace = partial(spikeout, archive=version_archive)
            save_spike_times = partial(generator_spikeout, archive=version_archive)
            for group, recorder in zip(LEG_L.musclegroups, musclerecorders_l):
                save_trace(group[k_nrns], group[k_name], i, recorder, "left")
            for group, recorder in zip(LEG_L.motogroups, motorecorders_mem_l):
                save_trace(group[k_nrns], 'mem_{}'.format(group[k_name]), i, recorder, "left")
            for group, recorder in zip(LEG_L.affgroups, affrecorders_l):
                save_trace(group[k_nrns], group[k_name], i, recorder, "left")
            for group, recorder in zip(LEG_L.intgroups, recorders_l):
                save_trace(group[k_nrns], group[k_name], i, recorder, "left")
            for group, recorder in zip(LEG_L.musclegroups, force_recorders_l):
                save_trace(group[k_nrns], 'force_{}'.format(group[k_name]), i, recorder, "left")
            for group, recorder in zip(LEG_L.musclegroups, muscle_units_recorders_l):
                save_trace(group[k_nrns], 'units_{}'.format(group[k_name]), i, recorder, "left")
            for group, recorder in zip(LEG_L.musclegroups, muscle_am_recorders_l):
                save_trace(group[k_nrns], 'am_{}'.format(group[k_name]), i, recorder, "left")

            for group, recorder in zip(LEG_R.musclegroups, musclerecorders_r):
                save_trace(group[k_nrns], group[k_name], i, recorder, "right")
            for group, recorder in zip(LEG_R.motogroups, motorecorders_mem_r):
                save_trace(group[k_nrns], 'mem_{}'.format(group[k_name]), i, recorder, "right")
            for group, recorder in zip(LEG_R.affgroups, affrecorders_r):
                save_trace(group[k_nrns], group[k_name], i, recorder, "right")
            for group, recorder in zip(LEG_R.intgroups, recorders_r):
                save_trace(group[k_nrns], group[k_name], i, recorder, "right")
            for group, recorder in zip(LEG_R.musclegroups, force_recorders_r):
                save_trace(group[k_nrns], 'force_{}'.format(group[k_name]), i, recorder, "right")
            for group, recorder in zip(LEG_R.musclegroups, muscle_units_recorders_r):
                save_trace(group[k_nrns], 'units_{}'.format(group[k_name]), i, recorder, "right")
            for group, recorder in zip(LEG_R.musclegroups, muscle_am_recorders_r):
                save_trace(group[k_nrns], 'am_{}'.format(group[k_name]), i, recorder, "right")

            for leg, label in ((LEG_L, 'left'), (LEG_R, 'right')):
                if bs_cmd is not None:
                    cut_gids = [gid for group in leg.dict_CV_gener.values() for gid in group]
                    if treadmill is not None:
                        side = 'L' if leg.leg_l else 'R'
                        cut_gids.extend(treadmill.feedback.cut_gids[side])
                    command_gids = bs_cmd.left_cmd_gids if label == 'left' else bs_cmd.right_cmd_gids
                    for pathway, gids in (('Ia', leg.gener_Iagids), ('Ib', leg.gener_Ibgids),
                                          ('CUT', cut_gids), ('BS', command_gids)):
                        gid_set = set(gids)
                        save_spike_times([(gid, vec) for gid, vec in leg.gen_spike_vectors
                                            if gid in gid_set], pathway, i, label)
                for (recorded_leg, pool_name), vectors in feedback_cell_recorders.items():
                    if recorded_leg == label:
                        save_spike_times(vectors, pool_name, i, label)

            # spikeout(cpg_ex.gener_Ibgids, 'vel', i, vel_vecs_recorders)
            # spikeout(cpg_ex.gener_Ibgids, 'v0', i, v0_vecs_recorders)
            # print(f"      ✅ Spike data saved")

            del (motorecorders_mem_l, motorecorders_mem_r,
                 affrecorders_l, affrecorders_r,
                 recorders_l, recorders_r,
                 musclerecorders_l, musclerecorders_r,
                 force_recorders_l, force_recorders_r,
                 muscle_units_recorders_l, muscle_units_recorders_r,
                 muscle_am_recorders_l, muscle_am_recorders_r)
            gc.collect()

            logging.info(f"      Saving STDP weight changes...")
            save_stdp_weights(LEG_L, STDP_DIR_LEFT, i, version_archive)
            save_stdp_weights(LEG_R, STDP_DIR_RIGHT, i, version_archive)
            if archive is not None:
                archive.flush()

            print(f"   ✅ All results saved successfully")
            logging.info("Results recorded")

            print(f"🏁 [rank {rank}] VERSION {i + 1} COMPLETED SUCCESSFULLY")

        except Exception as version_error:
            if archive is not None:
                archive.close()
            print(f"❌ [rank {rank}] VERSION {i + 1} FAILED: {version_error}")
            logging.error(f"Version {i + 1} error: {version_error}")
            import traceback

            print(f"Traceback: {traceback.format_exc()}")
            raise

    if archive is not None:
        archive.attrs['complete'] = True
        archive.close()
        pending_path.chmod(S_IMODE(Path(file_name, 'run_config.json').stat().st_mode))
        pending_path.replace(archive_path)
        print(f'   ✅ Consolidated results saved to {archive_path}')
    print(f"🏁 [rank {rank}] MAIN EXECUTION FINISHED")
    logging.info("=== MAIN EXECUTION END ===")
    finish()
